"""
Independent fplbench-methodology scorer for FPL projection providers.

Metrics (matching fplbench.com methodology):
  - rmse_sel1 / mae_sel1 : RMSE & MAE on players with a fixture and selected_by_percent >= 1.0%
  - rmse_all  / mae_all  : RMSE & MAE on all players with a fixture
  - ndcg15               : NDCG@15 across all players with a fixture (gain = max(0, actual_pts))
  - top15_acc            : |PredTop15 ∩ ActualTop15| / 15 across all players with a fixture
  - fh_pts               : Official-rules £100.0m 15-man Free Hit squad (max 3/club) optimized
                           with fplbench role weights: C=2.0, VC=1.0322, XI=1.0,
                           Bench GK=0.0194, Bench 1/2/3=0.2603 / 0.0751 / 0.0165,
                           scored using actual points with autosubs & C->VC rollover.
  - cap_pts              : Actual points of top-predicted captain candidate (doubled = 2x).

Note: Missing player predictions default to 0.0 per fplbench rules.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pulp

POS_MAP = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
ROOT = Path(__file__).resolve().parent

W_CAP = 2.0
W_VC = 1.0322
W_XI = 1.0
W_BGK = 0.0194
W_B1 = 0.2603
W_B2 = 0.0751
W_B3 = 0.0165


def fetch_json(url: str) -> dict | list:
    req = urllib.request.Request(url, headers={"User-Agent": "fpl-oracle-bench/1.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read())


def load_csv_preds(path: Path) -> dict[int, float]:
    out: dict[int, float] = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[int(row["element_id"])] = float(row["xp"])
    return out


def load_oracle_holdout(path: Path) -> tuple[dict[int, float], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    preds = {int(r["element"]): float(r["expected_points"]) for r in data.get("predictions", [])}
    return preds, {
        "model_version": data.get("model_version"),
        "frozen_at": data.get("frozen_at"),
        "deadline_utc": data.get("deadline_utc"),
        "source_kind": data.get("source_kind"),
    }


def load_official_ep(path: Path) -> dict[int, float]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[int, float] = {}
    for row in data.get("elements", []):
        ep = row.get("ep_next")
        eid = row.get("element", row.get("id"))
        if ep is not None and eid is not None:
            try:
                out[int(eid)] = float(ep)
            except (TypeError, ValueError):
                pass
    return out


def load_fpl_forecast(path: Path) -> dict[int, float]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {int(k): float(v) for k, v in data.get("predictions", {}).items()}


def solve_fplbench_fh(
    player_ids: list[int],
    pred_map: dict[int, float],
    meta: dict[int, dict[str, Any]],
    actual_pts: dict[int, int],
    actual_min: dict[int, int],
    budget_m: float = 100.0,
) -> dict[str, Any]:
    """Optimize a legal £100.0m 15-man Free Hit squad using fplbench role weights."""
    prob = pulp.LpProblem("fplbench_fh", pulp.LpMaximize)
    s = {i: pulp.LpVariable(f"s_{i}", cat="Binary") for i in player_ids}
    xi = {i: pulp.LpVariable(f"x_{i}", cat="Binary") for i in player_ids}
    cap = {i: pulp.LpVariable(f"c_{i}", cat="Binary") for i in player_ids}
    vc = {i: pulp.LpVariable(f"v_{i}", cat="Binary") for i in player_ids}
    b1 = {i: pulp.LpVariable(f"b1_{i}", cat="Binary") for i in player_ids}
    b2 = {i: pulp.LpVariable(f"b2_{i}", cat="Binary") for i in player_ids}
    b3 = {i: pulp.LpVariable(f"b3_{i}", cat="Binary") for i in player_ids}
    bgk = {i: pulp.LpVariable(f"bg_{i}", cat="Binary") for i in player_ids}

    prob += pulp.lpSum(
        pred_map.get(i, 0.0)
        * (
            W_XI * xi[i]
            + (W_CAP - W_XI) * cap[i]
            + (W_VC - W_XI) * vc[i]
            + W_BGK * bgk[i]
            + W_B1 * b1[i]
            + W_B2 * b2[i]
            + W_B3 * b3[i]
        )
        for i in player_ids
    )

    prob += pulp.lpSum(s.values()) == 15
    prob += pulp.lpSum(meta[i]["cost_m"] * s[i] for i in player_ids) <= budget_m + 1e-6
    for pos, cnt in [("GKP", 2), ("DEF", 5), ("MID", 5), ("FWD", 3)]:
        prob += pulp.lpSum(s[i] for i in player_ids if meta[i]["pos"] == pos) == cnt
    for tm in {meta[i]["team"] for i in player_ids}:
        prob += pulp.lpSum(s[i] for i in player_ids if meta[i]["team"] == tm) <= 3

    prob += pulp.lpSum(xi.values()) == 11
    prob += pulp.lpSum(xi[i] for i in player_ids if meta[i]["pos"] == "GKP") == 1
    prob += pulp.lpSum(xi[i] for i in player_ids if meta[i]["pos"] == "DEF") >= 3
    prob += pulp.lpSum(xi[i] for i in player_ids if meta[i]["pos"] == "DEF") <= 5
    prob += pulp.lpSum(xi[i] for i in player_ids if meta[i]["pos"] == "MID") >= 2
    prob += pulp.lpSum(xi[i] for i in player_ids if meta[i]["pos"] == "MID") <= 5
    prob += pulp.lpSum(xi[i] for i in player_ids if meta[i]["pos"] == "FWD") >= 1
    prob += pulp.lpSum(xi[i] for i in player_ids if meta[i]["pos"] == "FWD") <= 3

    prob += pulp.lpSum(cap.values()) == 1
    prob += pulp.lpSum(vc.values()) == 1
    prob += pulp.lpSum(bgk.values()) == 1
    prob += pulp.lpSum(b1.values()) == 1
    prob += pulp.lpSum(b2.values()) == 1
    prob += pulp.lpSum(b3.values()) == 1

    for i in player_ids:
        prob += xi[i] <= s[i]
        prob += cap[i] <= xi[i]
        prob += vc[i] <= xi[i]
        prob += cap[i] + vc[i] <= xi[i]
        if meta[i]["pos"] == "GKP":
            prob += xi[i] + bgk[i] == s[i]
            prob += b1[i] == 0
            prob += b2[i] == 0
            prob += b3[i] == 0
        else:
            prob += bgk[i] == 0
            prob += xi[i] + b1[i] + b2[i] + b3[i] == s[i]

    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[prob.status] != "Optimal":
        raise RuntimeError(f"FH MILP status: {pulp.LpStatus[prob.status]}")

    xi_ids = [i for i in player_ids if pulp.value(xi[i]) > 0.5]
    cap_id = next(i for i in player_ids if pulp.value(cap[i]) > 0.5)
    vc_id = next(i for i in player_ids if pulp.value(vc[i]) > 0.5)
    bgk_id = next(i for i in player_ids if pulp.value(bgk[i]) > 0.5)
    b1_id = next(i for i in player_ids if pulp.value(b1[i]) > 0.5)
    b2_id = next(i for i in player_ids if pulp.value(b2[i]) > 0.5)
    b3_id = next(i for i in player_ids if pulp.value(b3[i]) > 0.5)

    # Apply official FPL autosubs + C->VC rollover
    eff_xi = list(xi_ids)
    gk_xi = next(i for i in eff_xi if meta[i]["pos"] == "GKP")
    if actual_min.get(gk_xi, 0) == 0 and actual_min.get(bgk_id, 0) > 0:
        eff_xi[eff_xi.index(gk_xi)] = bgk_id

    used_bench = set()
    bench_order = [b1_id, b2_id, b3_id]
    missing_out = [i for i in list(eff_xi) if meta[i]["pos"] != "GKP" and actual_min.get(i, 0) == 0]
    for out_id in missing_out:
        for bid in bench_order:
            if bid in used_bench or actual_min.get(bid, 0) == 0:
                continue
            cand = [bid if x == out_id else x for x in eff_xi]
            d_cnt = sum(1 for x in cand if meta[x]["pos"] == "DEF")
            m_cnt = sum(1 for x in cand if meta[x]["pos"] == "MID")
            f_cnt = sum(1 for x in cand if meta[x]["pos"] == "FWD")
            if d_cnt >= 3 and m_cnt >= 2 and f_cnt >= 1:
                eff_xi = cand
                used_bench.add(bid)
                break

    active_cap = cap_id
    if actual_min.get(cap_id, 0) == 0 and actual_min.get(vc_id, 0) > 0:
        active_cap = vc_id

    fh_pts = sum(actual_pts.get(i, 0) for i in eff_xi) + (actual_pts.get(active_cap, 0) if active_cap in eff_xi else 0)
    return {
        "fh_pts": int(fh_pts),
        "captain": meta[cap_id]["name"],
        "captain_pts": int(actual_pts.get(cap_id, 0)),
        "active_captain": meta[active_cap]["name"],
        "squad_cost_m": round(sum(meta[i]["cost_m"] for i in xi_ids + [bgk_id, b1_id, b2_id, b3_id]), 1),
    }


def score_provider(
    pred_map: dict[int, float],
    fixture_ids: list[int],
    sel1_ids: list[int],
    meta: dict[int, dict[str, Any]],
    actual_pts: dict[int, int],
    actual_min: dict[int, int],
    all_league_ids: list[int],
) -> dict[str, Any]:
    # Missing predictions default to 0.0 per fplbench methodology
    def arr(ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        p = np.array([float(pred_map.get(i, 0.0)) for i in ids], dtype=float)
        y = np.array([float(actual_pts.get(i, 0)) for i in ids], dtype=float)
        return p, y

    p_all, y_all = arr(fixture_ids)
    e_all = p_all - y_all
    p_s1, y_s1 = arr(sel1_ids)
    e_s1 = p_s1 - y_s1

    # NDCG@15 & Top-15 across all players with a fixture
    ranked_pred = sorted(fixture_ids, key=lambda i: (-float(pred_map.get(i, 0.0)), i))[:15]
    ranked_act = sorted(fixture_ids, key=lambda i: (-actual_pts.get(i, 0), i))[:15]
    dcg = sum(max(0.0, float(actual_pts.get(pid, 0))) / math.log2(idx + 2) for idx, pid in enumerate(ranked_pred))
    idcg = sum(max(0.0, float(actual_pts.get(pid, 0))) / math.log2(idx + 2) for idx, pid in enumerate(ranked_act))
    ndcg15 = (dcg / idcg) if idcg > 0 else 0.0
    top15_acc = len(set(ranked_pred) & set(ranked_act)) / 15.0

    fh = solve_fplbench_fh(all_league_ids, pred_map, meta, actual_pts, actual_min, budget_m=100.0)
    return {
        "n_all": len(fixture_ids),
        "n_sel1": len(sel1_ids),
        "rmse_sel1": round(float(np.sqrt(np.mean(e_s1**2))), 4),
        "mae_sel1": round(float(np.mean(np.abs(e_s1))), 4),
        "bias_sel1": round(float(np.mean(e_s1)), 4),
        "rmse_all": round(float(np.sqrt(np.mean(e_all**2))), 4),
        "mae_all": round(float(np.mean(np.abs(e_all))), 4),
        "bias_all": round(float(np.mean(e_all)), 4),
        "ndcg15": round(float(ndcg15), 4),
        "top15_acc": round(float(top15_acc), 4),
        "fh_pts": fh["fh_pts"],
        "captain": fh["captain"],
        "captain_pts": fh["captain_pts"],
    }


def score_gameweek(gw: int, oracle_dir: Path | None = None) -> dict[str, Any]:
    bs = fetch_json("https://fantasy.premierleague.com/api/bootstrap-static/")
    fx = fetch_json(f"https://fantasy.premierleague.com/api/fixtures/?event={gw}")
    live = fetch_json(f"https://fantasy.premierleague.com/api/event/{gw}/live/")
    teams_with_fx = {f["team_h"] for f in fx} | {f["team_a"] for f in fx}
    teams = {t["id"]: t["short_name"] for t in bs["teams"]}

    meta = {
        e["id"]: {
            "name": e["web_name"],
            "team": e["team"],
            "team_short": teams[e["team"]],
            "pos": POS_MAP[e["element_type"]],
            "cost_m": e["now_cost"] / 10.0,
            "sel": float(e["selected_by_percent"]),
        }
        for e in bs["elements"]
    }
    actual_pts = {x["id"]: int(x["stats"]["total_points"]) for x in live["elements"]}
    actual_min = {x["id"]: int(x["stats"]["minutes"]) for x in live["elements"]}

    fixture_ids = [e["id"] for e in bs["elements"] if e["team"] in teams_with_fx and e["id"] in actual_pts]
    sel1_ids = [i for i in fixture_ids if meta[i]["sel"] >= 1.0]

    providers: dict[str, dict[int, float]] = {}
    info: dict[str, Any] = {}

    pub_csv = ROOT / "predictions" / f"gw{gw}.csv"
    if pub_csv.exists():
        providers["fpl_oracle"] = load_csv_preds(pub_csv)
    elif oracle_dir and (oracle_dir / "holdout" / f"gw{gw}_predictions.json").exists():
        pmap, imeta = load_oracle_holdout(oracle_dir / "holdout" / f"gw{gw}_predictions.json")
        providers["fpl_oracle"] = pmap
        info["fpl_oracle"] = imeta

    if oracle_dir:
        ep = load_official_ep(oracle_dir / "snapshots" / f"gw{gw}_official_ep.json")
        if ep:
            providers["official_ep_next"] = ep
        ff = load_fpl_forecast(oracle_dir / "benchmarks" / f"gw{gw}" / "fpl_forecast.json")
        if ff:
            providers["fpl_forecast"] = ff

    results = {}
    for name, pmap in providers.items():
        results[name] = score_provider(pmap, fixture_ids, sel1_ids, meta, actual_pts, actual_min, fixture_ids)
    return {"gw": gw, "info": info, "providers": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Score GW predictions with fplbench.com metrics.")
    parser.add_argument("--gw", type=int, required=True)
    parser.add_argument("--oracle-data", type=Path, default=Path(r"C:\Users\anshw\Documents\fpl-oracle\data"))
    args = parser.parse_args()
    res = score_gameweek(args.gw, args.oracle_data)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
