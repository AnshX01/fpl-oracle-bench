"""
Export a pre-deadline frozen FPL Oracle gameweek forecast into the public
fplbench-compatible CSV format with SHA-256 checksum and metadata sidecar.

Usage:
    python export_gw.py --gw 19 --source "C:/Users/anshw/Documents/fpl-oracle/data/holdout/gw19_predictions.json"
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

POS_MAP = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
ROOT = Path(__file__).resolve().parent


def fetch_json(url: str) -> dict | list:
    req = urllib.request.Request(url, headers={"User-Agent": "fpl-oracle-bench/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read())


def export_gameweek(gw: int, source_json: Path, out_dir: Path | None = None, allow_overwrite: bool = False) -> Path:
    dest_dir = out_dir or (ROOT / "predictions")
    dest_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dest_dir / f"gw{gw}.csv"
    sha_path = dest_dir / f"gw{gw}.sha256"
    meta_path = dest_dir / f"gw{gw}_meta.json"

    if csv_path.exists() and not allow_overwrite:
        raise FileExistsError(f"{csv_path} already exists (frozen files are immutable unless --overwrite is passed).")

    src = json.loads(source_json.read_text(encoding="utf-8"))
    if int(src.get("gameweek", -1)) != gw:
        raise ValueError(f"Source gameweek {src.get('gameweek')} does not match --gw {gw}")

    bs = fetch_json("https://fantasy.premierleague.com/api/bootstrap-static/")
    teams = {t["id"]: t["short_name"] for t in bs["teams"]}
    elems = {e["id"]: e for e in bs["elements"]}
    ev = next((e for e in bs["events"] if e["id"] == gw), None)
    deadline_utc = src.get("deadline_utc") or (ev["deadline_time"] if ev else None)

    fx = fetch_json(f"https://fantasy.premierleague.com/api/fixtures/?event={gw}")
    teams_with_fixture = {f["team_h"] for f in fx} | {f["team_a"] for f in fx}

    rows = []
    for p in src.get("predictions", []):
        eid = int(p["element"])
        e = elems.get(eid)
        if not e:
            continue
        xp = float(p["expected_points"])
        if xp != xp:  # NaN guard
            continue
        has_fx = 1 if e["team"] in teams_with_fixture else 0
        rows.append(
            {
                "element_id": eid,
                "web_name": e["web_name"],
                "team": teams.get(e["team"], ""),
                "pos": POS_MAP.get(e["element_type"], ""),
                "now_cost": round(e["now_cost"] / 10.0, 1),
                "selected_by_percent": float(e["selected_by_percent"]),
                "has_fixture": has_fx,
                "status": e["status"],
                "chance_of_playing": e["chance_of_playing_next_round"]
                if e["chance_of_playing_next_round"] is not None
                else 100,
                "xp": round(xp, 3),
                "p10": round(float(p.get("p10", 0.0)), 3),
                "p50": round(float(p.get("p50", 0.0)), 3),
                "p90": round(float(p.get("p90", 0.0)), 3),
            }
        )

    rows.sort(key=lambda r: (-r["xp"], r["element_id"]))
    fieldnames = [
        "element_id",
        "web_name",
        "team",
        "pos",
        "now_cost",
        "selected_by_percent",
        "has_fixture",
        "status",
        "chance_of_playing",
        "xp",
        "p10",
        "p50",
        "p90",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    sha_path.write_text(f"{digest}  {csv_path.name}\n", encoding="utf-8")

    now_utc = datetime.now(timezone.utc)
    lead_hours = None
    if deadline_utc:
        dl_dt = datetime.fromisoformat(deadline_utc.replace("Z", "+00:00"))
        lead_hours = round((dl_dt - now_utc).total_seconds() / 3600.0, 2)

    meta = {
        "gameweek": gw,
        "exported_at_utc": now_utc.isoformat(),
        "source_frozen_at_utc": src.get("frozen_at"),
        "deadline_utc": deadline_utc,
        "hours_before_deadline_at_export": lead_hours,
        "model_version": src.get("model_version"),
        "manifest_hash": src.get("manifest_hash"),
        "snapshot_id": src.get("snapshot_id"),
        "player_count": len(rows),
        "players_with_fixture": sum(r["has_fixture"] for r in rows),
        "csv_sha256": digest,
        "top_10_by_xp": [
            {"element_id": r["element_id"], "web_name": r["web_name"], "team": r["team"], "pos": r["pos"], "now_cost": r["now_cost"], "xp": r["xp"]}
            for r in rows[:10]
        ],
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(rows)} players -> {csv_path} (SHA-256: {digest[:16]}..., {lead_hours}h pre-deadline)")
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export frozen FPL Oracle predictions to public fplbench CSV format.")
    parser.add_argument("--gw", type=int, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    export_gameweek(args.gw, args.source, allow_overwrite=args.overwrite)


if __name__ == "__main__":
    main()
