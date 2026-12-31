# fpl-oracle-bench

Public, timestamped, pre-deadline-frozen Fantasy Premier League (FPL) player projections scored using the [`fplbench.com`](https://www.fplbench.com/) methodology — built to track how **FPL Oracle** (`super_v3_g13_fcavail`) performs against **Official FPL `ep_next`** and **`fpl-forecast`** with zero hindsight.

- **Live FPL Entry:** [`1085141` — *Red Djed Redemption*](https://fantasy.premierleague.com/entry/1085141/history) (`2025/26`: `7.13M` → `2026/27 GW18`: **`13,518` OR**, Top `0.12%`, `8` consecutive green arrows from GW11 `780k`)
- **Latest Frozen Forecast:** [`predictions/gw19.csv`](predictions/gw19.csv) — **695 players**, frozen **`37.22h` before GW19 deadline** (`2027-01-01T18:30:00Z`)
- **SHA-256 Checksum:** `a4e164fa8d8543429e182d965849e7f67a30237529705f9a4ad3737848966aeb` ([`predictions/gw19.sha256`](predictions/gw19.sha256))

---

## Model Overview (FPL Oracle `super_v3_g13_fcavail`)

A 4-family ensemble trained strictly chronologically (no future leakage):
1. **Family A (`HB + JointMC`, `0.1556`):** Hierarchical Bayesian partial-pooling + scoreline-coupled full-match Monte Carlo simulator.
2. **Family B (`v11` Component GBDTs, `0.4422`):** Decomposed minutes, attacking, defending/CS, exact `DEFCON` (`>=10` CBIT DEF / `>=12` CBIRT MID+FWD), bonus, and cards/saves models with sharp bookmaker odds (`BFEClose` / `avg_1x2` / goalscorer de-vigging).
3. **Family C (`DirectPos`, `0.1222`):** Position-specific direct regressors (`LGBM_ET + XGB + CatBoost + Ridge`).
4. **Family D (`Two-Expert G13`, `0.2800`):** Two-stage `P(60+) * E[pts|60+] + P(1..59) * E[pts|1..59]` with healthy-minutes and lagged-ownership features.

---

## Evaluation Methodology (`fplbench.com` Compatible)

Every gameweek is scored on the exact `fplbench` metric set (`missing predictions = 0.0`):
- **`RMSE` / `MAE` (`sel >= 1%`):** Players with a fixture in GW `g` and `selected_by_percent >= 1.0%` (plus `All` fixture players).
- **`NDCG@15`:** Across all players with a fixture (`gain = max(0, actual_pts)`).
- **`Top-15` Accuracy:** `|PredTop15 ∩ ActualTop15| / 15` across all players with a fixture.
- **`£100.0m` Free Hit Pts:** Official-rules 15-man squad (`2 GKP / 5 DEF / 5 MID / 3 FWD`, max `3`/club, max `£100.0m`, legal XI) optimized via PuLP/CBC using `fplbench` role weights (`C ×2.0`, `VC ×1.0322`, `XI ×1.0`, `Bench GK ×0.0194`, `Bench 1/2/3 ×0.2603 / ×0.0751 / ×0.0165`), scored on actual points with FPL autosubs and `C → VC` rollover.

---

## Verified Holdout Scoreboard (`GW8–GW18`, Real Pre-Deadline Frozen Files)

### Paired Summary: `fpl_oracle` vs `Official ep_next` (`11` GWs: `GW8–GW18`)

| Provider | GWs | `RMSE` (`sel>=1%`) | `MAE` (`sel>=1%`) | `RMSE` (All) | `NDCG@15` | `Top-15` | `£100m` FH Total | Avg FH/GW |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fpl_oracle`** | `11` | **`3.2542`** *(10/11 wins)* | **`2.2810`** *(10/11 wins)* | **`2.1111`** | **`0.3756`** | **`0.1333`** | **`653`** *(6/11 wins)* | **`59.36`** |
| `official_ep_next` | `11` | `3.4854` *(1/11)* | `2.3758` *(1/11)* | `2.2531` | `0.3365` | `0.1030` | `590` *(5/11)* | `53.64` |

### Head-to-Head vs `fpl-forecast` (`2` GWs Captured: `GW17–GW18`)

| Provider | GWs | `RMSE` (`sel>=1%`) | `MAE` (`sel>=1%`) | `NDCG@15` | `Top-15` | `£100m` FH Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fpl_oracle`** | `17–18` | `3.3489` | `2.3248` | **`0.4515`** | **`0.2334`** | **`143`** (`56 + 87`) |
| `fpl_forecast` | `17–18` | **`3.2484`** | **`2.2630`** | `0.4466` | `0.1667` | `133` (`41 + 92`) |
| `official_ep_next` | `17–18` | `3.6232` | `2.4551` | `0.2885` | `0.0667` | `96` (`35 + 61`) |

### Gameweek-by-Gameweek Ledger (`GW7–GW18`)

Full CSV: [`results/historical_ledger.csv`](results/historical_ledger.csv) · JSON summary: [`results/summary.json`](results/summary.json)

| GW | `fpl_oracle` Model | Oracle `RMSE` (`sel>=1%`) | `ep_next` `RMSE` | Oracle `FH` | `ep_next` `FH` | `fpl_forecast` `FH` | Oracle `C` (`pts`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **GW7** | `v2026.10.16.1307` | `3.1276` | — | `77` | — | — | Haaland (`13`) |
| **GW8** | `v2026.10.18.1352` | **`3.2970`** | `3.8037` | **`42`** | `32` | — | B.Fernandes (`0`) |
| **GW9** | `v2026.10.22.0328` | **`2.8113`** | `3.1062` | `60` | **`67`** | — | Haaland (`2`) |
| **GW10** | `v2026.10.26.1532` | **`3.3119`** | `3.5450` | `59` | **`71`** | — | Rogers (`2`) |
| **GW11** | `v2026.11.03.1525` | **`3.2853`** | `3.4514` | **`41`** | `30` | — | Thiago (`0`) |
| **GW12** | `v2026.11.09.1511` | **`3.3058`** | `3.4836` | **`46`** | `34` | — | Groß (`2`) |
| **GW13** | `v2026.11.26.1118` | **`2.9361`** | `3.2669` | `59` | **`71`** | — | Haaland (`8`) |
| **GW14** | `v2026.11.26.1118` | **`3.2716`** | `3.5990` | **`72`** | `38` | — | B.Fernandes (`16`) |
| **GW15** | `v2026.11.26.1118` | `3.5896` | **`3.4242`** | `47` | **`66`** | — | B.Fernandes (`3`) |
| **GW16** | `v2026.11.26.1118` | **`3.2894`** | `3.4128` | `84` | **`85`** | — | Groß (`8`) |
| **GW17** | `v2026.12.20.0533` | **`3.1251`** | `3.3321` | **`56`** | `35` | `41` | B.Fernandes (`6`) |
| **GW18*** | `v2026.12.24.1015` | **`3.5727`** | `3.9142` | `87` | `61` | **`92`** | B.Fernandes (`8`) |

### Honest Caveats
1. **GW18 provisional flag:** `GW18` was scored while `data_checked=False` (`2026-12-31T05:11Z`); minor final bonus adjustments may shift GW18 by ~1–2 pts once officially finalized.
2. **Historical `sel >= 1%` & prices (`GW7–GW18`):** Because pre-GW ownership wasn't separately archived in early snapshots, `GW7–GW18` backfill uses current `selected_by_percent` (`n=176` players) and current `now_cost` identically across all providers for strict parity. **Starting `GW19`, every CSV freezes exact pre-deadline `selected_by_percent` and `now_cost` inline.**
3. **Known model weakness:** Raw `£12m+` elites suffer mild mean compression (`~-1.1` to `-1.5` bias across GW1–16 OOT), which we track explicitly alongside `Top-15` and `NDCG@15`.
4. **GW19 snapshot note:** [`predictions/gw19.csv`](predictions/gw19.csv) was exported **`37.22h` before the GW19 deadline** (`v2026.12.29.0516`, prior to final GW18 `data_checked` refit and late Friday presser quotes). Files in `predictions/` are never silently overwritten after commit.

---

## Latest Frozen Forecast: GW19 Top 10 (`predictions/gw19.csv`)

| Rank | Player | Club | Pos | Price | `xP` | `p10 – p90` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | **Haaland** | `MCI` | `FWD` | `£15.9m` | **`6.269`** | `2.37 – 13.41` |
| 2 | **Ødegaard** | `ARS` | `MID` | `£6.9m` | **`5.730`** | `2.09 – 10.91` |
| 3 | **Gibbs-White** | `NFO` | `MID` | `£7.9m` | **`5.613`** | `2.13 – 10.56` |
| 4 | **Isak** | `LIV` | `FWD` | `£9.1m` | **`5.605`** | `1.84 – 12.51` |
| 5 | **Havertz** | `ARS` | `FWD` | `£7.6m` | **`5.437`** | `1.77 – 12.11` |
| 6 | **Szoboszlai** | `LIV` | `MID` | `£6.9m` | **`5.353`** | `1.87 – 10.33` |
| 7 | **Palmer** | `CHE` | `MID` | `£9.5m` | **`5.230`** | `1.85 – 10.06` |
| 8 | **Rogers** | `CHE` | `MID` | `£8.1m` | **`5.157`** | `1.83 – 9.92` |
| 9 | **Wirtz** | `LIV` | `MID` | `£8.0m` | **`5.145`** | `0.00 – 10.28` |
| 10 | **Gabriel** | `ARS` | `DEF` | `£8.4m` | **`5.128`** | `1.21 – 10.75` |

---

## Reproducibility & Integrity Verification

```bash
# Verify GW19 checksum matches committed predictions
sha256sum -c predictions/gw19.sha256

# Re-score any finalized GW using official FPL API data
python score_fplbench.py --gw 19
```
