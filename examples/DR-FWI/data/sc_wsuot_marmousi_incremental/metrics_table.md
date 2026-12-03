# Marmousi-2 incremental refinement

Both origins: Stage1 150 + coarse Stage2 150 + fine Stage2 140 updates (smoke budgets excluded).
Previous HD is a historical reference with different budgets and regularization, not a single-factor ablation.

| Model | Full RMSE m/s | Center RMSE m/s | Center SSIM | Center deep RMSE m/s |
|---|---:|---:|---:|---:|
| 40m Stage2 WS | 510.48 | 349.08 | 0.49086 | 491.88 |
| Previous HD WS | 501.32 | 354.56 | 0.68017 | 539.54 |
| Incremental dip_l2 | 692.28 | 572.70 | 0.63735 | 964.47 |
| Incremental dip_ws_duot | 494.51 | 301.00 | 0.69651 | 459.30 |

| Model | 3000–3300 RMSE / bias m/s | 3300–3500 RMSE / bias m/s |
|---|---:|---:|
| 40m Stage2 WS | 541.71 / -248.07 | 687.20 / -423.95 |
| Previous HD WS | 646.42 / -347.17 | 717.66 / -584.60 |
| Incremental dip_l2 | 1078.63 / -870.84 | 1460.13 / -1351.51 |
| Incremental dip_ws_duot | 422.64 / -82.25 | 750.26 / -351.50 |
