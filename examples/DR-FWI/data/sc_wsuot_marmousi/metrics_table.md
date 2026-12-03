# Marmousi-2 · Reference · 40 shots × 100 receivers

Vp RMSE is in m/s. Pressure residual uses all offsets in the widest band (1.5–5 Hz).

| Run | Region | Vp RMSE | Relative L2 | SSIM | SNR (dB) | Shallow RMSE | Middle RMSE | Deep RMSE | Pressure relative RMS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial | full | 618.4 | 0.20664 | 0.2947 | 13.70 | 260.1 | 649.8 | 818.5 | 0.77858 |
| Initial | center | 592.4 | 0.19753 | 0.2639 | 14.09 | 308.0 | 618.3 | 765.5 | — |
| grid_l2 | full | 723.5 | 0.24178 | 0.2553 | 12.33 | 199.7 | 893.2 | 867.2 | 0.21034 |
| grid_l2 | center | 656.3 | 0.21881 | 0.2897 | 13.20 | 175.2 | 827.3 | 770.0 | — |
| dip_l2 | full | 680.8 | 0.22749 | 0.3029 | 12.86 | 153.3 | 719.8 | 930.8 | 0.20091 |
| dip_l2 | center | 628.5 | 0.20956 | 0.3050 | 13.57 | 179.6 | 573.5 | 915.7 | — |
| grid_ws_duot | full | 642.6 | 0.21474 | 0.2941 | 13.36 | 198.3 | 678.7 | 868.3 | 0.45200 |
| grid_ws_duot | center | 572.6 | 0.19092 | 0.2848 | 14.38 | 214.5 | 604.2 | 764.1 | — |
| dip_ws_duot | full | 553.2 | 0.18486 | 0.3139 | 14.66 | 167.8 | 592.0 | 742.0 | 0.27583 |
| dip_ws_duot | center | 458.0 | 0.15272 | 0.3129 | 16.32 | 187.1 | 510.0 | 584.2 | — |
| stage2 | full | 512.8 | 0.17137 | 0.5359 | 15.32 | 102.5 | 493.8 | 738.1 | 0.02227 |
| stage2 | center | 346.5 | 0.11553 | 0.5945 | 18.75 | 112.1 | 328.7 | 493.8 | — |

Long-offset onset and cross-correlation QC in the Stage 1 band

| Run | Matched / total | ≥ half cycle / matched | Median absolute lag (ms) | Unresolved |
|---|---:|---:|---:|---:|
| Initial | 2560 / 2576 | 888 / 2560 | 81.0 | 35.09% |
| grid_l2 | 2526 / 2576 | 165 / 2526 | 3.0 | 8.35% |
| dip_l2 | 2573 / 2576 | 3 / 2573 | 3.0 | 0.23% |
| grid_ws_duot | 2561 / 2576 | 202 / 2561 | 27.0 | 8.42% |
| dip_ws_duot | 2560 / 2576 | 0 / 2560 | 15.0 | 0.62% |
