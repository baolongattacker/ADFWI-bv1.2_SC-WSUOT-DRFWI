# Marmousi-2 · Smoke · 6 shots × 32 receivers

Vp RMSE is in m/s. Pressure residual uses all offsets in the widest band (1.5–5 Hz).

| Run | Region | Vp RMSE | Relative L2 | SSIM | SNR (dB) | Shallow RMSE | Middle RMSE | Deep RMSE | Pressure relative RMS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial | full | 618.4 | 0.20664 | 0.2947 | 13.70 | 260.1 | 649.8 | 818.5 | 0.88630 |
| Initial | center | 592.4 | 0.19753 | 0.2639 | 14.09 | 308.0 | 618.3 | 765.5 | — |
| grid_l2 | full | 620.7 | 0.20743 | 0.2933 | 13.66 | 260.8 | 653.3 | 820.8 | 0.82213 |
| grid_l2 | center | 595.1 | 0.19840 | 0.2630 | 14.05 | 307.2 | 622.5 | 768.6 | — |
| dip_l2 | full | 615.4 | 0.20565 | 0.2946 | 13.74 | 257.3 | 646.7 | 815.0 | 0.84983 |
| dip_l2 | center | 589.3 | 0.19647 | 0.2639 | 14.13 | 304.9 | 615.6 | 761.5 | — |
| grid_ws_duot | full | 618.8 | 0.20678 | 0.2945 | 13.69 | 258.5 | 651.2 | 818.8 | 0.82698 |
| grid_ws_duot | center | 592.4 | 0.19753 | 0.2639 | 14.09 | 305.1 | 619.9 | 765.4 | — |
| dip_ws_duot | full | 613.7 | 0.20507 | 0.2947 | 13.76 | 255.7 | 644.8 | 813.1 | 0.85136 |
| dip_ws_duot | center | 587.4 | 0.19584 | 0.2639 | 14.16 | 303.4 | 613.7 | 759.3 | — |
| stage2 | full | 621.8 | 0.20777 | 0.2843 | 13.65 | 257.3 | 654.7 | 823.3 | 0.77753 |
| stage2 | center | 597.5 | 0.19922 | 0.2511 | 14.01 | 302.9 | 622.4 | 776.2 | — |

Long-offset onset and cross-correlation QC in the Stage 1 band

| Run | Matched / total | ≥ half cycle / matched | Median absolute lag (ms) | Unresolved |
|---|---:|---:|---:|---:|
| Initial | 128 / 130 | 53 / 128 | 112.5 | 42.31% |
| grid_l2 | 128 / 130 | 53 / 128 | 108.0 | 42.31% |
| dip_l2 | 128 / 130 | 52 / 128 | 106.5 | 41.54% |
| grid_ws_duot | 128 / 130 | 53 / 128 | 106.5 | 42.31% |
| dip_ws_duot | 128 / 130 | 52 / 128 | 105.0 | 41.54% |
