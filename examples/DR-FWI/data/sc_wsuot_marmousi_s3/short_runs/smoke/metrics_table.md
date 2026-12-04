# S3 single-band 50-update ablation

Identical frozen band8-end start, 11Hz observations, Adam and original global cosine schedule. D/E replace the empirical depth scale with unit scale.
Spectral split: orthogonal FFT radial cutoff 1/800 m; finite-domain periodic convention.

| Case | Center RMSE | Center deep RMSE | Low-k RMSE | High-k RMSE | Final data objective | Final TV | Seconds | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 306.53 | 464.70 | 366.53 | 334.96 | 76.753 | 30.041 | 73.5 | 4.38 |
| B | 307.06 | 465.70 | 366.30 | 335.92 | 76.886 | 0 | 77.2 | 4.38 |
| C | 307.04 | 465.66 | 366.32 | 335.85 | 76.897 | 6.5464 | 73.5 | 4.38 |
| D | 306.48 | 464.36 | 366.78 | 335.52 | 89.678 | 30.175 | 75.5 | 4.38 |
| E | 306.64 | 464.65 | 366.71 | 335.80 | 89.677 | 6.5378 | 73.7 | 4.38 |
