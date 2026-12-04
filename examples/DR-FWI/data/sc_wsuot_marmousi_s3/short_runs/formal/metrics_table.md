# S3 single-band 50-update ablation

Identical frozen band8-end start, 11Hz observations, Adam and original global cosine schedule. D/E replace the empirical depth scale with unit scale.
Spectral split: orthogonal FFT radial cutoff 1/800 m; finite-domain periodic convention.

| Case | Center RMSE | Center deep RMSE | Low-k RMSE | High-k RMSE | Final data objective | Final TV | Seconds | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 302.78 | 461.54 | 361.94 | 337.49 | 654.21 | 32.209 | 3837.4 | 21.37 |
| B | 303.09 | 462.10 | 361.40 | 338.36 | 653.75 | 0 | 2434.2 | 21.37 |
| C | 302.79 | 461.55 | 361.85 | 337.58 | 654.18 | 31.169 | 4243.0 | 21.37 |
| D | 303.14 | 461.55 | 363.55 | 335.87 | 713.94 | 31.356 | 3852.3 | 21.37 |
| E | 303.14 | 461.55 | 363.51 | 335.91 | 713.93 | 30.329 | 3835.2 | 21.37 |
