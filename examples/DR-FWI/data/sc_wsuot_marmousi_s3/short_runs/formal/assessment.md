# S3 measured assessment

This is a single-band 50-update experiment. No module is automatically promoted to the formal multiband workflow.
A/B/C retain the original depth scaling. D/E replace both the illumination rule and the empirical depth scale; they test that replacement package.

| Case | Center bottom500 RMSE | Center bottom500 Bias | High-k error | Spectral coherence | Last center bottom500 TV/data |
|---|---:|---:|---:|---:|---:|
| A | 586.813 | -208.319 | 337.491 | 0.87014 | 0.040766 |
| B | 587.441 | -207.641 | 338.363 | 0.86984 | 0 |
| C | 586.817 | -208.312 | 337.580 | 0.87013 | 0.040434 |
| D | 586.145 | -223.466 | 335.871 | 0.86201 | 0.049735 |
| E | 586.146 | -223.463 | 335.914 | 0.86201 | 0.049293 |

Comparisons use bottom500 recovery, high-k error and structural phase coherence together, not objective magnitude alone.
- TV-off diagnostic (B/A): bottom500 RMSE +0.11%, high-k error +0.26%, coherence -0.0003; does not pass all follow-up criteria.
- adaptive TV (C/A): bottom500 RMSE +0.00%, high-k error +0.03%, coherence -0.0000; does not pass all follow-up criteria.
- bounded illumination replacement (D/A): bottom500 RMSE -0.11%, high-k error -0.48%, coherence -0.0081; does not pass all follow-up criteria.
- bounded illumination with adaptive TV (E/C): bottom500 RMSE -0.11%, high-k error -0.49%, coherence -0.0081; does not pass all follow-up criteria.

B is diagnostic only and is never promoted as a formal TV-free algorithm.
The follow-up screen is a transparent decision aid, not proof of a unique cause. Geometry sensitivities and gradient directions must also be assessed.
Recorded timings include actual device conditions; concurrent unrelated GPU workloads can affect throughput.

Geometry aperture comparison (C/B), same true exterior geology:
- center_deep: total directional Jacobian norm C/B = 1.132; RMS per trace C/B = 0.906.
- left_bottom: total directional Jacobian norm C/B = 1.576; RMS per trace C/B = 1.261.
- right_bottom: total directional Jacobian norm C/B = 1.421; RMS per trace C/B = 1.137.
Aperture sensitivity gains and residual recovery under reduced TV together bound the role of illumination; four local directions do not identify the full Jacobian nullspace.
