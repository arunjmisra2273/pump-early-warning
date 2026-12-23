| Model | Val Caught | Val FA/wk (Steady) | Test Caught | B6 Lead (h) | B7 Lead (h) | Test FA/wk (Steady) | Test FA Eps | Top-1 Stab | 58d CPU (s) | Size (KB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ML-1: PCA (SPE + T^2) | 1/2 | 0.21 (0.00) | 0/2 | MISS | MISS | 0.54 (0.27) | 4 | - | 0.7 | 1449.7 |
| ML-2: Isolation Forest | 1/2 | 0.00 (0.00) | 0/2 | MISS | MISS | 0.27 (0.14) | 2 | - | 93.95 | 2676.1 |
| DL-1: MLP Denoising AE | 1/2 | 0.00 (0.00) | 0/2 | MISS | MISS | 0.27 (0.14) | 2 | - | 0.56 | 1482.1 |
| DL-2: 1D-CNN AE (Raw 60m) | 2/2 | 0.85 (0.43) | 2/2 | 71.7 | 39.45 | 2.43 (2.16) | 18 | 0.4 | 7.18 | 319.4 |
