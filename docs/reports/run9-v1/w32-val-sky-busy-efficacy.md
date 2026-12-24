# W32 Heatmap Coverage Efficacy: Sky vs. Busy Boxes

Spatial units: `512x512` = `26.67% horizW x 42.11% vertH`; `324x324` = `16.88% horizW x 26.64% vertH` on `1920x1216`. Per-box background uses the annular ring (`2.9%..7.9% horizW`, threshold `0.48`).

## Scope: `full`

### Checkpoint `w32_best` (step `160000`, best_step `160000`)

| Box BG | GT | Top1@512 | Top3@512 | Top5@512 | Top10@512 | Top3@324 | <=64px (3.33%W) | p_target p50 | p_max_bg p50 | Uncontested Top1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sky | 6847 | 70.76% | 89.31% | 94.70% | 98.69% | 83.48% | 75.55% | 0.320 | 0.042 | 77.32% |
| busy | 6134 | 57.91% | 83.31% | 91.67% | 98.06% | 74.34% | 66.06% | 0.091 | 0.048 | 56.11% |

#### By Box Angular Size (Top-3 Center Coverage @ 512 / 324)

| Box BG | Size Bucket | GT | Top3 Center 512 | Top3 Whole 512 | Top3 Center 324 | p_target p50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| sky | `tiny_lt_0.83pct_16px` | 134 | 46.27% | 46.27% | 37.31% | 0.052 |
| sky | `small_0.83_to_1.67pct_16_32px` | 753 | 77.03% | 76.10% | 66.14% | 0.097 |
| sky | `medium_1.67_to_3.33pct_32_64px` | 2026 | 90.82% | 89.98% | 86.38% | 0.228 |
| sky | `large_ge_3.33pct_64px` | 3934 | 92.35% | 83.55% | 86.88% | 0.711 |
| busy | `tiny_lt_0.83pct_16px` | 507 | 71.60% | 70.81% | 61.14% | 0.038 |
| busy | `small_0.83_to_1.67pct_16_32px` | 925 | 81.19% | 79.35% | 63.46% | 0.035 |
| busy | `medium_1.67_to_3.33pct_32_64px` | 1570 | 82.04% | 80.89% | 76.37% | 0.111 |
| busy | `large_ge_3.33pct_64px` | 3132 | 86.46% | 78.48% | 78.67% | 0.175 |

- Confirmed-empty frames (71): max_peak p50=0.061, p90=0.170, p99=0.890, `>=0.35`: 2.82%, `>=0.50`: 2.82%

### Checkpoint `w32_ep5` (step `166670`, best_step `160000`)

| Box BG | GT | Top1@512 | Top3@512 | Top5@512 | Top10@512 | Top3@324 | <=64px (3.33%W) | p_target p50 | p_max_bg p50 | Uncontested Top1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sky | 6847 | 71.32% | 89.97% | 95.14% | 98.50% | 84.29% | 76.16% | 0.605 | 0.031 | 78.68% |
| busy | 6134 | 50.16% | 70.90% | 78.74% | 90.51% | 60.35% | 53.10% | 0.026 | 0.029 | 46.51% |

#### By Box Angular Size (Top-3 Center Coverage @ 512 / 324)

| Box BG | Size Bucket | GT | Top3 Center 512 | Top3 Whole 512 | Top3 Center 324 | p_target p50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| sky | `tiny_lt_0.83pct_16px` | 134 | 55.22% | 52.99% | 41.79% | 0.039 |
| sky | `small_0.83_to_1.67pct_16_32px` | 753 | 80.35% | 79.02% | 67.07% | 0.119 |
| sky | `medium_1.67_to_3.33pct_32_64px` | 2026 | 89.19% | 88.55% | 85.59% | 0.449 |
| sky | `large_ge_3.33pct_64px` | 3934 | 93.39% | 84.95% | 88.36% | 0.945 |
| busy | `tiny_lt_0.83pct_16px` | 507 | 44.38% | 43.59% | 33.14% | 0.007 |
| busy | `small_0.83_to_1.67pct_16_32px` | 925 | 77.84% | 75.68% | 58.81% | 0.015 |
| busy | `medium_1.67_to_3.33pct_32_64px` | 1570 | 72.80% | 71.59% | 65.80% | 0.079 |
| busy | `large_ge_3.33pct_64px` | 3132 | 72.19% | 64.69% | 62.48% | 0.039 |

- Confirmed-empty frames (71): max_peak p50=0.027, p90=0.052, p99=0.388, `>=0.35`: 1.41%, `>=0.50`: 1.41%

## Scope: `stratified_256`

### Checkpoint `w32_best` (step `160000`, best_step `160000`)

| Box BG | GT | Top1@512 | Top3@512 | Top5@512 | Top10@512 | Top3@324 | <=64px (3.33%W) | p_target p50 | p_max_bg p50 | Uncontested Top1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sky | 246 | 56.50% | 85.77% | 90.65% | 98.37% | 73.98% | 56.91% | 0.112 | 0.055 | 69.11% |
| busy | 192 | 53.65% | 82.29% | 89.58% | 95.83% | 76.04% | 68.23% | 0.101 | 0.044 | 59.90% |

#### By Box Angular Size (Top-3 Center Coverage @ 512 / 324)

| Box BG | Size Bucket | GT | Top3 Center 512 | Top3 Whole 512 | Top3 Center 324 | p_target p50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| sky | `tiny_lt_0.83pct_16px` | 9 | 22.22% | 22.22% | 11.11% | 0.061 |
| sky | `small_0.83_to_1.67pct_16_32px` | 76 | 82.89% | 81.58% | 63.16% | 0.105 |
| sky | `medium_1.67_to_3.33pct_32_64px` | 66 | 87.88% | 86.36% | 81.82% | 0.115 |
| sky | `large_ge_3.33pct_64px` | 95 | 92.63% | 75.79% | 83.16% | 0.539 |
| busy | `tiny_lt_0.83pct_16px` | 15 | 66.67% | 66.67% | 66.67% | 0.019 |
| busy | `small_0.83_to_1.67pct_16_32px` | 39 | 82.05% | 82.05% | 58.97% | 0.033 |
| busy | `medium_1.67_to_3.33pct_32_64px` | 26 | 80.77% | 80.77% | 80.77% | 0.156 |
| busy | `large_ge_3.33pct_64px` | 112 | 84.82% | 81.25% | 82.14% | 0.140 |

- Confirmed-empty frames (1): max_peak p50=0.010, p90=0.010, p99=0.010, `>=0.35`: 0.00%, `>=0.50`: 0.00%

### Checkpoint `w32_ep5` (step `166670`, best_step `160000`)

| Box BG | GT | Top1@512 | Top3@512 | Top5@512 | Top10@512 | Top3@324 | <=64px (3.33%W) | p_target p50 | p_max_bg p50 | Uncontested Top1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sky | 246 | 49.59% | 83.33% | 90.65% | 97.56% | 71.95% | 55.28% | 0.133 | 0.027 | 69.51% |
| busy | 192 | 46.35% | 71.88% | 79.17% | 90.10% | 58.33% | 53.65% | 0.021 | 0.027 | 46.35% |

#### By Box Angular Size (Top-3 Center Coverage @ 512 / 324)

| Box BG | Size Bucket | GT | Top3 Center 512 | Top3 Whole 512 | Top3 Center 324 | p_target p50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| sky | `tiny_lt_0.83pct_16px` | 9 | 77.78% | 77.78% | 55.56% | 0.038 |
| sky | `small_0.83_to_1.67pct_16_32px` | 76 | 80.26% | 75.00% | 57.89% | 0.114 |
| sky | `medium_1.67_to_3.33pct_32_64px` | 66 | 81.82% | 81.82% | 75.76% | 0.271 |
| sky | `large_ge_3.33pct_64px` | 95 | 87.37% | 76.84% | 82.11% | 0.488 |
| busy | `tiny_lt_0.83pct_16px` | 15 | 40.00% | 40.00% | 33.33% | 0.008 |
| busy | `small_0.83_to_1.67pct_16_32px` | 39 | 79.49% | 79.49% | 56.41% | 0.017 |
| busy | `medium_1.67_to_3.33pct_32_64px` | 26 | 73.08% | 69.23% | 61.54% | 0.105 |
| busy | `large_ge_3.33pct_64px` | 112 | 73.21% | 67.86% | 61.61% | 0.028 |

- Confirmed-empty frames (1): max_peak p50=0.015, p90=0.015, p99=0.015, `>=0.35`: 0.00%, `>=0.50`: 0.00%

