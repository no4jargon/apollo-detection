# W32 Heatmap Coverage Efficacy: Sky vs. Busy Boxes

Spatial units: `512x512` = `26.67% horizW x 42.11% vertH`; `324x324` = `16.88% horizW x 26.64% vertH` on `1920x1216`. Per-box background uses the annular ring (`2.9%..7.9% horizW`, threshold `0.48`).

## Scope: `full`

### Checkpoint `w32_best` (step `160000`, best_step `160000`)

| Box BG | GT | Top1@512 | Top3@512 | Top5@512 | Top10@512 | Top3@324 | <=64px (3.33%W) | p_target p50 | p_max_bg p50 | Uncontested Top1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sky | 8638 | 74.18% | 91.04% | 94.89% | 98.54% | 86.21% | 79.21% | 0.172 | 0.035 | 75.26% |
| busy | 6244 | 54.20% | 82.09% | 91.37% | 97.71% | 73.83% | 65.25% | 0.059 | 0.048 | 51.52% |

#### By Box Angular Size (Top-3 Center Coverage @ 512 / 324)

| Box BG | Size Bucket | GT | Top3 Center 512 | Top3 Whole 512 | Top3 Center 324 | p_target p50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| sky | `tiny_lt_0.83pct_16px` | 1012 | 72.13% | 71.34% | 62.25% | 0.040 |
| sky | `small_0.83_to_1.67pct_16_32px` | 1833 | 91.98% | 91.60% | 86.58% | 0.093 |
| sky | `medium_1.67_to_3.33pct_32_64px` | 1539 | 93.89% | 93.37% | 91.62% | 0.233 |
| sky | `large_ge_3.33pct_64px` | 4254 | 94.10% | 80.42% | 89.80% | 0.876 |
| busy | `tiny_lt_0.83pct_16px` | 1460 | 65.21% | 65.00% | 57.33% | 0.035 |
| busy | `small_0.83_to_1.67pct_16_32px` | 1042 | 77.74% | 76.87% | 66.60% | 0.066 |
| busy | `medium_1.67_to_3.33pct_32_64px` | 842 | 81.59% | 80.40% | 72.68% | 0.054 |
| busy | `large_ge_3.33pct_64px` | 2900 | 92.31% | 83.17% | 85.07% | 0.128 |

- Confirmed-empty frames (47): max_peak p50=0.038, p90=0.114, p99=0.636, `>=0.35`: 2.13%, `>=0.50`: 2.13%

## Scope: `stratified_256`

### Checkpoint `w32_best` (step `160000`, best_step `160000`)

| Box BG | GT | Top1@512 | Top3@512 | Top5@512 | Top10@512 | Top3@324 | <=64px (3.33%W) | p_target p50 | p_max_bg p50 | Uncontested Top1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sky | 199 | 59.30% | 85.93% | 90.95% | 97.49% | 81.41% | 73.37% | 0.130 | 0.034 | 71.36% |
| busy | 227 | 44.49% | 76.65% | 88.99% | 97.80% | 66.96% | 57.27% | 0.044 | 0.042 | 44.49% |

#### By Box Angular Size (Top-3 Center Coverage @ 512 / 324)

| Box BG | Size Bucket | GT | Top3 Center 512 | Top3 Whole 512 | Top3 Center 324 | p_target p50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| sky | `tiny_lt_0.83pct_16px` | 13 | 69.23% | 69.23% | 61.54% | 0.037 |
| sky | `small_0.83_to_1.67pct_16_32px` | 47 | 85.11% | 80.85% | 78.72% | 0.152 |
| sky | `medium_1.67_to_3.33pct_32_64px` | 40 | 95.00% | 95.00% | 95.00% | 0.298 |
| sky | `large_ge_3.33pct_64px` | 99 | 84.85% | 72.73% | 79.80% | 0.068 |
| busy | `tiny_lt_0.83pct_16px` | 43 | 60.47% | 60.47% | 48.84% | 0.038 |
| busy | `small_0.83_to_1.67pct_16_32px` | 55 | 61.82% | 60.00% | 49.09% | 0.077 |
| busy | `medium_1.67_to_3.33pct_32_64px` | 45 | 86.67% | 84.44% | 82.22% | 0.048 |
| busy | `large_ge_3.33pct_64px` | 84 | 89.29% | 84.52% | 79.76% | 0.046 |

