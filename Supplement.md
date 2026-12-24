# Supplementary model comparisons

## S1. Minimum co-assignment support

Six additional seeds, 16 groups, weight 0.15 and a ten-record residual group filter. ARI averages seed pairs. Other columns are means over seeds.

| Support |  Unassigned (%) | ARI | NPMI | Diversity | Silhouette |
|---|---|---|---|---|---|
| .025 | 15.38 | .5628 | .1531 | .7708 | .0869 |
| .050 | 19.41 | .5669 | .1529 | .7719 | .0947 |
| .075 | 22.90 | .5695 | .1551 | .7781 | .0996 |
| .100 | 25.74 | .5507 | .1580 | .7831 | .1085 |

## S2. Direct k-means

Six development seeds. Documents with non-positive silhouette were left unassigned. ARI averages seed pairs. Other columns are means over seeds.

| k  |  Unassigned (%)  |  ARI  |  NPMI  |  Diversity  |  Silhouette |
|---|---|---|---|---|---|
| 12  |  26.55  |  .3682  |  .1506  |  .7653  |  .1340 |
| 14  |  28.88  |  .3050  |  .1447  |  .8048  |  .1392 |
| 16  |  33.04  |  .3634  |  .1512  |  .7906  |  .1481 |
| 18  |  30.96  |  .2573  |  .1342  |  .7537  |  .1320 |
| 20  |  34.08  |  .2549  |  .1344  |  .7758  |  .1347 |

