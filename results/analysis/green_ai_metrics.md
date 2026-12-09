|            |   Macro-F1 |   Train energy (kJ) |   Train energy per sample-epoch (mJ) |   Macro-F1 per kJ |   Inference energy (mJ/img) |   CO2 per training run (g) |   GPU share of energy (%) |
|:-----------|-----------:|--------------------:|-------------------------------------:|------------------:|----------------------------:|---------------------------:|--------------------------:|
| MLP        |     0.9754 |               8.334 |                                1.715 |           0.117   |                      0.0442 |                     0.8797 |                     53.09 |
| Small CNN  |     0.9969 |              13     |                                2.675 |           0.07668 |                      0.5223 |                     1.372  |                     63.16 |
| Medium CNN |     0.9983 |              28.1   |                                5.783 |           0.03552 |                      2.564  |                     2.966  |                     77.94 |
| Deep CNN   |     0.9989 |              91.61  |                               18.85  |           0.0109  |                      7.688  |                     9.67   |                     79.44 |

Whole experiment (60 runs): 0.360 kWh measured, 137 g CO2 at the Türkiye grid intensity.