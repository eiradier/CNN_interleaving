| estimador         |   params |   in_ch |   MMAC_ventana |   MMAC_slot |   ms_slot_gpu |   ms_slot_cpu1 |   MMAC_pesos |   ms_pesos_cpu1 |   MMAC_estadistica |
|:------------------|---------:|--------:|---------------:|------------:|--------------:|---------------:|-------------:|----------------:|-------------------:|
| SRCNN             |    63266 |       2 |         56.599 |     795.199 |         0.146 |          7.52  |      nan     |         nan     |             nan    |
| ResNet            |   594946 |       5 |        532.095 |    7452.15  |         1.319 |         74.085 |      nan     |         nan     |             nan    |
| ResNet sin extras |   593218 |       2 |        530.547 |    7430.47  |         1.298 |         68.756 |      nan     |         nan     |             nan    |
| U-Net             |  1883426 |       5 |        375.689 |    5262.47  |         1.294 |         45.57  |      nan     |         nan     |             nan    |
| LMMSE ideal f=1   |        0 |       0 |        nan     |       3.099 |       nan     |          0.055 |      267.428 |          12.497 |            5369.46 |
| LMMSE ideal f=3   |        0 |       0 |        nan     |       3.168 |       nan     |          0.056 |      267.437 |          13.075 |            5369.46 |
| LMMSE robusto f=1 |        0 |       0 |        nan     |       3.099 |       nan     |          0.055 |      267.428 |          12.398 |             nan    |
| LMMSE robusto f=3 |        0 |       0 |        nan     |       3.168 |       nan     |          0.054 |      267.437 |          12.775 |             nan    |