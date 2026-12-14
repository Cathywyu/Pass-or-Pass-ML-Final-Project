# Q4 evaluation on 2024 (2,309,929 zone-hours, 11 models)

MASE scale (2023 weekly-naive MAE): 0.2405; city peak-hour threshold (2023 p95): 7,803 pickups/hour

## overall

```
                               MAE    RMSE    MASE  bias (pred - actual)  MAE in trips
Historical mean             0.2708  0.4283  1.1260               -0.1119        4.3284
Holiday-aware mean          0.2692  0.4266  1.1192               -0.1118        4.2327
Weekly naive (lag 168)      0.2974  0.5094  1.2367               -0.0017        4.4851
LR v3 (OLS)                 0.2533  0.3673  1.0532                0.0004        3.2116
LR v4a (Ridge)              0.2513  0.3713  1.0450               -0.0198        3.4183
LR v5                       0.2512  0.3660  1.0443               -0.0018        3.1910
LR v6 (final)               0.2502  0.3657  1.0405               -0.0092        3.2154
Historical mean + MAE cal.  0.2616  0.4729  1.0877               -0.1807        4.3195
LR v6 + MAE cal.            0.2188  0.3921  0.9096               -0.0892        3.1809
xgboost                     0.2422  0.3610  1.0070               -0.0319        2.8936
xgboost_mae                 0.2161  0.3911  0.8984               -0.1057        2.8654
```

## significance

```
                                            MAE difference  95% CI low  95% CI high  LR v6 (final) better on share of days significant (5%)
comparison                                                                                                                                 
LR v6 (final) − Historical mean                    -0.0205     -0.0253      -0.0162                                 0.8525              yes
LR v6 (final) − Holiday-aware mean                 -0.0189     -0.0236      -0.0146                                 0.8306              yes
LR v6 (final) − Weekly naive (lag 168)             -0.0472     -0.0528      -0.0421                                 1.0000              yes
LR v6 (final) − LR v3 (OLS)                        -0.0031     -0.0034      -0.0026                                 0.6995              yes
LR v6 (final) − LR v4a (Ridge)                     -0.0011     -0.0019      -0.0001                                 0.5792              yes
LR v6 (final) − LR v5                              -0.0009     -0.0014      -0.0003                                 0.6175              yes
LR v6 (final) − Historical mean + MAE cal.         -0.0114     -0.0181      -0.0050                                 0.5902              yes
LR v6 (final) − LR v6 + MAE cal.                    0.0315      0.0308       0.0321                                 0.0000              yes
LR v6 (final) − xgboost                             0.0081      0.0072       0.0090                                 0.0219              yes
LR v6 (final) − xgboost_mae                         0.0342      0.0328       0.0356                                 0.0000              yes
```

## by_borough

```
               Historical mean  Holiday-aware mean  Weekly naive (lag 168)  LR v3 (OLS)  LR v4a (Ridge)   LR v5  LR v6 (final)  Historical mean + MAE cal.  LR v6 + MAE cal.  xgboost  xgboost_mae
Borough                                                                                                                                                                                           
Bronx                   0.2096              0.2089                  0.2413       0.2293          0.2201  0.2283         0.2260                      0.1884            0.1748   0.2169       0.1756
Brooklyn                0.3674              0.3662                  0.3771       0.3311          0.3255  0.3292         0.3292                      0.3674            0.2868   0.3243       0.2900
EWR                     0.3381              0.3381                  0.3731       0.3269          0.3343  0.3236         0.3226                      0.2866            0.2790   0.3321       0.2784
Manhattan               0.2936              0.2892                  0.3267       0.2441          0.2502  0.2387         0.2397                      0.2898            0.2327   0.2253       0.2192
Queens                  0.2735              0.2731                  0.3140       0.2742          0.2726  0.2744         0.2719                      0.2588            0.2326   0.2673       0.2326
Staten Island           0.0163              0.0163                  0.0129       0.0236          0.0186  0.0214         0.0193                      0.0072            0.0069   0.0130       0.0069
```

## by_demand_level

```
              Historical mean  Holiday-aware mean  Weekly naive (lag 168)  LR v3 (OLS)  LR v4a (Ridge)   LR v5  LR v6 (final)  Historical mean + MAE cal.  LR v6 + MAE cal.  xgboost  xgboost_mae
demand_level                                                                                                                                                                                     
0                      0.0994              0.0988                  0.1585       0.1728          0.1556  0.1690         0.1629                      0.0282            0.0610   0.1417       0.0505
1-4                    0.5697              0.5692                  0.5688       0.4242          0.4441  0.4285         0.4341                      0.6920            0.5370   0.4590       0.5599
5-19                   0.6069              0.6022                  0.5326       0.4291          0.4403  0.4277         0.4396                      0.6212            0.4414   0.4438       0.4458
20-99                  0.2917              0.2853                  0.3043       0.2227          0.2337  0.2106         0.2140                      0.2919            0.2140   0.1980       0.1980
100+                   0.2257              0.2208                  0.2101       0.1496          0.1660  0.1493         0.1497                      0.2258            0.1497   0.1283       0.1283
```

## by_zone_tier

```
           Historical mean  Holiday-aware mean  Weekly naive (lag 168)  LR v3 (OLS)  LR v4a (Ridge)   LR v5  LR v6 (final)  Historical mean + MAE cal.  LR v6 + MAE cal.  xgboost  xgboost_mae
zone_tier                                                                                                                                                                                     
0                   0.2366              0.2359                  0.2571       0.2368          0.2303  0.2355         0.2337                      0.2244            0.1910   0.2278       0.1926
1                   0.4930              0.4921                  0.5460       0.4140          0.4221  0.4122         0.4148                      0.4885            0.4049   0.4127       0.4027
2                   0.2873              0.2818                  0.3234       0.2350          0.2448  0.2295         0.2300                      0.2868            0.2295   0.2113       0.2105
```

## busy_mae

```
                                   Historical mean  Holiday-aware mean  Weekly naive (lag 168)  LR v3 (OLS)  LR v4a (Ridge)   LR v5  LR v6 (final)  Historical mean + MAE cal.  LR v6 + MAE cal.  xgboost  xgboost_mae  zone-hours  share of trips
all 2024 zone-hours                         0.2708              0.2692                  0.2974       0.2533          0.2513  0.2512         0.2502                      0.2616            0.2188   0.2422       0.2161   2309929.0          1.0000
A. city-wide peak hours                     0.2961              0.2954                  0.2956       0.2489          0.2496  0.2485         0.2508                      0.2900            0.2193   0.2437       0.2178    258792.0          0.2119
B. zone extreme hours                       0.8938              0.8854                  0.5156       0.5519          0.5520  0.5454         0.5869                      0.9005            0.5874   0.5114       0.5119     24020.0          0.0837
C. unexpected surges (>=2x usual)           1.1928              1.1725                  0.7672       0.7651          0.7741  0.7449         0.7994                      1.1999            0.8000   0.7308       0.7313     26579.0          0.0245
```

## busy_bias

```
                                   Historical mean  Holiday-aware mean  Weekly naive (lag 168)  LR v3 (OLS)  LR v4a (Ridge)   LR v5  LR v6 (final)  Historical mean + MAE cal.  LR v6 + MAE cal.  xgboost  xgboost_mae
all 2024 zone-hours                        -0.1119             -0.1118                 -0.0017       0.0004         -0.0198 -0.0018        -0.0092                     -0.1807           -0.0892  -0.0319      -0.1057
A. city-wide peak hours                    -0.1960             -0.1952                 -0.0414      -0.0436         -0.0583 -0.0393        -0.0535                     -0.2579           -0.1327  -0.0690      -0.1419
B. zone extreme hours                      -0.8938             -0.8854                 -0.4611      -0.5512         -0.5449 -0.5445        -0.5866                     -0.9005           -0.5872  -0.5063      -0.5067
C. unexpected surges (>=2x usual)          -1.1928             -1.1718                 -0.7160      -0.7650         -0.7737 -0.7447        -0.7994                     -1.1999           -0.8000  -0.7269      -0.7274
```

## busy_city_totals

```
                            mean % error of city total  mean |% error|
Historical mean                                -0.2514          0.2516
Holiday-aware mean                             -0.2474          0.2476
Weekly naive (lag 168)                         -0.0745          0.1241
LR v3 (OLS)                                    -0.1027          0.1058
LR v4a (Ridge)                                 -0.0726          0.0923
LR v5                                          -0.1108          0.1122
LR v6 (final)                                  -0.1231          0.1245
Historical mean + MAE cal.                     -0.2535          0.2537
LR v6 + MAE cal.                               -0.1258          0.1271
xgboost                                        -0.0852          0.0880
xgboost_mae                                    -0.0877          0.0902
```

