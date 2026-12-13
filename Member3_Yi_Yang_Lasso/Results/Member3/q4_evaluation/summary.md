# Q4 evaluation on 2024 (2,309,929 zone-hours, 5 models)

MASE scale (2023 weekly-naive MAE): 0.2405; city peak-hour threshold (2023 p95): 7,803 pickups/hour

## overall

```
                        MAE    RMSE    MASE  bias (pred - actual)  MAE in trips
LR v6 (final)        0.2502  0.3657  1.0405               -0.0092        3.2154
LR v6 + MAE cal.     0.2188  0.3921  0.9096               -0.0892        3.1809
Lasso (α_min)        0.2489  0.3703  1.0350               -0.0306        3.3336
Lasso + MAE cal.     0.2227  0.4006  0.9262               -0.1074        3.3053
Lasso sparse (1-SE)  0.2498  0.3735  1.0386               -0.0372        3.3972
```

## significance

```
                                     MAE difference  95% CI low  95% CI high  LR v6 (final) better on share of days significant (5%)
comparison                                                                                                                          
LR v6 (final) − LR v6 + MAE cal.             0.0315      0.0308       0.0321                                 0.0000              yes
LR v6 (final) − Lasso (α_min)                0.0013      0.0008       0.0018                                 0.2240              yes
LR v6 (final) − Lasso + MAE cal.             0.0275      0.0262       0.0287                                 0.0082              yes
LR v6 (final) − Lasso sparse (1-SE)          0.0005     -0.0002       0.0011                                 0.3607               no
```

## by_borough

```
               LR v6 (final)  LR v6 + MAE cal.  Lasso (α_min)  Lasso + MAE cal.  Lasso sparse (1-SE)
Borough                                                                                             
Bronx                 0.2260            0.1748         0.2190            0.1758               0.2168
Brooklyn              0.3292            0.2868         0.3261            0.2940               0.3279
EWR                   0.3226            0.2790         0.3309            0.2804               0.3300
Manhattan             0.2397            0.2327         0.2447            0.2383               0.2485
Queens                0.2719            0.2326         0.2691            0.2351               0.2684
Staten Island         0.0193            0.0069         0.0184            0.0069               0.0186
```

## by_demand_level

```
              LR v6 (final)  LR v6 + MAE cal.  Lasso (α_min)  Lasso + MAE cal.  Lasso sparse (1-SE)
demand_level                                                                                       
0                    0.1629            0.0610         0.1459            0.0518               0.1410
1-4                  0.4341            0.5370         0.4558            0.5631               0.4646
5-19                 0.4396            0.4414         0.4626            0.4650               0.4712
20-99                0.2140            0.2140         0.2221            0.2221               0.2307
100+                 0.1497            0.1497         0.1575            0.1575               0.1604
```

## by_zone_tier

```
           LR v6 (final)  LR v6 + MAE cal.  Lasso (α_min)  Lasso + MAE cal.  Lasso sparse (1-SE)
zone_tier                                                                                       
0                 0.2337            0.1910         0.2294             0.194               0.2290
1                 0.4148            0.4049         0.4220             0.413               0.4252
2                 0.2300            0.2295         0.2356             0.235               0.2401
```

## busy_mae

```
                                   LR v6 (final)  LR v6 + MAE cal.  Lasso (α_min)  Lasso + MAE cal.  Lasso sparse (1-SE)  zone-hours  share of trips
all 2024 zone-hours                       0.2502            0.2188         0.2489            0.2227               0.2498   2309929.0          1.0000
A. city-wide peak hours                   0.2508            0.2193         0.2530            0.2275               0.2557    258792.0          0.2119
B. zone extreme hours                     0.5869            0.5874         0.6389            0.6395               0.6577     24020.0          0.0837
C. unexpected surges (>=2x usual)         0.7994            0.8000         0.8512            0.8519               0.8755     26579.0          0.0245
```

## busy_bias

```
                                   LR v6 (final)  LR v6 + MAE cal.  Lasso (α_min)  Lasso + MAE cal.  Lasso sparse (1-SE)
all 2024 zone-hours                      -0.0092           -0.0892        -0.0306           -0.1074              -0.0372
A. city-wide peak hours                  -0.0535           -0.1327        -0.0830           -0.1583              -0.0930
B. zone extreme hours                    -0.5866           -0.5872        -0.6388           -0.6395              -0.6577
C. unexpected surges (>=2x usual)        -0.7994           -0.8000        -0.8512           -0.8519              -0.8755
```

## busy_city_totals

```
                     mean % error of city total  mean |% error|
LR v6 (final)                           -0.1231          0.1245
LR v6 + MAE cal.                        -0.1258          0.1271
Lasso (α_min)                           -0.1448          0.1454
Lasso + MAE cal.                        -0.1474          0.1479
Lasso sparse (1-SE)                     -0.1506          0.1512
```

