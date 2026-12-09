# Fire-dynamics calibration: 30 episodes per scenario from seed 30000

beta: chance per step that a burning tile keeps burning (mean burn time 1 / (1 - beta) steps). cooldown: steps an extinguished tile is protected (1000 = rest of the episode).

## Contained

| beta | cooldown | policy | 2@0.05 | 3@0.06 | 3@0.08 | random3@0.06 | random@0.1 |
|---|---|---|---|---|---|---|---|
| 0.95 | 1000 | random | 50% | 27% | 7% | 30% | 37% |
| 0.95 | 1000 | oracle | 100% | 100% | 100% | 100% | 100% |
| 0.95 | 1000 | model:scouts_explore_move_high_seed7 | 100% | 93% | 80% | 83% | 93% |
| 0.95 | 15 | random | 43% | 13% | 7% | 27% | 23% |
| 0.95 | 15 | oracle | 100% | 100% | 100% | 100% | 100% |
| 0.95 | 15 | model:scouts_explore_move_high_seed7 | 100% | 93% | 80% | 87% | 93% |
| 0.95 | 3 | random | 37% | 7% | 0% | 23% | 33% |
| 0.95 | 3 | oracle | 100% | 100% | 100% | 100% | 100% |
| 0.95 | 3 | model:scouts_explore_move_high_seed7 | 100% | 93% | 80% | 87% | 97% |
| 0.99 | 1000 | random | 3% | 0% | 0% | 0% | 23% |
| 0.99 | 1000 | oracle | 100% | 100% | 100% | 100% | 100% |
| 0.99 | 1000 | model:scouts_explore_move_high_seed7 | 93% | 83% | 57% | 63% | 80% |
| 0.99 | 15 | random | 0% | 0% | 0% | 0% | 20% |
| 0.99 | 15 | oracle | 100% | 100% | 97% | 100% | 100% |
| 0.99 | 15 | model:scouts_explore_move_high_seed7 | 97% | 83% | 50% | 60% | 80% |
| 0.99 | 3 | random | 3% | 0% | 0% | 0% | 13% |
| 0.99 | 3 | oracle | 100% | 100% | 97% | 100% | 100% |
| 0.99 | 3 | model:scouts_explore_move_high_seed7 | 97% | 87% | 47% | 67% | 67% |
| 0.9 | 1000 | random | 100% | 97% | 100% | 97% | 90% |
| 0.9 | 1000 | oracle | 100% | 100% | 100% | 100% | 100% |
| 0.9 | 1000 | model:scouts_explore_move_high_seed7 | 100% | 100% | 97% | 100% | 100% |
| 0.9 | 15 | random | 100% | 100% | 90% | 90% | 87% |
| 0.9 | 15 | oracle | 100% | 100% | 100% | 100% | 100% |
| 0.9 | 15 | model:scouts_explore_move_high_seed7 | 100% | 100% | 100% | 100% | 97% |
| 0.9 | 3 | random | 100% | 100% | 90% | 93% | 93% |
| 0.9 | 3 | oracle | 100% | 100% | 100% | 100% | 100% |
| 0.9 | 3 | model:scouts_explore_move_high_seed7 | 100% | 100% | 100% | 100% | 97% |

## Houses saved (of 3)

| beta | cooldown | policy | 2@0.05 | 3@0.06 | 3@0.08 | random3@0.06 | random@0.1 |
|---|---|---|---|---|---|---|---|
| 0.95 | 1000 | random | 2.40 | 1.43 | 0.73 | 1.77 | 1.37 |
| 0.95 | 1000 | oracle | 3.00 | 2.97 | 2.90 | 3.00 | 3.00 |
| 0.95 | 1000 | model:scouts_explore_move_high_seed7 | 2.97 | 2.77 | 2.50 | 2.63 | 2.70 |
| 0.95 | 15 | random | 2.13 | 1.20 | 0.63 | 1.67 | 1.03 |
| 0.95 | 15 | oracle | 3.00 | 2.97 | 2.90 | 3.00 | 3.00 |
| 0.95 | 15 | model:scouts_explore_move_high_seed7 | 2.97 | 2.77 | 2.53 | 2.67 | 2.70 |
| 0.95 | 3 | random | 2.20 | 0.93 | 0.43 | 1.50 | 1.07 |
| 0.95 | 3 | oracle | 3.00 | 2.97 | 2.90 | 3.00 | 3.00 |
| 0.95 | 3 | model:scouts_explore_move_high_seed7 | 2.97 | 2.80 | 2.37 | 2.57 | 2.67 |
| 0.99 | 1000 | random | 0.53 | 0.43 | 0.23 | 0.43 | 0.83 |
| 0.99 | 1000 | oracle | 2.97 | 2.97 | 2.73 | 2.97 | 2.97 |
| 0.99 | 1000 | model:scouts_explore_move_high_seed7 | 2.90 | 2.67 | 2.27 | 2.73 | 2.73 |
| 0.99 | 15 | random | 0.57 | 0.23 | 0.03 | 0.13 | 0.67 |
| 0.99 | 15 | oracle | 2.97 | 2.97 | 2.73 | 2.97 | 2.97 |
| 0.99 | 15 | model:scouts_explore_move_high_seed7 | 2.93 | 2.57 | 1.60 | 2.30 | 2.53 |
| 0.99 | 3 | random | 0.47 | 0.13 | 0.13 | 0.17 | 0.50 |
| 0.99 | 3 | oracle | 2.97 | 2.97 | 2.63 | 2.97 | 2.97 |
| 0.99 | 3 | model:scouts_explore_move_high_seed7 | 2.93 | 2.70 | 1.60 | 2.43 | 2.27 |
| 0.9 | 1000 | random | 2.87 | 2.57 | 1.97 | 2.70 | 2.57 |
| 0.9 | 1000 | oracle | 3.00 | 2.97 | 2.93 | 2.93 | 2.97 |
| 0.9 | 1000 | model:scouts_explore_move_high_seed7 | 2.97 | 2.93 | 2.83 | 2.87 | 2.87 |
| 0.9 | 15 | random | 2.83 | 2.80 | 2.03 | 2.53 | 2.50 |
| 0.9 | 15 | oracle | 3.00 | 2.97 | 2.93 | 2.93 | 2.97 |
| 0.9 | 15 | model:scouts_explore_move_high_seed7 | 2.97 | 2.93 | 2.83 | 2.87 | 2.83 |
| 0.9 | 3 | random | 2.77 | 2.67 | 2.07 | 2.43 | 2.47 |
| 0.9 | 3 | oracle | 3.00 | 2.97 | 2.93 | 2.93 | 2.97 |
| 0.9 | 3 | model:scouts_explore_move_high_seed7 | 2.97 | 2.93 | 2.80 | 2.87 | 2.83 |

## Forest saved (tiles)

| beta | cooldown | policy | 2@0.05 | 3@0.06 | 3@0.08 | random3@0.06 | random@0.1 |
|---|---|---|---|---|---|---|---|
| 0.95 | 1000 | random | 310 | 231 | 135 | 255 | 202 |
| 0.95 | 1000 | oracle | 359 | 356 | 353 | 355 | 359 |
| 0.95 | 1000 | model:scouts_explore_move_high_seed7 | 358 | 347 | 320 | 332 | 342 |
| 0.95 | 15 | random | 290 | 220 | 137 | 254 | 152 |
| 0.95 | 15 | oracle | 359 | 356 | 353 | 355 | 359 |
| 0.95 | 15 | model:scouts_explore_move_high_seed7 | 358 | 347 | 316 | 332 | 344 |
| 0.95 | 3 | random | 295 | 194 | 107 | 231 | 168 |
| 0.95 | 3 | oracle | 359 | 356 | 353 | 355 | 359 |
| 0.95 | 3 | model:scouts_explore_move_high_seed7 | 358 | 347 | 310 | 331 | 341 |
| 0.99 | 1000 | random | 149 | 106 | 92 | 108 | 153 |
| 0.99 | 1000 | oracle | 360 | 359 | 356 | 359 | 360 |
| 0.99 | 1000 | model:scouts_explore_move_high_seed7 | 358 | 341 | 308 | 330 | 338 |
| 0.99 | 15 | random | 124 | 67 | 45 | 72 | 108 |
| 0.99 | 15 | oracle | 360 | 359 | 354 | 359 | 360 |
| 0.99 | 15 | model:scouts_explore_move_high_seed7 | 358 | 326 | 240 | 310 | 320 |
| 0.99 | 3 | random | 116 | 57 | 38 | 73 | 81 |
| 0.99 | 3 | oracle | 360 | 359 | 354 | 359 | 360 |
| 0.99 | 3 | model:scouts_explore_move_high_seed7 | 359 | 332 | 230 | 306 | 285 |
| 0.9 | 1000 | random | 349 | 330 | 287 | 331 | 310 |
| 0.9 | 1000 | oracle | 358 | 356 | 352 | 354 | 359 |
| 0.9 | 1000 | model:scouts_explore_move_high_seed7 | 357 | 351 | 339 | 350 | 352 |
| 0.9 | 15 | random | 348 | 337 | 297 | 328 | 303 |
| 0.9 | 15 | oracle | 358 | 356 | 352 | 354 | 359 |
| 0.9 | 15 | model:scouts_explore_move_high_seed7 | 357 | 351 | 339 | 350 | 351 |
| 0.9 | 3 | random | 350 | 332 | 296 | 327 | 316 |
| 0.9 | 3 | oracle | 358 | 356 | 352 | 354 | 359 |
| 0.9 | 3 | model:scouts_explore_move_high_seed7 | 357 | 351 | 339 | 350 | 351 |

## Re-ignitions per episode

| beta | cooldown | policy | 2@0.05 | 3@0.06 | 3@0.08 | random3@0.06 | random@0.1 |
|---|---|---|---|---|---|---|---|
| 0.95 | 1000 | random | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 0.95 | 1000 | oracle | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 0.95 | 1000 | model:scouts_explore_move_high_seed7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 0.95 | 15 | random | 1.2 | 2.2 | 4.2 | 1.0 | 5.5 |
| 0.95 | 15 | oracle | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 |
| 0.95 | 15 | model:scouts_explore_move_high_seed7 | 0.0 | 0.4 | 2.2 | 0.6 | 0.6 |
| 0.95 | 3 | random | 1.2 | 4.0 | 8.6 | 2.3 | 9.1 |
| 0.95 | 3 | oracle | 0.0 | 0.1 | 0.2 | 0.0 | 0.0 |
| 0.95 | 3 | model:scouts_explore_move_high_seed7 | 0.0 | 0.7 | 3.8 | 1.1 | 2.5 |
| 0.99 | 1000 | random | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 0.99 | 1000 | oracle | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 0.99 | 1000 | model:scouts_explore_move_high_seed7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 0.99 | 15 | random | 21.8 | 34.2 | 54.3 | 27.1 | 39.9 |
| 0.99 | 15 | oracle | 0.0 | 0.0 | 4.2 | 0.0 | 0.0 |
| 0.99 | 15 | model:scouts_explore_move_high_seed7 | 0.7 | 17.3 | 81.5 | 23.7 | 29.6 |
| 0.99 | 3 | random | 33.1 | 52.7 | 74.2 | 40.4 | 62.1 |
| 0.99 | 3 | oracle | 0.0 | 0.1 | 7.2 | 0.2 | 0.1 |
| 0.99 | 3 | model:scouts_explore_move_high_seed7 | 1.3 | 17.1 | 102.4 | 31.9 | 57.4 |
| 0.9 | 1000 | random | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 0.9 | 1000 | oracle | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 0.9 | 1000 | model:scouts_explore_move_high_seed7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 0.9 | 15 | random | 0.0 | 0.1 | 0.3 | 0.1 | 0.2 |
| 0.9 | 15 | oracle | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 0.9 | 15 | model:scouts_explore_move_high_seed7 | 0.0 | 0.0 | 0.1 | 0.0 | 0.2 |
| 0.9 | 3 | random | 0.0 | 0.4 | 0.3 | 0.2 | 0.6 |
| 0.9 | 3 | oracle | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 0.9 | 3 | model:scouts_explore_move_high_seed7 | 0.0 | 0.1 | 0.3 | 0.0 | 0.2 |
