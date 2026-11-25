# Compute accounting

A logical selection world is one input evaluated through native execution, including a differentiated input. Backward calls and differentiated rows are separate counters. Every verified mask requires 22 logical worlds. A cold context also obtains the factual native logit, one shared factual world, and Wikipedia checks an additional independent factual readout. A cached context can reuse that work. The selection caps exclude factual preparation and final verification, each reported separately. Shared computation is available equally. Acquisition is charged once per standalone explanation. Timing of archived P6/P2/P4 and gradient/IG rankings was remeasured and parity-checked on the same contexts. Structural ranking times include the seeded ordering. IG3 exchange retains its archived selection timing.

| dataset | method | worlds | grad_rows | back | verify_worlds | selection_s | verify_s | warm_s | online_s | total_s | settings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | P2 | 25.305 | 4.3516 | 2.1172 | 22 | 0.19961 | 0.084209 | 0.28382 | 0.39584 | 2.4348 | 128 |
| reddit | P4 | 18.953 | 1 | 1 | 22 | 0.18625 | 0.084209 | 0.27046 | 0.38248 | 2.4215 | 128 |
| reddit | P6 | 18 | 3 | 1 | 22 | 0.15681 | 0.084209 | 0.24102 | 0.35304 | 2.392 | 128 |
| reddit | ablation | 864 | 0 | 0 | 22 | 3.3251 | 0.08181 | 3.4069 | 3.4669 | 5.5058 | 128 |
| reddit | author8 | 12787 | 0 | 0 | 22 | 124.29 | 0.19441 | 124.49 | 124.67 | 126.71 | 128 |
| reddit | forward | 19673 | 0 | 0 | 22 | 72.799 | 0.077438 | 72.876 | 72.944 | 74.983 | 128 |
| reddit | gradient | 1 | 1 | 1 | 22 | 0.022746 | 0.084209 | 0.10695 | 0.21898 | 2.2579 | 128 |
| reddit | ig | 16 | 16 | 4 | 22 | 0.16046 | 0.084209 | 0.24466 | 0.35669 | 2.3957 | 128 |
| reddit | wrap_author8 | 12809 | 1 | 1 | 22 | 124.85 | 0.19441 | 125.04 | 125.23 | 127.27 | 128 |
| reddit | wrap_ig | 38 | 17 | 5 | 22 | 0.34263 | 0.084209 | 0.42684 | 0.53886 | 2.5778 | 128 |
| wiki | P2 | 26.453 | 5.5156 | 2.5052 | 22 | 1.8777 | 0.498 | 2.3757 | 2.8897 | 9.5147 | 384 |
| wiki | P4 | 18.961 | 1 | 1 | 22 | 1.0215 | 0.498 | 1.5195 | 2.0335 | 8.6585 | 384 |
| wiki | P6 | 18 | 3 | 1 | 22 | 1.2365 | 0.498 | 1.7345 | 2.2484 | 8.8734 | 384 |
| wiki | ablation | 864 | 0 | 0 | 22 | 22.019 | 0.40049 | 22.42 | 22.595 | 29.22 | 384 |
| wiki | author8 | 12650 | 0 | 0 | 22 | 512.66 | 0.67672 | 513.34 | 515.29 | 521.91 | 384 |
| wiki | forward | 16828 | 0 | 0 | 22 | 346.58 | 0.27326 | 346.86 | 348.22 | 354.84 | 384 |
| wiki | gradient | 1 | 1 | 1 | 22 | 0.27905 | 0.498 | 0.77704 | 1.291 | 7.916 | 384 |
| wiki | ig | 16 | 16 | 4 | 22 | 1.9921 | 0.498 | 2.4901 | 3.0041 | 9.6291 | 384 |
| wiki | wrap_author8 | 12671 | 1 | 1 | 22 | 514.43 | 0.67672 | 515.11 | 517.06 | 523.68 | 384 |
| wiki | wrap_ig | 37.922 | 17 | 5 | 22 | 6.0683 | 0.498 | 6.5663 | 7.0803 | 13.705 | 384 |

Warm service = selection + amortized on-stage verification. Online service also includes measured game setup. The standalone total adds historical census construction, shared bank build and full prefix construction charged to one request. Shared one-time preparation measurements come from the qualified P5 infrastructure. Wikipedia prefix caches use 121,412,864 bytes per seed. Actual fresh-process first response with prebuilt disk cache is a separately timed endpoint; concurrent system load and filesystem caches affect these times. Process high-water memory is an upper bound shared by work executed in that worker.

| dataset | method | d | k | process_to_first_s | select_s | verify_s | peak_kib |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wiki | P6 | 576 | 4 | 49.5 | 0.3904 | 0.2258 | 2568248 |
| wiki | P2 | 576 | 4 | 64.67 | 0.6517 | 0.1974 | 2577276 |
| wiki | P4 | 576 | 4 | 62.85 | 0.3968 | 0.2491 | 2553844 |
| wiki | ordinary | 576 | 4 | 59.95 | 0.375 | 0.226 | 2552964 |
| wiki | gradient | 576 | 4 | 51.07 | 0.1324 | 0.2771 | 2580032 |
| wiki | midpoint | 576 | 4 | 77.72 | 0.1366 | 0.2788 | 2561680 |
| wiki | ig | 576 | 4 | 162.3 | 0.5645 | 0.1869 | 2561300 |
| wiki | ablation | 576 | 4 | 66.69 | 5.467 | 0.2507 | 2571016 |
| wiki | kernel | 576 | 4 | 83.77 | 2.062 | 0.263 | 2566840 |
| wiki | mask | 576 | 4 | 119.5 | 7.008 | 0.8234 | 2563576 |
| wiki | author8 | 576 | 4 | 102 | 57.14 | 0.1314 | 2584356 |
| wiki | perm2 | 576 | 4 | 50.82 | 6.412 | 0.215 | 2581764 |
| wiki | wrap_author8 | 576 | 4 | 85.58 | 48.22 | 0.1249 | 2578808 |
| wiki | wrap_ig | 576 | 4 | 28.48 | 0.5423 | 0.1152 | 2575680 |
| wiki | wrap_gradient | 576 | 4 | 118.3 | 3.595 | 0.7159 | 2587608 |
| wiki | wrap_ablation | 576 | 4 | 35.14 | 4.145 | 0.1549 | 2583724 |
| reddit | P6 | 576 | 4 | 33.7 | 0.3407 | 0.07378 | 2591068 |
| reddit | P2 | 576 | 4 | 25.98 | 0.3147 | 0.0457 | 2581856 |
| reddit | P4 | 576 | 4 | 21.19 | 1.803 | 0.06763 | 2600388 |
| reddit | ordinary | 576 | 4 | 27.63 | 1.149 | 0.08793 | 2596028 |
| reddit | gradient | 576 | 4 | 48.15 | 0.2347 | 0.1708 | 2583844 |
| reddit | midpoint | 576 | 4 | 42.51 | 0.701 | 0.1866 | 2583904 |
| reddit | ig | 576 | 4 | 55.99 | 0.863 | 0.0721 | 2580816 |
| reddit | ablation | 576 | 4 | 14.84 | 0.8104 | 0.03075 | 2577740 |
| reddit | kernel | 576 | 4 | 55.64 | 1.26 | 0.1515 | 2580528 |
| reddit | mask | 576 | 4 | 12.77 | 1.335 | 0.05671 | 2585172 |
| reddit | author8 | 576 | 4 | 21.83 | 11.21 | 0.03109 | 2597856 |
| reddit | perm2 | 576 | 4 | 15.72 | 1.892 | 0.03357 | 2592528 |
| reddit | wrap_author8 | 576 | 4 | 25.71 | 12.3 | 0.03153 | 2586064 |
| reddit | wrap_ig | 576 | 4 | 30.03 | 1.312 | 0.03839 | 2579576 |
| reddit | wrap_gradient | 576 | 4 | 12.81 | 0.1954 | 0.03523 | 2586336 |
| reddit | wrap_ablation | 576 | 4 | 13.26 | 2.165 | 0.03665 | 2597384 |
| wiki | forward | 576 | 4 | 246.8 | 73.32 | 0.7398 | 2571500 |
| wiki | random_top | 576 | 4 | 183.9 | 0.002201 | 0.4563 | 2559284 |
| wiki | recency | 576 | 4 | 66.94 | 0.1079 | 0.557 | 2571360 |
| wiki | structural | 576 | 4 | 183.8 | 0.1321 | 0.5691 | 2566056 |
| wiki | IG3_exchange | 576 | 4 | 131.5 | 1.899 | 0.6264 | 2565148 |
| wiki | signed_balance | 576 | 4 | 84.48 | 1.652 | 0.7007 | 2562584 |
| wiki | wrap_midpoint | 576 | 4 | 54.31 | 0.343 | 0.1316 | 2579996 |
| wiki | ig64 | 576 | 4 | 216.8 | 20.19 | 0.3957 | 2569852 |
| wiki | wrap_ig64 | 576 | 4 | 195 | 17.16 | 0.4505 | 2572372 |
| wiki | perm1 | 576 | 4 | 312.5 | 81.87 | 4.122 | 2566076 |
| wiki | perm4 | 576 | 4 | 385.7 | 236.7 | 2.723 | 2560228 |
| wiki | wrap_perm1 | 576 | 4 | 43.71 | 6.669 | 0.2488 | 2584632 |
| wiki | wrap_perm2 | 576 | 4 | 125.1 | 11.97 | 0.165 | 2576384 |
| wiki | wrap_perm4 | 576 | 4 | 103.9 | 38.77 | 0.5911 | 2576304 |
| wiki | perm_guided | 576 | 4 | 50.23 | 8.198 | 0.1274 | 2582668 |
| wiki | panel_gradient | 576 | 4 | 85.6 | 2.277 | 1.112 | 2582512 |
| wiki | panel_midpoint | 576 | 4 | 154.4 | 9.41 | 4.638 | 2569640 |
| wiki | panel_ig | 576 | 4 | 30.45 | 1.501 | 0.1419 | 2593092 |
| wiki | panel_ablation | 576 | 4 | 35.74 | 12.5 | 0.1364 | 2594584 |
| wiki | panel_author8 | 576 | 4 | 182.5 | 123.7 | 0.1469 | 2581632 |
| wiki | wrap_panel_gradient | 576 | 4 | 84.9 | 2.935 | 0.5841 | 2564892 |
| wiki | wrap_panel_midpoint | 576 | 4 | 21.49 | 0.4784 | 0.1463 | 2580908 |
| wiki | wrap_panel_ig | 576 | 4 | 79.96 | 13.23 | 0.5325 | 2590220 |
| wiki | wrap_panel_ablation | 576 | 4 | 131.3 | 42.23 | 0.5699 | 2586576 |
| wiki | wrap_panel_author8 | 576 | 4 | 179.6 | 133.6 | 0.133 | 2588800 |
| reddit | forward | 576 | 4 | 48.09 | 5.562 | 0.03901 | 2572304 |
| reddit | random_top | 576 | 4 | 38.19 | 0.0004089 | 0.04928 | 2594300 |
| reddit | recency | 576 | 4 | 61.12 | 0.02356 | 0.1361 | 2582848 |
| reddit | structural | 576 | 4 | 30.08 | 0.0105 | 0.04433 | 2595596 |
| reddit | IG3_exchange | 576 | 4 | 38.17 | 1.562 | 0.08278 | 2583676 |
| reddit | signed_balance | 576 | 4 | 15.23 | 2.341 | 0.05407 | 2583328 |
| reddit | wrap_midpoint | 576 | 4 | 18.08 | 0.2081 | 0.0436 | 2571596 |
| reddit | ig64 | 576 | 4 | 13.88 | 0.5519 | 0.04326 | 2586552 |
| reddit | wrap_ig64 | 576 | 4 | 25.38 | 2.054 | 0.04609 | 2582344 |
| reddit | perm1 | 576 | 4 | 48.9 | 0.9854 | 0.03703 | 2580788 |
| reddit | perm4 | 576 | 4 | 19.27 | 3.933 | 0.04122 | 2578252 |
| reddit | wrap_perm1 | 576 | 4 | 26.96 | 1.212 | 0.04479 | 2584464 |
| reddit | wrap_perm2 | 576 | 4 | 35.84 | 7.466 | 0.165 | 2577796 |
| reddit | wrap_perm4 | 576 | 4 | 19.15 | 4.703 | 0.037 | 2578692 |
| reddit | perm_guided | 576 | 4 | 19.88 | 2.706 | 0.03984 | 2584960 |
| reddit | panel_gradient | 576 | 4 | 25.61 | 0.1182 | 0.04842 | 2577164 |
| reddit | panel_midpoint | 576 | 4 | 13.19 | 0.1336 | 0.03778 | 2584376 |
| reddit | panel_ig | 576 | 4 | 32.06 | 0.4328 | 0.04312 | 2579400 |
| reddit | panel_ablation | 576 | 4 | 14.79 | 2.7 | 0.03363 | 2587664 |
| reddit | panel_author8 | 576 | 4 | 121.4 | 89.89 | 0.1006 | 2573068 |
| reddit | wrap_panel_gradient | 576 | 4 | 11.34 | 0.1962 | 0.03674 | 2583584 |
| reddit | wrap_panel_midpoint | 576 | 4 | 11.21 | 0.2004 | 0.03664 | 2601908 |
| reddit | wrap_panel_ig | 576 | 4 | 23.6 | 1.367 | 0.04694 | 2576132 |
| reddit | wrap_panel_ablation | 576 | 4 | 56.99 | 8.37 | 0.185 | 2575888 |
| reddit | wrap_panel_author8 | 576 | 4 | 44.11 | 33.27 | 0.03581 | 2584644 |

[Per-setting breakdown](tables/settings.csv) · [Primary process clocks](tables/isolated_clocks.csv) · [Further process clocks](tables/extra_isolated_clocks.csv) · [Earlier measured shared build](../project_p5_large_scale_feature_benchmark/tables/shared_cost.json)
