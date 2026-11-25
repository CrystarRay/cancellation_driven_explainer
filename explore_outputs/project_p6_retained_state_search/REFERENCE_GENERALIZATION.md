# Generalization to strictly withheld donor values

| dataset | method | metric | n | cases | p6 | baseline | diff | lo | hi | block_lo | block_hi | lower |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reddit | IG3_exchange | unseen | 16 | 128 | 0.65054 | 0.62591 | 0.024625 | 0.000658 | 0.048197 | 0.0048614 | 0.044388 | 0.3125 |
| reddit | IG3_exchange | tail | 16 | 128 | 1.3422 | 1.3026 | 0.039641 | -0.0041118 | 0.087804 | 0.0032615 | 0.07602 | 0.3125 |
| reddit | P2 | unseen | 16 | 128 | 0.65054 | 0.61054 | 0.039997 | 0.0095667 | 0.069813 | 0.0087462 | 0.071247 | 0.3125 |
| reddit | P2 | tail | 16 | 128 | 1.3422 | 1.2779 | 0.064306 | 0.0032448 | 0.13117 | -0.0080245 | 0.13295 | 0.25 |
| reddit | P4 | unseen | 16 | 128 | 0.65054 | 0.62213 | 0.028408 | -0.010016 | 0.070674 | -0.00049044 | 0.057306 | 0.3125 |
| reddit | P4 | tail | 16 | 128 | 1.3422 | 1.3112 | 0.030979 | -0.030939 | 0.095392 | -0.054438 | 0.10683 | 0.25 |
| reddit | ordinary | unseen | 16 | 128 | 0.65054 | 0.63576 | 0.014774 | -0.019182 | 0.050724 | -0.015729 | 0.045277 | 0.4375 |
| reddit | ordinary | tail | 16 | 128 | 1.3422 | 1.3251 | 0.017088 | -0.030873 | 0.071228 | -0.038438 | 0.072613 | 0.375 |
| reddit | panel_no_anchor | unseen | 16 | 128 | 0.65054 | 0.68028 | -0.029741 | -0.05618 | -0.011551 | -0.051933 | -0.01273 | 0.9375 |
| reddit | panel_no_anchor | tail | 16 | 128 | 1.3422 | 1.3706 | -0.028384 | -0.045283 | -0.012055 | -0.045385 | -0.011383 | 0.6875 |
| wiki | IG3_exchange | unseen | 16 | 384 | 0.21403 | 0.21161 | 0.0024156 | -0.0010516 | 0.006766 | -0.00036518 | 0.0058466 | 0.4375 |
| wiki | IG3_exchange | tail | 16 | 384 | 0.5443 | 0.54334 | 0.00096687 | -0.0067461 | 0.0094935 | -0.0013989 | 0.004216 | 0.625 |
| wiki | P2 | unseen | 16 | 384 | 0.21403 | 0.21441 | -0.00037978 | -0.0043379 | 0.0031662 | -0.0028217 | 0.0020622 | 0.6875 |
| wiki | P2 | tail | 16 | 384 | 0.5443 | 0.54835 | -0.0040452 | -0.020336 | 0.0092565 | -0.010778 | 0.0026874 | 0.5625 |
| wiki | P4 | unseen | 16 | 384 | 0.21403 | 0.20542 | 0.0086113 | 0.00010989 | 0.016433 | -0.0010736 | 0.020549 | 0.125 |
| wiki | P4 | tail | 16 | 384 | 0.5443 | 0.53373 | 0.010572 | -0.0087193 | 0.025676 | -0.0042042 | 0.024517 | 0.1875 |
| wiki | ordinary | unseen | 16 | 384 | 0.21403 | 0.21347 | 0.00055379 | -0.0023402 | 0.004262 | -0.001826 | 0.0043547 | 0.5 |
| wiki | ordinary | tail | 16 | 384 | 0.5443 | 0.54884 | -0.004531 | -0.01094 | 0.0023931 | -0.010156 | 0.00047905 | 0.6875 |
| wiki | panel_no_anchor | unseen | 16 | 384 | 0.21403 | 0.21804 | -0.0040143 | -0.0099541 | -4.0617e-05 | -0.0092109 | -0.00076181 | 0.5625 |
| wiki | panel_no_anchor | tail | 16 | 384 | 0.5443 | 0.55409 | -0.0097874 | -0.021758 | -0.0012851 | -0.018346 | -0.0027974 | 0.875 |

The eight evaluation donors never enter method selection or optimization. For new links, matching projected values were excluded using the smallest nested pool against fitting rows and means, earlier P4 exclusions, P5 fitting and evaluation banks and earlier P6 phases. Distinctness at the smallest width implies distinctness at every nested larger width. The tail is the average of the largest two absolute errors. The Reddit panel improvement came with worse unseen mean and tail relative to P2. On Wikipedia the interval spans zero. A shared robust fidelity advantage is unsupported. [Raw reference IDs](locks/references.json) · [Independent signal strata](tables/signal_strata.csv)

[Figure 12](figures/12.png)
