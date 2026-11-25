# Track B · sparse subset selection

Every common wrapper uses the same BASE policy, charged factual derivative, native targets, two rounds and up to two measured proposals per round. The initial ranking changes across wrappers. The later exchange surrogate uses the fitting-panel gradients. The separately labeled perm_guided also replaces proposal slopes with three-reference permutation estimates.

| dataset | method | panel | unseen | suppression | worlds | back | online_s | settings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | P2 | 0.33532 | 0.61054 | 0.39462 | 25.305 | 2.1172 | 0.39584 | 128 |
| reddit | P4 | 0.42615 | 0.62213 | 0.19472 | 18.953 | 1 | 0.38248 | 128 |
| reddit | P6 | 0.26152 | 0.65054 | 0.30015 | 18 | 1 | 0.35304 | 128 |
| reddit | forward | 0.22071 | 0.66688 | 0.30728 | 19673 | 0 | 72.944 | 128 |
| reddit | mask | 0.46242 | 0.67085 | 0.40121 | 28 | 4 | 0.53627 | 128 |
| reddit | ordinary | 0.4178 | 0.63576 | 0.20089 | 19 | 1 | 0.33765 | 128 |
| reddit | perm_guided | 0.27772 | 0.63592 | 0.35323 | 2691 | 0 | 18.682 | 128 |
| reddit | wrap_ablation | 0.35277 | 0.60987 | 0.38946 | 886 | 1 | 3.6364 | 128 |
| reddit | wrap_author8 | 0.35954 | 0.62197 | 0.39308 | 12809 | 1 | 125.23 | 128 |
| reddit | wrap_gradient | 0.35388 | 0.60907 | 0.3954 | 23 | 2 | 0.4473 | 128 |
| reddit | wrap_ig | 0.35052 | 0.61108 | 0.41086 | 38 | 5 | 0.53886 | 128 |
| reddit | wrap_ig64 | 0.35174 | 0.60939 | 0.41102 | 86 | 17 | 0.87989 | 128 |
| reddit | wrap_midpoint | 0.35096 | 0.61756 | 0.40856 | 23 | 2 | 0.37067 | 128 |
| wiki | P2 | 0.028971 | 0.21441 | 0.038079 | 26.453 | 2.5052 | 2.8897 | 384 |
| wiki | P4 | 0.040759 | 0.20542 | 0.045163 | 18.961 | 1 | 2.0335 | 384 |
| wiki | P6 | 0.02694 | 0.21403 | 0.039606 | 18 | 1 | 2.2484 | 384 |
| wiki | forward | 0.027613 | 0.23229 | 0.037199 | 16828 | 0 | 348.22 | 384 |
| wiki | mask | 0.13415 | 0.25101 | 0.045781 | 28 | 4 | 5.8127 | 384 |
| wiki | ordinary | 0.030917 | 0.21347 | 0.038914 | 18.953 | 1 | 2.0429 | 384 |
| wiki | perm_guided | 0.027142 | 0.21457 | 0.04054 | 2308.2 | 0 | 109.86 | 384 |
| wiki | wrap_ablation | 0.029994 | 0.21371 | 0.03805 | 885.92 | 1 | 23.382 | 384 |
| wiki | wrap_author8 | 0.030151 | 0.21283 | 0.03745 | 12671 | 1 | 517.06 | 384 |
| wiki | wrap_gradient | 0.030517 | 0.21459 | 0.037622 | 22.922 | 2 | 2.6507 | 384 |
| wiki | wrap_ig | 0.030284 | 0.21423 | 0.037523 | 37.922 | 5 | 7.0803 | 384 |
| wiki | wrap_ig64 | 0.030223 | 0.21417 | 0.037647 | 85.922 | 17 | 4.9018 | 384 |
| wiki | wrap_midpoint | 0.030096 | 0.21429 | 0.03733 | 22.914 | 2 | 3.5232 | 384 |

Paired change produced by adding common search to the same credit vector, in panel-error logits.

| dataset | wrapped | difference | lo | hi |
| --- | --- | --- | --- | --- |
| reddit | wrap_ablation | -0.30371 | -0.41842 | -0.20197 |
| reddit | wrap_author8 | -0.32277 | -0.41431 | -0.23493 |
| reddit | wrap_gradient | -0.3087 | -0.42957 | -0.20111 |
| reddit | wrap_ig | -0.29781 | -0.41968 | -0.19184 |
| wiki | wrap_ablation | -0.097805 | -0.14577 | -0.058732 |
| wiki | wrap_author8 | -0.095315 | -0.14182 | -0.057391 |
| wiki | wrap_gradient | -0.094882 | -0.14072 | -0.057674 |
| wiki | wrap_ig | -0.096129 | -0.14409 | -0.057331 |

[Wikipedia Table B](tables/wiki_table_B.csv) · [Reddit Table B](tables/reddit_table_B.csv) · [Wrapper effects including cost and transfer](tables/wrapper_increment.csv)
