# Do reference-bank initialization and double swaps combine?

The reference-bank start improved Reddit donor transfer, while double swaps reduced panel error. On three separately enrolled links per dataset, adding double swaps to the bank start improved panel error on both datasets but increased unseen error by 0.00340 on Wikipedia and 0.00207 on Reddit. Both increases exceeded the registered 0.002 tolerance. The combination was rejected.

| dataset | method | panel | unseen | suppression | worlds | backwards | warm_s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | P2 | 0.005176 | 0.0694073 | -0.0891896 | 26 | 2.66667 | 0.0441629 |
| reddit | P3 | 0.0787745 | 0.118119 | -0.00906516 | 40 | 1 | 0.0490081 |
| reddit | combined | 0.00388796 | 0.0718243 | -0.0881702 | 22 | 1 | 0.0363722 |
| reddit | component | 0.00515094 | 0.0704333 | -0.0898076 | 22 | 1 | 0.0360229 |
| reddit | incumbent | 0.00611035 | 0.0697554 | -0.0875384 | 22 | 1 | 0.0349529 |
| wiki | P2 | 0.00216593 | 0.0322251 | -0.0264462 | 24 | 2.33333 | 0.151255 |
| wiki | P3 | 0.0314202 | 0.0571087 | 0.00659409 | 40 | 1 | 0.176067 |
| wiki | combined | 0.00329287 | 0.0354614 | -0.0339995 | 22 | 1 | 0.12984 |
| wiki | component | 0.00218139 | 0.0333732 | -0.0293106 | 21.75 | 1 | 0.138402 |
| wiki | incumbent | 0.00657437 | 0.032057 | -0.0348035 | 22 | 1 | 0.139968 |

[figures/14_combination.png](figures/14_combination.png)
