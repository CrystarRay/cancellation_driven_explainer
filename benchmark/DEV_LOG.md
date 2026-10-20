# Development log (dev cases only; every variant tried is recorded)

Fidelity in probability units, phi=0.2 unless noted. "floor" = protocol-compliant
(<= floor(phi*|Ec|)); GreeDy/PGExplainer natively use round(phi*|Ec|).

## 2026-10-20 local checks (in-process replay, not orx runs)

| id | cell | n dev | ours | ablation (additive) | QIEA native | QIEA+ | GreeDy round / floor | notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| v1 | tgat_wiki cf_existed | 10 | 0.5875 | 0.5410 | 0.5878 | 0.5882 | 0.6069 / 0.5896 | first-order packets, beam W=32 + pair blocks, ridge-corrected local search; 15 s/case |

v1 diagnosis: GreeDy exceeds the floor cap in 4/10 cases (round). Surrogate rank correlation on
evaluated (large) sets is poor in some cases (rho -0.34..0.95): TGAT root self-contexts absorb many
1-hop deletions, where first-order superposition is weakest.
| v2 | tgat_wiki cf_existed | 10 | 0.5922 | 0.5678 | 0.5878 | 0.5882 | 0.6069 / 0.5896 | 2nd-order packets; phases A (beam pool) + B (surrogate-pruned native greedy) + C (local search); W/T/L vs GreeDy-floor 4/6/0; 5.5 s/case after caching |
| v2 | tgn_wiki cf_existed | 10 | 0.5133 | 0.3002 | 0.5068 | 0.4951 | 0.3183 / 0.3157 | first-order TGN packets (mask-routed); vs QIEA native 6/1/3; QIEA Plus-base 0.4830 |
| v2+groups | tgat_wiki cf_existed | 10 | 0.5951 | - | 0.5878 | 0.5882 | 0.6069 / 0.5896 | + redundancy group blocks, ablation pair ties broken by pair objective |
| SC | tgat_wiki cf_existed | 10 | 0.5943 | 0.5947 | 0.5878 | 0.5882 | 0.6069 / 0.5896 | phase S (screened QIEA prior, packet-Banzhaf init, 350 evals) + C; additive ablation equal here |

Surrogate accuracy (random cap-sized sets, 8 dev cases): TGAT CF order1 rho .968/.974 (wiki/reddit) -> order2 .995/.997;
TGAT factual keep order1 .916 -> order2 .895 (no gain); TGN wiki CF order1 .965 -> order2 .981, factual .951 -> .974.
