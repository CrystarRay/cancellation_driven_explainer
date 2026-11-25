# Native replay and feature-address checks

Compact evaluation uses the released Wikipedia TGN replay; the second TGN replay records GRU parents, partner states and attention appearances. Paths before the first intervention share a factual prefix. Whole-prefix replay recomputes downstream batches. The two TGAT models on raw features and the CollegeMsg TGAT use their native temporal attention modules. Direct feature-table substitution serves as an independent logit check. Both new TGN hosts also reproduced vendor raw-message creation, last aggregation and GRU updates from zero state across five full batches.

| dataset | model | seed | d | factual_error | endpoint | cold | reference_contrast | fd_min_error | qualified |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wiki | TGN | 29 | 72 | 1.7764e-15 | 1.7764e-15 | 8.8818e-16 | 0.0223 | 7.4046e-12 | True |
| wiki | TGN | 29 | 1152 | 0 | 1.7764e-15 | 8.8818e-16 | 0.27562 | 9.024e-13 | True |
| wiki | TGN | 47 | 72 | 1.3323e-15 | 8.8818e-16 | 8.8818e-16 | 0.078527 | 2.9607e-13 | True |
| wiki | TGN | 47 | 1152 | 0 | 8.8818e-16 | 0 | 0.47798 | 4.5679e-13 | True |
| wiki | TGN | 11 | 72 | 0 | 3.5527e-15 | 1.7764e-15 | 0.12612 | 4.3837e-12 | True |
| wiki | TGN | 11 | 1152 | 0 | 2.6645e-15 | 2.6645e-15 | 1.6401 | 3.9361e-12 | True |
| uci | TGN | 7821 | 24 | 2.2204e-16 | 2.2204e-16 | 0 | 0.156 | 1.1561e-12 | True |
| uci | TGN | 7821 | 96 | 0 | 2.2204e-16 | 1.1102e-16 | 0.17163 | 6.2011e-13 | True |
| reddit | TGN | 0 | 72 | 9.5367e-07 | 4.7684e-07 | 4.7684e-07 | 0.014398 | 1.6172e-05 | True |
| reddit | TGN | 0 | 1152 | 0 | 0 | 1.4305e-06 | 0.14939 | 4.1647e-06 | True |
| reddit | TGAT | 0 | 72 | 0 | 4.7684e-07 | 9.5367e-07 | 0.1999 | 2.874e-06 | True |
| reddit | TGAT | 0 | 1152 | 0 | 4.7684e-07 | 9.5367e-07 | 1.7792 | 1.8869e-05 | True |
| uci | TGAT | 7821 | 24 | 5.9605e-08 | 0 | 2.9802e-07 | 0.098001 | 2.4684e-06 | True |
| uci | TGAT | 7821 | 96 | 5.9605e-08 | 0 | 1.7881e-07 | 0.73698 | 2.7165e-06 | True |
| wiki | TGAT | 0 | 72 | 4.7684e-07 | 2.3842e-07 | 4.7684e-07 | 0.13445 | 4.0701e-06 | True |
| wiki | TGAT | 0 | 1152 | 9.5367e-07 | 9.5367e-07 | 4.7684e-07 | 2.5683 | 3.343e-06 | True |

The locked gates were applied to two development widths per snapshot. Every released output reconstructs k original event/channel addresses; `source/analysis.py` checks masks and eleven keep/remove worlds per selection from saved arrays. Independent direct recomputation is sampled. A numerical gate on two development games does not prove bitwise parity for every possible history.
