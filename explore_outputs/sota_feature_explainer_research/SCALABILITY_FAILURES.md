# Cost of width, donor count and recurrent context

Development timings use cached exact batched singleton interventions. At fixed two donors, 16/32/64 eligible cells took 0.0234/0.0380/0.0757 seconds. With total eligible width held at 24, increasing from one to two to three historical events took 0.0167/0.0215/0.0334 seconds on development seed 11. The latter also changes the affected update cone.

The developmental cached forward and backward costs, original mutable prefix timing, verification and author coalition model calls are reported separately. The data support saving repeated native model-world evaluations when solving a group-selection task. They do not identify a general wall-time speedup over a single gradient attribution or a global scaling law. History depth, chronology, source activity and graph overlap covary. [Fixed-width event scaling](tables/event_scaling.csv) · [Summary and warm costs](tables/method_summary.csv)
