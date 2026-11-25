# Frozen weights and architecture

The three Wikipedia TGN seeds use Final1985, full float64 repaired attention, last-message GRU and 200-event batches. QIEA supplies the raw-data TGAT snapshots and Reddit TGN; seed 0 is an archive identifier with unknown training RNG seed. All TGAT hosts use two temporal-attention layers, two heads and ten neighbors. Reddit TGN preserves the native float32 checkpoint and singleton decoder grouping. UCI uses new seed 7821 weights on both architectures.

| dataset | model | seed | sha |
| --- | --- | --- | --- |
| reddit | TGAT | 0 | e96e296bdcbec31b0af5f8830ea8811626161b896d16f4ef7a74cf2ae3cf91dd |
| reddit | TGN | 0 | 8477a6f27bab0b84c94663c051eaae53e357f787a0c141f52fda64ad0cd3015e |
| uci | TGAT | 7821 | aa083bdd0db0898810c8351f1d0f1b434c72f11af328b60b9db2e2df8d8a1e84 |
| uci | TGN | 7821 | 7a236db67b0db5ccee623d030705ad53e00bc53e3b808479798d095c5180d441 |
| wiki | TGAT | 0 | 51d30740236340bcd5d3a755e790022661cdcd5548357b724121bc06e4a9a4dc |
| wiki | TGN | 11 | 10ed80226036d16abfd0f80d41091dd79b7b9ad0b5b7e5e9faeef4e29767d486 |
| wiki | TGN | 29 | 1c7f585fb704f43c881f58b572f0ae005f90e0e22c6e7363b8d11e820630434c |
| wiki | TGN | 47 | c4a99f31b91370909b1ae5174d6210530b45a197a8051ced899ccd8085569a25 |

For the six existing raw snapshots the study loaded weights without training. For the two new eight-channel predictors the protocol locked Adam 0.003, one configuration, no dropout and three chronological passes. Best validation AP selected TGN epoch 3 and TGAT epoch 2. The vendor supplies chronological split code; individual original-training logs and sampled negative IDs for the QIEA weights were unavailable. Test predictor metrics below are a fresh audit under the declared split. Checkpoint paths and complete hashes are in `tables/predictors.csv`.
