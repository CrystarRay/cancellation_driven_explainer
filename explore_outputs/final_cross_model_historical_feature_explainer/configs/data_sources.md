# Inputs and upstream software

Wikipedia edits and Reddit posts use the published interaction vectors in the QIEA/TGAT processed assets. JODIE describes producing text features with Linguistic Inquiry and Word Count categories. These are released predictor input coordinates. The signed score attached to a coordinate has no word-level interpretation in this package. [JODIE paper](https://cs.stanford.edu/~srijan/pubs/jodie-kdd2019.pdf) · [dataset release](https://snap.stanford.edu/jodie/)

CollegeMsg records observed source, target and Unix timestamp. The source data and the two derived-channel checkpoints are shipped. The causal feature formulas, training standardization and resulting asset hashes are preserved. [SNAP CollegeMsg](https://snap.stanford.edu/data/CollegeMsg.html)

The adapted TGNNSHAP author function comes from commit 0d9bbb0236ac19cb3ba2541f6745f074d45ddf1d. The historical supported-host reproduction and function provenance are archived in Project P (tables/original_shap.json). The new native valuation fixes topology and time. [Author repository](https://github.com/ds-jrg/TGNNSHAP) · [feature-Owen paper](https://arxiv.org/abs/2604.24078)

The frozen selector is loaded directly from the original P6 release. Check source digests in configs/environment.json and the prior release locks. Historical feature inputs and trained weights have individual SHA-256 rows in configs/input_hashes.json and tables/predictors.csv. Dataset-specific metrics are computed from raw native intervention records in this package.
