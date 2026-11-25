# Three temporal interaction datasets

Wikipedia edits and Reddit posts use the released 172-dimensional interaction inputs supplied with JODIE/TGAT. The JODIE paper describes a Linguistic Inquiry and Word Count (LIWC) text representation for posts and edits. Endpoints, event IDs and timestamps are metadata and stay factual. The transformed text channels retain their coordinate identities. No semantic label or word is inferred from a coordinate number. CollegeMsg exposes sender, receiver and Unix time. The extra eight channels in this study are derived.

| dataset | events | nodes | channels | train | validation | test |
| --- | --- | --- | --- | --- | --- | --- |
| Wikipedia | 157474 | 9227 | 172 | 110232 | 23621 | 23621 |
| Reddit | 672447 | 10984 | 172 | 470713 | 100867 | 100867 |
| UCI | 59835 | 1899 | 8 | 41884 | 8975 | 8976 |

Timestamp quantiles, count/tie handling, hashes and preprocessing appear in `configs/datasets.json`, `configs/input_hashes.json` and `source/data.py`. Wikipedia Final1985 also applies its archived fitting-node exclusions. [JODIE paper, §4.1](https://cs.stanford.edu/~srijan/pubs/jodie-kdd2019.pdf) · [JODIE datasets](https://snap.stanford.edu/jodie/) · [CollegeMsg release](https://snap.stanford.edu/data/CollegeMsg.html)
