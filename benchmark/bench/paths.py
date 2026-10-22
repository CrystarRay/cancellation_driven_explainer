"""Fixed locations of code and large read-only assets.

Run snapshots contain only committed code. Data, checkpoints and third-party
sources live in a read-only asset cache restored from the verified
artifacts-v1 release (comparison-sources + datasets) plus a pinned clone of
QIEA-TGX-Plus. BENCH_ASSETS may override the cache root.
"""
import os
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
REPO = BENCH.parent
ASSETS = Path(os.environ.get("BENCH_ASSETS", "C:/Users/vuong/orx_cache/assets-v1"))
NATIVE = ASSETS / "explore_outputs/tgnn_sota_comparison/sources/QIEA-TGX-native"
CODY = ASSETS / "explore_outputs/tgnn_sota_comparison/sources/CoDy"
PLUS = ASSETS / "QIEA-TGX-Plus"
PLUS_COMMIT = "9fc1e74cd4d854a39acef19adf7adc2a75099e75"
NATIVE_COMMIT = "8793d95bacd39881ca66ca45cdea90b1c272968f"
QIEA_NATIVE_WRAPPER = REPO / "explore_outputs/tgnn_sota_comparison/qiea_native"
TGN_DEPS = QIEA_NATIVE_WRAPPER / "dependencies/tgn_modules"
PLANS = BENCH / "plans"

SETTINGS = {
    "tgat_wiki": ("wikipedia", "tgat"),
    "tgat_reddit": ("reddit", "tgat"),
    "tgn_wiki": ("wikipedia", "tgn"),
    "tgn_reddit": ("reddit", "tgn"),
}
# (factual, existed) codes used by the native runners.
TYPES = {
    "cf_existed": (0, 1),
    "cf_nonexisted": (0, 0),
    "fac_existed": (1, 1),
    "fac_nonexisted": (1, 0),
}
