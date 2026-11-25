# Frozen callable historical feature explainer

The release uses the soft shortfall rule, the original three reference worlds, two starting proposals and two exchange rounds. It returns k original event IDs and raw coordinates, factual values and signed first-order contributions, native keep/remove logits, reference measurements, traces, runtime, memory and counts. Preserved code and protocol hashes predate confirmation.

from explainer_p3 import TemporalFeatureExplainerP3
    explainer = TemporalFeatureExplainerP3('wiki', seed=11, feature_budget=8)
    result = explainer.explain(query_id=143165)

Import from the P3 source directory. For a new native query supply its enrollment-format historical manifest. Metadata, eligible events, indices and earlier donor IDs are validated. [Public interface](source/explainer_p3.py) · [Frozen configuration](locks/freeze.json) · [Native example](examples/wiki_143165.json)
