import json
from pathlib import Path
from tempfile import TemporaryDirectory

from sampling_cliff.cancellation_prediction import previous_contexts


def test_new_query_exclusions_include_legacy_selections_and_carried_forward_history():
    with TemporaryDirectory() as directory:
        first=Path(directory)/"legacy.json"
        first.write_text(json.dumps({"selected":[{"context_node":11,"target":{"event_id":101}}],
                                     "excluded_contexts":[7],"excluded_targets":[71]}))
        second=Path(directory)/"recent.json"
        second.write_text(json.dumps({"holdout":[{"probe":{"context_node":12,"target":{"event_id":102}}}],
                                      "cases":[{"context_node":13,"target_event_id":103}]}))
        contexts,targets=previous_contexts([first,second])
    assert contexts=={7,11,12,13}
    assert targets=={71,101,102,103}
