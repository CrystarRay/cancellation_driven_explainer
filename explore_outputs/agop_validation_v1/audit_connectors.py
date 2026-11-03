"""Local primary-source readiness audit; no substitute official-method scores."""
from pathlib import Path
import subprocess
from campaign import ASSETS, HERE, sha256_file, write_json


def audit():
    sources=ASSETS/'explore_outputs/tgnn_sota_comparison/sources'
    tempme=sources/'TempME'; shap=sources/'TGNNSHAP'
    native_temporal=Path('/home/chenruizhang/projects/LLM_Counterfactual_for_gnn/T-GNNExplainer/tgnnexplainer/xgraph/models/ext/tgn/model/temporal_attention.py')
    files=[tempme/'README.md',tempme/'models/explainer.py',shap/'Explainers/Shapley4TGNN/Explainer.py',
           ASSETS/'explore_outputs/tgnn_sota_comparison/COMPARABILITY_REPORT.md',native_temporal]
    evidence={str(p):sha256_file(p) for p in files}
    tracked=subprocess.check_output(['rg','--files',str(tempme),'--hidden'],text=True).splitlines()
    weights=[p for p in tracked if Path(p).suffix.lower() in ('.pth','.pt','.ckpt','.pkl','.pickle','.h5','.hdf5','.safetensors')]
    result={'source_hashes':evidence,'tempme_scanned_source':str(tempme),'tempme_weight_candidates':weights,
        'tempme_status':'not_run_no_compatible_trained_explainer_asset_in_audited_source',
        'tempme_interface':'models/explainer.py:104-127 requires base features/embeddings and motif inputs; README requires training explainer',
        'tgnnshap_status':'not_run_no_verified_same_native_backbone_imputation_connector',
        'tgnnshap_interface':'Explainer.py:13-15 imports DyGLib TGNN/BatchSubgraphs; 145-154 imputes event data and uses sigmoid;169 nsamples=4400,l1_reg=False',
        'old_dyglib_results':'Different checkpoint, queries, candidate histories and masking; not portable to this score table',
        'warning':'Readiness failures are not method defeats. Imputation attribution may legitimately be evaluated on a common deletion benchmark once connector/backbone alignment is verified.',
        'audit_source_sha256':sha256_file(Path(__file__))}
    write_json(HERE/'CONNECTOR_AUDIT.json',result); print(result)


if __name__=='__main__': audit()
