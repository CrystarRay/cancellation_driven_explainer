import contextlib
import io
import json
from pathlib import Path
import subprocess
import torch
import numpy as np
from engine import HERE, SOURCE, load, inputs, sha256, write_json
from common import verify_copy

ROOT = HERE.parent / 'runs/qiea_cross_model_v1'

def main():
    ROOT.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    verify_copy()
    files = [*HERE.glob('*.py'), HERE/'PROTOCOL.md',
             * (HERE.parent/'combination_v1').glob('*.py'),
             * (HERE.parent/'qiea_native').glob('*.py')]
    write_json(ROOT/'source_lock.json', {str(p.resolve()):sha256(p) for p in files})
    write_json(ROOT/'execution.json', {'status':'PREPARING', 'git_head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()})
    for backbone in ('tgat', 'tgn'):
        for dataset in ('wikipedia', 'reddit'):
            cell = ROOT/f'{backbone}_{dataset}'
            cell.mkdir()
            source = SOURCE/f'dataset/test_data/test_existed_cf_{backbone}_{dataset}.csv'
            table = np.loadtxt(source, delimiter=',')
            write_json(cell/'targets.json', {'source':str(source), 'sha256':sha256(source),
                'development_rows':list(range(10)), 'confirmation_rows':list(range(20,30)),
                'development':table[:10].tolist(), 'confirmation':table[20:30].tolist()})
            cfg, events, model, explainer, checkpoint = load(dataset, backbone)
            for cohort, indices in [('development',range(10)), ('confirmation',range(20,30))]:
                cases=[]
                with torch.no_grad():
                    for j, index in enumerate(indices):
                        row = table[index]
                        record = events.iloc[int(row[3])-1]
                        assert (int(record.u),int(record.i),float(record.ts)) == (int(row[0]),int(row[1]),float(row[2]))
                        with contextlib.redirect_stdout(io.StringIO()):
                            explainer._initialize(int(row[3]))
                        candidates = list(map(int,explainer.candidate_events))
                        full=float(model.get_prob(*inputs(row))[0])
                        restricted=float(model.get_prob(*inputs(row),edge_idx_preserve_list=candidates)[0])
                        assert full>.5 and abs(full-restricted)<1e-6, (backbone,dataset,index,full,restricted)
                        cases.append({'row_index':j, 'source_row_index':index, 'target':row.tolist(),
                            'candidates':candidates,'p_full':full,'candidate_identity_error':abs(full-restricted),
                            'qiea_budget':max(1,int(.1*len(candidates))),
                            'native_greedy_budget':max(1,int(round(.1*len(candidates))))})
                write_json(cell/f'{cohort}_plan.json', {'dataset':dataset,'backbone':backbone,'cohort':cohort,
                    'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
                    'target_file':str(source),'target_file_sha256':sha256(source),'cases':cases})
            print(json.dumps({'prepared':cell.name}),flush=True)
            del model, explainer
    write_json(ROOT/'plans_lock.json',{str(p.resolve()):sha256(p) for p in ROOT.glob('*/*plan.json')})
    write_json(ROOT/'execution.json',{'status':'PREPARED'})

if __name__=='__main__': main()
