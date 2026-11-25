from solver3 import *
def seal():
    assert not (OUT/'runs/test').exists(),'Confirmation already initiated'
    f=read('locks/freeze.json');write('locks/elimination_freeze.json',f)
    final=Policy(**f['variants']['P3'])
    f['variants']['matched_policy']=asdict(replace(final,rule='hard' if final.rule!='hard' else 'soft'))
    f.update(protocol=digest(OUT/'PROTOCOL.md'),code={k:digest(OUT/'source'/k) for k in ['solver3.py','common3.py','explainer_p3.py','run3.py','control3.py']},utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    write('locks/freeze.json',f)
    record('G5','FREEZE','The released selector is identical to the pruning decision.','Sealed the callable, right-sized matched decision-rule control and service-time thresholds before opening confirmation.','fresh native confirmation',frozen_at=f['utc'],algorithm=f['variants']['P3'])
if __name__=='__main__':seal()
