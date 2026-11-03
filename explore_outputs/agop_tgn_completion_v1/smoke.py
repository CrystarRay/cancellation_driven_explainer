"""Local derivative smoke, excluded from locked outcome cohorts."""
import json
import numpy as np
from correction import CorrectedHost, Host, HERE

rows=[]
for dataset,eid in (('wikipedia',141726),('reddit',605202)):
    host=CorrectedHost(dataset,'tgn'); target=host.target(eid)
    events=sorted({r.event_id for r in host.trace(target)}); n=len(events)
    with Host.gates(host,target,events) as native:
        original,g_native=native.gradient(np.ones(n))
    with host.gates(target,events) as gated:
        value,g=gated.gradient(np.ones(n)); directions=[]
        for idx in sorted({int(np.argmax(abs(g_native))),int(np.argmax(abs(g)))}):
            d=np.zeros(n); d[idx]=1
            checks=[]
            for eps in (.001,.0001,.00003):
                fd=(gated.value(np.ones(n)+eps*d)-gated.value(np.ones(n)-eps*d))/(2*eps)
                checks.append({'epsilon':eps,'finite_difference':fd})
            directions.append({'event':events[idx],'original_autograd':g_native[idx],
                               'corrected_gradient':g[idx],'finite_differences':checks})
        row={'dataset':dataset,'query':eid,'original_logit':original,'corrected_logit':value,
             'directions':directions,'native_checks':gated.native_checks,
             'forward_difference':gated.max_forward_difference,'mask_rows':gated.masked_rows,
             'saturated_rows':gated.saturated_rows}
    host.check_state(); rows.append(row); print(json.dumps(row),flush=True)
(HERE/'SMOKE.json').write_text(json.dumps(rows,indent=2)+'\n')
