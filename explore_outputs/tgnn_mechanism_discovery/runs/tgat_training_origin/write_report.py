from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[4];BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery';RESULTS=BASE/'results';RUN=Path(__file__).resolve().parent
analysis=json.loads((RESULTS/'tgat_training_origin_analysis.json').read_text());audit=json.loads((RESULTS/'tgat_training_origin_audit.json').read_text());assert audit['status']=='PASS'
rows=[];functional=[];geometry_rows=[]
exposures=[]
initial_rs=[];initial_qs=[]
qualification_rows=[]
for ds,d in analysis['datasets'].items():
    seeds=d['per_seed']
    qualification_rows.append(f"| {ds.title()} | {100*np.mean([s['initial_qualified_fraction'] for s in seeds]):.2f}% | {100*np.mean([s['normal_qualified_fraction'] for s in seeds]):.2f}% | {100*np.mean([s['shuffled_qualified_fraction'] for s in seeds]):.2f}% |")
    plan=json.loads((RESULTS/f'{ds}_training_origin_plan.json').read_text())
    batches=np.load(ROOT/plan['schedules']['101']['path'])['positions']
    exposures.append(f"{ds.title()} {np.sum(batches>=0)/len(plan['split']['train_event_ids']):.2f} training-set passes")
    for s in d['per_seed']:
        initial_rs.append(s['initial_R']);initial_qs.append(s['initial_qualified_fraction'])
        rows.append(f"| {ds.title()} | {s['seed']} | {s['normal_validation_auc']:.3f} / {s['shuffled_validation_auc']:.3f} | {s['initial_R']:.3f} | {s['normal_R']:.3f} | {s['shuffled_R']:.3f} | {s['paired_R_difference']:+.3f} |")
        functional.append(f"| {ds.title()} | {s['seed']} | {s['initial_qualified_fraction']:.3f} | {s['normal_qualified_fraction']:.3f} | {s['shuffled_qualified_fraction']:.3f} | {s['normal_rotation_defined']}/32 | {s['normal_rotation_contrast']:+.3f} |")
        init=d['trajectory_metrics'][f"{s['seed']}/normal"]['0']['summary']
        normal=d['trajectory_metrics'][f"{s['seed']}/normal"]['1024']['summary']
        shuffled=d['trajectory_metrics'][f"{s['seed']}/shuffled"]['1024']['summary']
        cosines=' / '.join(f"{v['roles']['cross_same_role']['mean_cosine']:.3f}" for v in (init,normal,shuffled))
        norms=' / '.join(f"{v['readout_norm_median']:.4f}" for v in (init,normal,shuffled))
        geometry_rows.append(f"| {ds.title()} | {s['seed']} | {cosines} | {norms} |")
text=f'''# TGAT early training: origin of opposing historical readouts

2026-10-15 local date. Candidate-only controlled retraining; original frozen
checkpoint training history is not recovered. Fixed1024 updates per arm,
2 datasets x3 paired seeds, same architecture/data/inputs/init/dropout/optimizer.
The fixed update budget corresponds to {', '.join(exposures)}; epoch exposure
is not equal across datasets, while it is identical within each seed pair.

- Task-specific increase in opposing-readout frequency gate: **{analysis['amplification_result']}**.
- Preregistered initialization-increase gate (each seed gains>=.20 in R): **{analysis['created_result']}**.
- Exact nonlinear functional-cancellation gate: **{analysis['functional_result']}**.
- Separate final normal-training rotation/When gate: **{analysis['when_result']}**.

Each gate requires its own frozen criteria on BOTH datasets; none rescues another.
All per-seed results and early trajectories are retained, including unfavorable
initialization, null contrasts, incomplete training and failed gates.

The strict readout-frequency gate fails because Reddit seed202 has normal
R=.96875 versus shuffled R=.98524, violating the required positive contrast
in every seed. The initialization-increase gate also fails. In contrast, all
six normal runs meet the separately frozen functional qualification increase
criterion and the final rotation criterion. This supports a task-related
increase in strong functional cancellation within these probes, while stable
growth in sign-opposition frequency is not established by its full gate.

Initial R spans {min(initial_rs):.3f}–{max(initial_rs):.3f} across the six seed/dataset
pairs. Exact qualified cancellation is already present in {sum(q>0 for q in initial_qs)}/6
initializations (query fractions {min(initial_qs):.3f}–{max(initial_qs):.3f}). Therefore
TGAT parameter training is not required for every instance of opposing readout
or cancellation in these fixed probes. This is evidence of pre-existing capacity,
not architectural necessity or a universal random-network prevalence estimate.
The paired training gates test additional task-related amplification/function.

The functional gate and readout-frequency gate answer different questions.
Functional qualification under the fixed raw-logit threshold can increase while
the stricter stable increase in sign-opposition frequency fails. Direction and
scale both change during training; no unique direction-mediated explanation is
claimed from these rates.

| Dataset | Initial qualified | Normal final qualified | Shuffled final qualified |
|---|---:|---:|---:|
{chr(10).join(qualification_rows)}

These are descriptive means across3 seeds, each on the same32 queries, not96
independent training replications or population prevalence estimates.

## Primary readout result

R is the query-mean fraction of negative effective-coefficient cosines across
target endpoints, same packet role.32 fixed queries/Bs per dataset; coefficients
are the validated fixed-attention+fixed-LayerNorm/ReLU conditional readout in
shared hidden coordinates, anchored at direct B masking. It is activation/B
conditional, not a context-free parameter identity. Raw vectors, norms and
continuous cosine plus same-endpoint controls are retained in diagnostic files.

| Dataset | Seed | Validation AUC normal / shuffled | Initial R | Normal final R | Shuffled final R | Paired R contrast |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

The protocol names the added increase gate `task-created`, but its mathematical
definition does not require low initial R. It cannot demonstrate creation from
an absent initial mechanism, even if its scalar gate passes. This naming limitation
is disclosed in the [interpretation note](runs/tgat_training_origin/INTERPRETATION_NOTE.md);
all frozen calculations and gate keys remain unchanged.

Amplification requires all3 normal final validation AUC>=.75 and paired AUC gap
>=.10;>=24 defined queries in all0/final arms; every normal final R>=.70; all3
normal-minus-shuffled R contrasts>0 with mean>=.15, BOTH datasets. The initialization-increase gate also
requires each seed's normal final R-initial R>=.20. Three seeds are experimental
replications; queries do not increase the number of independent training runs.
No pooled significance or posthoc seed/subgroup/checkpoint selection is used.

| Dataset | Seed | Continuous cosine: initial / normal / shuffled | Median coefficient norm: initial / normal / shuffled |
|---|---:|---:|---:|
{chr(10).join(geometry_rows)}

Sign-opposition frequency R can already be high at initialization with a weak
negative cosine. Shuffled training can retain sign opposition while coefficients
become small. These preplanned descriptive controls prevent conflating sign,
angular strength, absolute effect magnitude and task-created existence. They do
not replace any failed primary gate or independently identify a norm-mediated cause.

## Functional cancellation and When boundary

| Dataset | Seed | Initial qualified fraction | Normal final | Shuffled final | Defined normal rotations | Normal high-minus-low |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(functional)}

The original nonlinear qualification uses opposite physical-p/complement effects
with abs>=.01 and both recursive/complete-effect blocking gains>=.01, with the
same fixed semantic focal p. Functional pass requires each normal final fraction
to exceed both initialization and final shuffled fractions by>=.10, BOTH sets.
These raw qualification rates are logit-scale sensitive; coefficient norms are
reported, so functional changes cannot be attributed to direction alone.

The separate When test aligns/opposes endpoint sums by one orthogonal map on
all physical local B-deletion changes at the non-focal endpoint, keeping each
packet norm, within-endpoint Gram, membership/direct mask/baseline and focal dp.
Full nonlinear top computation and native clamps are replayed. Passing requires
>=24 defined cases per final normal seed, all3 high-minus-low contrasts>0 and
mean>=.05, BOTH sets. These are activation hybrids, not natural-history edits.
Initialization/shuffled trajectories are fully reported; a final effect does not
imply absence at initialization or rescue failed prospective prediction.

## Training design and chronology

The source lookup found upstream Adam1e-4,70/85% temporal split,10% node holdout,
BCE positive+uniform-destination-negative,dropout.1. train.sh requestsK10 but
learn_edge.py omits passing num_neighbors, so constructor default20 applies there.
Released original run logs, exact seed and intermediate states are missing.
This experiment explicitly uses current diagnostic K10,2 layers/heads,172-wide
zero node/real edge features, FP32,bs512,1024 fixed updates; no convergence claim.
Sorted deterministic node selection and correct final partial batch are declared
changes from upstream's ordering/slicing. It is not trusted original reproduction.

A global source/asset/split/batch/negative/random-label/query lock predates all
training/trajectory outputs. Normal and balanced within-batch randomized
supervision share exact initialization, input schedule and per-update seeded
dropout. Fixed checkpoints0,1,8,64,256,1024; optimizer and RNG states retained.
Held-out512 positive queries plus fixed uniform negatives per validation/test
split are diagnostic only. No weight selection, early stopping or tuning.
Uniform negatives can include real edges, preserving that source limitation.

Mechanism cases are the first32 membership-eligible cases from the OLD examined
development cohort. B selection uses endpoint counts/shared roles and numeric IDs,
focal p uses(group,row), no trained norm/effect/label. Same query/B/windows/focal
across all trajectories. Existing targeted retained windows and conditional
cohort limits apply. Released weights are measured on these same probes only
as descriptive references, not provenance-matched trajectory endpoints.

## Meaning and limits

A real-versus-random-supervision difference isolates a training-objective change
conditional on this model/data/optimizer/budget. It does not identify which link
structure drives it or prove mediation by a particular learned parameter block.
Architecture/random initialization can already yield opposing paths; a failed
created gate must remain failure. Six saved times only locate behavior between
snapshots. Early training and three seeds cannot establish universal origins,
convergence, temporal specificity, architecture transfer or literature novelty.
Prior overlap/count/coherence predictive failures remain unchanged.

## Integrity

Six dedicated implementation checks plus92 prior regressions. Independent audit
checks source/assets, split and schedule/label balance, exclusion of held-out
loss targets, paired initial parameter and dropout RNG identity, checkpoint/
optimizer integrity, all raw labels/gains, all coefficient cosine summaries,
rotation invariants and performance AUC arithmetic. Native fresh diagnostic
replays: {audit['native_replays']}; raw role cases recomputed:
{audit['role_cases_recomputed']}; checkpoints audited:{audit['checkpoints_audited']}.
Unmasked/native bounds1e-6/1e-5, float64 rotation Gram1e-10, injected norm1e-5.
GPU/CPU command/environment/actual Slurm accounting and source archive retained;
model/vendor/previous evidence untouched.

Operational deviation: only one requested H2003g71GB slice was available.
Unstarted tasks were cancelled and resubmitted unchanged on smaller H2001g35GB
slices, retaining identical hardware within each pair and the maximum3-GPU
concurrency/budget. The original seed101 Wikipedia pair used3g. This pre-mechanism
resource decision, all cancelled-job accounting and the unchanged scientific lock
are preserved in the [resource record](runs/tgat_training_origin/RESOURCE_DEVIATION.md).
Exact floating-point trajectories across different MIG sizes are not asserted.

- [Frozen protocol](PREREG_TGAT_TRAINING_ORIGIN.md)
- [Global training/probe lock](results/tgat_training_origin_lock.json)
- [Analysis](results/tgat_training_origin_analysis.json), [audit](results/tgat_training_origin_audit.json)
- [Experiment](runs/tgat_training_origin/experiment.py), [independent audit source](runs/tgat_training_origin/audit.py)
- [Commands](runs/tgat_training_origin/command.sh), [run summary](runs/tgat_training_origin/run_summary.json)
- [Trajectory figure PNG](TGAT_TRAINING_ORIGIN.png), [PDF](TGAT_TRAINING_ORIGIN.pdf)
- [Continuous cosine/norm figure PNG](TGAT_TRAINING_READOUT_GEOMETRY.png), [PDF](TGAT_TRAINING_READOUT_GEOMETRY.pdf)
'''
(BASE/'TGAT_TRAINING_ORIGIN_REPORT.md').write_text(text)
fig,axes=plt.subplots(2,4,figsize=(16,7),layout='constrained');steps=[0,1,8,64,256,1024]
for row,(ds,d) in enumerate(analysis['datasets'].items()):
    for col,(metric,title) in enumerate([('R','Cross-endpoint opposing readouts'),('Q','Exact qualified cancellation'),('when','High minus low rotation'),('auc','Validation performance')]):
        ax=axes[row,col]
        for arm,color in [('normal','tab:blue'),('shuffled','tab:orange')]:
            values=[]
            for seed in (101,202,303):
                t=d['trajectory_metrics'][f'{seed}/{arm}'];ys=[]
                for step in steps:
                    s=t[str(step)]['summary'];ys.append(s['roles']['cross_same_role']['negative_fraction'] if metric=='R' else s['qualified_fraction'] if metric=='Q' else s['rotation_contrast'] if metric=='when' else t[str(step)]['validation_auc'])
                ax.plot(steps,ys,color=color,alpha=.25,lw=1);values.append(ys)
            ax.plot(steps,np.nanmean(np.array(values,dtype=float),axis=0),color=color,lw=2,label=arm)
        ax.set_xscale('symlog',linthresh=1);ax.set(xticks=[0,1,8,64,256,1024],xticklabels=['0','1','8','64','256','1024'],xlabel='Optimizer updates',title=f'{ds.title()}: {title}')
        if metric=='auc':ax.axhline(.5,color='grey',lw=1)
        else:
            ref=d['released_reference'];refvalue=ref['roles']['cross_same_role']['negative_fraction'] if metric=='R' else ref['qualified_fraction'] if metric=='Q' else ref['rotation_contrast']
            if refvalue is not None:ax.axhline(refvalue,color='grey',ls=':',lw=1,label='released reference')
        if metric=='when':ax.axhline(0,color='grey',lw=.7)
        else:ax.set_ylim(-.03,1.03)
        if row==0 and col==0:ax.legend(fontsize=8)
fig.suptitle('Fixed early-training trajectories: thin lines = seeds; thick lines = means (not confidence intervals)')
for ext in ('png','pdf'):fig.savefig(BASE/f'TGAT_TRAINING_ORIGIN.{ext}',dpi=180)
fig2,axes2=plt.subplots(2,2,figsize=(10,7),layout='constrained')
for row,(ds,d) in enumerate(analysis['datasets'].items()):
    for col,metric in enumerate(('mean_cosine','readout_norm_median')):
        ax=axes2[row,col]
        for arm,color in [('normal','tab:blue'),('shuffled','tab:orange')]:
            values=[]
            for seed in (101,202,303):
                ys=[]
                for step in steps:
                    s=d['trajectory_metrics'][f'{seed}/{arm}'][str(step)]['summary']
                    ys.append(s['roles']['cross_same_role']['mean_cosine'] if metric=='mean_cosine' else s[metric])
                ax.plot(steps,ys,color=color,alpha=.25,lw=1);values.append(ys)
            ax.plot(steps,np.mean(values,axis=0),color=color,lw=2,label=arm)
        ax.set_xscale('symlog',linthresh=1);ax.set(xticks=steps,xticklabels=list(map(str,steps)),xlabel='Optimizer updates',title=f'{ds.title()}: '+('Mean cross-endpoint cosine' if col==0 else 'Median effective coefficient norm'))
        ref=d['released_reference'];value=ref['roles']['cross_same_role']['mean_cosine'] if col==0 else ref[metric]
        ax.axhline(value,color='grey',ls=':',lw=1,label='released reference')
        if col==0:ax.axhline(0,color='grey',lw=.7);ax.set_ylim(-1,1)
        else:ax.set_yscale('log')
        if row==0 and col==0:ax.legend(fontsize=8)
fig2.suptitle('Preplanned descriptive direction and scale controls; no replacement gates')
for ext in ('png','pdf'):fig2.savefig(BASE/f'TGAT_TRAINING_READOUT_GEOMETRY.{ext}',dpi=180)
