from __future__ import annotations
import csv, json, math, statistics
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
RESULTS=ROOT/'results'/'phase5b'
DIAG=RESULTS/'diagnostics'
FIG=RESULTS/'figures'
FIG.mkdir(parents=True,exist_ok=True)
COLORS={'graphsage_dqn':'#1d4ed8','mlp_dqn':'#ea580c','imitation':'#16a34a'}
LABELS={'graphsage_dqn':'GraphSAGE-DQN','mlp_dqn':'MLP-DQN','imitation':'GraphSAGE imitation'}

def rcsv(path):
    with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def wcsv(path,rows):
    keys=[]
    for r in rows:
        for k in r:
            if k not in keys:keys.append(k)
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def f(x):return float(x) if x not in ('',None,'None') else float('nan')
def b(x):return x in (True,'True','true','1',1)
def avg(xs):return statistics.mean(xs) if xs else float('nan')
def sd(xs):return statistics.stdev(xs) if len(xs)>1 else 0.0

def save(stem,fig,rows):
    wcsv(FIG/(stem+'.csv'),rows)
    fig.savefig(FIG/(stem+'.png'),dpi=300,bbox_inches='tight')
    fig.savefig(FIG/(stem+'.pdf'),bbox_inches='tight')
    plt.close(fig)

registry=json.loads((RESULTS/'checkpoint-registry.json').read_text(encoding='utf-8'))
selected={(r['method'],int(r['seed'])):int(r['selected_point']) for r in registry['selected']}
# Selected-checkpoint Q predictions versus policy-specific continuation returns.
qall=rcsv(DIAG/'q_calibration.csv')
qsel=[r for r in qall if r['method'] in ('graphsage_dqn','mlp_dqn') and int(r['point'])==selected[r['method'],int(r['seed'])]]
wcsv(FIG/'q_calibration_selected.csv',qsel)
fig,ax=plt.subplots(figsize=(7.4,6.2))
for method in ('graphsage_dqn','mlp_dqn'):
    rr=[r for r in qsel if r['method']==method]
    ax.scatter([f(r['realized_policy_continuation_return']) for r in rr],
               [f(r['predicted_q']) for r in rr],s=19,alpha=.48,
               color=COLORS[method],label=f"{LABELS[method]} (n={len(rr)})",edgecolors='none')
lims=[min(f(r['realized_policy_continuation_return']) for r in qsel+[{'realized_policy_continuation_return':'-0.4'}]),
      max(max(f(r['realized_policy_continuation_return']) for r in qsel),max(f(r['predicted_q']) for r in qsel))]
ax.plot(lims,lims,'--',color='#374151',lw=1,label='y = x')
ax.axhline(0,color='#9ca3af',lw=.8);ax.axvline(0,color='#9ca3af',lw=.8)
ax.set_xlim(lims);ax.set_ylim(lims);ax.set_xlabel('Realized policy continuation return')
ax.set_ylabel('Predicted valid-action Q value');ax.set_title('Phase 5B: selected-checkpoint Q calibration\nReturns follow the frozen policy; they are not optimal Q values')
ax.legend(frameon=False,fontsize=8);save('q_calibration_selected',fig,qsel)

# Calibration error stratified by family, size, and remaining episode fraction.
strata=defaultdict(list)
for r in qsel:
    strata[(r['method'],r['family'],int(r['nodes']),float(r['remaining_bin']))].append(r)
strata_rows=[]
for (m,fam,nodes,rem),rr in sorted(strata.items()):
    strata_rows.append({'method':m,'family':fam,'nodes':nodes,'remaining_fraction_bin':rem,'valid_action_rows':len(rr),
       'mean_absolute_calibration_error':avg([f(x['absolute_calibration_error']) for x in rr]),
       'positive_q_fraction':avg([b(x['positive_q_prediction']) for x in rr]),
       'mean_predicted_q':avg([f(x['predicted_q']) for x in rr]),
       'mean_policy_continuation_return':avg([f(x['realized_policy_continuation_return']) for x in rr])})
wcsv(FIG/'q_calibration_strata_selected.csv',strata_rows)
fig,axes=plt.subplots(2,3,figsize=(12,6.6),sharey=True)
families=['er','ba','sbm'];sizes=[20,50,100];rems=sorted({r['remaining_fraction_bin'] for r in strata_rows})
for mi,m in enumerate(('graphsage_dqn','mlp_dqn')):
  for ri,rem in enumerate(rems):
    ax=axes[mi,ri]; mat=np.full((3,3),np.nan)
    for r in strata_rows:
      if r['method']==m and float(r['remaining_fraction_bin'])==rem:
       mat[families.index(r['family']),sizes.index(int(r['nodes']))]=float(r['mean_absolute_calibration_error'])
    im=ax.imshow(mat,aspect='auto',cmap='magma',vmin=0,vmax=max(0.3,np.nanmax(mat) if np.isfinite(mat).any() else 0.3))
    ax.set_xticks(range(3),sizes);ax.set_yticks(range(3),families)
    ax.set_title(f"{LABELS[m]} · remaining {rem:g}")
    ax.set_xlabel('Graph size')
    if ri==0:ax.set_ylabel('Family')
    for i in range(3):
      for j in range(3):
       if np.isfinite(mat[i,j]):ax.text(j,i,f'{mat[i,j]:.3f}',ha='center',va='center',color='white',fontsize=8)
fig.colorbar(im,ax=axes.ravel().tolist(),label='Mean absolute Q / continuation-return error',shrink=.85)
fig.suptitle('Phase 5B: selected-checkpoint Q calibration strata',y=1.02)
# Matrix data saved as the CSV above.
fig.savefig(FIG/'q_calibration_strata_selected.png',dpi=300,bbox_inches='tight')
fig.savefig(FIG/'q_calibration_strata_selected.pdf',bbox_inches='tight');plt.close(fig)

# Fixed-state action equivariance, near ties, Q/logit swap error, and autonomous structure distance.
sym=rcsv(DIAG/'partition_symmetry.csv')
fixed=[r for r in sym if r['scope']=='fixed_training_observation' and b(r['equivariance_eligible'])
       and int(r['point'])==selected[r['method'],int(r['seed'])]]
by=defaultdict(list)
for r in fixed:by[(r['method'],int(r['seed']))].append(r)
auto=[r for r in sym if r['scope']=='autonomous_training_rollout' and int(r['point'])==selected[r['method'],int(r['seed'])]]
byauto=defaultdict(list)
for r in auto:byauto[(r['method'],int(r['seed']))].append(r)
sym_rows=[]
for (m,seed),rr in sorted(by.items()):
    decisive=[r for r in rr if not b(r['near_tie_original']) and not b(r['near_tie_swapped'])]
    ar=byauto.get((m,seed),[])
    sym_rows.append({'method':m,'seed':seed,'eligible_genuine_states':len(rr),'decisive_non_tie_states':len(decisive),
     'equivariance_rate_all_genuine':avg([b(r['equivariant']) for r in rr]),
     'equivariance_rate_non_ties':avg([b(r['equivariant']) for r in decisive]),
     'near_tie_original_fraction':avg([b(r['near_tie_original']) for r in rr]),
     'near_tie_swapped_fraction':avg([b(r['near_tie_swapped']) for r in rr]),
     'mean_swapped_score_max_abs_error':avg([f(r['swapped_q_max_abs_error']) for r in rr]),
     'autonomous_graphs':len(ar),
     'mean_partition_label_invariant_distance':avg([f(r['partition_label_invariant_distance']) for r in ar]),
     'max_objective_invariance_error':max([f(r['objective_invariance_error']) for r in ar],default=float('nan')),
     'all_feasibility_invariant':all(b(r['feasibility_invariant']) for r in ar) if ar else None})
wcsv(FIG/'partition_symmetry_selected.csv',sym_rows)
fig,axes=plt.subplots(1,3,figsize=(13,4.4))
for i,(metric,title,ylabel) in enumerate([
 ('equivariance_rate_non_ties','Fixed-state action equivariance','Equivariance rate'),
 ('mean_swapped_score_max_abs_error','Swapped score error','Mean max absolute error'),
 ('mean_partition_label_invariant_distance','Autonomous partition difference','Label-invariant node distance')]):
    for j,m in enumerate(('graphsage_dqn','mlp_dqn','imitation')):
       rr=[r for r in sym_rows if r['method']==m]; vals=[float(r[metric]) for r in rr if r[metric] not in ('',None) and math.isfinite(float(r[metric]))]
       axes[i].scatter([j+(k-2)*.055 for k in range(len(vals))],vals,color=COLORS[m],s=24,alpha=.8)
       if vals:axes[i].plot([j-.18,j+.18],[avg(vals),avg(vals)],color=COLORS[m],lw=2)
    axes[i].set_xticks(range(3),[LABELS[m] for m in ('graphsage_dqn','mlp_dqn','imitation')],rotation=18,ha='right')
    axes[i].set_title(title);axes[i].set_ylabel(ylabel);axes[i].grid(axis='y',alpha=.2)
fig.suptitle('Phase 5B: selected-checkpoint partition-label diagnostics (n=5 seeds)',y=1.02)
save('partition_symmetry_selected',fig,sym_rows)

# Representation metrics by checkpoint, reported as mean +/- sample SD across the five seeds.
rep=rcsv(DIAG/'representation_health.csv')
rep_rows=[r for r in rep if r['method'] in ('graphsage_dqn','imitation')]
rep_agg=[]
metrics=['embedding_variance','embedding_effective_rank','inactive_channels_fraction','embedding_mean_l2_norm',
         'mean_pairwise_cosine_nonzero','zero_embedding_action_change_rate']
for method in ('graphsage_dqn','imitation'):
  points=sorted({int(r['point']) for r in rep_rows if r['method']==method})
  maxpoint=max(points)
  for point in points:
    rr=[r for r in rep_rows if r['method']==method and int(r['point'])==point]
    out={'method':method,'point':point,'normalized_progress':point/maxpoint,'seed_count':len(rr)}
    for metric in metrics:
      xs=[f(r[metric]) for r in rr if r[metric] not in ('',None)]
      out[metric+'_mean']=avg(xs);out[metric+'_sample_sd']=sd(xs)
    rep_agg.append(out)
wcsv(FIG/'representation_health_aggregate.csv',rep_agg)
fig,axes=plt.subplots(2,3,figsize=(12,7.2))
plot_specs=[('embedding_variance','Embedding variance',True),('embedding_effective_rank','Effective rank',False),
 ('inactive_channels_fraction','Inactive-channel fraction',False),('embedding_mean_l2_norm','Mean node-embedding L2 norm',False),
 ('mean_pairwise_cosine_nonzero','Mean pairwise cosine',False),('zero_embedding_action_change_rate','Argmax change after zeroing embedding',False)]
for ax,(metric,title,logy) in zip(axes.ravel(),plot_specs):
 for method in ('graphsage_dqn','imitation'):
  rr=[r for r in rep_agg if r['method']==method]
  x=[float(r['normalized_progress']) for r in rr];y=[float(r[metric+'_mean']) for r in rr];e=[float(r[metric+'_sample_sd']) for r in rr]
  ax.plot(x,y,marker='o',color=COLORS[method],label=LABELS[method]);ax.fill_between(x,[a-z for a,z in zip(y,e)],[a+z for a,z in zip(y,e)],color=COLORS[method],alpha=.13)
 if logy:ax.set_yscale('log')
 ax.set_title(title);ax.set_xlabel('Fraction of method-specific training budget');ax.grid(alpha=.2)
axes[0,0].set_ylabel('Mean ± sample SD across seeds');axes[1,0].set_ylabel('Mean ± sample SD across seeds');axes[0,0].legend(frameon=False,fontsize=8)
fig.suptitle('Phase 5B: GraphSAGE representation health (DQN steps and imitation updates use separate budgets)',y=1.02)
save('representation_health_detailed',fig,rep_agg)

# Action-head dependence diagnostics at each selected checkpoint.
enc=rcsv(DIAG/'encoder_contribution.csv')
enc_rows=[]
for method in ('graphsage_dqn','imitation'):
 for seed in (11,22,33,44,55):
  point=selected[method,seed]
  rr=[r for r in enc if r['method']==method and int(r['seed'])==seed and int(r['point'])==point]
  rp=next(r for r in rep if r['method']==method and int(r['seed'])==seed and int(r['point'])==point)
  enc_rows.append({'method':method,'seed':seed,'selected_point':point,'fixed_states':len(rr),
   'zero_embedding_action_change_rate':avg([b(r['action_changed_after_zeroing_embedding']) for r in rr]),
   'mean_full_signed_score_gap':avg([f(r['full_signed_gap']) for r in rr]),
   'mean_zero_embedding_signed_score_gap':avg([f(r['zero_embedding_signed_gap']) for r in rr]),
   'q_gap_embedding_gradient_norm':f(rp['q_gap_embedding_gradient_norm']),
   'q_gap_shared_feature_gradient_norm':f(rp['q_gap_decision_gradient_norm']),
   'encoder_parameter_delta_l2_from_initial':f(rp['encoder_parameter_delta_l2_from_initial']),
   'checkpoint_sha256':rp['checkpoint_sha256']})
wcsv(FIG/'encoder_contribution_selected.csv',enc_rows)
fig,axes=plt.subplots(1,2,figsize=(9,4.3))
for j,method in enumerate(('graphsage_dqn','imitation')):
 rr=[r for r in enc_rows if r['method']==method]
 vals=[r['zero_embedding_action_change_rate'] for r in rr]
 axes[0].scatter([j+(k-2)*.05 for k in range(5)],vals,color=COLORS[method],s=28)
 axes[0].plot([j-.18,j+.18],[avg(vals),avg(vals)],color=COLORS[method],lw=2)
 for r in rr:
  axes[1].scatter(r['q_gap_shared_feature_gradient_norm'],r['q_gap_embedding_gradient_norm'],color=COLORS[method],s=32)
axes[0].set_xticks([0,1],[LABELS['graphsage_dqn'],LABELS['imitation']],rotation=10,ha='right');axes[0].set_ylabel('Genuine decisions changing after zeroing embedding');axes[0].set_title('Argmax sensitivity')
axes[1].set_xlabel('Local score-gap sensitivity to shared features');axes[1].set_ylabel('Local score-gap sensitivity to embedding');axes[1].set_title('Selected-state input gradients')
fig.suptitle('Phase 5B: encoder contribution diagnostics (n=5 seeds)',y=1.02)
save('encoder_contribution_selected',fig,enc_rows)

# Register supplementary diagnostic figures and record the frozen-analysis recovery.
summary_path=RESULTS/'phase5b-summary.json';summary=json.loads(summary_path.read_text(encoding='utf-8'))
new_files=[]
for stem in ('q_calibration_selected','q_calibration_strata_selected','partition_symmetry_selected','representation_health_detailed','encoder_contribution_selected'):
 for ext in ('png','pdf','csv'):
  rel=f'results/phase5b/figures/{stem}.{ext}'
  if rel not in summary.get('figures',[]):summary.setdefault('figures',[]).append(rel)
  new_files.append(rel)
summary['figure_count']=len({Path(x).stem for x in summary['figures'] if Path(x).suffix in ('.png','.pdf','.csv')})
summary['additional_diagnostic_figures']=new_files
summary['analysis_recovery']={
 'scope':'post-run reporting only; no source, protocol, model, checkpoint, or evaluation data changed',
 'issues':['selected checkpoint registry key alias: point from selected_point',
           'paired comparison tuple key flattening handled by results/phase5b/analysis_recovery.py',
           'representation figure uses measured q_gap_embedding_gradient_norm and is labeled as score-gap sensitivity'],
 'frozen_source_tree_unchanged':True}
summary_path.write_text(json.dumps(summary,sort_keys=True,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
print(json.dumps({'supplementary_figures':5,'figure_count':summary['figure_count'],'q_selected_rows':len(qsel),
                  'q_strata_rows':len(strata_rows),'symmetry_seed_rows':len(sym_rows),'representation_checkpoints':len(rep_agg),
                  'encoder_selected_seed_rows':len(enc_rows)},indent=2))
