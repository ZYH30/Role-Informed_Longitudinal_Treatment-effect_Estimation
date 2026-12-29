"""Format archived numerical summaries for the conference tables. No model fits."""
import argparse
from pathlib import Path
import pandas as pd
p=argparse.ArgumentParser()
p.add_argument('--inputs',type=Path,default=Path(__file__).resolve().parent/'inputs')
p.add_argument('--out',type=Path,default=Path('tables'))
a=p.parse_args()
a.out.mkdir(exist_ok=True,parents=True)
def get(i,s):return pd.read_csv(a.inputs/f'fig{i}'/(s+'.csv'))
def out(name,rows):
    (a.out/(name+'.tex')).write_text(''.join(' & '.join(str(v) for v in r)+r' \\'+'\n' if type(r)!=str else r+'\n' for r in rows),encoding='utf-8')
def f(x,k=3): return f'{x:.{k}f}'
def a1(x):return f(x*100,1)
def pm(x):return f'{1000*x:.3f}'
def ci(x):return f'$[{pm(x.ci_lower)}, {pm(x.ci_upper)}]$'
d=get(4,'Table_1_role_recovery')
names=['Full history','Treatment lasso','Outcome lasso','Double selection','LOAL adaptation','Without nonlinear check','Uncalibrated check','Protected roles']
out('roles',[[names[i],f(x.macro_f1),a1(x.confounder_recall),a1(x.instrument_inclusion_rate),a1(x.collider_inclusion_rate),a1(x.abstention_rate)] for i,x in d.iterrows()])
d=get(4,'Supplement_role_by_cell')
z=d[d.method=='v3_protected_maxcal_joint_rescue'].sort_values('cell_id')
u=d[d.method=='v2_dynamic_role_safe_abstain'].set_index('cell_id')
names=['Strong nonlinear','Threshold','U-shaped','Interaction','Weak main effect','Lagged nonlinear']
out('rolemechanism',[[name,a1(u.loc[r.cell_id].confounder_recall_mean),a1(r.confounder_recall_mean),a1(r.instrument_inclusion_rate_mean),a1(r.collider_inclusion_rate_mean),a1(r.abstention_rate_mean)] for name,(_,r) in zip(names,z.iterrows())])
d=get(5,'history_performance_by_cell')
rows=[]
for i,(ep,name) in enumerate([('s10_latent_residual_case_mix','Latent risk'),('shared_reference','Reference')]):
 if i:rows.append(r'\midrule')
 sub=d[d.endpoint==ep]
 for setting,(_,g) in zip(['Base','Confounding','Nonlinearity','Weak support'],sub.groupby('cell_id')):
    g=g.set_index('method').loc[['factorized_shared_action','history_additive_shared','history_necessity_target_equivalence_q']]
    rows.append([name,setting,pm(g.truth.iloc[0])]+list(map(pm,g.rmse))+list(map(pm,g.bias)))
out('history',rows)
d=get(5,'effect_performance')
rows=[]
for n,(_,g) in enumerate(d.groupby('cell_id')):
    x=g[g.estimator=='gcomp'].iloc[0]
    v=g[g.estimator=='sdr'].sort_values('rmse').iloc[0]
    rows.append(['E'+str(n+1),pm(x.truth),pm(x.bias),pm(x.empirical_sd),pm(v.bias),pm(v.empirical_sd),a1(1-x.rmse/v.rmse)])
out('effect',rows)
rows=[]
for name,filename in [('History','Supplement_History-necessity_study'),('Structure','Supplement_Three-structure_study'),('Validation','q90'),('Binary borrowing','binary90')]:
 d=get(6,filename)
 for _,x in d[d.group_type=='overall'].iterrows():
    rows.append([name,str(x.tasks),pm(x.error_sd),pm(x.mean_refit_se),a1(x.naive_coverage),f(x.normal_coverage*100,2),a1(x.finite_v_coverage),f'$[{a1(x.coverage_exact_lower)}, {a1(x.coverage_exact_upper)}]$'])
out('coverage',rows)
d=get(6,'Supplement_source_all_comparators')
names=['Stable','Case mix','Policy','Moderate rate and case mix','Strong rate and policy','Moderate value and policy','Strong value and case mix','Combined shift','Partial overlap','Hidden history']
rows=[]
for name,(k,g) in zip(names,d.groupby('scenario')):
 g=g.set_index('method')
 x=g.loc['hs_iut_omt']
 rows.append([name]+[f(100*n,0) for n in [g.loc['standardization_only'].pass_rate,g.loc['residual_only'].pass_rate,g.loc['hs_omt'].pass_rate,x.pass_rate,x.uncertain_rate,x.fail_rate]])
out('source',rows)
d=get(6,'Supplement_borrowing_profiles')
rows=[]
for i,(pr,(_,g)) in enumerate(zip(['0.05','0.55','1.00'],d[d.group_type=='source_profile'].groupby('group'))):
 if i:rows.append(r'\midrule')
 for name,(_,x) in zip(['Target only','Binary','Continuous'],g.sort_values('method').iterrows()):
    rows.append([pr,name,pm(x.bias),pm(x.rmse),pm(x.error_sd),pm(x.mean_refit_se),f(x.calibration_loss)])
out('borrowing',rows)
d=get(3,'Supplement_clinical_all_estimators')
rows=[]
for site in ['MIMIC-IV','eICU']:
 if rows:rows.append(r'\midrule')
 for oc,nm in [('Recorded death','Recorded death'),('Documented hypoglycemia','Low glucose'),('Composite','Composite'),('unit_death_by_24h','Unit death'),('hospital_death_by_24h','Hospital death')]:
    g=d[(d.Outcome==oc)&(d.Database==site)].set_index('estimator')
    if not len(g):continue
    rows.append([site,nm]+['$'+pm(g.loc[j].estimate)+'$' for j in ['incremental_ipw_ht','incremental_ipw_hajek','gcomp','sdr']]+[ci(g.loc['sdr'])])
out('contrasts',rows)
d=get(3,'Table_9_monitoring_process')
s=get(3,'clinical_source_support').set_index('component')
rows=[]
for ch,name,scale,k in [('rate','Monitoring (pp)',100,2),('value','Value (SD)',1,3)]:
 if rows:rows.append(r'\midrule')
 for t,(_,x) in enumerate(d[d.channel==ch].sort_values('component').iterrows()):
    q=s.loc[x.component]
    interval=f'$[{f(x.componentwise_equivalence_lower*scale,k)}, {f(x.componentwise_equivalence_upper*scale,k)}]$'
    rows.append([name,str(6*(t+1))+' h',f'{q.eligible_rows:,}','$'+f(x.estimate*scale,k)+'$',interval,a1(q.target_history_overlap_fraction),a1(q.source_weight_ess_fraction),f(q.maximum_weighted_absolute_smd)])
out('monitoring',rows)
d=get(3,'clinical_hospital_summary')
rows=[]
for key,name in [('recorded_death_by_24h','Recorded death'),('documented_hypoglycemia_lt54','Low glucose'),('primary_outcome','Composite')]:
 x=d[d.outcome==key].iloc[0]
 rows.append([name]+['$'+pm(k)+'$' for k in [x.overall_sdr_contrast,x.loo_minimum,x.loo_maximum,x.fold_contrast_minimum,x.fold_contrast_maximum]]+[str(x.hospital_specific_negative),str(x.hospital_specific_positive)])
out('deletions',rows)

# Submitted paper. The earlier exports retain the original study lookup names.
s=get(3,'clinical_source_support').set_index('component')
rows=[]
for t in range(3):
    r=s.loc[f'rate_t{t}']
    v=s.loc[f'value_t{t}']
    for site,col in [('MIMIC-IV','source_rows'),('eICU','target_rows')]:
        rows.append([str(6*(t+1)) if site=='MIMIC-IV' else '',site,
                     f'{r[col]:,}',f'{v[col]:,}',a1(v[col]/r[col])+r'\%'])
out('table02_retesting',rows)

jumps=get(6,'paired_weight_jumps')
rows=[]
for side in ['source','target']:
    for field,method in [('binary_jump','Binary'),('scb_jump','Continuous')]:
        x=jumps[jumps.deleted_source==side][field].abs()
        rows.append([side.title(),method,f(x.mean(),4),f(x.pow(2).mean(),4)]+
                    [int((x>q).sum()) for q in (0,.5,.75,.9,.99)])
out('table14_weight_changes',rows)

rows=[]
d=get(3,'Supplement_clinical_all_estimators')
for site in ['MIMIC-IV','eICU']:
    for label,name in [('Recorded death','Recorded death'),('Documented hypoglycemia','Low glucose'),('Composite','Either event')]:
        items=d[(d.Outcome==label)&(d.Database==site)].set_index('estimator')
        rows.append([site,name]+[ci(items.loc[method]) for method in ('incremental_ipw_ht','incremental_ipw_hajek','gcomp')])
out('table17_alternative_intervals',rows)

rows=[]
folds=get(3,'eicu_fold_contrasts').set_index(['outcome','fold'])
for k,size in enumerate([17259,12881,15142]):
    rows.append([k+1,f'{size:,}']+[pm(folds.loc[(outcome,k),prob])
                         for outcome in ('recorded_death_by_24h','documented_hypoglycemia_lt54','primary_outcome')
                         for prob in ('0.5','2.0')])
out('table18_fold_risks',rows)

rows=[]
for ch,name in [('rate','Retesting'),('value','Glucose')]:
    for t in range(3):
        x=s.loc[f'{ch}_t{t}']
        rows.append([name,f'{6*(t+1)} h',f'{round(x.source_rows*x.source_weight_ess_fraction):,}',
                     f(100*x.source_probability_clip_fraction)+r'\%',x.history_feature_count,
                     f(x.source_weight_p99,2),f(x.source_weight_maximum,2),f(x.maximum_weighted_absolute_smd)])
out('table19_support',rows)
