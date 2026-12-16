"""Flat, signed reference contrasts for auditing the article and estimation choices."""
from values14 import *
names={'A':'Periodic','B':'Corrective','C':'Default fixed','G':'Adaptive','D':'Reliability rule adapted from Shi et al. [9]','E':'Lifetime rule adapted from Yang et al. [10]','F':'Preset constant-weight replication','K':'Separately tuned constant weights','Q':'Frozen network for planning weights','J':'Rolling controller with cleaning and requested load','N':'Without load reduction','U':'No grouped outages','V':'No covariance increment in the filter','I':'Linear interpolation','T':'Adaptive terminal weights only','W':'Spending surcharge only','O':'Original wear and timing','X':'Original wear, revised timing','Y':'Revised wear, original timing','Z':'Revised wear and timing'}
audit=d[(d.profile=='SH')&(d.budget==16)&(d.fee==1.45)&(d.metric=='cost')]
data=[]
for a in audit.itertuples():
   left=row(a.first);right=row(a.second)
   assert left.n==right.n==a.n*2
   assert abs(a.mean-left.cost+right.cost)<1.e-8
   x=dict(first=a.first,second=a.second,policy_first=names[a.first],policy_second=names[a.second],seeds=a.n,cost_first=left.cost,cost_second=right.cost,first_minus_second=a.mean,low95=a.lo,high95=a.hi)
   for key in ['net','hours','trip_total','exc_total','in_service_steps_total','proactive_shutdowns_total','infeasible_total','solves_total','load_delivery_pct']:
       x[key+'_first']=left[key];x[key+'_second']=right[key]
   data.append(x)
f=base/'analysis_b/technical_checks.csv'
z=pd.DataFrame(data)
if f.exists():pd.testing.assert_frame_equal(z,pd.read_csv(f),check_dtype=False,check_exact=False,atol=1.e-7,rtol=1.e-7)
else:z.to_csv(f,float_format='%.12g',index=False,lineterminator='\n')
print(len(z),'reference and model-check contrasts verified.')
