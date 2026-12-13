"""Re-execute the exact 512-sample profile on all WSN partitions."""
import argparse
import numpy as np,pandas as pd
import experiment as e
from stable_reg import RefinedReg
p=argparse.ArgumentParser();p.add_argument('--wsn',required=True);a=p.parse_args()
e.VARIANTS={'Window512_AND_OR':lambda n:RefinedReg(n,width='original',window=512,mode='endpoints'),'Window512_OR':lambda n:RefinedReg(n,width='original',window=512,mode='OR')}
v=pd.read_csv(a.wsn).to_numpy(float);rows=[];trace=[]
for seed in range(10,20):
 z=v[np.random.default_rng(seed).permutation(len(v))]
 for online,k in [(True,36),(False,127)]:
  for m in e.VARIANTS:
   r,t=e.run(z[:,:4],z[:,4],k,online,m,seed,'WSN');rows.append(r)
   if seed==10:trace.extend(t)
pd.DataFrame(rows).to_csv('memory_runs_wsn.csv',index=False);pd.DataFrame(trace).to_csv('memory_traces_wsn.csv',index=False)
pd.DataFrame(rows).groupby(['dataset','protocol','model']).agg(rmse=('rmse','mean'),sd=('rmse','std'),mae=('mae','mean'),rules=('final_rules','mean'),seconds=('seconds','mean')).reset_index().to_csv('memory_summary_wsn.csv',index=False)
