"""One final sensitivity comparison: 512 vs 256 samples; all datasets use same
window, original widths and LOFO FWSCR. WSN unchanged because n=182 < 256.
"""
import argparse
import numpy as np,pandas as pd
from sklearn.datasets import load_diabetes
import experiment as e
from stable_reg import RefinedReg
p=argparse.ArgumentParser();p.add_argument('--ett',required=True);p.add_argument('--suite',choices=['diabetes','ett'],required=True);a=p.parse_args()
e.VARIANTS={'Window512_OR':lambda n:RefinedReg(n,width='original',window=512,mode='OR'),'Window512_AND_OR':lambda n:RefinedReg(n,width='original',window=512,mode='endpoints')}
rows=[];trace=[]
def runset(name,X,y,k,seed):
 for m in e.VARIANTS:
  r,t=e.run(X,y,k,True,m,seed,name);rows.append(r)
  if seed in (3,0):trace.extend(t)
  pd.DataFrame(rows).to_csv('memory_runs_'+a.suite+'.csv',index=False)
  print(name,seed,m,round(r['rmse'],4),flush=True)
if a.suite=='diabetes':
 X,y=load_diabetes(return_X_y=True,scaled=False)
 for seed in range(3,8):
  ix=np.random.default_rng(seed).permutation(len(y));runset('Diabetes',X[ix],y[ix],88,seed)
else:
 v=pd.read_csv(a.ett).drop(columns=['date']).to_numpy(float)
 for i,name in [(10000,'ETTh1_new'),(0,'ETTh1_first'),(5000,'ETTh1_disjoint')]:runset(name,v[i:i+1500],v[i+1:i+1501,-1],300,0)
pd.DataFrame(rows).groupby(['dataset','protocol','model']).agg(rmse=('rmse','mean'),sd=('rmse','std'),mae=('mae','mean'),rules=('final_rules','mean'),seconds=('seconds','mean')).reset_index().to_csv('memory_summary_'+a.suite+'.csv',index=False);pd.DataFrame(trace).to_csv('memory_traces_'+a.suite+'.csv',index=False)
