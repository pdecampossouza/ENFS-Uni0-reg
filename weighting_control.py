"""Controlled follow-up of published FWSCR alternatives, same original width,
consistent ridge and 256-sample window. No parameter tuning by dataset.
"""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.datasets import load_diabetes
import experiment as e
from stable_reg import RefinedReg
V={
 'Single_Ridge_OR':lambda n:RefinedReg(n,width='original',window=None,weighting='single'),
 'Single_Window_OR':lambda n:RefinedReg(n,width='original',window=256,weighting='single'),
 'LOFO_Window_AND_OR':lambda n:RefinedReg(n,width='original',window=256,mode='endpoints'),
 'Single_Window_AND_OR':lambda n:RefinedReg(n,width='original',window=256,mode='endpoints',weighting='single'),
}
e.VARIANTS=V
p=argparse.ArgumentParser();p.add_argument('--wsn',required=True);p.add_argument('--ett',required=True);a=p.parse_args();rows=pd.read_csv("weighting_runs.csv").to_dict("records") if Path("weighting_runs.csv").exists() else [];traces=[]
def runset(name,X,y,k,seed,online=True):
 for m in V:
  if any(r["dataset"]==name and r["seed"]==seed and r["protocol"]==("online" if online else "static") and r["model"]==m for r in rows): continue
  r,t=e.run(X,y,k,online,m,seed,name);rows.append(r)
  if seed in (10,3,0):traces.extend(t)
  pd.DataFrame(rows).to_csv('weighting_runs.csv',index=False)
  print(name,seed,online,m,round(r['rmse'],4),flush=True)
v=pd.read_csv(a.wsn).to_numpy(float)
for seed in range(10,20):
 z=v[np.random.default_rng(seed).permutation(len(v))];runset('WSN',z[:,:4],z[:,4],36,seed);runset('WSN',z[:,:4],z[:,4],127,seed,False)
X,y=load_diabetes(return_X_y=True,scaled=False)
for seed in range(3,8):
 ix=np.random.default_rng(seed).permutation(len(y));runset('Diabetes',X[ix],y[ix],88,seed)
v=pd.read_csv(a.ett).drop(columns=['date']).to_numpy(float)
for i,name in [(10000,'ETTh1_new'),(0,'ETTh1_first'),(5000,'ETTh1_disjoint')]:runset(name,v[i:i+1500],v[i+1:i+1501,-1],300,0)
pd.DataFrame(rows).groupby(['dataset','protocol','model']).agg(rmse=('rmse','mean'),sd=('rmse','std'),mae=('mae','mean'),rules=('final_rules','mean'),saturation=('initial_saturation','mean'),activation_sd=('initial_activation_sd','mean'),seconds=('seconds','mean')).reset_index().to_csv('weighting_summary.csv',index=False);pd.DataFrame(traces).to_csv('weighting_traces.csv',index=False)
