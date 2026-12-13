"""Exploratory paired audit; no selection on test, no federation. Settings
fixed before execution. New permutations reuse samples; new ETTh1 segment
is disjoint from earlier segments. Warmup-only X scaling."""
import argparse, time
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.datasets import load_diabetes
import diagnostic as d
from stable_reg import RefinedReg
VARIANTS={
 'Paper_OR':lambda n:d.VectorNet(n),
 'Linear':lambda n:d.FixedLinearBasis(),
 'TS_fixed':lambda n:d.FixedLinearBasis(ts=True),
 'Ridge_OR':lambda n:RefinedReg(n,width='original',window=None),
 'RMS_Ridge_OR':lambda n:RefinedReg(n,width='rms',window=None),
 'Window_OR':lambda n:RefinedReg(n,width='original',window=256),
 'RMS_Window_OR':lambda n:RefinedReg(n,width='rms',window=256),
 'RMS_Window_AND_OR':lambda n:RefinedReg(n,width='rms',window=256,mode='endpoints'),
}
def run(X,y,k,online,name,seed,dataset):
    start=time.perf_counter();m=VARIANTS[name](X.shape[1]).fit(X[:k],y[:k]); init=m.n_rules_;trace=[]
    z=np.stack([m._outputs(m._x(x)) for x in X[:k]]) if hasattr(m,'geometry') else None
    saturation=float((z>.99).mean()) if z is not None else np.nan
    sd=float(z.std(0).mean()) if z is not None else np.nan
    for t in range(k,len(y)):
        p=m.predict_one(X[t]); assert np.isfinite(p),(dataset,name,seed,t)
        trace.append(dict(dataset=dataset,seed=seed,protocol='online' if online else 'static',model=name,t=t,target=y[t],prediction=p,rules=m.n_rules_))
        if online:m.learn_one(X[t],y[t])
    err=np.array([r['prediction']-r['target'] for r in trace]);out=dict(dataset=dataset,seed=seed,protocol=trace[0]['protocol'],model=name,n=len(err),mae=abs(err).mean(),rmse=np.sqrt(np.mean(err**2)),initial_rules=init,final_rules=m.n_rules_,initial_saturation=saturation,initial_activation_sd=sd,seconds=time.perf_counter()-start)
    return out,trace

def main():
 p=argparse.ArgumentParser();p.add_argument('--wsn',required=True);p.add_argument('--ett',required=True);p.add_argument('--suite',choices=['wsn','diabetes','ett'],required=True);p.add_argument('--seed-start',type=int);p.add_argument('--seed-stop',type=int);a=p.parse_args();rows=[];traces=[]
 def runset(dataset,X,y,k,seed,online=True):
  for name in VARIANTS:
   r,t=run(X,y,k,online,name,seed,dataset);rows.append(r)
   if seed in (10,3,0):traces.extend(t)
   pd.DataFrame(rows).to_csv('runs_'+a.suite+'.csv',index=False)
   print(dataset,seed,online,name,round(r['rmse'],4),round(r['seconds'],2),flush=True)
 if a.suite=='wsn':
  v=pd.read_csv(a.wsn).to_numpy(float)
  for seed in range(a.seed_start if a.seed_start is not None else 10,a.seed_stop if a.seed_stop is not None else 20):
   z=v[np.random.default_rng(seed).permutation(len(v))];runset('WSN',z[:,:4],z[:,4],36,seed);runset('WSN',z[:,:4],z[:,4],127,seed,False)
 if a.suite=='diabetes':
  X,y=load_diabetes(return_X_y=True,scaled=False)
  for seed in range(a.seed_start if a.seed_start is not None else 3,a.seed_stop if a.seed_stop is not None else 8):
   ix=np.random.default_rng(seed).permutation(len(y));runset('Diabetes',X[ix],y[ix],88,seed)
 if a.suite=='ett':
  v=pd.read_csv(a.ett).drop(columns=['date']).to_numpy(float)
  for i,name in [(10000,'ETTh1_new'),(0,'ETTh1_first'),(5000,'ETTh1_disjoint')]:
   runset(name,v[i:i+1500],v[i+1:i+1501,-1],300,0)
 df=pd.DataFrame(rows);df.groupby(['dataset','protocol','model']).agg(rmse=('rmse','mean'),sd=('rmse','std'),mae=('mae','mean'),rules=('final_rules','mean'),saturation=('initial_saturation','mean'),activation_sd=('initial_activation_sd','mean'),seconds=('seconds','mean')).reset_index().to_csv('summary_'+a.suite+'.csv',index=False);pd.DataFrame(traces).to_csv('traces_'+a.suite+'.csv',index=False)
if __name__=='__main__':main()
