"""Independent diagnostic; no changes to original code. TS is not full ANFIS."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from enfs_uni0_reg import ENFS_Uni0_Reg, ScalarRLS, ADPA

class RidgeHead(ScalarRLS):
    def fit(self,Z,y,ids):
        self.ids=list(ids); A=np.c_[np.ones(len(Z)),Z]
        reg=np.diag(np.r_[0.,np.full(len(ids),1/self.q0)])
        self.v=np.linalg.lstsq(np.vstack([A,np.sqrt(reg)]),np.r_[y,np.zeros(A.shape[1])],rcond=None)[0]
        G=A.T@A+reg; P=np.linalg.solve(G,np.eye(len(G))); self.P=(P+P.T)/2

class VectorNet(ENFS_Uni0_Reg):
    def _outputs(self,x):
        c=np.stack([r.center for r in self.geometry.clouds]); sig=np.array([r.sigma for r in self.geometry.clouds]); a=np.exp(-.5*((x-c)/sig[:,None])**2); w=self.sep.weights
        if self.mode=='AND': return np.prod(1-w*(1-a),axis=1)
        if self.mode=='OR': return 1-np.prod(1-w*a,axis=1)
        return super()._outputs(x)

class DiagnosticNet(VectorNet):
    def __init__(self,d,mode='OR',ridge_head=False,freeze_geometry=False,freeze_weights=False,weighting='lofo',standardize=True):
        super().__init__(d,mode=mode,weighting=weighting,standardize=standardize)
        if ridge_head: self.head=RidgeHead(self.head.q0,self.head.ff)
        self.freeze_geometry=freeze_geometry; self.freeze_weights=freeze_weights
    def learn_one(self,x,y):
        x=self._x(x); y=float(y)
        if self.freeze_weights: k=int(y>=self.sep.y_mean)
        else: k=self.sep.update(x,y)
        if not self.freeze_geometry:
            self._sync_modes(self.geometry.update(x,k)); self.head.sync(self.ids)
        self.head.update(np.r_[1.,self._outputs(x)],y); return self

class FixedLinearBasis:
    def __init__(self,ts=False): self.ts=ts
    def basis(self,x):
        x=(x-self.offset)/self.scale; a=np.r_[1.,x]
        if not self.ts: return a
        logz=-.5*np.sum(((x-self.C)/self.s[:,None])**2,axis=1)
        z=np.exp(logz-logz.max()); z/=z.sum()
        return (z[:,None]*a).ravel()
    def fit(self,X,y):
        self.offset=X.mean(0); self.scale=np.where(X.std(0)>1e-12,X.std(0),1.)
        if self.ts:
            g=ADPA(X.shape[1]); g.fit((X-self.offset)/self.scale,np.zeros(len(X),int))
            self.C=np.stack([r.center for r in g.clouds]); self.s=np.array([r.sigma for r in g.clouds]); self.n_rules_=len(self.s)
        else: self.n_rules_=0
        A=np.stack([self.basis(x) for x in X]); p=A.shape[1]; reg=.001*np.eye(p)
        if not self.ts: reg[0,0]=0.
        self.v=np.linalg.lstsq(np.vstack([A,np.sqrt(reg)]),np.r_[y,np.zeros(p)],rcond=None)[0]
        self.P=np.linalg.solve(A.T@A+reg,np.eye(p)); return self
    def predict_one(self,x): return float(self.basis(x)@self.v)
    def learn_one(self,x,y):
        a=self.basis(x); p=self.P@a; denom=1+a@p
        self.v+=p*(y-a@self.v)/denom; P=self.P-np.outer(p,p)/denom; self.P=(P+P.T)/2

VARIANTS={
 'OR_original':lambda d:VectorNet(d),
 'OR_ridge':lambda d:DiagnosticNet(d,ridge_head=True),
 'AND_original':lambda d:VectorNet(d,mode='AND'),
 'AND_ridge':lambda d:DiagnosticNet(d,mode='AND',ridge_head=True),
 'OR_ridge_fixed_geometry':lambda d:DiagnosticNet(d,ridge_head=True,freeze_geometry=True),
 'OR_ridge_fixed_weights':lambda d:DiagnosticNet(d,ridge_head=True,freeze_weights=True),
 'OR_ridge_fixed_both':lambda d:DiagnosticNet(d,ridge_head=True,freeze_geometry=True,freeze_weights=True),
 'OR_single':lambda d:VectorNet(d,weighting='single'),
 'OR_unscaled':lambda d:VectorNet(d,standardize=False),
 'TS_fixed':lambda d:FixedLinearBasis(ts=True),
 'Linear_ridge':lambda d:FixedLinearBasis(),
}

def run(X,y,k,online,name,seed,dataset):
    m=VARIANTS[name](X.shape[1]).fit(X[:k],y[:k]); initial_rules=m.n_rules_; record=[]
    if hasattr(m,'geometry'):
        Z=np.stack([m._outputs(m._x(x)) for x in X[:k]]); A=np.c_[np.ones(k),Z]; singular=np.linalg.svd(A,compute_uv=False)
        rank=int(np.linalg.matrix_rank(A)); cond=float(singular[0]/singular[-1]) if singular[-1]>0 else float('inf')
        saturation=float((Z>.99).mean()); initial_w=m.sep.weights.tolist(); init_max_v=float(np.max(np.abs(m.head.v)))
    else: rank=None; cond=None; saturation=None; initial_w=None; init_max_v=None
    for t in range(k,len(y)):
        pred=m.predict_one(X[t]); assert np.isfinite(pred), (name,seed,t)
        row=dict(dataset=dataset,seed=seed,protocol='20/80 prequential' if online else '70/30 static',model=name,t=t,target=float(y[t]),prediction=pred,rules=m.n_rules_)
        if hasattr(m,'geometry') and seed==0:
            z=m._outputs(m._x(X[t])); row['max_activation']=float(z.max()); row['max_v']=float(np.max(np.abs(m.head.v)))
        record.append(row)
        if online:m.learn_one(X[t],y[t])
    err=np.array([r['prediction']-r['target'] for r in record]); result=dict(dataset=dataset,seed=seed,protocol=record[0]['protocol'],model=name,n=len(err),mae=float(np.mean(abs(err))),rmse=float(np.sqrt(np.mean(err**2))),initial_rules=initial_rules,final_rules=m.n_rules_,initial_weights=initial_w,initial_condition=cond,initial_rank=rank,initial_saturation=saturation,initial_max_v=init_max_v)
    return result,record

def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=30);p.add_argument('--external',action='store_true');p.add_argument('--wsn',default='data.csv');p.add_argument('--ett',default='ETTh1.csv'); a=p.parse_args(); out=Path(__file__).parent
    raw=pd.read_csv(a.wsn); assert raw.shape==(182,5); X=raw.iloc[:,:4].to_numpy(float);y=raw.iloc[:,4].to_numpy(float)
    assert np.allclose(raw.mean(),[24375,27.5,55,250,94.07],atol=.01)
    rows=[]; traces=[]
    for seed in range(a.seeds):
        ix=np.random.default_rng(seed).permutation(len(y)); x,t=X[ix],y[ix]
        for online,k in [(False,int(.7*len(y))),(True,int(.2*len(y)))]:
            for name in VARIANTS:
                r,rr=run(x,t,k,online,name,seed,'WSN');rows.append(r)
                if seed==0: traces.extend(rr)
        if seed%5==0: print('WSN seed',seed,flush=True)
        pd.DataFrame(rows).to_csv(out/'runs_partial.csv',index=False)
    if a.external:
        from sklearn.datasets import load_diabetes
        X,y=load_diabetes(return_X_y=True,scaled=False)
        models=['OR_original','OR_ridge','AND_original','AND_ridge','OR_ridge_fixed_geometry','OR_ridge_fixed_both','TS_fixed','Linear_ridge']
        for seed in range(3):
            ix=np.random.default_rng(seed).permutation(len(y)); x,t=X[ix],y[ix]
            for name in models:
                r,rr=run(x,t,88,True,name,seed,'Diabetes');rows.append(r)
                if seed==0:traces.extend(rr)
            print('Diabetes seed',seed,flush=True)
        raw=pd.read_csv(a.ett); vals=raw.drop(columns=['date']).to_numpy(float); assert raw.columns[-1]=='OT'
        X=vals[:1500]; y=vals[1:1501,-1]
        for name in models:
            r,rr=run(X,y,300,True,name,0,'ETTh1');rows.append(r); traces.extend(rr);print('ETTh1',name,flush=True)
    df=pd.DataFrame(rows); df.to_csv(out/'runs.csv',index=False); pd.DataFrame(traces).to_csv(out/'traces_seed0.csv',index=False)
    sm=df.groupby(['dataset','protocol','model']).agg(mae=('mae','mean'),rmse=('rmse','mean'),rmse_sd=('rmse','std'),rules_initial=('initial_rules','mean'),rules_final=('final_rules','mean'),cond_median=('initial_condition','median'),saturation=('initial_saturation','mean'),max_v_median=('initial_max_v','median')).reset_index(); sm.to_csv(out/'summary.csv',index=False); print(sm.to_string(index=False),flush=True)
if __name__=='__main__':main()
