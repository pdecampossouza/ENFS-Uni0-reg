"""Optional refinement, not original Sensors implementation. No unpublished operators.
Same ADPA centers and births, FWSCR, logical operators and signed linear head.
"""
from collections import deque
import numpy as np
from enfs_uni0_reg import ENFS_Uni0_Reg, ScalarRLS, logical_neuron

class ConsistentRidge(ScalarRLS):
    """Regularized ELM, matching information matrix for subsequent RLS."""
    def fit(self,Z,y,ids):
        self.ids=list(ids); A=np.c_[np.ones(len(Z)),Z]
        reg=np.diag(np.r_[0.,np.full(len(ids),1/self.q0)])
        G=A.T@A+reg
        # Positive definite since at least one observation and penalized nonbias columns.
        self.v=np.linalg.solve(G,A.T@y)
        P=np.linalg.solve(G,np.eye(len(G))); self.P=(P+P.T)/2

class RefinedReg(ENFS_Uni0_Reg):
    """Optional RMS Gaussian widths, consistent ridge, bounded causal refit.
    Refit stores past observations and labels; NOT identical to single-pass RLS.
    Premise evolution and operators inherited from the paper-style model.
    """
    def __init__(self,n_features,*,width='original',window=512,mode='endpoints',**kw):
        if width not in ('rms','original') or (window is not None and (not isinstance(window,int) or window<2)):
            raise ValueError('invalid width/window')
        super().__init__(n_features,mode=mode,**kw)
        if self.neuron is not None or self.bootstrap or self.head.ff!=1:
            raise ValueError('refinement supports built-in logical modes, no Bolasso, forgetting=1')
        self.width=width; self.window=window; self.head=ConsistentRidge(self.head.q0,self.head.ff)
        self.buf=deque(maxlen=window) if window is not None else None
        self.recalibrations=0
    def _sigmas(self):
        s=np.array([r.sigma for r in self.geometry.clouds]);
        return np.maximum(s/np.sqrt(self.d),self.geometry.min_sigma) if self.width=='rms' else s
    def _memberships(self,X):
        C=np.stack([r.center for r in self.geometry.clouds]); S=self._sigmas()
        with np.errstate(over='ignore',under='ignore'):
            return np.exp(-.5*((np.asarray(X)[:,None,:]-C[None,:,:])/S[None,:,None])**2)
    def _matrix(self,X):
        a=self._memberships(X); w=self.sep.weights
        if self.mode=='AND': return np.prod(1-w*(1-a),axis=2)
        if self.mode=='OR': return 1-np.prod(1-w*a,axis=2)
        if self.mode=='endpoints':
            mask=np.array([self.modes[i]=='AND' for i in self.ids]);
            return np.where(mask[None,:],np.prod(1-w*(1-a),axis=2),1-np.prod(1-w*a,axis=2))
        return np.array([[logical_neuron(row,w,self.modes[i]) for row,i in zip(sample,self.ids)] for sample in a])
    def _outputs(self,x): return self._matrix(np.asarray(x)[None,:])[0]
    def _refit(self):
        X=np.stack([x for x,y in self.buf]); y=np.array([y for x,y in self.buf]); self.head.fit(self._matrix(X),y,self.ids); self.recalibrations+=1
    def fit(self,X,y):
        super().fit(X,y)
        if self.buf is not None:
            self.buf.extend((self._x(x).copy(),float(t)) for x,t in zip(X,y)); self._refit()
        return self
    def learn_one(self,x,y):
        if not self.fitted: raise RuntimeError('fit first')
        x=self._x(x); y=float(y)
        if not np.isfinite(y): raise ValueError('invalid target')
        k=self.sep.update(x,y); ev=self.geometry.update(x,k); self._sync_modes(ev)
        if self.buf is None:
            self.head.sync(self.ids); self.head.update(np.r_[1.,self._outputs(x)],y)
        else:
            self.buf.append((x.copy(),y)); self._refit()
        return self
    def explain_one(self,x,threshold=.135):
        xx=self._x(x); a=self._memberships(xx[None,:])[0];z=self._outputs(xx);v=self.head.v[1:];rows=[]
        for r,act,c,mu,s in zip(self.geometry.clouds,z,v,a,self._sigmas()):
            rows.append(dict(id=r.id,operator=self.modes[r.id],center=(r.center*self.scale+self.offset).tolist(),sigma=(s*self.scale).tolist(),support=r.support,weights=self.sep.weights.tolist(),memberships=mu.tolist(),activation=float(act),consequent=float(c),contribution=float(act*c)))
        return dict(prediction=float(self.head.v[0]+z@v),bias=float(self.head.v[0]),rules=rows,completeness=bool(z.max()>=threshold),max_activation=float(z.max()),max_joint_membership=float(a.min(1).max()),threshold=threshold,target_mean=self.sep.y_mean)
    def snapshot(self):
        rows=super().snapshot()
        for r,s in zip(rows,self._sigmas()):r['sigma']=float(s)
        return rows

def similarity_consistency(model, reference_X, *, target_scale, threshold=.8):
    """Historical diagnostics, using the effective Gaussian widths."""
    if not np.isfinite(target_scale) or target_scale<=0:raise ValueError('positive target_scale required')
    C=np.stack([r.center for r in model.geometry.clouds]); s=model._sigmas();v=model.head.v[1:]; n=len(v)
    geom=np.exp(-.5*((C[:,None]-C[None,:])/(s[:,None,None]+s[None,:,None]))**2).mean(-1)
    Z=model._matrix(np.stack([model._x(x) for x in reference_X]));lo=np.minimum(Z[:,:,None],Z[:,None,:]).sum(0);hi=np.maximum(Z[:,:,None],Z[:,None,:]).sum(0)
    logical=np.divide(lo,hi,out=np.full_like(lo,np.nan),where=hi>0);cons=np.exp(-np.abs(v[:,None]-v[None,:])/target_scale);mask=np.triu(np.ones((n,n),bool),1);lm=mask&np.isfinite(logical)
    return dict(ids=model.ids,geometric=geom,logical=logical,consequent=cons,consistency=float(1-((geom>=threshold)&(geom>cons))[mask].mean()) if mask.any() else float('nan'),logical_consistency=float(1-((logical>=threshold)&(logical>cons))[lm].mean()) if lm.any() else float('nan'),coverage=float((Z.max(1)>=.135).mean()))
