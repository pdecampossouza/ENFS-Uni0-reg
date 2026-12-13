"""ENFS-Uni0-reg: documented reconstruction, not original MATLAB release.
Sources: Sensors 2022, DOI 10.3390/s22145446, Sec. 4; author's revised
ENFS-Uni0 classifier (blob f1ee185373dc27b7dd9828d86459a47de5b114f7).
This is a local reference implementation.
"""
from dataclasses import dataclass
import numpy as np


def adpa_initial(X):
    """Author's revised classification ADPA geometry (Euclidean), with guards.
    Rank by density, nearest-neighbor path, peaks, filter singleton clouds,
    nested-mean distance filtering. Final cloud means recomputed from partition.
    """
    U, counts = np.unique(X, axis=0, return_counts=True)
    if len(U) == 1:
        return U.copy(), np.zeros(len(X), int)
    D = np.linalg.norm(U[:, None]-U[None, :], axis=2)
    density = counts/np.maximum((D**2)@counts, 1e-12)
    pos = int(np.argmax(density)); order = [pos]
    remaining = np.ones(len(U), bool); remaining[pos] = False
    for _ in range(len(U)-1):
        pos = int(np.argmin(np.where(remaining, D[pos], np.inf)))
        order.append(pos); remaining[pos] = False
    peaks = [order[0]]
    for i in range(1,len(order)-1):
        if density[order[i]] > density[order[i-1]] and density[order[i]] >= density[order[i+1]]:
            peaks.append(order[i])
    if density[order[-1]] > density[order[-2]]: peaks.append(order[-1])
    centers = U[peaks]
    def assign(C): return np.argmin(np.linalg.norm(X[:,None]-C[None,:],axis=2),axis=1)
    for _ in range(len(centers)+1):
        labels = assign(centers); groups = [X[labels==i] for i in range(len(centers))]
        kept = [g for g in groups if len(g)>=2] or [max(groups,key=len)]
        C = np.stack([g.mean(0) for g in kept]); n = np.array([len(g) for g in kept])
        if len(C)<=2: centers=C; break
        dist = np.linalg.norm(C[:,None]-C[None,:],axis=2); ds=dist[np.triu_indices(len(C),1)]
        for _ in range(2): ds=ds[ds<=ds.mean()+1e-12]
        radius=float(ds.mean()/2) if len(ds) else 0.
        dens=n/np.maximum((dist**2)@n,1e-12)
        ids=[i for i in range(len(C)) if not any((dist[i,j]<radius and (dens[j]>dens[i] or (dens[j]==dens[i] and j<i))) for j in range(len(C)) if i!=j)]
        centers=C[ids or [int(np.argmax(dens))]]
        if len(centers)==len(groups): break
    labels=assign(centers)
    # Fix final empty-cloud handling and keep final memberships and means aligned.
    kept=np.unique(labels); remap=np.full(len(centers),-1,int); remap[kept]=np.arange(len(kept))
    return np.stack([X[labels==i].mean(0) for i in kept]), remap[labels]


class FWSCR:
    """Dy-Brodley LOFO trace criterion (Sensors Eqs. 9-11), pooled scatter.
    Pseudo-labels: y>=mean. Initial batch mean; online mean including current y.
    Past labels remain fixed at assignment, no past X or y kept. Not a causal
    feature attribution; it is an importance score for above/below-mean targets.
    """
    def __init__(self,d,ridge=1e-8,weighting='lofo'):
        if d<1 or ridge<=0 or weighting not in ('lofo','single'): raise ValueError('invalid FWSCR settings')
        self.d=d; self.ridge=ridge; self.weighting=weighting; self.n=np.zeros(2,dtype=int)
        self.mean=np.zeros((2,d)); self.M2=np.zeros((2,d,d)); self.y_mean=0.; self.count=0
        self.weights=np.ones(d); self.J=np.zeros(d)
    def add_label(self,x,k):
        self.n[k]+=1; delta=x-self.mean[k]; self.mean[k]+=delta/self.n[k]
        self.M2[k]+=np.outer(delta,x-self.mean[k])
    def fit(self,X,y):
        self.count=len(y); self.y_mean=float(np.mean(y))
        for x,t in zip(X,y): self.add_label(x,int(t>=self.y_mean))
        return self.compute()
    def update(self,x,y):
        self.count+=1; self.y_mean+=(y-self.y_mean)/self.count
        k=int(y>=self.y_mean); self.add_label(x,k); self.compute(); return k
    def compute(self):
        if np.any(self.n==0) or self.d==1:
            self.weights=np.ones(self.d); self.J=np.zeros(self.d); return self.weights.copy()
        N=self.n.sum(); mu=(self.n[:,None]*self.mean).sum(0)/N
        Sw=self.M2.sum(0)/N; Sw=(Sw+Sw.T)/2
        Sb=sum(n*np.outer(m-mu,m-mu) for n,m in zip(self.n,self.mean))/N
        if self.weighting=='single':
            self.J=np.maximum(0.,np.diag(Sb)/(np.diag(Sw)+self.ridge)); mx=self.J.max()
            self.weights=self.J/mx if mx>1e-12 else np.ones(self.d)
            return self.weights.copy()
        J=[]
        for j in range(self.d):
            mask=np.arange(self.d)!=j; A=Sw[np.ix_(mask,mask)]; B=Sb[np.ix_(mask,mask)]
            # Regularization is explicit. On fixed standardized coordinates ridge
            # is absolute; caller should standardize disparate physical scales.
            J.append(max(0.,float(np.trace(np.linalg.solve(A+self.ridge*np.eye(len(A)),B)))))
        self.J=np.array(J); mx=self.J.max()
        self.weights=np.clip(1-(self.J-self.J.min())/mx,0,1) if mx>1e-12 else np.ones(self.d)
        return self.weights.copy()


@dataclass
class Cloud:
    id: int
    center: np.ndarray
    sigma: float
    support: int
    pseudo_counts: np.ndarray


class ADPA:
    """Revised author classifier's geometric branch only, with stable IDs.
    Supervised pseudo-label/purity birth is OPTIONAL and off by default for
    regression: pseudo-labels are a relevance device, not output classes.
    No arbitrary pruning by default; optional cap is a declared engineering choice.
    """
    def __init__(self,d,min_sigma=.08,max_rules=None,supervised_birth=False,purity=.8):
        self.d=d; self.min_sigma=min_sigma; self.max_rules=max_rules; self.supervised_birth=supervised_birth; self.purity=purity
        self.clouds=[]; self.K=0; self.mean=np.zeros(d); self.M2=0.; self.next_id=0; self.retired_support=0
    def _global(self,x):
        self.K+=1; delta=x-self.mean; self.mean+=delta/self.K; self.M2+=float(delta@(x-self.mean))
    def _add(self,c,s,n,counts):
        cloud=Cloud(self.next_id,c.copy(),max(float(s),self.min_sigma),int(n),np.asarray(counts,int).copy()); self.next_id+=1; self.clouds.append(cloud); return cloud
    def _budget(self,events):
        while self.max_rules is not None and len(self.clouds)>self.max_rules:
            i=int(np.argmin([r.support for r in self.clouds])); r=self.clouds.pop(i); self.retired_support+=r.support
            events.append({'type':'prune','id':r.id,'support':r.support})
    def fit(self,X,k):
        for x in X: self._global(x)
        C,idx=adpa_initial(X); radius=max(np.sqrt(max(self.M2/self.K,0)/2),self.min_sigma); events=[]
        for i,c in enumerate(C):
            group=X[idx==i]; sigma=np.sqrt(np.mean(np.sum((group-c)**2,axis=1))) if len(group)>1 else radius
            r=self._add(c,sigma,len(group),np.bincount(k[idx==i],minlength=2)); events.append({'type':'birth','id':r.id,'reason':'initial'})
        self._budget(events); return events
    def update(self,x,k):
        self._global(x); var=max(self.M2/self.K,1e-12); radius=max(np.sqrt(var/2),self.min_sigma); events=[]
        C=np.stack([r.center for r in self.clouds]); d=np.linalg.norm(C-x,axis=1); i=int(np.argmin(d)); r=self.clouds[i]
        dens=1/(1+np.sum((C-self.mean)**2,axis=1)/var); dx=1/(1+np.sum((x-self.mean)**2)/var)
        reason=None
        if dx>dens.max()+1e-12 or dx<dens.min()-1e-12: reason='density'
        elif d[i]>radius: reason='radius'
        elif self.supervised_birth and (int(np.argmax(r.pseudo_counts))!=k or r.pseudo_counts.max()/r.support<self.purity): reason='pseudo_label'
        if reason:
            r=self._add(x,radius,1,np.eye(2,dtype=int)[k]); events.append({'type':'birth','id':r.id,'reason':reason})
            self._budget(events)
        else:
            r.support+=1; r.center+=(x-r.center)/r.support; r.sigma=radius; r.pseudo_counts[k]+=1
            events.append({'type':'update','id':r.id})
        return events


def logical_neuron(a,w,mode='OR',beta=.5,e=.5):
    """Endpoint Uni-nullneurons (AND/OR); optional known interior ordinal sum.
    UNI: conventional representable unineuron with neutral relevance transform.
    MIXED: same special-case as revised repo; not all printed Table 4 cases.
    """
    a=np.asarray(a,float); w=np.asarray(w,float)
    if mode=='AND': return float(np.prod(1-w*(1-a)))
    if mode=='OR': return float(1-np.prod(1-w*a))
    if mode=='MIXED':
        if np.any(a==beta) or (np.any(a<beta) and np.any(a>beta)): return float(beta)
        if np.all(a<beta): return float(beta*(1-np.prod(1-w*a/beta)))
        return float(beta+(1-beta)*np.prod(1-w*(1-a)/(1-beta)))
    if mode=='UNI':
        q=w*a+(1-w)*e
        if np.any(q==0): return 0. # conjunctive convention at (0,1)
        if np.any(q==1): return 1.
        logit=np.log(q)-np.log1p(-q); L=np.sum(logit)-(len(q)-1)*(np.log(e)-np.log1p(-e))
        return float(np.exp(-np.logaddexp(0.,-L)))
    raise ValueError('unknown logical neuron')


class ScalarRLS:
    """ELM initial pseudoinverse then global scalar RLS, bias included.
    Covariance initialization q0 I follows the author's revised classifier.
    Resize preserves stable rule IDs, not array positions; new coefficient zero.
    """
    def __init__(self,q0=1000.,forgetting=1.): self.q0=q0; self.ff=forgetting; self.ids=[]; self.v=None; self.P=None
    def fit(self,Z,y,ids):
        self.ids=list(ids); A=np.c_[np.ones(len(Z)),Z]; self.v=np.linalg.pinv(A,rcond=1e-8)@y; self.P=self.q0*np.eye(len(self.v))
    def sync(self,ids):
        ids=list(ids)
        if ids==self.ids: return
        old={i:k+1 for k,i in enumerate(self.ids)}; common=[(0,0)]+[(j+1,old[i]) for j,i in enumerate(ids) if i in old]
        new_i,old_i=map(list,zip(*common)); v=np.zeros(len(ids)+1); P=self.q0*np.eye(len(v))
        v[new_i]=self.v[old_i]; P[np.ix_(new_i,new_i)]=self.P[np.ix_(old_i,old_i)]
        self.v=v; self.P=P; self.ids=ids
    def update(self,a,y):
        p=self.P@a; denom=self.ff+a@p
        if not np.isfinite(denom) or denom<=0: raise FloatingPointError('invalid RLS denominator')
        self.v+=p*(y-a@self.v)/denom; P=(self.P-np.outer(p,p)/denom)/self.ff; self.P=(P+P.T)/2
        if not np.all(np.isfinite(self.v)) or not np.all(np.isfinite(self.P)): raise FloatingPointError('nonfinite RLS')


class ENFS_Uni0_Reg:
    """Local regressor. Fit on past warmup; predict_one then learn_one.
    Fixed warmup standardization of X only; outputs are in original y units.
    OR is default (Sensors reported experiment); 'endpoints' offers seeded mixed
    per-rule AND/OR modes as in author's classifier. Custom neuron hook is ready
    for alternative user-provided operators; none is enabled by default.
    """
    def __init__(self,n_features,*,mode='OR',forgetting=1.,q0=1000.,ridge=1e-8,min_sigma=.08,max_rules=None,
                 standardize=True,random_state=42,supervised_birth=False,bootstrap=0,consensus=.6,lasso_alpha=.005,neuron=None,weighting='lofo'):
        if n_features<1 or mode not in ('AND','OR','MIXED','UNI','endpoints') or not 0<forgetting<=1 or not q0>0 or not ridge>0 or not min_sigma>0 or (max_rules is not None and max_rules<1) or bootstrap<0 or not 0<consensus<=1 or lasso_alpha<=0:
            raise ValueError('invalid model configuration')
        self.d=n_features; self.mode=mode; self.standardize=standardize; self.rng=np.random.default_rng(random_state); self.neuron=neuron
        self.geometry=ADPA(n_features,min_sigma,max_rules,supervised_birth); self.sep=FWSCR(n_features,ridge,weighting); self.head=ScalarRLS(q0,forgetting)
        self.modes={}; self.events=[]; self.bootstrap=bootstrap; self.consensus=consensus; self.alpha=lasso_alpha; self.selection=[]; self.fitted=False
    def _x(self,x):
        x=np.asarray(x,float)
        if x.shape!=(self.d,) or not np.all(np.isfinite(x)): raise ValueError('invalid x')
        return (x-self.offset)/self.scale
    @property
    def n_rules_(self): return len(self.geometry.clouds)
    @property
    def ids(self): return [r.id for r in self.geometry.clouds]
    def _sync_modes(self,events):
        for event in events:
            if event['type']=='birth': self.modes[event['id']]=str(self.rng.choice(['AND','OR'])) if self.mode=='endpoints' else self.mode
            elif event['type']=='prune': self.modes.pop(event['id'],None)
        self.events.extend(dict(t=self.geometry.K,**event) for event in events)
    def _outputs(self,x):
        w=self.sep.weights
        out=[]
        for r in self.geometry.clouds:
            with np.errstate(over='ignore',under='ignore'):
                a=np.exp(-.5*((x-r.center)/r.sigma)**2)
            z=self.neuron(a,w,r.id) if self.neuron else logical_neuron(a,w,self.modes[r.id])
            if not np.isfinite(z) or not 0<=z<=1: raise FloatingPointError('invalid activation')
            out.append(z)
        return np.array(out)
    def fit(self,X,y):
        X=np.asarray(X,float); y=np.asarray(y,float)
        if self.fitted or X.ndim!=2 or X.shape[1]!=self.d or y.shape!=(len(X),) or len(X)==0 or not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)): raise ValueError('fit expects fresh finite X and scalar y')
        self.offset=X.mean(0) if self.standardize else np.zeros(self.d); sd=X.std(0) if self.standardize else np.ones(self.d); self.scale=np.where(sd>1e-12,sd,1.)
        X=(X-self.offset)/self.scale; self.sep.fit(X,y); k=(y>=self.sep.y_mean).astype(int); self._sync_modes(self.geometry.fit(X,k))
        Z=np.stack([self._outputs(x) for x in X])
        if self.bootstrap and len(self.ids)>1:
            from sklearn.linear_model import LassoLars
            votes=np.zeros(len(self.ids))
            for _ in range(self.bootstrap):
                b=self.rng.integers(len(X),size=len(X)); votes+=np.abs(LassoLars(alpha=self.alpha).fit(Z[b],y[b]).coef_)>1e-9
            freq=votes/self.bootstrap; keep=freq>=self.consensus
            if not keep.any(): keep[np.argmax(freq)]=True
            self.selection=[{'id':i,'frequency':float(f),'selected':bool(s)} for i,f,s in zip(self.ids,freq,keep)]
            ev=[]
            for j in reversed(np.flatnonzero(~keep)):
                r=self.geometry.clouds.pop(j); self.geometry.retired_support+=r.support; ev.append({'type':'prune','id':r.id,'support':r.support,'reason':'bolasso'})
            self._sync_modes(ev); Z=Z[:,keep]
        self.head.fit(Z,y,self.ids); self.fitted=True; return self
    def predict_one(self,x):
        if not self.fitted: raise RuntimeError('fit first')
        return float(np.r_[1.,self._outputs(self._x(x))]@self.head.v)
    def predict(self,X): return np.array([self.predict_one(x) for x in X])
    def learn_one(self,x,y):
        if not self.fitted: raise RuntimeError('fit first')
        x=self._x(x); y=float(y)
        if not np.isfinite(y): raise ValueError('invalid target')
        k=self.sep.update(x,y); events=self.geometry.update(x,k); self._sync_modes(events); self.head.sync(self.ids)
        self.head.update(np.r_[1.,self._outputs(x)],y); return self
    def partial_fit(self,X,y):
        if len(X)!=len(y): raise ValueError('length mismatch')
        for x,t in zip(X,y): self.learn_one(x,t)
        return self
    def explain_one(self,x,threshold=.135):
        x=self._x(x); z=self._outputs(x); v=self.head.v[1:]; records=[]
        for r,act,c in zip(self.geometry.clouds,z,v):
            a=np.exp(-.5*((x-r.center)/r.sigma)**2)
            records.append(dict(id=r.id,operator=self.modes[r.id],center=(r.center*self.scale+self.offset).tolist(),sigma=(r.sigma*self.scale).tolist(),support=r.support,
                weights=self.sep.weights.tolist(),memberships=a.tolist(),activation=float(act),consequent=float(c),contribution=float(act*c)))
        return dict(prediction=float(self.head.v[0]+z@v),bias=float(self.head.v[0]),rules=records,completeness=bool(z.max()>=threshold),max_activation=float(z.max()),max_joint_membership=max(min(r['memberships']) for r in records),threshold=float(threshold),target_mean=self.sep.y_mean)
    def snapshot(self):
        return [dict(id=r.id,center=r.center.copy(),sigma=r.sigma,support=r.support,weights=self.sep.weights.copy(),operator=self.modes[r.id],consequent=float(v)) for r,v in zip(self.geometry.clouds,self.head.v[1:])]


def temporal_changes(before,after,*,target_scale):
    """Identity-aware temporal explanation; coordinates must share fixed scale.
    No positional matching, no spurious similarities for births or removals.
    Crossing-height metric is width-blind at identical centers; report widths too.
    """
    if not np.isfinite(target_scale) or target_scale<=0: raise ValueError('positive target_scale required')
    B={r['id']:r for r in before}; A={r['id']:r for r in after}; rows=[]
    for i in sorted(B.keys()|A.keys()):
        if i not in B: rows.append(dict(id=i,status='birth')); continue
        if i not in A: rows.append(dict(id=i,status='prune')); continue
        b,a=B[i],A[i]; delta=a['center']-b['center']; s=float(np.exp(-.5*(delta/(a['sigma']+b['sigma']))**2).mean()); dv=a['consequent']-b['consequent']
        rows.append(dict(id=i,status='retained',center_shift=float(np.linalg.norm(delta)),sigma_change=float(a['sigma']-b['sigma']),geometric_similarity=s,consequent_change=float(dv),consequent_similarity=float(np.exp(-abs(dv)/target_scale)),weight_change=float(np.linalg.norm(a['weights']-b['weights'])),operator_changed=a['operator']!=b['operator']))
    return rows


def similarity_consistency(model, reference_X, *, target_scale, threshold=.8):
    """Diagnostics, not learning. Same reference X for all pairs.
    Geometric: Edwin's crossing-height mean (blind to width if centers coincide).
    Logical: fuzzy Jaccard on actual activations. Consequent: signed distance
    exp(-|v_i-v_j|/target_scale), scale fixed from past calibration. Raw v is a
    signed additive coefficient, not standalone rule target. No pair -> NaN.
    """
    if not np.isfinite(target_scale) or target_scale<=0: raise ValueError('positive target_scale required')
    R=model.geometry.clouds; n=len(R); C=np.stack([r.center for r in R]); s=np.array([r.sigma for r in R]); v=model.head.v[1:]
    geom=np.exp(-.5*((C[:,None]-C[None,:])/(s[:,None,None]+s[None,:,None]))**2).mean(-1)
    Z=np.stack([model._outputs(model._x(x)) for x in reference_X]); lo=np.minimum(Z[:,:,None],Z[:,None,:]).sum(0); hi=np.maximum(Z[:,:,None],Z[:,None,:]).sum(0)
    logical=np.divide(lo,hi,out=np.full_like(lo,np.nan),where=hi>0)
    cons=np.exp(-np.abs(v[:,None]-v[None,:])/target_scale); mask=np.triu(np.ones((n,n),bool),1)
    conflict=(geom>=threshold)&(geom>cons); frac=float(1-conflict[mask].mean()) if mask.any() else float('nan')
    lmask=mask&np.isfinite(logical); lconf=(logical>=threshold)&(logical>cons); lfrac=float(1-lconf[lmask].mean()) if lmask.any() else float('nan')
    return dict(ids=model.ids,geometric=geom,logical=logical,consequent=cons,consistency=frac,logical_consistency=lfrac,mean_max_activation=float(Z.max(1).mean()),coverage=float((Z.max(1)>=.135).mean()))
