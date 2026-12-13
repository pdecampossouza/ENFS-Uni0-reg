"""Functional tests of final profile. No benchmark tuning."""
import json
from pathlib import Path
import numpy as np
from enfs_uni0_reg import ENFS_Uni0_Reg,logical_neuron
from stable_reg import RefinedReg,ConsistentRidge,similarity_consistency
rng=np.random.default_rng(20261213)
res={}
# Ridge and RLS compared against independent augmented least squares.
max_ridge=0.;max_rls=0.;count=0
for n in (1,5,50,128):
 for L in (1,3,17):
  Z=rng.random((n,L));Z[:,0]=1.-1e-10*Z[:,0];Y=rng.normal(size=n)
  h=ConsistentRidge();h.fit(Z,Y,list(range(L)));A=np.c_[np.ones(n),Z];reg=np.diag(np.r_[0.,np.full(L,.001)])
  def qr(A,Y):return np.linalg.lstsq(np.vstack([A,np.sqrt(reg)]),np.r_[Y,np.zeros(L+1)],rcond=None)[0]
  max_ridge=max(max_ridge,float(np.max(abs(h.v-qr(A,Y)))))
  for j in range(10):
   a=np.r_[1.,rng.random(L)];y=float(rng.normal());h.update(a,y);A=np.vstack([A,a]);Y=np.r_[Y,y];max_rls=max(max_rls,float(np.max(abs(h.v-qr(A,Y)))));count+=1
assert max_ridge<1e-7 and max_rls<1e-7,(max_ridge,max_rls)
res.update(ridge_comparisons=12,rls_comparisons=count,ridge_max_coefficient_error=max_ridge,rls_max_coefficient_error=max_rls)
# Model variants share the same ADPA structure and feature weights if given
# identical inputs; compare exact rule memberships, signed additive prediction.
X=rng.normal(size=(145,4));y=1.2*X[:,0]-X[:,1]**2+.6*X[:,2];base=ENFS_Uni0_Reg(4).fit(X[:30],y[:30]);m=RefinedReg(4,window=64).fit(X[:30],y[:30]);m2=RefinedReg(4,window=64).fit(X[:30],y[:30]);err=0.;scalarerr=0.;prefixerr=0.;n=0
for t in range(30,len(y)):
 p=m.predict_one(X[t]);p2=m2.predict_one(X[t]);ex=m.explain_one(X[t]);err=max(err,abs(p-(ex['bias']+sum(r['contribution'] for r in ex['rules']))));scalarerr=max(scalarerr,max(abs(r['activation']-logical_neuron(r['memberships'],r['weights'],r['operator'])) for r in ex['rules']));prefixerr=max(prefixerr,abs(p-p2))
 if t==90: # target changes only after both predictions for sample 90
  assert prefixerr==0
 m.learn_one(X[t],y[t]);m2.learn_one(X[t],y[t]+100 if t>=90 else y[t]);base.learn_one(X[t],y[t]);n+=1
 assert m.ids==base.ids and np.array_equal(m.sep.weights,base.sep.weights)
 assert all(np.array_equal(a.center,b.center) and a.sigma==b.sigma and a.support==b.support for a,b in zip(m.geometry.clouds,base.geometry.clouds))
 assert len(m.buf)<=64 and np.isfinite(m.head.v).all()
assert err<1e-9 and scalarerr<1e-12
s=similarity_consistency(m,X[:30],target_scale=max(y[:30].std(),1e-12));assert np.allclose(np.diag(s['geometric']),1) and np.allclose(np.diag(s['logical']),1) and np.allclose(np.diag(s['consequent']),1)
res.update(structure_checks=n,causal_prefix_predictions=61,explanation_max_error=err,operator_max_error=scalarerr,bounded_memory_max=64)
# Constant/duplicated data, negative/constant targets, one feature.
for d in (1,3,10):
 for mode in ('OR','AND','endpoints'):
  x=np.ones((20,d)); yy=np.ones(20)*-3.5
  a=RefinedReg(d,mode=mode,window=12).fit(x[:5],yy[:5]);a.partial_fit(x[5:],yy[5:]);assert np.isfinite(a.predict(x)).all() and np.max(abs(a.predict(x)-yy))<1e-7
res['degenerate_cases']=9
# Bounded memory sizes 256/512 identical if history never exceeds 256.
a=RefinedReg(4,window=256).fit(X[:30],y[:30]);b=RefinedReg(4,window=512).fit(X[:30],y[:30]);diff=0.
for t in range(30,len(y)):
 diff=max(diff,abs(a.predict_one(X[t])-b.predict_one(X[t])));a.learn_one(X[t],y[t]);b.learn_one(X[t],y[t])
assert diff==0;res['window_equivalence_predictions']=len(y)-30;res['window_equivalence_max_error']=diff
Path('functional_verification.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
