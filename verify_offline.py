"""Functional tests for full-batch use and read-only linguistic export."""
import json,tempfile
import numpy as np
from offline_reg import OfflineReg
from stable_reg import RefinedReg
from enfs_uni0_reg import ENFS_Uni0_Reg
from fuzzy_rules import rule_records,export_rules,explain_prediction,predict_from_rules

def main():
    rng=np.random.default_rng(20261213); X=rng.normal(size=(550,3)); y=2*X[:,0]-X[:,1]**2+.5*X[:,2]; Xt=rng.normal(size=(32,3))
    report={'batch_checks':0,'export_checks':0,'online_snapshots':0,'max_export_prediction_error':0.,'max_batch_coefficient_error':0.}
    for mode in ('AND','OR','endpoints','UNI','MIXED'):
        m=OfflineReg(3,mode=mode).fit(X,y)
        Z=m._matrix(np.stack([m._x(x) for x in X])); A=np.c_[np.ones(len(X)),Z]; L=np.diag(np.r_[0.,np.full(m.n_rules_,np.sqrt(1/m.head.q0))]); ref=np.linalg.lstsq(np.vstack([A,L]),np.r_[y,np.zeros(A.shape[1])],rcond=None)[0]
        err=float(np.max(np.abs(m.head.v-ref))); report['max_batch_coefficient_error']=max(report['max_batch_coefficient_error'],err); assert np.allclose(m.head.v,ref,rtol=1e-7,atol=1e-7)
        before=m.head.v.copy(); pred=m.predict(Xt); assert np.array_equal(before,m.head.v); assert m.geometry.K==len(X); assert m.buf is None
        try: m.learn_one(Xt[0],1.); raise AssertionError('offline update accepted')
        except RuntimeError: pass
        report['batch_checks']+=1
        with tempfile.TemporaryDirectory() as d:
            from pathlib import Path
            export_rules(m,d,['a','b','c']); data=json.loads((Path(d)/'rules.json').read_text()); restored=predict_from_rules(data,Xt)
            delta=float(np.max(np.abs(pred-restored))); report['max_export_prediction_error']=max(report['max_export_prediction_error'],delta); assert np.allclose(pred,restored,rtol=1e-10,atol=1e-9)
            for xx in Xt:
                ex=explain_prediction(m,xx,['a','b','c']); assert np.isclose(ex['bias']+sum(r['contribution'] for r in ex['rules']),m.predict_one(xx),rtol=1e-10,atol=1e-9)
                report['export_checks']+=1
    for m in (ENFS_Uni0_Reg(3),RefinedReg(3),RefinedReg(3,width='rms')):
        m.fit(X[:60],y[:60]);
        for t in (60,61,62,63,64):
            m.learn_one(X[t],y[t]); before=m.head.v.copy()
            with tempfile.TemporaryDirectory() as d:
                data=export_rules(m,d,['a','b','c']); err=float(np.max(np.abs(predict_from_rules(data,Xt)-m.predict(Xt)))); report['max_export_prediction_error']=max(report['max_export_prediction_error'],err); assert np.allclose(predict_from_rules(data,Xt),m.predict(Xt),rtol=1e-10,atol=1e-9)
            assert np.array_equal(before,m.head.v);report['online_snapshots']+=1
    # Tied centers have identical rank, single region/zero-variance features handled.
    x=np.column_stack([np.ones(40),np.arange(40.),np.zeros(40)]); m=OfflineReg(3).fit(x,np.arange(40.)); rr=rule_records(m); assert all(r['antecedents'][0]['label']=='single region' for r in rr)
    categorical=rule_records(m,['coded','b','c'],categorical_features={'coded'})
    assert all(r['antecedents'][0]['label'].startswith('coded region') for r in categorical)
    report['categorical_display_check']=True
    report['constant_feature_check']=True
    print(json.dumps(report,indent=2));open('offline_verification.json','w').write(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
