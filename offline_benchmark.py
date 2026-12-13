"""Paired offline holdout comparisons; fit preprocessing only on training data."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from enfs_uni0_reg import ENFS_Uni0_Reg
from offline_reg import OfflineReg
from fuzzy_rules import export_rules,explain_prediction
import json


def main():
    p=argparse.ArgumentParser();p.add_argument('--wsn',required=True);p.add_argument('--ett',required=True);args=p.parse_args()
    runs=[]; example=None
    def compare(name,X,y,train,test,seed,feature_names=None):
        nonlocal example
        variants={'Paper_OR':ENFS_Uni0_Reg(X.shape[1]),'Offline_OR':OfflineReg(X.shape[1],mode='OR'),'Offline_AND_OR':OfflineReg(X.shape[1]),'Linear_Ridge':make_pipeline(StandardScaler(),Ridge(alpha=.001))}
        for label,m in variants.items():
            m.fit(X[train],y[train]); pred=m.predict(X[test]); err=pred-y[test]
            assert np.isfinite(pred).all()
            runs.append(dict(dataset=name,seed=seed,model=label,n_train=len(train),n_test=len(test),rmse=float(np.sqrt(np.mean(err**2))),mae=float(np.mean(abs(err))),rules=getattr(m,'n_rules_',np.nan)))
            if name=='WSN' and seed==10 and label=='Offline_AND_OR':
                out=Path('example_output/wsn'); export_rules(m,out,feature_names,target_name='number of barriers')
                ex=explain_prediction(m,X[test[0]],feature_names,target_name='number of barriers');ex['observed_target']=float(y[test[0]])
                (out/'explanation.json').write_text(json.dumps(ex,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
                example=(m,X[train],X[test[0]],ex,feature_names)
    df=pd.read_csv(args.wsn);v=df.to_numpy(float);names=list(df.columns[:-1])
    for seed in range(10,20):
        ids=np.random.default_rng(seed).permutation(len(v));compare('WSN',v[:,:4],v[:,4],ids[:127],ids[127:],seed,names)
    X,y=load_diabetes(return_X_y=True,scaled=False)
    for seed in range(3,8):
        ids=np.random.default_rng(seed).permutation(len(y));k=int(.7*len(y));compare('Diabetes',X,y,ids[:k],ids[k:],seed)
    v=pd.read_csv(args.ett).drop(columns=['date']).to_numpy(float)
    for start,name in [(0,'ETTh1_first'),(5000,'ETTh1_second'),(10000,'ETTh1_third')]:
        x=v[start:start+1500];y=v[start+1:start+1501,-1];compare(name,x,y,np.arange(1050),np.arange(1050,1500),0)
    r=pd.DataFrame(runs);r.to_csv('offline_runs.csv',index=False); s=r.groupby(['dataset','model']).agg(rmse=('rmse','mean'),sd=('rmse','std'),mae=('mae','mean'),rules=('rules','mean'),runs=('seed','count')).reset_index();s.to_csv('offline_summary.csv',index=False);print(s.to_string(index=False))
    if example is not None:
        m,Xt,x,ex,names=example
        import matplotlib.pyplot as plt
        from fuzzy_rules import rule_records
        rec=rule_records(m,names,target_name='number of barriers')
        fig,axs=plt.subplots(2,2,figsize=(11,6.6),layout='constrained')
        for j,ax in enumerate(axs.flat):
            lo,hi=float(Xt[:,j].min()),float(Xt[:,j].max());grid=np.linspace(lo,hi,400)
            if lo==hi:grid=np.linspace(lo-1,hi+1,400)
            for rr in rec:
                a=rr['antecedents'][j];mu=np.exp(-.5*((grid-a['center'])/a['sigma'])**2);ax.plot(grid,mu,label=f"R{rr['id']} ({a['label']})",lw=1.6)
            ax.axvline(x[j],ls='--',color='black',lw=1);ax.set_title(f"{names[j]} | impact = {m.sep.weights[j]:.2f}");ax.set_ylabel('Membership');ax.set_ylim(-.03,1.05);ax.legend(fontsize=8,loc='best')
        fig.suptitle('ENFS-Uni0-reg: linguistic Gaussian premises (WSN training split)',fontsize=14);fig.savefig('example_output/wsn/membership_functions.png',dpi=180);plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,4.2),layout='constrained');vals=[ex['bias']]+[r['contribution'] for r in ex['rules']];labs=['Bias']+[f"Rule {r['id']} ({r['operator']})" for r in ex['rules']];ax.barh(labs,vals);ax.axvline(0,color='black',lw=.8);ax.set_xlabel('Signed additive contribution');ax.set_title(f"Prediction = {ex['prediction']:.2f} | observed = {ex['observed_target']:.2f}");fig.savefig('example_output/wsn/local_contributions.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
