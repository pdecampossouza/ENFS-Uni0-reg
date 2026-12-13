"""Figures from archived benchmark summaries and causal traces."""
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from pathlib import Path
D=Path(__file__).parent
S=pd.concat([pd.read_csv(D/f'summary_{x}.csv') for x in ('wsn','diabetes','ett')]); M=pd.concat([pd.read_csv(D/f'memory_summary_{x}.csv') for x in ('wsn','diabetes','ett')]);
order=['WSN','Diabetes','ETTh1_first','ETTh1_disjoint','ETTh1_new']; labels=['WSN','Diabetes','ETTh1 (1)','ETTh1 (2)','ETTh1 (3)']
L=S[(S.protocol=='online')&(S.model=='Linear')].set_index('dataset').loc[order,'rmse']; C=M[(M.protocol=='online')&(M.model=='Window512_AND_OR')].set_index('dataset').loc[order,'rmse']; O=M[(M.protocol=='online')&(M.model=='Window512_OR')].set_index('dataset').loc[order,'rmse'];
R=pd.DataFrame({'dataset':order,'linear_rmse':L.values,'refined_mixed_rmse':C.values,'refined_or_rmse':O.values,'mixed_relative_pct':100*(C.values/L.values-1)});R.to_csv(D/'recommended_profile.csv',index=False)
fig,axs=plt.subplots(1,2,figsize=(11.6,4.2),layout='constrained');ax=axs[0];y=np.arange(5);ax.barh(y-.18,C.values/L.values*100,height=.32,label='Refined AND/OR',color='#16697a');ax.barh(y+.18,O.values/L.values*100,height=.32,label='Refined OR',color='#a8b8c5');ax.axvline(100,color='black',ls='--',lw=1,label='Linear = 100%');ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlabel('RMSE relative to linear regression (%)');ax.set_title('(a) Same configuration across datasets',loc='left',fontsize=11);ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(0.5,-0.16),ncol=3,frameon=False);ax.grid(axis='x',alpha=.16)
for i,r in enumerate(C.values/L.values*100):ax.text(r+1,i-.18,f'{r:.1f}',va='center',fontsize=8)
ax.set_xlim(0,max(O.values/L.values*100)*1.13)
ax=axs[1];t=pd.read_csv(D/'memory_traces_ett.csv');t=t[(t.dataset=='ETTh1_new')&(t.model=='Window512_AND_OR')].sort_values('t');b=pd.read_csv(D/'traces_ett.csv');b=b[(b.dataset=='ETTh1_new')&(b.model=='Linear')].sort_values('t');sel=slice(0,240);ax.plot(t.t.iloc[sel],t.target.iloc[sel],label='Measured target',color='#202020',lw=1.5);ax.plot(t.t.iloc[sel],t.prediction.iloc[sel],label='Refined AND/OR',color='#16697a',lw=1.1);ax.plot(b.t.iloc[sel],b.prediction.iloc[sel],label='Linear',color='#9099a1',lw=1.0,alpha=.85);ax.set_xlabel('Stream index (after warmup)');ax.set_ylabel('Oil temperature');ax.set_title('(b) ETTh1: first 240 prequential forecasts',loc='left',fontsize=11);ax.legend(fontsize=8);ax.grid(alpha=.15)
fig.savefig(D/'reference_refinement.png',dpi=180);fig.savefig(D/'reference_refinement.svg');plt.close(fig)
print(R.to_string(index=False))
