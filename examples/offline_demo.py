"""Run from the repository root: python examples/offline_demo.py"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from offline_reg import OfflineReg
from fuzzy_rules import export_rules, explain_prediction
from stable_reg import similarity_consistency

X,y=load_diabetes(return_X_y=True,scaled=False)
names=load_diabetes().feature_names
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.3,random_state=42)
model=OfflineReg(Xtr.shape[1]).fit(Xtr,ytr)
pred=model.predict(Xte)
print(f'Offline RMSE: {np.sqrt(np.mean((pred-yte)**2)):.3f}; rules: {model.n_rules_}')
folder=Path('example_output/offline')
export_rules(model,folder,names,target_name='disease progression',categorical_features={'sex'})
explain=explain_prediction(model,Xte[0],names,target_name='disease progression',categorical_features={'sex'})
(folder/'explanation.json').write_text(json.dumps(explain,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
metrics=similarity_consistency(model,Xte,target_scale=max(float(ytr.std()),1e-12))
np.savez(folder/'similarities.npz',**metrics)
print((folder/'rules.txt').read_text(encoding='utf-8').splitlines()[:3])
