import numpy as np
from stable_reg import RefinedReg
rng=np.random.default_rng(42);X=rng.normal(size=(300,3));y=X[:,0]-.6*X[:,1]+np.sin(X[:,2]);m=RefinedReg(3).fit(X[:60],y[:60]);err=[]
for x,t in zip(X[60:],y[60:]):
    p=m.predict_one(x);err.append(p-t);m.learn_one(x,t)
ex=m.explain_one(X[-1]);print('RMSE',np.sqrt(np.mean(np.square(err))),'rules',m.n_rules_,'coverage',ex['completeness']);print('Prediction',ex['prediction'],'bias + contributions',ex['bias']+sum(r['contribution'] for r in ex['rules']))
