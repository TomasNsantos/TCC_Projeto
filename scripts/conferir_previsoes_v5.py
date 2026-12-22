"""Confere por simulação as previsões da Fonte B do registro v5 (docs/registro_v5.md, seção 4).
Independente do gerador; não lê nem gera dados da v5."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.metrics import roc_auc_score as auc
r=np.random.default_rng(0)
def feats(n,lam,modo,f_ativa=1.0):
    X=[];g=[]
    for i in range(n):
        c=r.poisson(lam,24)
        at=r.random()<f_ativa
        if modo=="unica": c[0]+=1
        if modo=="desemb" and at: c=c+np.bincount(np.minimum(r.uniform(0,24,295).astype(int),23),minlength=24)
        t=np.flatnonzero(c); d=np.diff(t)
        X.append([c.sum(),t[0] if len(t) else np.nan,d.mean() if len(d) else np.nan,d.std() if len(d) else np.nan,d.std()/d.mean() if len(d) else np.nan])
    return np.array(X,float)
def go(lam,modo,f=1.0,n=24000):
    P=feats(n,lam,modo,f);N=feats(n,lam,"neg");X=np.r_[P,N];y=np.r_[np.ones(n),np.zeros(n)]
    p=r.permutation(2*n);a,b=p[:n],p[n:]
    m=H(max_iter=80,learning_rate=.08,max_leaf_nodes=15,random_state=0).fit(X[a],y[a]);return auc(y[b],m.predict_proba(X[b])[:,1])
for l in (.1,1,10,100): print("leitura unica lam",l,"formula",round(.5+.5*np.exp(-l),3),"sim",round(go(l,"unica"),3),flush=True)
for f in (.5,.6,.7,.8,.9,1): print("por desembolso, fracao ativa",f,"teoria",.5+.5*f,"sim",round(go(1,"desemb",f,8000),3),flush=True)
