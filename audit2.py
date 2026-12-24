"""Colab private text stage and public statistical verification."""
import numpy as np,pandas as pd,json,re
from pathlib import Path
from scipy.stats import false_discovery_control
import statsmodels.api as sm
R=Path('revision');R.mkdir(exist_ok=True)
I=pd.read_csv('data/indicators.csv',index_col=0)
def code():
    D=pd.read_json('broad.jsonl',lines=True).set_index('row').loc[I.index]
    t=D.title.fillna('')+'. '+D.abstract.fillna('')
    rules=json.loads(Path('data/design.json').read_text())['rules']
    def has(p):return t.str.contains(r'\b(?:'+p+r')\b',case=False,regex=True)
    def flags(d):return pd.DataFrame({k:has(v) for k,v in d.items()})
    T,F,L,O=map(flags,rules)
    # The old abbreviation was case-insensitive. The new primary rule requires a phrase.
    Z=pd.DataFrame(index=t.index)
    Z['oldML']=T.pop('Machine learning')
    Z['oldNN']=T.pop('Deep learning')
    Z['ML']=has('machine[ -]learning')
    Z['contextML']=Z.ML|(t.str.contains(r'\bML\b')&has(r'algorithm\w*|predict\w*|classifier\w*|training|supervised|unsupervised|models?'))
    Z['DL']=has(r'deep[ -](?:learning|neural networks?)|LSTMs?|CNNs?|convolutional neural networks?|long short[ -]term memory|transformer[ -]based (?:models?|networks?)')
    Z['NN']=has(r'neural networks?|ANNs?|multilayer perceptrons?|MLPs?')&~Z.DL
    Z['explicit']=L.any(axis=1)
    Z['timecue']=has(r'(?:daily|hourly|weekly|monthly|real[ -]time|short[ -]term|medium[ -]term|long[ -]term)[ -](?:inventory|production|order\w*|schedul\w*|planning|replenish\w*|dispatch\w*|routing|capacity|facility|decision\w*)')
    Z['taskcue']=has(r'order[ -]up[ -]to|reorder points?|flow[ -]shop schedul\w*|job[ -]shop schedul\w*|facility location|network design|aggregate production planning|sales and operations planning')
    Z['target']=O.any(axis=1)
    Z['review']=D.doc_type.str.contains('Review')
    Z['literal']=I.literal
    for k,v in zip(['RL','GenAI','Fuzzy','Agents'],T):Z[k]=T[v]
    Z=Z.join(F)
    Z.astype(int).to_csv(R/'flags.csv')
def stats():
    Z=pd.read_csv(R/'flags.csv',index_col=0).astype(bool)
    assert I.index.equals(Z.index)
    f=['Procurement','Forecasting','Inventory','Production','Transport']
    tail=['RL','GenAI','Fuzzy','Agents']
    definitions={'split':['ML','DL','NN']+tail,'context':['contextML','DL','NN']+tail,'bare':['oldML','DL','NN']+tail,'legacy':['oldML','oldNN']+tail}
    idx=I.primary;years=I.year<=2025
    groups={'through25':idx&years,'recent':idx&I.year.between(2021,2025),'all':idx,'majority':I.vote&years,'BGE':I.bge&years,'E5':I.e5&years,'both':I.bge&I.e5&years,'lexical':~I.border&years,'nonreview':idx&~Z.review&years,'majorityAll':I.vote}
    stable=pd.read_csv('data/stability_by_topic.csv',index_col=0).meanJ
    groups['omitWeak']=idx&years&~I.after.isin(stable[stable<.50].index)
    pairs=[];coverage=[]
    for name,mask in groups.items():
      for label,tech in definitions.items():
        if label!='split' and name not in ['through25','all','recent']:continue
        z=Z[mask];v=z[tech].to_numpy(int);u=z[f].to_numpy(int)
        pair=(v.sum(1)>0)&(u.sum(1)>0)
        coverage.append([name,label,len(z),v[:,0].sum(),v[:,1].sum(),v[:,2].sum() if label!='legacy' else None,pair.sum(),(pair&z.target).sum(),(pair&z.explicit).sum(),(pair&z.explicit&z.target).sum(),(pair&(z.explicit|z.timecue)&z.target).sum(),(pair&(z.explicit|z.timecue|z.taskcue)&z.target).sum()])
        g=pd.cut(I.year[mask],[0,2020,2023,2025,2026]).cat.codes.to_numpy()
        blocks=[np.flatnonzero(g==i) for i in np.unique(g)]
        rng=np.random.default_rng(2026)
        sims=np.stack([sum(v[s].T@u[rng.permutation(s)] for s in blocks) for _ in range(4999)])
        obs=v.T@u;exp=sims.mean(0)
        p=(1+(abs(sims-exp)>=abs(obs-exp)).sum(0))/5000
        q=false_discovery_control(p.ravel()).reshape(p.shape)
        for i,k in enumerate(tech):
          for j,h in enumerate(f):pairs.append([name,label,k,h,len(z),obs[i,j],exp[i,j],p[i,j],q[i,j]])
    P=pd.DataFrame(pairs,columns='sample rule tech task N obs exp p q'.split())
    C=pd.DataFrame(coverage,columns='sample rule N ML neural_deep NN pair target explicit four time_extended task_extended'.split())
    P.to_csv(R/'tests.csv',index=False);C.to_csv(R/'coverage.csv',index=False)
    print(C.head(4).to_string(index=False))
    print(P.query("sample=='through25' and rule=='split' and q<.05").round(4).to_string(index=False))
    y=I.loc[idx&I.year.between(2021,2025)]
    data=[]
    for i in range(16):
        # No finite slope when all events are confined to the endpoint year.
        if y.loc[y.after==i,'year'].nunique()<2 and set(y.loc[y.after==i,'year']).issubset({2021,2025}):
            data.append([i,np.nan,np.nan,np.nan,1.0,False])
            continue
        fit=sm.GLM((y.after==i).astype(int),sm.add_constant(y.year-2023),family=sm.families.Binomial()).fit()
        data.append([i,np.exp(fit.params.iloc[1]),*np.exp(fit.conf_int().iloc[1]),fit.pvalues.iloc[1],fit.converged])
    Q=pd.DataFrame(data,columns=['topic','OR','lo','hi','p','converged']);Q['q']=false_discovery_control(Q.p)
    Q.to_csv(R/'logistic.csv',index=False);print(Q.loc[Q.q<.05].round(5).to_string(index=False))
if __name__=='__main__':
    if Path('broad.jsonl').exists():code()
    stats()
