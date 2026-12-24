"""Run in a private directory with broad.jsonl and the archived data folder."""
import pandas as pd, numpy as np, re, json, zipfile, hashlib
from pathlib import Path
D=pd.read_json('broad.jsonl',lines=True).set_index('row')
I=pd.read_csv('data/indicators.csv',index_col='excel_row')
J=pd.read_csv('data/IJPR_topics.csv',index_col=0)
assert D.index.is_unique and I.index.is_unique and set(I.index)==set(D.index)
D=D.loc[I.index]
assert (D.status.eq('candidate')==~I.border).all() and I.border.sum()==85
assert I.primary.sum()==1010 and (I.loc[J.index,'after']==J.after).all() and len(J)==21
# All markers are document-level and may refer to unrelated clauses.
patterns={
'forecast':r'forecast\w*|demand prediction',
'stock':r'inventor(?:y|ies)|replenish\w*|order quantit\w*|safety stock',
'supplier':r'supplier\w*|procurement|sourcing',
'production':r'production planning|production schedul\w*|scheduling|capacity planning|lot[ -]sizing',
'route':r'routing|vehicle route\w*|transportation|last[ -]mile|dispatch\w*',
'learn':r'machine learning|deep learning|neural networks?|random forests?|support vector machines?|XGBoost|LSTM|transformers?|reinforcement learning',
'optim':r'optimi[sz]\w*|mathematical programming|mixed[ -]integer|heuristic\w*|genetic algorithms?',
'multi':r'multi[ -]?criteria|AHP|TOPSIS|DEMATEL|fuzzy\w*',
'benchmark':r'benchmark\w*|baselines?|compar(?:e[ds]?|ing|ison[s]?)|outperform\w*|versus',
'metric':r'costs?|service levels?|lead times?|emissions?|accuracy|RMSE|MAE|MAPE|stockouts?|makespan|delay[s]?',
'sim':r'simulat\w*|synthetic data|numerical experiments?',
'empirical':r'real[ -](?:world|life) data(?:sets?)?|real data(?:sets?)?|historical data|industrial data|transaction(?:al)? data|case stud(?:y|ies)',
'field':r'field (?:trials?|experiments?|tests?)|pilot (?:stud(?:y|ies)|implementations?|projects?)|deployed in|implemented in (?:a|an|the) (?:company|factory|plant|warehouse|firm)',
'review':r'systematic (?:literature )?reviews?|bibliometric\w*|literature reviews?|scoping reviews?'}
s=D.title.fillna('')+'. '+D.abstract.fillna('')
X=pd.DataFrame({k:s.str.contains(r'\b(?:'+p+r')\b',case=False) for k,p in patterns.items()})
tasks=list(patterns)[:5]
X['task']=X[tasks].any(axis=1)
X['method']=X[['learn','optim','multi']].any(axis=1)
X['pair']=X.task & X.method
X['both']=X.pair & X.benchmark & X.metric
X['ijpr']=X.index.isin(J.index)
X['unassigned']=I.after.eq(-1)
X['majority']=I.vote
X['primary']=I.primary
X['context']=X[['sim','empirical','field']].any(axis=1)
X.index.name='excel_row'
def summarise(x):
    y=x[x.pair]
    return [len(x),len(y),*y[['learn','optim','multi','benchmark','metric','both','sim','empirical','field']].sum().tolist(),int((~y.context).sum()),int((y.both&y.context).sum())]
A=X[X.primary]
sets={'All':A,'IJPR':A[A.ijpr],'Unassigned':A[A.unassigned],'Majority':X[X.majority],'Without review markers':A[~A.review],**{k:A[A[k]] for k in tasks}}
R=pd.DataFrame({k:summarise(v) for k,v in sets.items()},index='N pair ML Opt MC Compare Metric Joint Sim Case Field None JointContext'.split()).T
print(R.to_string())
print('auto crosscheck',pd.crosstab(I.bge[~I.border],I.e5[~I.border]).to_string())
print('referred',pd.crosstab(I.primary[I.border],X.pair[I.border]).to_string())
print('IJPR any field terms',A[A.ijpr].field.sum())
Y=I[I.primary & I.year.between(2021,2025)]
key=pd.read_csv('data/trends2025.csv',index_col=0).pp_year.idxmax()
def slope(y):
    return 100*np.polyfit(y.year,y.after.eq(key).astype(float),1)[0]
assert round(slope(Y),2)==2.03
L=pd.Series({str(t):slope(Y[Y.year!=t]) for t in range(2021,2026)},name='slope_pp')
print('omitted year',L.to_string())
# A blinded author worksheet stays private. An independent human decision is required.
ids=I[I.border].index.tolist()+I[~I.border].sample(n=100,random_state=2026).index.tolist()
W=D.loc[ids,['title','abstract']].sample(frac=1,random_state=2026).reset_index()
W.columns=['excel_row','title','abstract']
for k in ['AI_relevant','SCM_relevant','decision','reason']: W[k]=''
W.to_csv('PRIVATE_author_review.csv',index=False,encoding='utf-8-sig')
for f,x in [('decision_markers',X.astype(int)),('decision_counts',R),('omit_year',L)]:x.to_csv(f+'.csv')
with zipfile.ZipFile('derived_decisions.zip','w',8) as z:
    for f in ['decision_markers.csv','decision_counts.csv','omit_year.csv']:z.write(f)
print('Verified rows',len(X),'private worksheet',len(W))
