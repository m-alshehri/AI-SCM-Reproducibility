# Sensitivity to the transport vocabulary in archived row order.
from pathlib import Path
import pandas as pd,numpy as np,json
from scipy.stats import false_discovery_control
I=pd.read_csv('data/indicators.csv',index_col=0)
Z=pd.read_csv('revision/flags.csv',index_col=0).astype(bool)
narrow=pd.read_csv('restricted.csv',index_col=0).restricted.astype(bool)
assert I.index.equals(Z.index) and Z.index.equals(narrow.index)
assert (Z.Transport | ~narrow).all()
if Path('broad.jsonl').exists():
    D=pd.read_json('broad.jsonl',lines=True).set_index('row').loc[I.index]
    t=D.title.fillna('')+'. '+D.abstract.fillna('')
    r=json.loads(Path('data/design.json').read_text())['rules'][1]['Transport']
    match=lambda p:t.str.contains(r'\b(?:'+p+r')\b',case=False)
    assert (match(r)==Z.Transport).all()
    assert (match(r.removeprefix('logistics|'))==narrow).all()
T=['ML','DL','NN','RL','GenAI','Fuzzy','Agents']
F=['Procurement','Forecasting','Inventory','Production','Transport']
m=I.primary & (I.year<=2025)
G=pd.cut(I.year[m],[0,2020,2023,2025]).cat.codes.to_numpy()
blocks=[np.flatnonzero(G==i) for i in np.unique(G)]
rows=[]
for name,tflag in [('broad',Z.Transport),('restricted',narrow)]:
    z=Z.assign(Transport=tflag).loc[m]
    pair=z[T].any(axis=1)&z[F].any(axis=1)
    print(name,len(z),pair.sum(),(pair&z.explicit&z.target).sum())
    x=z[T].to_numpy(int)
    y=z[F].to_numpy(int)
    rng=np.random.default_rng(2026)
    sims=np.stack([sum(x[s].T@y[rng.permutation(s)] for s in blocks) for _ in range(4999)])
    o=x.T@y
    e=sims.mean(0)
    p=(1+(abs(sims-e)>=abs(o-e)).sum(0))/5000
    q=false_discovery_control(p.ravel()).reshape(p.shape)
    for i,k in enumerate(T):
        for j,h in enumerate(F):
            rows.append([name,k,h,o[i,j],e[i,j],o[i,j]/e[i,j],p[i,j],q[i,j]])
R=pd.DataFrame(rows,columns='definition tech task obs exp lift p q'.split())
pd.testing.assert_frame_equal(R,pd.read_csv('lift.csv'),check_dtype=False,atol=1e-10,rtol=1e-10)
print(R.query("tech=='ML' or q<.05").round(5))
V=pd.read_csv('revision/tests.csv').query("rule=='split'")
print(V.query("sample in ['both','lexical'] and tech in ['ML','DL','NN']"))
labels=pd.read_csv('revision/labels.csv',index_col=0).A42
selected=I.primary & I.year.between(2024,2025) & Z.GenAI
ref_id=pd.read_csv('revision/matches.csv').query('topic==0 and seed==42 and model=="A"').new.item()
gen=labels.loc[I.index[selected]]
assert (len(gen),gen.eq(ref_id).sum(),gen.lt(0).sum())==(39,16,6)
print('Percentage outside matched group:',100*gen.ne(ref_id).mean())
