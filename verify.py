"""Verification of archived estimates, with no access to publication text."""
# %% Read archived indicators and check screening decisions
from pathlib import Path
import numpy as np
import pandas as pd

P = Path('data')
a = pd.read_csv(P/'indicators.csv', index_col=0)
assert a.index.is_unique and len(a)==1077
for label, suffix in [('bge',''),('e5','_e5')]:
    assert a[label].equals((a['ai'+suffix]>0) & (a['scm'+suffix]>0))
majority = a[['primary','bge','e5']].sum(axis=1)>=2
assert majority.equals(a.vote) and majority.sum()==993
b = a.loc[a.primary]
assert len(b)==1010 and b.after.ge(0).sum()==816
print('Eligible, assigned, majority:',len(b),b.after.ge(0).sum(),majority.sum())

def bh(p):
    p = np.asarray(p).ravel()
    order = p.argsort()
    ranked = p[order]*len(p)/np.arange(1,len(p)+1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    return np.minimum(1, adjusted[np.argsort(order)])

# %% RQ1 and RQ2. Topic assignments, annual counts and period contrasts
names = pd.read_csv(P/'topic_names.csv',index_col=0).label
annual = pd.crosstab(b.year,b.after.astype(int))
saved = pd.read_csv(P/'annual.csv',index_col=0)
saved.columns=saved.columns.astype(int)
pd.testing.assert_frame_equal(annual,saved,check_names=False,check_dtype=False)
change = pd.read_csv(P/'complete_period_change.csv',index_col=0)
periods = []
for start,end in [(2021,2023),(2024,2025)]:
    counts=annual.loc[start:end].sum()
    periods.append(counts.loc[change.index]/counts.sum())
np.testing.assert_allclose((periods[1]-periods[0])*100,change.pp)
np.testing.assert_allclose(bh(change.p),change.q)
print('Adjusted period contrasts below .05:',names.loc[change.index[change.q<.05]].tolist())

# %% RQ2. Year permutation tests, first excluding and then including partial 2026
for end in [2025,2026]:
    w=b.loc[b.year.between(2021,end)]
    x=w.year.to_numpy(float)
    x=x-x.mean()
    # Separate column for abstentions, then drop it while keeping all rows.
    y=np.eye(17)[w.after.astype(int).to_numpy(),:16]
    rng=np.random.default_rng(2026)
    slope=x@y/(x@x)*100
    sim=np.stack([rng.permutation(x) for _ in range(9999)])@y/(x@x)*100
    p=(1+(abs(sim)>=abs(slope)-1e-10).sum(axis=0))/10000
    archive=pd.read_csv(P/f'trends{end}.csv')
    np.testing.assert_allclose(slope,archive.pp_year,atol=1e-10)
    np.testing.assert_allclose(bh(p),archive.q)
    print('Through',end,'significant topic IDs:',np.flatnonzero(bh(p)<.05))

# %% RQ3. Joint coverage of technique, function, level and outcome terms
tech,func,level,target=[b.filter(regex='^'+prefix+'_').any(axis=1) for prefix in 'TFLO']
joint=tech & func
assert [joint.sum(),(joint&target).sum(),(joint&level).sum(),(joint&target&level).sum()]==[207,80,10,3]
print('Technique and function / with target / with level / both:',207,80,10,3)

# %% RQ4. Preserve publication periods and shuffle whole function vectors
for label,subset in [('primary_pairs',b),('vote',a[majority]),('vote_to25',a[majority & (a.year<=2025)])]:
    techniques=subset.filter(regex='^T_')
    functions=subset.filter(regex='^F_')
    v=techniques.to_numpy(int)
    u=functions.to_numpy(int)
    g=pd.cut(subset.year,[0,2020,2023,2025,2026]).cat.codes.to_numpy()
    groups=[np.flatnonzero(g==i) for i in np.unique(g)]
    rng=np.random.default_rng(2026)
    def draw():
        return sum(v[s].T @ u[rng.permutation(s)] for s in groups)
    sims=np.stack([draw() for _ in range(4999)])
    obs=v.T@u
    exp=sims.mean(axis=0)
    p=(1+(abs(sims-exp)>=abs(obs-exp)).sum(axis=0))/5000
    result=pd.read_csv(P/(label+'.csv'),index_col=[0,1])
    expected_index=pd.MultiIndex.from_product([techniques.columns.str[2:],functions.columns.str[2:]])
    assert expected_index.equals(result.index)
    np.testing.assert_array_equal(obs.ravel(),result.iloc[:,0])
    np.testing.assert_allclose(exp.ravel(),result.iloc[:,1])
    np.testing.assert_allclose(bh(p),result.q)
    print(label,len(subset),'records, verified',len(result),'pairs')
print('All verification checks passed.')

# Descriptive sensitivity of the fixed topic to removing one year
from pathlib import Path
import pandas as pd
import numpy as np
rev_dir=Path('data')
rev_I=pd.read_csv(rev_dir/'indicators.csv')
rev_Y=rev_I[rev_I.primary & rev_I.year.between(2021,2025)]
rev_L=pd.read_csv(rev_dir/'omit_year.csv',index_col=0)
for year, expected in rev_L.slope_pp.items():
    y=rev_Y[rev_Y.year!=year]
    assert np.isclose(100*np.polyfit(y.year,y.after.eq(7).astype(float),1)[0],expected)
rev_R=pd.read_csv(rev_dir/'decision_counts.csv',index_col=0)
assert (rev_R.N >= rev_R.pair).all() and (rev_R.pair >= rev_R.Joint).all()
assert (rev_R.Joint >= rev_R.JointContext).all()
assert rev_R.loc['All',['N','pair','Joint','JointContext']].tolist()==[1010,272,41,22]
print(rev_L.to_string())
print(rev_R.to_string())
