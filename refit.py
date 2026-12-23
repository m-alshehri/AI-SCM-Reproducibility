"""Optional private rerun for the exact licensed export. Run prepare.py first.
Keep inputs, model outputs and logs private. Stage numbers follow the original notebook.
The primary 85-case assessment is replayed using frozen decisions, not independently adjudicated here.
"""
from pathlib import Path
import hashlib
if hashlib.sha256(Path('WOS.xls').read_bytes()).hexdigest() != '0cd2c5bbd10271c2d3276543f9bce4ec8481ae41fdc7286eeb038e29eead7fda':
    raise ValueError('Wrong source file for row-specific decisions')
# %% Stage 0
import pandas as pd, numpy as np, torch
D=pd.read_json('broad.jsonl',lines=True).set_index('row')
Q=D.query("status=='scope_check'")
assert len(Q)==85 and len(D)==1077
print(Q.index.tolist())
from sentence_transformers import SentenceTransformer
torch.set_num_threads(2)
encoder=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
print('Encoder ready',encoder.max_seq_length)

# %% Stage 1
# Encode complete titles and abstracts only. Average overlapping chunks by new token count.
from sklearn.preprocessing import normalize
from pathlib import Path
import json, hashlib
print('Source SHA256',hashlib.sha256(Path('broad.jsonl').read_bytes()).hexdigest())
tok=encoder.tokenizer
chunks=[]; owners=[]; weights=[]
for row,text in D.text.items():
    ids=tok.encode(text,add_special_tokens=False,truncation=False)
    for p in range(0,len(ids),190):
        chunks.append(tok.decode(ids[max(0,p-24):p+190],skip_special_tokens=True));owners.append(row);weights.append(min(190,len(ids)-p))
V=encoder.encode(chunks,batch_size=16,normalize_embeddings=True,show_progress_bar=False)
X=pd.DataFrame(normalize(pd.DataFrame(V*np.array(weights)[:,None],index=owners).groupby(level=0).sum().loc[D.index]),index=D.index)
# Positive and contrasting anchors for semantic triage. Final decisions follow review of text.
anchors=['Artificial intelligence, machine learning or intelligent decision support models','General technology, management or digitalization without a specific AI method','Supply chain management, procurement, logistics, manufacturing operations, inventory and demand forecasting','Unrelated social or physical science and general business strategy']
S=X.loc[Q.index].values@encoder.encode(anchors,normalize_embeddings=True).T
scores=pd.DataFrame({'AI_margin':S[:,0]-S[:,1],'SCM_margin':S[:,2]-S[:,3]},index=Q.index)
print(X.shape,len(chunks))

# %% Stage 3
# Check actual chunk lengths, then retrieve evidence on the dimension missed by the original lexical filter.
import re
print('Longest encoded chunk',max(len(tok.encode(z)) for z in chunks))
assert max(len(tok.encode(z)) for z in chunks)<=encoder.max_seq_length

# %% Stage 4
# Score every sentence on missing dimension; retain excerpts in screening audit for traceability.
parts={i:re.split(r'(?<=[.!?]) +',r.text) for i,r in Q.iterrows()}
sentences=[s for ss in parts.values() for s in ss]; labels=np.repeat(Q.index,[len(ss) for ss in parts.values()])
Y=encoder.encode(sentences,normalize_embeddings=True,show_progress_bar=False)@encoder.encode(anchors,normalize_embeddings=True).T
best={}
for i,r in Q.iterrows():
    d=0 if 'check_AI' in r['flags'] else 2
    ix=np.where(labels==i)[0]; j=ix[Y[ix,d].argmax()];best[i]=sentences[j]

# %% Stage 5
# Fit one common topic space across all publication years. Exclude year from embeddings.
from bertopic import BERTopic
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
import importlib.metadata as md
print({k:md.version(k) for k in ['bertopic','umap-learn','hdbscan','sentence-transformers']})
stop=sorted(ENGLISH_STOP_WORDS.union('supply chain chains artificial intelligence ai scm management study paper research results using based findings approach proposed studies analysis new use used'.split()))
def fit_topics(seed):
    m=BERTopic(umap_model=UMAP(n_neighbors=15,n_components=5,min_dist=0.,metric='cosine',random_state=seed),hdbscan_model=HDBSCAN(min_cluster_size=15,min_samples=5,metric='euclidean',prediction_data=True),vectorizer_model=CountVectorizer(stop_words=stop,ngram_range=(1,2),min_df=1),verbose=False)
    t,p=m.fit_transform(A.text.tolist(),embeddings=X.loc[A.index].values.astype('float32'))
    return m,t,p

# %% Stage 11
# AI-assisted title/abstract screening of 85 lexical misses (no independent human validation).
# Require an identifiable AI approach tied to supply chain or production planning, logistics or returns.
# General digitalisation, generic optimisation or passing mentions are insufficient.
keep={452:'Agent simulation in logistics',457:'Fuzzy cognitive maps for SCM',499:'AI and retail return policy',501:'AI in sales and operations planning',552:'ML scenario selection for supply resilience',572:'Clustering and demand forecasting for inventory',589:'Knowledge-based resource planning in manufacturing',608:'Software agents in SCM',665:'Agent systems for e-procurement',669:'Genetic programming for demand and inventory control',726:'Multiagent supply chain dynamics',755:'LightGBM for demand forecasting',820:'ML and production flow from materials to delivery',825:'Artificial bee colony for cold chain logistics',854:'Swarm optimisation of supply network design',889:'AIoT alignment with SC processes',956:'Voting classifier for supply chain risk',1087:'Causal Bayesian network for supply chains'}
other={204:'Digital assets using SCM as analogy',739:'SCM one of several possible e-commerce uses',823:'Generic heuristics; specific AI method unclear',846:'Intelligent platform; AI mechanism unclear',1082:'Bundling and pricing only',1104:'LED identification; no demonstrated supply chain task',961:'Food production broadly, no clear SCM decision',957:'Organisational learning does not establish machine learning',953:'Distribution agents do not establish software agents'}
assert set(keep)<=set(Q.index)
screen=Q[['id','title','flags']].join(scores);screen['evidence_candidate']=pd.Series(best)
screen['include']=screen.index.isin(keep)
screen['reason']=[keep.get(i,other.get(i,'Insufficient specific AI evidence' if 'check_AI' in r['flags'] else 'Insufficient SCM task evidence')) for i,r in Q.iterrows()]
A=D.loc[(D.status=='candidate')|D.index.isin(keep)].copy()
assert len(A)==992+len(keep)
print('Rescued',len(keep),'held out',len(Q)-len(keep),'model input',len(A))
print(screen[['include','reason']].to_string())

# %% Stage 12
model,A['topic'],A['strength']=fit_topics(42)
for k,n in A.topic.value_counts().sort_index().items():print(k,n,', '.join(w for w,_ in model.get_topic(k)[:7]))

# %% Stage 13
# Outliers remain in denominators. 2026 is incomplete (22 December export).
counts=pd.crosstab(A.year,A.topic); shares=counts.div(counts.sum(axis=1),axis=0)*100
period=pd.cut(A.year,[0,2020,2023,2025,2026],labels=['Through 2020','2021-23','2024-25','2026 partial'])
P=pd.crosstab(period,A.topic); H=P.div(P.sum(axis=1),axis=0)*100
print('Annual volume',counts.sum(axis=1).to_dict());print('Period sizes',P.sum(axis=1).tolist())
print(H.T.round(1).to_string())
print('Annual counts');print(counts.loc[2020:].to_string())

out=Path('WoS_results');out.mkdir(exist_ok=True)

# %% Stage 15
# Sensitivity to the 18 additional decisions with topic assignments held fixed; independent seed refit below.
from sklearn.metrics import adjusted_rand_score
base=A[A.status=='candidate']; B=pd.crosstab(period.loc[base.index],base.topic,normalize='index')*100
print('Max period-share shift (pp), fixed model',round((H-B.reindex_like(H).fillna(0)).abs().max().max(),2))
print('Year | % of all eligible records'); print(shares.loc[2020:].round(1).to_string())
print('Non-empty years',len(counts),'assigned',sum(A.topic!=-1))
assert counts.values.sum()==len(A)==P.values.sum() and np.allclose(shares.sum(axis=1),100)
for seed in [17,73]:
    _,t,_=fit_topics(seed);print('Seed',seed,'topics',len(set(t)-{-1}),'unassigned',t.count(-1),'ARI vs 42 incl. outliers',round(adjusted_rand_score(A.topic,t),3))

# %% Stage 18
# 2. Replicated BERTopic comparison on the same 1,010 records. No year or citation features.
from itertools import combinations
from sklearn.metrics import silhouette_score
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_distances
E=X.loc[A.index].values.astype('float32'); docs=A.text.tolist(); original=A.topic.to_numpy().copy()
assert E.shape==(1010,384) and (original==-1).sum()==295
seeds=[42,17,73,101,131,167,193,211,239,263,293,317]
# Cache independent reduced spaces. First 6 for selection, final 6 for replication.
def reduce(seed,nn):
    return UMAP(n_neighbors=nn,n_components=5,min_dist=0.,metric='cosine',random_state=seed,n_jobs=1).fit_transform(E)
spaces={}
for nn in [15,30,50]:
    for seed in seeds: spaces[nn,seed]=reduce(seed,nn)
    print('Finished',nn,flush=True)

# %% Stage 19
# Topic evaluation in original embedding space plus document co-occurrence of keywords.
from bertopic.vectorizers import ClassTfidfTransformer
from scipy.sparse import csr_matrix
cv=CountVectorizer(stop_words=stop,min_df=5,token_pattern=r'(?u)\b[a-z][a-z]+\b')
W=cv.fit_transform(docs); voc=cv.get_feature_names_out(); binary=W.sign(); dfreq=np.asarray(binary.sum(axis=0)).ravel(); N=len(A)
Dist=cosine_distances(E);np.fill_diagonal(Dist,0)
def terms(y):
    keys,inv=np.unique(y,return_inverse=True)
    mat=csr_matrix((np.ones(N,dtype=int),(inv,np.arange(N))),shape=(len(keys),N))@W
    weights=ClassTfidfTransformer().fit_transform(mat).toarray()
    return {k:v.argsort()[::-1][:10] for k,v in zip(keys,weights) if k!=-1}
def evaluate(y):
    ok=y>=0; top=terms(y); ids=np.array(list(top.values())); u,ix=np.unique(ids,return_inverse=True);ix=ix.reshape(ids.shape)
    Z=binary[:,u];co=(Z.T@Z).toarray();a,b=np.triu_indices(10,1);joint=co[ix[:,a],ix[:,b]]/N
    prod=dfreq[ids[:,a]]*dfreq[ids[:,b]]/N**2
    npmi=np.where(joint>0,np.log(np.maximum(joint,1e-20)/prod)/(-np.log(np.maximum(joint,1e-20))),-1)
    return dict(k=len(top),noise=100*(1-ok.mean()),largest=100*np.bincount(y[ok]).max()/N,sil=silhouette_score(Dist[ok][:,ok],y[ok],metric='precomputed'),npmi=npmi.mean(),div=len(u)/ids.size)
def ari(ys):return np.mean([adjusted_rand_score(a,b) for a,b in combinations(ys,2)])
def cluster(c,s):
    nn,m,h=c
    return HDBSCAN(min_cluster_size=m,min_samples=h,metric='euclidean').fit_predict(spaces[nn,s])
base=(15,15,5); configs=[(nn,m,h) for nn in [15,30,50] for m in [15,22] for h in [2,3,5]]
def bench(c,ss):
    ys=[cluster(c,s) for s in ss]; z=pd.DataFrame([evaluate(y) for y in ys]).mean().to_dict();z['ari']=ari(ys);return z
print('Baseline reproduction',adjusted_rand_score(original,cluster(base,42)))
grid=pd.DataFrame([{**dict(zip(['nn','size','samples'],c)),**bench(c,seeds[:6])} for c in configs]);print(grid.round(4).to_string(index=False))

# %% Stage 20
# Alternative BERTopic backend: cluster normalized full vectors, retain an ambiguity class.
# Restrict native BLAS threads for a small CPU VM.
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from sklearn.metrics import silhouette_samples
from functools import lru_cache
@lru_cache(None)
def direct(k,s):
    with threadpool_limits(limits=1):
        km=KMeans(n_clusters=k,n_init=12,random_state=s).fit(E)
    y=km.labels_.copy(); val=silhouette_samples(Dist,y,metric='precomputed'); y[val<=0]=-1
    return y
def test_family(fn,ss):
    ys=[fn(s) for s in ss]; z=pd.DataFrame([evaluate(y) for y in ys]).mean().to_dict();z['ari']=ari(ys);return z
alt=pd.DataFrame([test_family(lambda s:direct(k,s),seeds[:6]) for k in [12,14,16,18,20]])
print(alt.round(4).to_string(index=False))

# %% Stage 21
# Conservative non-exclusive lexical indicators. Missing means no listed expression, not absence of practice.
tech={'Machine learning':r'machine[ -]learning|ML','Deep learning':r'deep[ -]learning|neural networks?|LSTM|CNNs?', 'Reinforcement learning':r'reinforcement[ -]learning|Q[ -]learning','Generative AI':r'generative (?:AI|artificial intelligence)|gen[ -]?AI|large language models?|LLMs?|ChatGPT','Fuzzy systems':r'fuzzy','Agents':r'multi[ -]?agent|agent[ -]based|software agents?|intelligent agents?'}
func={'Procurement':r'procurement|sourcing|supplier (?:selection|evaluation|assessment|ranking)','Forecasting':r'(?:demand|sales) (?:forecast\w*|prediction)|forecast\w* (?:of )?(?:demand|sales)','Inventory':r'inventor(?:y|ies)|replenish\w*|safety stock|stockouts?','Production':r'production (?:scheduling|planning|control)|job[ -]shop|lot[ -]sizing|scheduling','Transport':r'logistics|transportation|freight|vehicle routing|last[ -]mile|shipment\w*'}
levels={l:l+r'[ -](?:decision\w*|planning|level|choices?)' for l in ['strategic','tactical','operational']}
def matches(d):return pd.DataFrame({k:A.text.str.contains(r'\b(?:'+v+r')\b',case=False,regex=True).astype(int) for k,v in d.items()})
T,F,L=map(matches,[tech,func,levels]);print('Coverage',*[int(z.any(axis=1).sum()) for z in [T,F,L]],'all',int((T.any(axis=1)&F.any(axis=1)&L.any(axis=1)).sum()))
print(T.T.dot(F).to_string());print(L.sum().to_dict())
import scipy.stats as st
from statsmodels.stats.multitest import multipletests
# Null model: permute function vectors within periods; preserve co-label structure and period margins.
groups=[np.where(period==p)[0] for p in period.cat.categories];R=np.random.default_rng(2026)
def random_table():return sum(T.values[g].T@F.values[R.permutation(g)] for g in groups)
sim=np.stack([random_table() for _ in range(4999)])
obs=T.values.T@F.values;exp=sim.mean(axis=0);pv=(1+(abs(sim-exp)>=abs(obs-exp)).sum(axis=0))/5000
pairs=pd.DataFrame({'observed':obs.flatten(),'expected':exp.flatten(),'p':pv.flatten(),'q':multipletests(pv.flatten(),method='fdr_bh')[1]},index=pd.MultiIndex.from_product([T.columns,F.columns]))
print(pairs.query('q<0.05').round(3).to_string());print('sparse expectation',sum(pairs.expected<5))
labelled=pd.concat([T,F,L],axis=1);labelled.to_csv(out/'lexical_labels.csv');pairs.to_csv(out/'co_mentions.csv');pd.Series({**tech,**func,**levels}).to_csv(out/'patterns.csv')
print(T.groupby(period,observed=True).sum().to_string());print(F.groupby(period,observed=True).sum().to_string())

# %% Stage 22
# Predefine balanced ranking before examining replication seeds; co-primary goals: lower abstention, higher ARI & NPMI.
variants={str(c):(lambda s,c=c:cluster(c,s)) for c in configs}
variants.update({'K'+str(k):(lambda s,k=k:direct(k,s)) for k in [12,14,16,18,20]})
combined=pd.concat([grid.drop(columns=['nn','size','samples']),alt],ignore_index=True);combined.index=list(variants)
metrics=['ari','npmi','noise','div','sil']; rank=combined[metrics].copy();rank.noise=-rank.noise
combined['score']=rank.rank(pct=True).dot([.35,.25,.25,.10,.05]);bkey=str(base);b0=combined.loc[bkey]
short=combined.query('ari>@b0.ari and npmi>@b0.npmi and noise<@b0.noise and largest<=35').sort_values('score',ascending=False)
print('Improving candidates');print(short.round(4).to_string())
if len(short):
    choice=short.index[0];print('Selected',choice)
    replication=pd.DataFrame({c:test_family(variants[c],seeds[6:]) for c in [bkey,choice]}).T
    print('Replication');print(replication.round(4).to_string())
combined.to_csv(out/'tuning.csv')

# %% Stage 23
# No first-stage model met all gates. Exploratory extension: blend document cosine and repeated density co-assignment.
# Within each seed, combine nine HDBSCAN partitions. Noise never counts as agreement.
from scipy.cluster.hierarchy import linkage,cut_tree
from scipy.spatial.distance import squareform
@lru_cache(None)
def consensus(s):
    co=np.zeros((N,N),dtype='float32')
    for nn in (15,30,50):
        for h in (2,3,5):
            v=cluster((nn,15,h),s);co+=((v[:,None]==v)&(v[:,None]>=0))
    co/=9;np.fill_diagonal(co,1);return co
@lru_cache(None)
def hierarchy(s,w):
    dis=w*(1-consensus(s))+(1-w)*Dist
    return linkage(squareform(np.sqrt(2*np.maximum(dis,0)),checks=False),method='ward')
@lru_cache(None)
def blend(s,k,w):
    z=cut_tree(hierarchy(s,w),n_clusters=k).ravel();strength=np.zeros(N)
    for j in range(k):
        ids=np.where(z==j)[0];strength[ids]=(consensus(s)[np.ix_(ids,ids)].sum(axis=1)-1)/max(len(ids)-1,1)
    z[strength<.10]=-1
    return z
extra={f'W{w}K{k}':(lambda s,k=k,w=w:blend(s,k,w)) for w in [.05,.15,.30] for k in [12,16,20]}
variants.update(extra)
more=pd.DataFrame({c:test_family(fn,seeds[:6]) for c,fn in extra.items()}).T
print(more.round(4).to_string())

# %% Stage 24
# Threshold sensitivity at fixed resolution (16) and blend (.15); remove residual groups below ten texts.
def gated(s,th):
    z=cut_tree(hierarchy(s,.15),n_clusters=16).ravel()
    for j in range(16):
        ids=np.where(z==j)[0];avg=(consensus(s)[np.ix_(ids,ids)].sum(axis=1)-1)/max(len(ids)-1,1)
        z[ids[avg<th]]=-1
        if sum(z==j)<10:z[z==j]=-1
    return z
thresholds={str(th)+'gate':(lambda s,th=th:gated(s,th)) for th in [.025,.05,.075,.10]}
variants.update(thresholds)
limits=pd.DataFrame({c:test_family(fn,seeds[:6]) for c,fn in thresholds.items()}).T
print(limits.round(4).to_string())
combined=pd.concat([combined.iloc[:23].drop(columns='score'),more,limits])
metrics=['ari','npmi','noise','div','sil']; rank=combined[metrics].copy();rank.noise=-rank.noise
combined['score']=rank.rank(pct=True).dot([.35,.25,.25,.10,.05]);bkey=str(base);b0=combined.loc[bkey]
short=combined.query('ari>@b0.ari and npmi>@b0.npmi and noise<@b0.noise and largest<=35').sort_values('score',ascending=False)
print('Improving candidates');print(short.round(4).to_string())
if len(short):
    choice=short.index[0];print('Selected',choice)
    replication=pd.DataFrame({c:test_family(variants[c],seeds[6:]) for c in [bkey,choice]}).T
    print('Replication');print(replication.round(4).to_string())
combined.to_csv(out/'tuning_all.csv')

# %% Stage 25
# Use seed 42 for the displayed partition, as in the original notebook. Independent reruns are reported separately.
Ynew=variants[choice](42).copy()
from bertopic.dimensionality import BaseDimensionalityReduction
from bertopic.cluster import BaseCluster
# BERTopic uses supplied cluster labels without a second projection or refit.
tuned=BERTopic(umap_model=BaseDimensionalityReduction(),hdbscan_model=BaseCluster(),vectorizer_model=CountVectorizer(stop_words=stop,min_df=1,ngram_range=(1,2)))
yfinal,_=tuned.fit_transform(docs,embeddings=E,y=Ynew)
yfinal=np.array(yfinal);assert adjusted_rand_score(yfinal,Ynew)>.99999 and (yfinal==-1).sum()==(Ynew==-1).sum()
print('Seed 42: baseline vs revised');print(pd.DataFrame([evaluate(original),evaluate(yfinal)]).round(4).to_string())
res=A[['id','doi','year','doc_type','title','status']].copy();res['before']=original;res['after']=yfinal
C=pd.crosstab(period,res.after);K=C.div(C.sum(axis=1),axis=0)*100
annual_n=pd.crosstab(A.year,res.after);annual_s=annual_n.div(annual_n.sum(axis=1),axis=0)*100
assert C.values.sum()==1010==annual_n.values.sum()
for k in sorted(set(yfinal)):
    print('%d/%d'%(k,sum(yfinal==k)),', '.join(x for x,w in tuned.get_topic(k)[:6]),'|',*C[k].tolist())
print('Unassigned both, recovered, new abstentions',sum((original<0)&(yfinal<0)),sum((original<0)&(yfinal>=0)),sum((original>=0)&(yfinal<0)))
print('Annual counts');print(annual_n.loc[2021:].to_string())
print('Cross-tabs before/after');print(pd.crosstab(res.before,res.after).to_string())

# %% Stage 26
# Weighted winner improves mean metrics but reduces coverage on seed 42. Explore a coverage-oriented operating point.
# Require >=80% average coverage in development, positive coherence and ARI gains vs baseline. Report every threshold.
winner=choice; weighted_labels=yfinal.copy();weighted_rob=replication.copy()
coverage_candidates=short.query('noise<=20')
print(coverage_candidates.index.tolist());choice=coverage_candidates.index[0]
valid=pd.DataFrame({key:test_family(variants[key],seeds[6:]) for key in [bkey,winner,*thresholds]}).T
print(valid.round(4).to_string());print('Exploratory coverage choice',choice)
valid.to_csv(out/'replication.csv')

# %% Stage 27
# Use seed 42 for the displayed partition, as in the original notebook. Independent reruns are reported separately.
Ynew=variants[choice](42).copy()
from bertopic.dimensionality import BaseDimensionalityReduction
from bertopic.cluster import BaseCluster
# BERTopic uses supplied cluster labels without a second projection or refit.
tuned=BERTopic(umap_model=BaseDimensionalityReduction(),hdbscan_model=BaseCluster(),vectorizer_model=CountVectorizer(stop_words=stop,min_df=1,ngram_range=(1,2)))
yfinal,_=tuned.fit_transform(docs,embeddings=E,y=Ynew)
yfinal=np.array(yfinal);assert adjusted_rand_score(yfinal,Ynew)>.99999 and (yfinal==-1).sum()==(Ynew==-1).sum()
print('Seed 42: baseline vs revised');print(pd.DataFrame([evaluate(original),evaluate(yfinal)]).round(4).to_string())
res=A[['id','doi','year','doc_type','title','status']].copy();res['before']=original;res['after']=yfinal
C=pd.crosstab(period,res.after);K=C.div(C.sum(axis=1),axis=0)*100
annual_n=pd.crosstab(A.year,res.after);annual_s=annual_n.div(annual_n.sum(axis=1),axis=0)*100
assert C.values.sum()==1010==annual_n.values.sum()
for k in sorted(set(yfinal)):
    print('%d/%d'%(k,sum(yfinal==k)),', '.join(x for x,w in tuned.get_topic(k)[:6]),'|',*C[k].tolist())
print('Unassigned both, recovered, new abstentions',sum((original<0)&(yfinal<0)),sum((original<0)&(yfinal>=0)),sum((original>=0)&(yfinal<0)))
print('Annual counts');print(annual_n.loc[2021:].to_string())
print('Cross-tabs before/after');print(pd.crosstab(res.before,res.after).to_string())

# %% Stage 28
# Evaluate matched topics across replication seeds; a missing match scores zero Jaccard.
from scipy.optimize import linear_sum_assignment
keys=sorted(set(yfinal)-{-1})
def match_topics(ref,y):
    left=sorted(set(ref)-{-1});right=sorted(set(y)-{-1})
    J=np.array([[((ref==a)&(y==b)).sum()/((ref==a)|(y==b)).sum() for b in right] for a in left]);ii,jj=linear_sum_assignment(-J)
    return {left[i]:(right[j],J[i,j]) for i,j in zip(ii,jj)}
def delta(y,k,mask=None):
    if mask is None:mask=np.ones(N,dtype=bool)
    return 100*((y[mask&(A.year.between(2024,2025).values)]==k).mean()-(y[mask&(A.year.between(2021,2023).values)]==k).mean())
checks=[]
for s in seeds[6:]:
    y=variants[choice](s);mapping=match_topics(yfinal,y)
    for k in keys:
        j,simj=mapping.get(k,(-2,0));checks.append([s,k,simj,delta(y,j) if simj else np.nan])
reps=pd.DataFrame(checks,columns=['seed','topic','J','change']);reps.to_csv(out/'topic_replications.csv',index=False)
rob=reps.groupby('topic').agg(meanJ=('J','mean'),matched=('change','count'),lo=('change','min'),hi=('change','max'))
rob['change']=[delta(yfinal,k) for k in keys];rob['without_reviews']=[delta(yfinal,k,~A.doc_type.str.contains('Review').values) for k in keys];rob['without_18']=[delta(yfinal,k,(A.status=='candidate').values) for k in keys]
print(rob.round(2).to_string());print('Record types',A.doc_type.value_counts().to_dict())
print('Decision coverage',L.sum().to_dict());print('Any technique and any function',int((T.any(axis=1)&F.any(axis=1)).sum()))
rob.to_csv(out/'stability_by_topic.csv')

# %% Stage 29
# Check changes between complete periods. Fisher tests are conditional descriptions of the export.
from scipy.stats import fisher_exact
from statsmodels.stats.proportion import confint_proportions_2indep
p1=A.year.between(2021,2023);p2=A.year.between(2024,2025);review=A.doc_type.str.contains('Review')
rows=[]
for k in keys:
    a,b=C[k].iloc[1:3].tolist();lo,hi=confint_proportions_2indep(b,405,a,195,method='newcomb',compare='diff')
    rows.append((k,a,b,100*(b/405-a/195),100*lo,100*hi,fisher_exact([[a,195-a],[b,405-b]]).pvalue))
change=pd.DataFrame(rows,columns=['topic','n1','n2','pp','lower','upper','p']).set_index('topic');change['q']=multipletests(change.p,method='fdr_bh')[1];print(change.round(4).to_string())
print('Industry 4.0 (topic/all), GenAI mentions, GenAI inside topic zero, review mix')
for group in [p1,p2,A.year.eq(2026)]:
    print([(sum(group&sel&(yfinal==3)),sum(group&sel)) for sel in [review,~review]],int(T.loc[group,'Generative AI'].sum()),int(T.loc[group&(yfinal==0),'Generative AI'].sum()),int(sum(group&(yfinal==0))))
print('Significant pairs');print(pairs.query('q<0.05').to_string());print('Projection overlap when both assigned')
for key in [bkey,choice]:
    ys=[variants[key](s) for s in seeds[6:]];ar=[];sz=[]
    for left,right in combinations(ys,2):
        common=(left>=0)&(right>=0);ar.append(adjusted_rand_score(left[common],right[common]));sz.append(sum(common))
    print(key,round(np.mean(ar),3),round(np.mean(sz),1))
change.to_csv(out/'complete_period_change.csv')

# %% Stage 30
# Matched-denominator sensitivity; exclusions change composition only, no re-fit.
print('Same common core across algorithms for each seed pair')
core=[]
for s,t in combinations(seeds[6:],2):
    q=[variants[key](u) for key in [bkey,choice] for u in [s,t]];mask=np.all(np.array(q)>=0,axis=0)
    core.append([sum(mask),adjusted_rand_score(q[0][mask],q[1][mask]),adjusted_rand_score(q[2][mask],q[3][mask])])
print('N, before and after',np.mean(core,axis=0))
print('GenAI exact label counts over years',T.groupby(A.year).sum()['Generative AI'].tail(7).to_dict())
print('Frequencies',T.sum().to_dict(),F.sum().to_dict())
print('Sustainability coarser grouping vs green')
for kk in [[7],[8],[7,8],[3]]:
    print(kk,[(int(sum(m&np.isin(yfinal,kk))),int(sum(m))) for m in [p1,p2,p1&~review,p2&~review]])
# Redo the primary permutation comparisons with calendar-year strata and no reviews.
def paircheck(mask,by):
    v=T.values[mask];u=F.values[mask];g=by[mask];sets=[np.where(g==p)[0] for p in np.unique(g)];rng=np.random.default_rng(2026)
    perms=np.stack([v.T@u[np.concatenate([rng.permutation(s) for s in sets])[np.argsort(np.concatenate(sets))]] for _ in range(4999)])
    o=v.T@u; e=perms.mean(axis=0);p=(1+(abs(perms-e)>=abs(o-e)).sum(axis=0))/5000
    return pd.DataFrame({'obs':o.ravel(),'exp':e.ravel(),'q':multipletests(p.ravel(),method='fdr_bh')[1]},index=pairs.index)
for label,mask,g in [('year',np.ones(N,dtype=bool),A.year.values),('nonreview',~review.values,period.cat.codes.values)]:
    z=paircheck(mask,g);print(label,z.loc[pairs.q<.05].round(4).to_string());z.to_csv(out/(label+'_pairs.csv'))
print('Unassigned by year',annual_s[-1].tail(6).round(2).to_dict());print('Year 2005 missing?',2005 not in annual_n.index)

# %% Stage 31
import matplotlib.pyplot as plt, seaborn as sns

names2={-1:'Unassigned',0:'Adoption and generative AI',1:'Food and agriculture',2:'Forecasting and inventory',3:'Industry 4.0 and digitalization',4:'Logistics and supplier evaluation',5:'Blockchain and traceability',6:'Implementation and integration',7:'Sustainability, energy and carbon',8:'Green supply chain performance',9:'Optimization and reinforcement learning',10:'Resilience and capabilities',11:'Industrial data and manufacturing',12:'Healthcare and pharmaceuticals',13:'IoT and RFID',14:'Multi-agent systems',15:'Manufacturer-retailer strategies'}
assert C.sum(axis=0).tolist()==[194,95,88,83,79,66,63,58,48,47,36,33,31,29,25,18,17], 'Refresh labels after refitting'
plt.close("all")
res['label']=res.after.map(names2);res['weighted_winner_raw_id']=weighted_labels
for tag,tab in [('period_counts',C),('period_percent',K),('annual_counts',annual_n),('annual_percent',annual_s)]:tab.rename(columns=names2).to_csv(out/('revised_'+tag+'.csv'))
profile=pd.DataFrame([dict(topic=k,name=names2[k],n=int(C[k].sum()),terms=', '.join(w for w,v in tuned.get_topic(k)),**({} if k<0 else rob.loc[k].to_dict())) for k in names2]);profile.to_csv(out/'revised_topics.csv',index=False)
print(C.to_string());print(annual_n.to_csv())
for metric,data in [('reference',pd.DataFrame({key:evaluate(variants[key](42)) for key in [bkey,winner,choice]}).T),('replication',valid)]:data.to_csv(out/(metric+'_metrics.csv'))
fig2,ax=plt.subplots(figsize=(10,7));sns.heatmap(annual_s.loc[2021:].T.rename(index=names2),annot=True,fmt='.1f',cmap='YlGnBu',ax=ax,cbar_kws={'label':'Percent of all annual records'});ax.set_xticklabels(['2021','2022','2023','2024','2025','2026*']);ax.set_title('Revised research themes | *incomplete export year');ax.set_ylabel('');plt.tight_layout();fig2.savefig(out/'revised_heatmap.png',dpi=190,bbox_inches='tight');plt.show()
f3,ax=plt.subplots(figsize=(9,6));d=change.sort_values('pp');ax.errorbar(d.pp.to_numpy(),np.arange(len(d)),xerr=np.vstack([(d.pp-d.lower).to_numpy(),(d.upper-d.pp).to_numpy()]),fmt='o',color='#12605e',capsize=3);ax.axvline(0,color='gray',ls=':');ax.set_yticks(range(len(d)),[names2[k] for k in d.index]);ax.set_xlabel('Percentage point change | 2024â25 minus 2021â23');ax.set_title('Conditional 95% intervals, before multiplicity adjustment');plt.tight_layout();f3.savefig(out/'changes.png',dpi=190,bbox_inches='tight');plt.show()

# %% Stage 33
raw=pd.read_excel('WOS.xls',engine='xlrd');raw.index+=2

# %% Stage 39
# Reviewer audit: verify original labels, denominators and source linkage before sensitivity analysis.
print('workspace', [x for x in ['A','T','F','raw','res','yfinal','period','paircheck','out'] if x in globals()])
assert len(A)==1010 and (res.after.values==yfinal).all() and A.index.equals(T.index) and A.index.equals(F.index)
print('Verified rows',len(A),'IJPR records',int(raw.loc[A.index,'Source Title'].str.upper().eq('INTERNATIONAL JOURNAL OF PRODUCTION RESEARCH').sum()))

# %% Stage 40
# Post hoc scope / publication-mix sensitivity. Fixed labels, no imputation or re-fitting.
ijpr=raw.loc[A.index,'Source Title'].str.upper().eq('INTERNATIONAL JOURNAL OF PRODUCTION RESEARCH')

strictAI=A.text.str.contains(r'\b(?:artificial intelligence|AI|machine[ -]learning|deep[ -]learning|reinforcement[ -]learning|neural networks?|generative AI|ChatGPT|large language models?|GenAI)\b',case=False)
strictSC=A.text.str.contains(r'\b(?:supply[ -]chains?|SCM|GSCM)\b',case=False)
strict=strictAI & strictSC
recent=A.year.between(2021,2025)
article=A.doc_type.isin(['Article','Article; Early Access'])
checksets={'All':A.year.notna(),'Explicit AI and SCM':strict,'Articles only':article,'Not review':~review,'Assigned':res.after.ge(0),'Only original 992':A.status.eq('candidate')}
rows_audit=[]
for name,mask in checksets.items():
    for k in [7,3,2,10]:
        a,b=[int((mask&m).sum()) for m in (p1,p2)];x,y=[int((mask&m&res.after.eq(k)).sum()) for m in (p1,p2)]
        rows_audit.append([name,int(mask.sum()),k,a,b,x,y,100*(y/b-x/a)])
sa=pd.DataFrame(rows_audit,columns=['mask','all_years','topic','N1','N2','n1','n2','pp']);print(sa.query('topic==7 or topic==3').round(2).to_string(index=False));sa.to_csv(out/'review_scope.csv',index=False)

# %% Stage 41
# Recheck all 30 contrasts without 2026, and without early sparse years. Full multiplicity control within each family.
for title,subset in [('to2025',A.year.le(2025)),('2021to2025',recent),('explicit',strict),('article',article)]:
    sens=paircheck(subset.values,period.cat.codes.values);sens.to_csv(out/('audit_'+title+'.csv'))
    print(title,int(subset.sum()),'significant',int((sens.q<.05).sum()),sens.loc[pairs.q<.05].round(4).to_string());print('others',sens.loc[(pairs.q>=.05)&(sens.q<.05)].index.tolist())

# %% Stage 45
# Independent model check: no WoS metadata, original labels or cluster names as encoder inputs.
import numpy as np, pandas as pd, torch, os
from sentence_transformers import SentenceTransformer
print('Workspace', [x for x in ['raw','D','A','res','X','Q','T','F','L','out','paircheck','p1','p2'] if x in globals()],flush=True)
assert len(D)==1077 and len(A)==1010 and len(raw)==1106

second_id='BAAI/bge-small-en-v1.5'
rev2='5c38ec7c405ec4b44b94cc5a9bb96e735b38267a'
print('Frozen model revision',rev2,flush=True)
enc2=SentenceTransformer(second_id,revision=rev2,device='cpu')
print('Ready',enc2.max_seq_length,flush=True)

# %% Stage 46
# TI/AB sensitivity subset only. Full search including AK appears below.
def literal2(p):return raw[['Article Title','Abstract']].fillna('').apply(lambda x:x.str.contains(p,case=False,regex=True)).any(axis=1)
queryflag=literal2(r'\bartificial\s+intelligence\b')&literal2(r'\bsupply\s+chain\s+management\b')
print('Both literal phrases (export / cleaned / model)',int(queryflag.sum()),int(queryflag.loc[D.index].sum()),int(queryflag.loc[A.index].sum()),flush=True)
# Token split without lossy decoding. Average normalised vectors by new token count. Batch by length.
import time
start2=time.time();torch.set_num_threads(2);tok2=enc2.tokenizer;segments2=[]
for idx2,txt2 in D.text.items():
    tokens2=tok2.encode(txt2,add_special_tokens=False,truncation=False,verbose=False)
    for pos2 in range(0,len(tokens2),320):
        ids2=[tok2.cls_token_id]+tokens2[max(0,pos2-32):pos2+320]+[tok2.sep_token_id];segments2.append((idx2,min(320,len(tokens2)-pos2),ids2))
segments2.sort(key=lambda z:len(z[2]));print('Chunks and maximum',len(segments2),len(segments2[-1][2]),flush=True)
assert len(segments2[-1][2])<=enc2.max_seq_length
enc2.eval();vec2=[]
with torch.inference_mode():
    for j2 in range(0,len(segments2),16):
        batch2=torch.nn.utils.rnn.pad_sequence([torch.tensor(a[2]) for a in segments2[j2:j2+16]],batch_first=True,padding_value=tok2.pad_token_id);pack2={'input_ids':batch2,'attention_mask':batch2.ne(tok2.pad_token_id).long()}
        vec2.extend(torch.nn.functional.normalize(enc2(dict(pack2))['sentence_embedding'],dim=1).cpu().numpy())
        if j2%240==0:print('Encoded',len(vec2),round(time.time()-start2),'s',flush=True)
from sklearn.preprocessing import normalize
E2=pd.DataFrame(np.array(vec2)*np.array([s[1] for s in segments2])[:,None],index=[s[0] for s in segments2]).groupby(level=0).sum().loc[D.index]
E2.loc[:,:]=normalize(E2);assert np.isfinite(E2.values).all() and len(E2)==1077
print('BGE embeddings',E2.shape)

# %% Stage 47
# Independent zero-shot scope screen. No threshold fitting or target labels in prediction.
from sklearn.metrics import cohen_kappa_score,adjusted_rand_score,adjusted_mutual_info_score
anchors2=[['Artificial intelligence and machine learning support decisions.','Neural networks and deep learning predict outcomes.','Intelligent agents and generative AI automate tasks.','This review examines applications of artificial intelligence.'],['Digital transformation and information systems support decisions.','Regression and conventional statistical methods predict outcomes.','Mathematical programming and simulation optimise tasks.','This review examines applications of blockchain technology.'],['Supply chain management links suppliers and customers.','Production planning and inventory replenishment respond to demand forecasts.','Logistics and distribution networks manage freight and deliveries.','Purchasing and sourcing decisions affect supply chain resilience.'],['Corporate management links employees and customers.','Patient diagnosis and treatment planning respond to clinical needs.','Communication networks manage data and computing resources.','Marketing and financial decisions affect company performance.']]
proto2=enc2.encode(sum(anchors2,[]),normalize_embeddings=True,show_progress_bar=False).reshape(4,4,-1).mean(1)
score2=E2.values@proto2.T
ck2=pd.DataFrame({'ai':score2[:,0]-score2[:,1],'scm':score2[:,2]-score2[:,3]},index=D.index)
ck2['bge']=ck2.min(axis=1)>0
ck2['primary']=D.index.isin(A.index);ck2['literal']=queryflag;ck2['border']=D.status.eq('scope_check')
assert ck2.border.sum()==85
for name2,g2 in [('85',ck2[ck2.border]),('all',ck2),('992',ck2[~ck2.border])]:
 print(name2,'literal',g2.literal.sum(),'both in,primary only,BGE only,both out',[(g2.primary.eq(i)&g2.bge.eq(j)).sum().item() for i,j in [(1,1),(1,0),(0,1),(0,0)]], 'agree',round((g2.primary==g2.bge).mean(),4),'k',round(cohen_kappa_score(g2.primary,g2.bge),4),'included at -.01,0,.01',[(g2[['ai','scm']].min(axis=1)>t).sum().item() for t in [-.01,0,.01]])
print('relaxed punctuation', (literal2(r'\bartificial[\W_]+intelligence\b')&literal2(r'\bsupply[\W_]+chain[\W_]+management\b')).sum())
print(res.index.equals(A.index),res.after.unique(),res.groupby('after').label.first().to_dict())

# %% Stage 48
# Partition independently on same 1010 texts; align only after fitting
from sklearn.cluster import AgglomerativeClustering
from scipy.optimize import linear_sum_assignment
Z2=E2.loc[A.index].values
parts2={k:AgglomerativeClustering(n_clusters=k,linkage='ward').fit_predict(Z2) for k in [12,16,20]}
y2=res.after.reindex(A.index).astype(int).values;known2=y2>=0
assert known2.sum()==816
fit2=pd.DataFrame([[k,adjusted_rand_score(y2[known2],z[known2]),adjusted_mutual_info_score(y2[known2],z[known2])] for k,z in parts2.items()],columns=['k','ARI','AMI'])
print(fit2.round(4).to_string(index=False))
z2=parts2[16];cm2=pd.crosstab(y2[known2],z2[known2]).reindex(index=range(16),columns=range(16),fill_value=0).values
jac2=cm2/(cm2.sum(0)[None,:]+cm2.sum(1)[:,None]-cm2)
row2,col2=linear_sum_assignment(-jac2)
map2=pd.DataFrame({'topic':row2,'BGE':col2,'common':cm2[row2,col2],'J':jac2[row2,col2]})
print('mean median',map2.J.mean(),map2.J.median());print(map2.round(3).to_string(index=False))
trend2=[]
for lab2,mask2,part2 in [('main',np.ones(len(A),bool),y2),('literal',queryflag.loc[A.index].values,y2),('both',ck2.loc[A.index,'bge'].values,y2),('BGE Ward',np.ones(len(A),bool),np.argsort(col2)[z2])]:
 for lo2,hi2 in [(2021,2023),(2024,2025)]:
  sub2=mask2&A.year.between(lo2,hi2).to_numpy(dtype=bool)
  trend2.append([lab2,lo2,int(sub2.sum())]+[int((part2[sub2]==k).sum()) for k in range(16)])
trend2=pd.DataFrame(trend2,columns=['set','start','n']+list(range(16)))
print(trend2.to_string(index=False))

# %% Stage 50
# Apply the existing within-period permutation test and FDR procedure separately
pairsets2={}
for colname2 in ['literal','bge']:
 maskcheck2=ck2.loc[A.index,colname2].to_numpy(dtype=bool)
 resultcheck2=paircheck(maskcheck2,period.cat.codes.values)
 pairsets2[colname2]=resultcheck2
 print(colname2,int(maskcheck2.sum()),resultcheck2.loc[(pairs.q<.05)|(resultcheck2.q<.05)].round(4).to_string())
for _,tr2 in trend2.iloc[::2].iterrows():
 other2=trend2.loc[tr2.name+1]
 print(tr2['set'],{k:round(float(100*(other2[k]/other2.n-tr2[k]/tr2.n)),3) for k in [3,7]})

# %% Stage 53
query2='(TI=("artificial intelligence") OR AB=("artificial intelligence") OR AK=("artificial intelligence")) AND (TI=("supply chain management") OR AB=("supply chain management") OR AK=("supply chain management"))'
print(query2, [c for c in raw if 'keyword' in c.lower()])
fieldsAK=['Article Title','Abstract','Author Keywords']
def matchAK(sep):
    flags=pd.DataFrame(index=raw.index)
    for key,phrase in [('AI','artificial intelligence'),('SCM','supply chain management')]:
        p=r'\b'+sep.join(phrase.split())+r'\b'
        for tag,c in zip(['TI','AB','AK'],fieldsAK):flags[key+tag]=raw[c].fillna('').str.contains(p,case=False,regex=True)
        flags[key]=flags[[key+t for t in ['TI','AB','AK']]].any(axis=1)
    flags['both']=flags.AI & flags.SCM
    flags['TI_AB_only']=(flags.AITI|flags.AIAB)&(flags.SCMTI|flags.SCMAB)
    return flags
ak3=matchAK(r'\s+');ak3['flexible']=matchAK(r'[\W_]+').both
assert ak3.TI_AB_only.equals(queryflag)
for key,ix in [('export',raw.index),('clean',D.index),('model',A.index),('border',ck2.index[ck2.border])]:
 print(key,len(ix),ak3.loc[ix,['TI_AB_only','both','flexible']].sum().to_dict())
print('nonliteral rows',ak3.index[~ak3.both].tolist()[:25])

# %% Stage 57
# Third independent encoder, symmetrical E5 query prefix. Frozen contrasts before looking at predictions.
third_id='intfloat/e5-small-v2'
rev3='ffb93f3bd4047442299a41ebb6fa998a38507c52';print(rev3,flush=True)
enc3=SentenceTransformer(third_id,revision=rev3,device='cpu')
print('ready',enc3.max_seq_length)

# %% Stage 58
import time
start3=time.time();torch.set_num_threads(2);tok3=enc3.tokenizer;segments3=[]
for idx3,txt3 in D.text.items():
    tokens3=tok3.encode(txt3,add_special_tokens=False,truncation=False,verbose=False)
    for pos3 in range(0,len(tokens3),320):
        ids3=[tok3.cls_token_id]+tok3.encode('query: ',add_special_tokens=False)+tokens3[max(0,pos3-32):pos3+320]+[tok3.sep_token_id];segments3.append((idx3,min(320,len(tokens3)-pos3),ids3))
segments3.sort(key=lambda z:len(z[2]));print('Chunks and maximum',len(segments3),len(segments3[-1][2]),flush=True)
assert len(segments3[-1][2])<=enc3.max_seq_length
enc3.eval();vec3=[]
with torch.inference_mode():
    for j3 in range(0,len(segments3),16):
        batch3=torch.nn.utils.rnn.pad_sequence([torch.tensor(a[2]) for a in segments3[j3:j3+16]],batch_first=True,padding_value=tok3.pad_token_id);pack3={'input_ids':batch3,'attention_mask':batch3.ne(tok3.pad_token_id).long()}
        vec3.extend(torch.nn.functional.normalize(enc3(dict(pack3))['sentence_embedding'],dim=1).cpu().numpy())
        if j3%240==0:print('Encoded',len(vec3),round(time.time()-start3),'s',flush=True)
from sklearn.preprocessing import normalize
E3=pd.DataFrame(np.array(vec3)*np.array([s[1] for s in segments3])[:,None],index=[s[0] for s in segments3]).groupby(level=0).sum().loc[D.index]
E3.loc[:,:]=normalize(E3);assert np.isfinite(E3.values).all() and len(E3)==1077
print('E5 embeddings',E3.shape)

# %% Stage 59
# Three procedures; common contrasts with BGE isolate encoder sensitivity. No fitted cutoffs.
from sklearn.metrics import cohen_kappa_score
pE=enc3.encode(['query: '+x for x in sum(anchors2,[])],normalize_embeddings=True,show_progress_bar=False).reshape(4,4,-1).mean(1)
sE=E3.values@pE.T
vE=ck2.copy();vE['ai_e5']=sE[:,0]-sE[:,1];vE['scm_e5']=sE[:,2]-sE[:,3]
vE['e5']=(vE.ai_e5>0)&(vE.scm_e5>0);vE['vote']=vE[['primary','bge','e5']].sum(axis=1)>=2
for tagE,bE in [('all',vE),('border',vE[vE.border]),('automatic',vE[~vE.border])]:
 print(tagE,bE.groupby(['primary','bge','e5']).size().to_dict(),bE[['e5','vote']].sum().to_dict(),[round(cohen_kappa_score(bE.e5,bE[col]),4) for col in ['primary','bge']]);missE=bE[bE.primary&~bE.vote];print('lost AI, SCM, both',[( ((missE.ai<=0)==u)&((missE.scm<=0)==v)).sum().item() for u,v in [(1,0),(0,1),(1,1)]])
print('both reject same axis',((vE.ai<=0)&(vE.ai_e5<=0)&vE.primary).sum(),((vE.scm<=0)&(vE.scm_e5<=0)&vE.primary).sum())
print('TF definitions',T.dtypes.iloc[0], F.dtypes.iloc[0],A.index.equals(T.index), D.columns.tolist())

# %% Stage 60
# Complete majority corpus including newly admitted cases. Reuse text rules and original permutation function with local matrices.
import inspect,re
from statsmodels.stats.multitest import multipletests
M3=D.loc[vE.vote].copy()
def match3(data,d):return pd.DataFrame({k:data.text.str.contains(r'\b(?:'+v+r')\b',case=False,regex=True).astype(int) for k,v in d.items()})
assert np.array_equal(match3(A,tech).values,T.values) and np.array_equal(match3(A,func).values,F.values)
MT3,MF3=match3(M3,tech),match3(M3,func)
import types
mpair3=types.FunctionType(paircheck.__code__,dict(paircheck.__globals__,T=MT3,F=MF3))
mg3=pd.cut(M3.year,[0,2020,2023,2025,2026]).cat.codes.values
mtests3={}
for tag3,mask3 in [('vote',np.ones(len(M3),bool)),('vote_to25',(M3.year<=2025).to_numpy(dtype=bool))]:
 mt3=mpair3(mask3,mg3);mtests3[tag3]=mt3;print(tag3,mask3.sum(),mt3.loc[(pairs.q<.05)|(mt3.q<.05)].round(4).to_string())
# Conditional randomisation trend test within each analysis window, all 16 topics jointly permuted
ann3=pd.crosstab(A.year,res.after);print(ann3.loc[2021:2026, [3,7]].assign(total=ann3.sum(axis=1)).to_string())
trendtables3={}
for end3 in [2025,2026]:
 ix3=A.year.between(2021,end3);xx3=A.loc[ix3,'year'].to_numpy(float);xx3-=xx3.mean();yy3=np.eye(17)[res.loc[ix3,'after'].astype(int).values,:16];rng3=np.random.default_rng(2026)
 slope3=xx3@yy3/(xx3@xx3)*100;sim3=np.stack([rng3.permutation(xx3) for _ in range(9999)])@yy3/(xx3@xx3)*100
 pv3=(1+(abs(sim3)>=abs(slope3)-1e-10).sum(axis=0))/10000
 tt3=pd.DataFrame({'pp_year':slope3,'p':pv3,'q':multipletests(pv3,method='fdr_bh')[1]});trendtables3[end3]=tt3;print(end3,tt3.loc[(tt3.q<.05)|tt3.index.isin([3,7])].round(4).to_string(),tt3.q.min())
outcomes3={'cost':r'costs?|cost savings?','service':r'service levels?|fill rates?|on[ -]time deliver(?:y|ies)','emissions':r'emissions?|carbon footprints?','time':r'lead times?|delivery times?|cycle times?'}
O3=match3(A,outcomes3);dims3=pd.DataFrame({k:a.any(axis=1).to_numpy() for k,a in zip(['tech','function','level','target'],[T,F,L,O3])},index=A.index)
print('outcomes',O3.sum().to_dict(),dims3.sum().to_dict(),'TF TFO TFL TFLO',*[int(dims3.iloc[:,i].all(axis=1).sum()) for i in [[0,1],[0,1,3],[0,1,2],[0,1,2,3]]])
