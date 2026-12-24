"""Private. Run after prepare.py from exact export. Only derived summaries go to revision/."""
from pathlib import Path
from itertools import combinations
import pandas as pd,numpy as np,torch,hashlib
from sklearn.preprocessing import normalize
from sklearn.metrics import adjusted_rand_score as ARI,adjusted_mutual_info_score as AMI,silhouette_score
from sklearn.metrics.pairwise import cosine_distances
from sklearn.feature_extraction.text import CountVectorizer,ENGLISH_STOP_WORDS
from scipy.cluster.hierarchy import linkage,cut_tree
from scipy.spatial.distance import squareform
from scipy.sparse import csr_matrix
from scipy.optimize import linear_sum_assignment
from umap import UMAP
from hdbscan import HDBSCAN
from bertopic.vectorizers import ClassTfidfTransformer
from importlib.metadata import version
R=Path('revision');R.mkdir(exist_ok=True)
D=pd.read_json('broad.jsonl',lines=True).set_index('row')
I=pd.read_csv('data/indicators.csv',index_col=0)
assert set(D.index)==set(I.index) and len(D)==1077
if 'X' not in globals():
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(2)
    encoder=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    source=Path('refit.py').read_text()
    exec(source[source.index('from sklearn.preprocessing import normalize'):source.index('# Positive and contrasting anchors')])
assert X.shape==(1077,384) and X.index.equals(D.index)
A=D.loc[I.index[I.primary]]
assert len(A)==1010
stop=sorted(ENGLISH_STOP_WORDS.union('supply chain chains artificial intelligence ai scm management study paper research results using based findings approach proposed studies analysis new use used'.split()))
def lexical(d):
    cv=CountVectorizer(stop_words=stop,min_df=5,token_pattern=r'(?u)\b[a-z][a-z]+\b')
    W=cv.fit_transform(d.text);return W,cv.get_feature_names_out()
def describe(y,W,voc):
    n=len(y);keys,inv=np.unique(y,return_inverse=True)
    Z=csr_matrix((np.ones(n,dtype=int),(inv,np.arange(n))),shape=(len(keys),n))@W
    c=ClassTfidfTransformer().fit_transform(Z).toarray()
    m={k:r.argsort()[::-1][:10] for k,r in zip(keys,c) if k>=0}
    b=W.sign();df=np.asarray(b.sum(axis=0)).ravel();ids=np.array(list(m.values()))
    u,inv=np.unique(ids,return_inverse=True);ix=inv.reshape(ids.shape)
    H=b[:,u];co=(H.T@H).toarray();a,h=np.triu_indices(10,1);joint=co[ix[:,a],ix[:,h]]/n
    prod=df[ids[:,a]]*df[ids[:,h]]/n**2
    jp=np.clip(joint,1e-20,1-1e-12)
    score=np.where(joint>0,np.log(jp/prod)/-np.log(jp),-1).mean()
    return {k:[(voc[i],float(c[j,i])) for i in m[k]] for j,k in enumerate(keys) if k>=0},score,len(u)/ids.size
def fit(E,dist,seed):
    C=np.zeros_like(dist,dtype=np.float32)
    for nn in [15,30,50]:
        V=UMAP(n_neighbors=nn,n_components=5,min_dist=0.,metric='cosine',random_state=seed,n_jobs=1).fit_transform(E)
        for h in (2,3,5):
            z=HDBSCAN(min_cluster_size=15,min_samples=h,metric='euclidean').fit_predict(V)
            C+=((z[:,None]==z)&(z[:,None]>=0))
    C/=9;np.fill_diagonal(C,1)
    L=linkage(squareform(np.sqrt(2*np.maximum(.15*(1-C)+.85*dist,0)),checks=False),method='ward')
    y=cut_tree(L,n_clusters=16).ravel()
    for j in range(16):
        ids=np.flatnonzero(y==j)
        sup=(C[np.ix_(ids,ids)].sum(1)-1)/max(len(ids)-1,1)
        y[ids[sup<.025]]=-1
        if (y==j).sum()<10:y[y==j]=-1
    return y
def overlap(a,b):
    ka=np.unique(a[a>=0]);kb=np.unique(b[b>=0])
    S=np.array([[((a==i)&(b==j)).sum()/((a==i)|(b==j)).sum() for j in kb] for i in ka])
    return ka,kb,S
ref=I.loc[A.index,'after'].astype(int).to_numpy()
orig,_,_=describe(ref,*lexical(A))
out=[]
for i,terms in orig.items():
    rows=A.index[ref==i];U=X.loc[rows].values;order=rows[np.argsort(-(U@U.mean(0)),kind='stable')]
    exemplar=[int(j) for j in order if pd.notna(A.loc[j,'doi']) and str(A.loc[j,'doi']).startswith('10.')][:2]
    assert len(exemplar)==2
    for rank,(term,weight) in enumerate(terms,1):
        q=exemplar[rank-1] if rank<3 else None
        out.append([i,rank,term,weight,str(q) if q else '',A.loc[q,'doi'] if q else ''])
pd.DataFrame(out,columns='topic rank term weight row doi'.split()).to_csv(R/'terms.csv',index=False)
print('Terms ready',flush=True)
versions=['numpy','scipy','pandas','torch','sentence-transformers','umap-learn','hdbscan','bertopic','scikit-learn','statsmodels']
(R/'environment.txt').write_text('\n'.join(f'{p}=={version(p)}' for p in versions))
rows=[];match=[];labels=pd.DataFrame(index=A.index)
for code,d in [('A',A),('B',A[A.year<=2025]),('C',A[~A.doc_type.str.contains('Review')]),('D',A[(A.year<=2025)&~A.doc_type.str.contains('Review')])]:
    E=X.loc[d.index].values.astype('float32');dist=cosine_distances(E);np.fill_diagonal(dist,0)
    W,voc=lexical(d);r=I.loc[d.index,'after'].astype(int).values
    ys=[]
    for seed in [42,193,211]:
        y=fit(E,dist,seed);ys.append(y);ok=y>=0
        labels[code+str(seed)]=pd.Series(y,index=d.index)
        terms,coh,div=describe(y,W,voc)
        ka,kb,S=overlap(r,y)
        lexical_sim=np.array([[len(set(dict(orig[i]))&set(dict(terms[j])))/len(set(dict(orig[i]))|set(dict(terms[j]))) for j in kb] for i in ka])
        row,col=linear_sum_assignment(-(.8*S+.2*lexical_sim))
        for a,b in zip(row,col):
            i,j=ka[a],kb[b]
            ch=lambda z:100*(z[d.year.between(2024,2025)].mean()-z[d.year.between(2021,2023)].mean())
            match.append([code,seed,i,j,S[a,b],lexical_sim[a,b],ch(r==i),ch(y==j),' '.join(dict(terms[j]))])
        rows.append([code,seed,len(d),len(terms),int((~ok).sum()),silhouette_score(dist[ok][:,ok],y[ok],metric='precomputed'),coh,div,ARI(r,y),AMI(r,y),S[row,col].mean()])
        print(code,seed,len(d),int((~ok).sum()),round(ARI(r,y),3),flush=True)
    for x in rows[-3:]:x.append(np.mean([ARI(a,b) for a,b in combinations(ys,2)]))
    pd.DataFrame(rows,columns='model seed N topics noise sil npmi diversity ARI AMI mean_J seed_ARI'.split()).to_csv(R/'scenarios.csv',index=False)
    pd.DataFrame(match,columns='model seed topic new J term_J fixed_pp refit_pp terms'.split()).to_csv(R/'matches.csv',index=False)
    labels.to_csv(R/'labels.csv')
print('Four refits complete')
