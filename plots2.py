"""Vector plots for the manuscript. Read only released indicators and estimates."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd,numpy as np
from statsmodels.stats.proportion import confint_proportions_2indep
out=Path('plots');out.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'text.color':'#163449','axes.labelcolor':'#163449','xtick.color':'#163449','ytick.color':'#163449'})
navy='#164469';teal='#007362'
labels=['Adoption and generative AI','Food and agriculture','Forecasting and inventory','Industry 4.0 and digitalisation','Logistics and supplier evaluation','Blockchain and traceability','Implementation and integration','Sustainability, energy and carbon','Green supply chain performance','Optimisation and RL','Resilience and capabilities','Industrial data and manufacturing','Healthcare and pharmaceuticals','IoT and RFID','Multi-agent systems','Manufacturer–retailer strategies','Unassigned']
def save(n):
    plt.savefig(out/f'figure{n}.pdf',bbox_inches='tight',pad_inches=.13,metadata={'CreationDate':None})
    plt.close()
def heat(a,ys,xs,kind):
    f,ax=plt.subplots(figsize=(6.6,len(ys)*.35+.75))
    cm=LinearSegmentedColormap.from_list('textblue',['#f4f8fa','#a3d6dd','#257c94','#0c3c60'])
    im=ax.imshow(a,aspect='auto',cmap=cm,vmin=0,vmax=a.max())
    np.testing.assert_allclose(im.get_array(),a)
    for (i,j),v in np.ndenumerate(a):
        label=(f'{v:.1f}' if kind==2 else str(int(v))+('*' if sig[i,j] else ''))
        ax.text(j,i,label,ha='center',va='center',color='white' if v>.54*a.max() else navy)
    ax.set_xticks(range(len(xs)),xs);ax.set_yticks(range(len(ys)),ys);ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=7);ax.spines[:].set_visible(False)
    if kind==2:
        ax.set_ylim(len(ys)+.9,-.5)
        ax.axhline(len(ys)-.32,color=navy,lw=1)
        ax.text(-.61,len(ys)+.25,'Total records (n)',ha='right',va='center',weight='bold')
        for j,v in enumerate(tot):ax.text(j,len(ys)+.25,str(int(v)),ha='center',va='center',weight='bold')
    save(kind)
annual=pd.read_csv('data/annual.csv',index_col=0).loc[2021:2026]
tot=annual.sum(axis=1)
assert list(tot)==[32,86,77,130,275,308]
heat(annual.div(tot,axis=0).mul(100).T.reindex([str(i) for i in range(16)]+['-1']).to_numpy(),labels,['2021','2022','2023','2024','2025','2026*'],2)
a=pd.read_csv('data/complete_period_change.csv',index_col=0).sort_values('pp',ascending=False)
fig,ax=plt.subplots(figsize=(7.7,6.1))
ax.axvline(0,color='#5b7185',lw=1.3);ax.grid(axis='x',color='#dde7ed',lw=.6)
ax.set_xlim(-12.5,8.55);ax.set_ylim(15.65,-.7);ax.set_xticks([-12,-8,-4,0,4,8])
ax.set_yticks(range(len(a)),[labels[i] for i in a.index]);ax.set_xlabel('Change in share (percentage points)',labelpad=10)
ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=7)
for i,(k,r) in enumerate(a.iterrows()):
    lo,hi=100*np.array(confint_proportions_2indep(int(r.n2),405,int(r.n1),195,compare='diff',method='newcomb'))
    p=100*(r.n2/405-r.n1/195)
    np.testing.assert_allclose([p,lo,hi],[r.pp,r.lower,r.upper],atol=1e-7)
    color=teal if r.q<.05 else navy
    line,caps,bars=ax.errorbar(p,i,xerr=[[p-lo],[hi-p]],fmt='o',capsize=3,color=color,ms=5,lw=1.45)
    np.testing.assert_allclose(line.get_xydata(),[[p,i]])
    np.testing.assert_allclose(bars[0].get_segments()[0],[[lo,i],[hi,i]])
    ax.text(1.025,i,f'{p:+.2f}'+('*' if r.q<.05 else ''),transform=ax.get_yaxis_transform(),va='center',ha='left',color=color)
assert len(a)==16
save(3)
T=pd.read_csv('revision/tests.csv').query("sample=='through25' and rule=='split'")
assert len(T)==35 and T.N.eq(702).all()
sig=T.q.to_numpy().reshape(7,5)<.05
heat(T.obs.to_numpy().reshape(7,5),['Machine learning','Deep learning markers','Other neural terms','Reinforcement learning','Generative AI','Fuzzy systems','Agents'],['Procurement','Forecasting','Inventory','Production','Transport and\nlogistics'],4)
print('Checked 16 contrasts, 32 endpoints, 35 cells and six totals.')
