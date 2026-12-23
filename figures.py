"""Recreate the values of the three data figures as standalone SVG files."""
from pathlib import Path
from html import escape
import pandas as pd
import numpy as np
root=Path('data')
out=Path('figures')
out.mkdir(exist_ok=True)
names=pd.read_csv(root/'topic_names.csv',index_col=0).label
def label(x,y,value,anchor='start',color='#12344b',size=14):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{escape(str(value))}</text>'
def save(name,title,subtitle,rows,items):
    head=f'<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="{134+rows*32}" font-family="Arial, sans-serif"><rect width="100%" height="100%" fill="white"/>'
    text=label(20,32,title,size=22)+label(20,58,subtitle)
    (out/name).write_text(head+text+''.join(items)+'</svg>',encoding='utf8')
def heat(name,title,subtitle,frame,mark=None):
    items=[]
    width=670/len(frame.columns)
    for j,key in enumerate(frame.columns):
        items.append(label(350+(j+.5)*width,92,key,'middle'))
    for i,(key,row) in enumerate(frame.iterrows()):
        y=104+i*32
        items.append(label(20,y+20,key))
        for j,value in enumerate(row):
            ratio=value/frame.values.max()
            x=350+j*width
            items.append(f'<rect x="{x}" y="{y}" width="{width-2}" height="30" fill="#105477" fill-opacity="{.06+.94*ratio}"/>')
            s=f'{value:.1f}' if mark is None else str(int(value))+('*' if mark[i,j] else '')
            items.append(label(x+width/2,y+20,s,'middle','white' if ratio>.55 else '#12344b'))
    save(name,title,subtitle,len(frame),items)
a=pd.read_csv(root/'annual.csv',index_col=0).loc[2021:2026]
a.columns=a.columns.astype(int)
a=a.div(a.sum(axis=1),axis=0).mul(100).T.reindex([*range(16),-1]).rename(index=names,columns={2026:'2026*'})
heat('annual.svg','Annual publication shares','Percent of all records in each year, including abstentions. * Partial year.',a)
d=pd.read_csv(root/'complete_period_change.csv',index_col=0).sort_values('pp',ascending=False)
def px(x):return 372+(x+15)*20
items=[label(px(i),92,i,'middle') for i in range(-15,16,5)]
items.append(f'<path d="M{px(0)} 102 v512" stroke="#82929d" stroke-dasharray="4 3"/>')
for i,(k,row) in enumerate(d.iterrows()):
    y=119+32*i
    col='#006958' if row.q<.05 else '#105477'
    items.extend([label(20,y+4,names[k]),f'<path d="M{px(row.lower)} {y} H{px(row.upper)}" stroke="{col}" stroke-width="2"/><circle cx="{px(row.pp)}" cy="{y}" r="5" fill="{col}"/>',label(1030,y+4,f'{row.pp:+.2f}'+('*' if row.q<.05 else ''),'end',col)])
save('period_change.svg','Change in topic share (percentage points)','2024–2025 minus 2021–2023. Unadjusted 95% Newcombe intervals. * Adjusted q < .05.',len(d),items)
pairs=pd.read_csv(root/'primary_pairs.csv',index_col=[0,1])
axes=[pairs.index.get_level_values(j).unique() for j in [0,1]]
heat('pairs.svg','Technique and function co-mentions','Record counts across all years. * Adjusted q < .05 in period-stratified permutations.',pd.DataFrame(pairs.observed.to_numpy().reshape(6,5),index=axes[0],columns=axes[1]),pairs.q.to_numpy().reshape(6,5)<.05)
