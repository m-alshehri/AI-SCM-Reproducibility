"""Python 3.9+, xlrd==2.0.2. Run from any directory. Never writes to source."""
from pathlib import Path
import csv,json,hashlib,html,re,unicodedata,collections,xlrd
out=Path.cwd()
source=out/'WOS.xls'
if hashlib.sha256(source.read_bytes()).hexdigest() != '0cd2c5bbd10271c2d3276543f9bce4ec8481ae41fdc7286eeb038e29eead7fda':
    raise ValueError('Original export required. Row-specific screening decisions are not portable to a new search.')
s=xlrd.open_workbook(str(source)).sheet_by_name('savedrecs')
headers=s.row_values(0)
rows=[dict(zip(headers,s.row_values(i))) for i in range(1,s.nrows)]
def tidy(v):
    v=unicodedata.normalize('NFC',html.unescape(str(v)))
    return ' '.join(re.sub('[\u200b\ufeff\u00ad]','',v).split())
def doi(r):
    return re.sub(r'^https?://(?:dx\.)?doi.org/','',tidy(r['DOI']).lower())
def withdrawn(r):
    return 'Retracted Publication' in r['Document Type'] or r['Article Title'].upper().startswith('RETRACTED:')
bad={doi(r) for r in rows if withdrawn(r) and doi(r)}
scm=re.compile(r'\b(?:[a-z]*scm|supply[ -]*(?:chain|network)\w*|value chains?|logistics|inventor(?:y|ies)|procurement|supplier\w*|warehouse\w*|warehousing|freight|shipment\w*|replenish\w*|distribution networks?|cross[ -]docking|demand forecast\w*|last[ -]mile|vehicle routing|order fulfil\w*|sourcing|production planning|re-?order\w*)\b',re.I)
ai=re.compile(r'\b(?:artificial intelligence|AI|GenAI|XAI|AIGC|machine learning|deep learning|reinforcement learning|neural net\w*|expert systems?|knowledge[ -]based systems?|large language models?|LLMs?|ChatGPT|natural language processing|NLP|random forests?|support vector machines?|fuzzy logic|genetic algorithms?|computer vision|multi[ -]agent\w*|intelligent agents?|decision trees?|gradient boosting|XGBoost|ML|CNN|LSTM|BERT)\b',re.I)
def clean(a):
    a=re.sub(r'\s*(?:Copyright\s*)?(?:\(C\)|©)\s*(?:19|20)\d\d.{0,450}$','',a)
    if a.startswith('Purpose') and re.search('Design/methodology/approach|Originality/value',a):
        a=re.sub(r'^Purpose(?:\s*[-:–—])?\s*','',a)
        a=re.sub(r'(?:Design/methodology/approach|Originality/value|Research limitations/implications|Practical implications|Social implications|Findings)(?=[A-Z]|\s*[-:–—]|\s+[A-Z])(?:\s*[-:–—])?\s*',' ',a)
    return tidy(a)
data=[];seen={}
for n,r in enumerate(rows,2):
    t=tidy(r['Article Title']); a=clean(tidy(r['Abstract'])); d=doi(r); y=int(r['Publication Year'])
    text=t.rstrip('.')+'. '+a if a else t
    key=(t.casefold(),a.casefold());typ=r['Document Type']; flags=[]
    if not scm.search(text):flags.append('check_SCM')
    if not ai.search(text):flags.append('check_AI')
    if len(text.split())>300:flags.append('check_token_limit')
    if r['Language']!='English':flags.append('non_English_source')
    if not d:flags.append('no_DOI')
    if y>=int(r['Date of Export'][:4]):flags.append('incomplete_or_future_year')
    if withdrawn(r):reason='retracted'
    elif d in bad:reason='shares_retracted_DOI'
    elif not a or not t:reason='missing_text'
    elif typ.startswith('Editorial'):reason='editorial'
    elif y>int(r['Date of Export'][:4]):reason='future_year'
    elif key in seen:reason='same_text_as_row_'+str(seen[key])
    else:
        seen[key]=n
        reason='scope_check' if any(f in flags for f in ['check_AI','check_SCM']) else 'candidate'
    data.append(dict(row=n,id=r['UT (Unique WOS ID)'],year=y,early_access=r['Early Access Date'],doi=d,doc_type=typ,language=r['Language'],status=reason,flags='|'.join(flags),words=len(text.split()),title=t,abstract=a,text=text))

assert len(data)==1106
broad=[r for r in data if r['status'] in ('scope_check','candidate')]
assert len(broad)==1077
with (out/'broad.jsonl').open('x',encoding='utf8') as f:
    for record in broad:
        print(json.dumps(record,ensure_ascii=False),file=f)
print('Prepared private modelling input. Do not redistribute broad.jsonl.')
