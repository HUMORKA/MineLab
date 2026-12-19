import json,pymupdf,requests,concurrent.futures as cf,re,html
from pathlib import Path
# no bs4
refs=json.load(open('selection.json'))
papers={'tpami33':'2108.02158','tpami7':'2103.00860','ijcv5':'2404.03327','tip10':'2504.12204','ijcv3':'2306.01343','tip4':'2008.11434'}
def retrieve(k):
 s=requests.Session();s.trust_env=False
 try:
  if k in papers:
   u='https://arxiv.org/pdf/'+papers[k]
   r=s.get(u,timeout=(8,25))
   if r.content[:4]!=b'%PDF':print(k,r.status_code);return
   doc=pymupdf.open(stream=r.content,filetype='pdf')
   t='\n'.join(p.get_text() for p in doc)
   Path(k+'.text').write_text(t)
   print(k,len(doc),len(t),t[:145].replace('\n',' '))
  else:
   u='https://link.springer.com/article/'+refs[k]['DOI']
   r=s.get(u,timeout=(8,18))
   import re; t=re.search(r'<meta name="description" content="(.*?)"',r.text);print(k, t.group(1)[:150] if t else r.status_code);return
   a=page.select_one('#Abs1-content') or page.select_one('.c-article-section__content')
   if a:
    t=a.get_text(' ',strip=True)
    Path(k+'.abs').write_text(t)
    print(k,r.status_code,len(t),t[:75])
   else:print(k,r.status_code,'no abstract')
 except Exception as e:print(k,type(e).__name__)
with cf.ThreadPoolExecutor(3) as pool:list(pool.map(retrieve,[*papers,'ijcv1','ijcv8','ijcv0']))
