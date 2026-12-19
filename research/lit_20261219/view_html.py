import requests,concurrent.futures as cf,re,html,json
from pathlib import Path
refs=json.load(open('selection.json'))
targets={'ijcv5':'https://arxiv.org/html/2404.03327v2','tip10':'https://arxiv.org/html/2504.12204v1','tpami33':'https://arxiv.org/abs/2108.02158','tpami23':'https://pubmed.ncbi.nlm.nih.gov/38536689/','ijcv1':'https://link.springer.com/article/'+refs['ijcv1']['DOI'],'ijcv8':'https://link.springer.com/article/'+refs['ijcv8']['DOI'],'ijcv3':'https://arxiv.org/abs/2306.01343','ijcv5a':'https://arxiv.org/abs/2404.03327','tip10a':'https://arxiv.org/abs/2504.12204'}
def retrieve(k):
 s=requests.Session();s.trust_env=False
 try:
  r=s.get(targets[k],timeout=(5,12),stream=True)
  if r.status_code!=200:print(k,r.status_code);return
  text=html.unescape(' '.join(re.sub('<[^>]*>',' ',re.sub(r'<(script|style)\b[^>]*>.*?</\1>',' ',r.content.decode(errors='ignore'),flags=re.S|re.I)).split()))
  i=text.find('Abstract')
  Path(k+'.body').write_text(text)
  print(k,len(text),text[:75],text[max(0,i):max(0,i)+75])
 except Exception as e:print(k,type(e).__name__)
with cf.ThreadPoolExecutor(4) as p:list(p.map(retrieve,targets))
