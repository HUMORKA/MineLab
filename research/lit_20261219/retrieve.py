import requests,json,time,re
from pathlib import Path
from collections import OrderedDict
picks={'tpami':[23,33,4,0,11,27,2,7],'ijcv':[0,1,3,5,8,13,22],'tip':[15,10,16,9,7,19,8,22,21,4]}
refs={}
for k,ids in picks.items():
 a=json.load(open('cr_'+k+'.json'))
 for i in ids:
  x=a[i];refs[k+str(i)]=x
Path('selection.json').write_text(json.dumps(refs,ensure_ascii=False,indent=1))
for i in range(0,len(refs),7):
 sub=list(refs)[i:i+7]; path=Path(f'oa{i}.json')
 if not path.exists():
  s=requests.Session();s.trust_env=False
  try:
   r=s.get('https://api.openalex.org/works',params={'filter':'doi:'+'|'.join(refs[k]['DOI'] for k in sub),'per_page':12,'select':'doi,display_name,id,abstract_inverted_index,publication_year,locations,open_access,ids,biblio'},timeout=(7,23))
   if r.status_code!=200:print('failed',r.status_code,r.text[:170]);continue
   path.write_text(json.dumps(r.json()['results']))
  except Exception as e:print(type(e).__name__);continue
  time.sleep(.5)
 for x in json.loads(path.read_text()):
  k=next(k for k,r in refs.items() if x['doi'].lower().endswith(r['DOI'].lower()))
  abstract=' '.join(v for _,v in sorted((j,w) for w,s in (x['abstract_inverted_index'] or {}).items() for j in s))
  if abstract:Path(k+'.abs').write_text(abstract)
  print(k,len(abstract),x['publication_year'],x['biblio']['volume'],[r['pdf_url'] for r in x['locations'] if r['pdf_url']][:2])
