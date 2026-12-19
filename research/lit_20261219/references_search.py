"""Public bibliographic metadata, no project records are sent."""
import requests, json, time, os, re
from pathlib import Path
import concurrent.futures as cf
qs=[('tip','1057-7149','low-light image enhancement'),('tpami','0162-8828','low-light image enhancement'),('ijcv','0920-5691','low-light image enhancement'),('tipdet','1057-7149','low-light object detection'),('detect','0162-8828','low-light object detection adverse illumination'),('ijdet','0920-5691','low-light object detection'),('denoise','0162-8828','extreme low light noise modeling'),('fusion','1057-7149','image enhancement degradation robust detection')]
def query(i):
 name,issn,q=i
 s=requests.Session();s.trust_env=False
 p=Path('cr_'+name+'.json')
 if not p.is_file():
  r=s.get('https://api.crossref.org/journals/'+issn+'/works',params={'query.title':q,'rows':40,'filter':'type:journal-article,until-pub-date:2026-12-19','select':'title,author,DOI,abstract,container-title,published,volume,page,link'},timeout=(8,22))
  if r.status_code!=200:print(name,r.status_code,r.text[:140]);return
  p.write_text(json.dumps(r.json()['message']['items'],ensure_ascii=False,indent=1))
 a=json.loads(p.read_text())
 print(name,len(a),sum('abstract' in x for x in a))
for i in qs:
 try:query(i)
 except Exception as e:print(i[0],type(e).__name__)
 time.sleep(.45)
