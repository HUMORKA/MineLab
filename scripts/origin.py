"""Inspect nominal split overlap and match public detection sets to the supplied files."""
import hashlib,json,csv
from pathlib import Path
import pandas as pd
from collections import Counter
from zipfile import ZipFile
from xml.etree import ElementTree as ET
out=Path("results/audit")
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def belt():
    a=pd.read_csv(out/'CUMT-BelT.csv')
    train=set(a.loc[a.member.str.startswith("训练集/"),"sha256"])
    test=set(a.loc[a.member.str.startswith("测试集/"),"sha256"])
    print('belt',len(train),len(test),len(train&test))
    info={'unique_train':len(train),'unique_test':len(test),'overlap':len(train&test)}
    (out/'belt_split.json').write_text(json.dumps(info))
def helmet():
    a=pd.read_csv(out/'CUMT-HelmeT.csv',keep_default_na=False)
    archive=ZipFile("data/incoming/CUMT-HelmeT.zip")
    ims=a[a.width>0].copy()
    xml=a[a.ext=='.xml'].copy()
    signed={}
    rows=[]
    for split in ('train','val','test'):
        paths=sorted(Path('data/detection2/images',split).glob('*.jpg'))
        keys={digest(p):p.name for p in paths}
        assert len(keys)==len(paths) and not set(signed)&set(keys)
        signed.update({s:split for s in keys})
        members=ims[ims.sha256.isin(keys)]
        rows.append([split,len(paths),members.sha256.nunique(),len(paths)-members.sha256.nunique()])
    pd.DataFrame(rows,columns=['Split','Used','Found','Absent']).to_csv('docs/coverage.csv',index=False)
    print('coverage',rows)
    ims['split']=ims.sha256.map(signed).fillna('unused')
    ims.to_csv(out/'helmet_split.csv',index=False)
    classes=Counter()
    for n in xml.member:
        raw=archive.read(n)
        if b'<!DOCTYPE' in raw.upper():raise ValueError(n)
        if len(raw)>2**20:raise ValueError(n)
        x=ET.fromstring(raw)
        classes.update(o.findtext('name') for o in x.findall('object'))
    print('classes',classes)
    print('members',a.ext.value_counts().head(10).to_dict())
    print('directories',ims.member.map(lambda x:str(Path(x).parent)).value_counts().head(10).to_dict())
    print('splits',ims['split'].value_counts().to_dict())
    print('images',ims.member.head(4).tolist(),ims.member.tail(4).tolist())
    print('xml',xml.member.head(2).tolist())
    print('unused',ims[ims.split=='unused'].member.head(6).tolist())
    print('unseen on timestamp blocks',ims[ims.split=='unused'].member.map(lambda x:Path(x).stem[:10]).value_counts().head(15).to_dict())
    (out/'helmet_report.json').write_text(json.dumps(dict(coverage=rows,classes=classes,images=len(ims),unique=ims.sha256.nunique(),xml=len(xml)),ensure_ascii=False,indent=2))
if __name__=='__main__':
    belt()
    if (out/'CUMT-HelmeT.json').is_file():helmet()
