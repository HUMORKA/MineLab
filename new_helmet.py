"""Evaluate the additional MHDD test blocks using the same frozen detector."""
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET
from collections import Counter,defaultdict
import json,hashlib,yaml,csv,sys
import pandas as pd
from PIL import Image
import io
base=Path("data/extra_helmet").resolve()
models=['Raw','Official','Full','Blend','Expanded42']
def labels(raw,w,h):
    xml=ET.fromstring(raw)
    ans=[]
    for obj in xml.findall('object'):
        name=obj.findtext('name')
        if name not in ('helmet','no-helmet'):continue
        rect=[max(0,min(float(obj.findtext('bndbox/'+k)),limit)) for k,limit in zip(['xmin','ymin','xmax','ymax'],[w,h,w,h])]
        x,y,r,b=rect
        if r<=x or b<=y:continue
        ans.append("%d %.7f %.7f %.7f %.7f"%(int(name=='helmet'),(x+r)/2/w,(y+b)/2/h,(r-x)/w,(b-y)/h))
    return ans
def prep():
    data=pd.read_csv('results/audit/helmet_split.csv',keep_default_na=False)
    z=ZipFile('data/incoming/CUMT-HelmeT.zip')
    originals=Path("data/Helmet")
    old={hashlib.sha256(f.read_bytes()).hexdigest() for f in originals.glob('*.jpg')}
    used=set()
    collapsed=0
    for f in originals.glob('*.xml'):
        a=f.read_bytes()
        b=z.read('an2/'+f.name)
        assert a.replace(b'\r\n',b'\n')==b.replace(b'\r\n',b'\n')
        collapsed+=1
    assert collapsed==6421
    counts=Counter()
    rows=[]
    for m in models:
        for folder in ['labels','images']:(base/folder/m).mkdir(exist_ok=True,parents=True)
        (base/(m+'.yaml')).write_text(yaml.safe_dump({'path':str(base),'train':'images/Raw','val':'images/'+m,'test':'images/'+m,'names':['no-helmet','helmet']}))
    (base/'input').mkdir(exist_ok=True)
    for _,row in data.sort_values('member').iterrows():
        f=Path(row.member)
        if (originals/f.name).is_file():continue
        counts['additional_files']+=1
        assert f.stem.startswith('MHDD_')
        if (int(f.stem.split('_')[1])//100)%5!=3:continue
        counts['in_test_blocks']+=1
        if row.sha256 in old or row.sha256 in used:
            counts['duplicate']+=1
            continue
        b=z.read(row.member)
        assert hashlib.sha256(b).hexdigest()==row.sha256 and row['split']=='unused'
        w,h=Image.open(io.BytesIO(b)).size
        boxes=labels(z.read('an2/'+f.stem+'.xml'),w,h)
        if not boxes:
            counts['no_valid_boxes']+=1
            continue
        counts['boxes']+=len(boxes)
        used.add(row.sha256)
        (base/'input'/f.name).write_bytes(b)
        for m in models:(base/'labels'/m/(f.stem+'.txt')).write_text('\n'.join(boxes)+'\n')
        rows.append([f.name,w,h,row.sha256,len(boxes)])
    counts['evaluated']=len(rows)
    counts['normalized_xml']=collapsed
    pd.DataFrame(rows,columns=['file','w','h','sha256','boxes']).to_csv(base/'manifest.csv',index=False)
    Path('results/audit/new_helmet.json').write_text(json.dumps(counts,indent=2))
    print(counts)
def infer():
    from extra import technique,load_mixer,load,predict,rgb,F,torch
    from expanded import saved
    from ultralytics import YOLO
    methods=[technique("Official"),technique("Full"),load_mixer(),saved("expanded42")]
    meta=pd.read_csv(base/'manifest.csv')
    groups=defaultdict(list)
    for _,r in meta.iterrows():
        groups[tuple(round(v*480/max(r.w,r.h)) for v in (r.w,r.h))].append(Path(r.file))
    n=0
    with torch.inference_mode():
        for (w,h),files in groups.items():
            for j in range(0,len(files),2):
                fs=files[j:j+2]
                if all((base/'images'/m/(p.stem+'.png')).is_file() for p in fs for m in models):continue
                x=torch.cat([F.interpolate(load(base/'input'/p),(h,w),mode='bilinear',align_corners=False) for p in fs])
                a,b=[predict(f,x).clamp(0,1) for f in methods[:2]]
                c=methods[2](x,a,b)
                d=predict(methods[3],x).clamp(0,1)
                for m,out in zip(models,[x,a,b,c,d]):
                    for p,v in zip(fs,out):
                        Image.fromarray(rgb(v[None])).save(base/'images'/m/(p.stem+'.png'),compress_level=1)
                n+=len(fs)
                if n%50<2:print('prepared',n)
    del methods
    torch.cuda.empty_cache()
    scores=[]
    for m in models:
        assert len(list((base/'images'/m).glob('*.png')))==len(meta)
        det=YOLO('results/helmet2/weights/best.pt')
        res=det.val(data=str(base/(m+'.yaml')),split='test',imgsz=480,device=0,batch=8,workers=0,plots=False,verbose=False,project='results/new_detection',name=m,exist_ok=True)
        scores.append([m,res.box.map50,res.box.map,res.box.mr,*res.box.maps.tolist()])
        print(m,scores[-1])
    d=pd.DataFrame(scores,columns=['Method','AP50','AP50-95','Recall','No helmet','Helmet'])
    d.to_csv('results/new_detection.csv',index=False)
    d.to_csv('docs/new_detection.csv',index=False,float_format='%.4f')
    print('COMPLETE')
if __name__=='__main__':
    if 'prep' in sys.argv:prep()
    if 'infer' in sys.argv:infer()
