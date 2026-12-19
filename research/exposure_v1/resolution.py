"""Post-hoc resolution sensitivity. Regenerate views from native source, keep D0 weights fixed."""
from pathlib import Path
import shutil,hashlib,os,sys
from concurrent.futures import ThreadPoolExecutor
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import detector as det
from detector import DG,ROOT,torch,np,pd,json,time
from PIL import Image
from torch.nn.functional import interpolate
R=DG/'scale'
def path(split):
    return ROOT/('data/extra_helmet/input' if split=='extra' else 'data/detection2/images/'+split)
def audit():
    rows=[]
    with ZipFile(ROOT/'data/incoming/CUMT-HelmeT.zip') as z:
        for f in sorted(path('extra').glob('*.jpg')):
            xml=ET.fromstring(z.read('an2/'+f.stem+'.xml'))
            with Image.open(f) as im:w,h=im.size
            size=(int(xml.findtext('size/width','0')),int(xml.findtext('size/height','0')))
            want=[]
            for o in xml.findall('object'):
                label=o.findtext('name')
                if label not in ('no-helmet','helmet'):continue
                box=[np.clip(float(o.findtext('bndbox/'+k)),0,lim) for k,lim in zip(['xmin','ymin','xmax','ymax'],[w,h,w,h])]
                a,b,c,d=box
                if a<c and b<d:want.append([float(label=='helmet'),(a+c)/2/w,(b+d)/2/h,(c-a)/w,(d-b)/h])
            saved=np.loadtxt(DG/'labels/extra_raw'/(f.stem+'.txt'),ndmin=2)
            assert saved.shape==np.shape(want) and np.allclose(saved,want,atol=6.e-8,rtol=0)
            rows.append([f.stem,w,h,*size,size==(w,h),len(saved),int((saved[:,0]==0).sum())])
    a=pd.DataFrame(rows,columns='image width height xml_w xml_h size_match count n0'.split())
    assert len(a)==542 and a.n0.sum()==3622
    a.to_csv(R/'labels_audit.csv',index=False)
    print('XML',len(a),'dimension mismatch',int((~a.size_match).sum()),'boxes',a['count'].sum())
def profiles():
    rows=[]
    for split in ['train','val','test','extra']:
        for f in sorted(path(split).glob('*.jpg')):
            with Image.open(f) as im:w,h=im.size
            for c,x,y,a,b in np.loadtxt(DG/'labels'/f'{split}_raw'/(f.stem+'.txt'),ndmin=2):
                if c==0:rows.append([split,f.stem,w,h,480*np.sqrt(a*b*w*h)/max(w,h)])
    df=pd.DataFrame(rows,columns='subset image w h side480'.split())
    df.to_csv(R/'sizes.csv',index=False)
    print(df.groupby('subset').side480.describe().round(3))
def make_split(split,n):
    view='px'+str(n)
    imgs=DG/'images'/f'{split}_{view}'
    labels=DG/'labels'/f'{split}_{view}'
    for folder in [imgs,labels]:folder.mkdir(exist_ok=True)
    def one(f):
        lab=f.stem+'.txt'
        output=imgs/(f.stem+'.png')
        if not (labels/lab).exists():shutil.copyfile(DG/'labels'/f'{split}_raw'/lab,labels/lab)
        if output.is_file():return
        with Image.open(f) as im:
            w,h=im.size
            x=torch.from_numpy(np.array(im.convert('RGB'))).permute(2,0,1).unsqueeze(0).float().div_(255)
        dims=[round(d*n/max(w,h)) for d in (h,w)]
        arr=interpolate(x,dims,mode='bilinear',align_corners=False).mul(255).round().byte()[0].permute(1,2,0).numpy()
        temp=output.with_suffix('.partial')
        Image.fromarray(arr).save(temp,format='PNG',compress_level=1)
        temp.replace(output)
    paths=sorted(path(split).glob('*.jpg'))
    assert len(paths)==det.K[split]
    with ThreadPoolExecutor(6) as p:list(p.map(one,paths))
    assert len(list(imgs.glob('*.png')))==len(paths)
    print('ready',split,n,time.asctime(),flush=True)
def evaluate(n):
    tag='D0x'+str(n)
    view='raw' if n==480 else 'px'+str(n)
    result=[]
    for split in ['val','test','extra']:
        fr,boxes,metrics=det.infer('raw',view,split,tag,imgsz=n,bs=2)
        if split=='val':
            th=det.cutoff(fr,boxes)
            (R/f'{n}_cutoff.json').write_text(json.dumps({'threshold':th}))
        row=det.collect(tag,split,fr,boxes,metrics,th)
        result.append(row)
        print(tag,split,row['map50'],row['nohelmet_recall'],row['fp100'],time.asctime(),flush=True)
    pd.DataFrame(result).to_csv(R/f'{n}.csv',index=False)
def main():
    torch.set_num_threads(1)
    audit()
    profiles()
    evaluate(480)
    for n in (960,1440):
        for part in ('val','test','extra'):make_split(part,n)
        evaluate(n)
    res=pd.concat([pd.read_csv(DG/'results.csv').query("pipeline=='D0'"),pd.read_csv(R/'480.csv'),pd.read_csv(R/'960.csv'),pd.read_csv(R/'1440.csv')])
    res.to_csv(R/'results.csv',index=False)
    print('RESOLUTION COMPLETE',time.asctime(),flush=True)
if __name__=='__main__':main()
