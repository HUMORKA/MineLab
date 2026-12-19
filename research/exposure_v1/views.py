"""Create matched-view training sets without altering prior data and test images."""
from runner import *
from collections import defaultdict
from evaluate import rgb
import shutil
from concurrent.futures import ThreadPoolExecutor
DG=D/'det'
OLD=ROOT/'data/detection2'
EXTRA=ROOT/'data/extra_helmet'
VIEWS=['raw','official']
def filepath(kind,part,view,filename):return DG/kind/f'{part}_{view}'/filename
def copy(source,dest):
    if not dest.exists():shutil.copyfile(source,dest)
    assert source.stat().st_size==dest.stat().st_size
def save(p,arr):
    tmp=p.with_suffix('.part')
    Image.fromarray(arr).save(tmp,format='PNG',compress_level=1)
    tmp.replace(p)
def dirs(part,views):
    for view in views:
        for kind in ['images','labels']:(DG/kind/f'{part}_{view}').mkdir(parents=True,exist_ok=True)
@torch.no_grad()
def prepare_train(b,part,pool):
    dirs(part,[*VIEWS,'mix'])
    files=sorted((OLD/'images'/part).glob('*.jpg'))
    assert len(files)==dict(train=1797,val=632)[part]
    group=defaultdict(list)
    choices=[p.name for p in files]
    random.Random(42).shuffle(choices)
    half=set(choices[:len(choices)//2])
    manifest=[]
    for p in files:
        with Image.open(p) as im:w,h=im.size
        shape=tuple(round(dim*480/max(h,w)) for dim in [h,w])
        label=OLD/'labels'/part/(p.stem+'.txt')
        for view in [*VIEWS,'mix']:copy(label,filepath('labels',part,view,label.name))
        view='official' if p.name in half else 'raw'
        manifest.append([p.name,sha(p),sha(label),view,*shape])
        if not all(filepath('images',part,v,p.stem+'.png').exists() for v in VIEWS):
            group[shape].append(p)
    df=pd.DataFrame(manifest,columns='image sha label_sha mix height width'.split())
    df.to_csv(DG/f'{part}_manifest.csv',index=False)
    cnt=0
    pending=[]
    for shape,fs in group.items():
        for i in range(0,len(fs),2):
            paths=fs[i:i+2]
            x=torch.cat([F.interpolate(read(p).float()/255,shape,mode='bilinear',align_corners=False) for p in paths])
            o=b(x)[-1]
            for j,p in enumerate(paths):
                for view,z in zip(VIEWS,(x,o)):
                    target=filepath('images',part,view,p.stem+'.png')
                    pending.append(pool.submit(save,target,rgb(z[j:j+1])))
            if len(pending)>=32:
                for f in pending:f.result()
                pending=[]
            cnt+=len(paths)
            if cnt%150<2:print('views',part,cnt,len(files),time.asctime(),flush=True)
    for f in pending:f.result()
    for rec in df.itertuples():
        name=Path(rec.image).stem+'.png'
        copy(filepath('images',part,rec.mix,name),filepath('images',part,'mix',name))
    for v in [*VIEWS,'mix']:
        fs=sorted((DG/'images'/f'{part}_{v}').glob('*.png'))
        assert len(fs)==len(files)
        for p in fs:
            with Image.open(p) as im:
                assert max(im.size)==480
                im.verify()
    print('views complete',part,len(files),flush=True)
    return set(df.sha)
def holdout():
    for part,root,n in [('test',OLD,668),('extra',EXTRA,542)]:
        dirs(part,VIEWS)
        names=[]
        for v in VIEWS:
            src='Raw' if v=='raw' else 'Official'
            files=sorted((root/'images'/src).glob('*.png'))
            assert len(files)==n
            names.append([p.stem for p in files])
            for p in files:
                label=root/'labels'/src/(p.stem+'.txt')
                copy(p,filepath('images',part,v,p.name))
                copy(label,filepath('labels',part,v,label.name))
        assert names[0]==names[1]
        for p in names[0]:
            assert sha(filepath('labels',part,'raw',p+'.txt'))==sha(filepath('labels',part,'official',p+'.txt'))
        print('copied fixed tests',part,n)
def main():
    torch.set_num_threads(3)
    b=Frozen()
    holdout()
    with ThreadPoolExecutor(3) as pool:
        val=prepare_train(b,'val',pool)
        train=prepare_train(b,'train',pool)
    test={sha(p) for p in (OLD/'images/test').glob('*.jpg')}
    more=set(pd.read_csv(EXTRA/'manifest.csv').sha256)
    assert [len(s) for s in [train,val,test,more]]==[1797,632,668,542]
    assert len(train|val|test|more)==1797+632+668+542
    print('VIEWS COMPLETE',time.asctime(),flush=True)
if __name__=='__main__':main()
