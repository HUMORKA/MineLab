"""No-reference evaluation from a frozen manifest, with resumable image-level records."""
from extra import load_mixer, technique, predict, load, rgb, loe, torch, F, np, Path, Image
import pyiqa,csv,os,sys,json,zipfile,hashlib
import pandas as pd
from PIL import ImageDraw
from expanded import saved
def manifest(ds):
    if ds=='cmuid':
        root=Path('data/CMUID')
        a=pd.read_csv("results/audit/CUMT-CMUID.csv",keep_default_na=False)
        all_hr=a[a.member.str.contains('/CUMID_train_HR/',regex=False) & (a.width>0)]
        assert len(all_hr)==600, len(all_hr)
        a=all_hr.drop_duplicates('sha256').copy()
        a=a[(a.width>0)&(a.match=='')].copy()
        assert 0<len(a)<=600
        with zipfile.ZipFile('data/incoming/CUMT-CMUID.zip') as z:
            for i,r in a.iterrows():
                f=root/(str(r['index']).zfill(6)+r.ext)
                b=f.read_bytes() if f.is_file() else z.read(r.member)
                assert hashlib.sha256(b).hexdigest()==r.sha256
                if not f.is_file():f.write_bytes(b)
                a.at[i,'file']=f.name
        a[['file','member','sha256']].to_csv(root/'manifest.csv',index=False)
        return [root/k for k in a.file]
    if ds=='dark':
        root=Path("data/DsLMF_dark")
        a=pd.read_csv(root/'manifest.csv')
        assert len(a)==1500
        assert a.sha256.is_unique and a['mean'].between(5,85).all()
        # Simple random sampling without replacement, fixed before model evaluation.
        return [root/k for k in sorted(a.sample(300,random_state=42).file)]
    if ds=='dshold':
        a=sorted(Path('data/DsLMF').glob('*.jpg'))
        assert len(a)==4800
        ids=a[4000::8]
        assert {k.stem for k in ids}=={k.stem for k in Path("data/sim/Test/Normal").glob('*.png')}
        return ids
    if ds=='smoke':
        return sorted(Path('data/DsLMF').glob('*.jpg'))[:4]
    raise ValueError(ds)
def collate(ds,df):
    keys=['niqe','brisque','loe','clip']
    assert df.groupby('method').size().nunique()==1
    assert not df.duplicated(['method','image']).any()
    assert np.isfinite(df[keys]).all().all()
    table=df.groupby('method',sort=False)[keys].mean()
    print(table)
    table.to_csv(f'docs/{ds}.csv',index_label='Method',float_format='%.4f')
    root=Path("results",ds)
    canvas=Image.new("RGB",(4*306,346),"white")
    for i,k in enumerate(['Raw','Official','Full','Blend']):
        im=Image.open(root/(k+'.png')).resize((300,200))
        crop=im.crop((91,62,211,118)).resize((300,140))
        ImageDraw.Draw(im).rectangle((91,62,211,118),outline='#f23b37',width=2)
        canvas.paste(im,(306*i,0));canvas.paste(crop,(306*i,205))
    canvas.save(f'docs/{ds}.png')
@torch.no_grad()
def run(ds):
    files=manifest(ds)
    print('images',len(files),ds)
    root=Path('results',ds)
    root.mkdir(exist_ok=True)
    (root/'files.txt').write_text('\n'.join(map(str,files)))
    metrics=[pyiqa.create_metric(k,device='cuda') for k in ['niqe','brisque']]
    nets={k:technique(k) for k in ('Official','Control','A','B','Full')}
    mixer=load_mixer()
    if ds!='smoke':nets['Expanded42']=saved('expanded42')
    def convert(x):return (x.clamp(0,1)*255).round()/255
    batch=3
    for t in range(0,len(files),batch):
        path=root/f'part{t:06d}.csv'
        if path.is_file():continue
        subset=files[t:t+batch]
        x=torch.cat([F.interpolate(load(f),(320,480),mode='bilinear',align_corners=False) for f in subset])
        x=convert(x)
        outs={'Raw':x,'Gamma':x.sqrt()}
        for k,m in nets.items():outs[k]=convert(predict(m,x))
        outs['Blend']=mixer(x,outs['Official'],outs['Full'])
        rows=[]
        for k,v in outs.items():
            v=convert(v)
            scores=[m(v).view(-1).cpu().numpy() for m in metrics]
            assert all(len(s)==len(subset) for s in scores)
            for j,f in enumerate(subset):
                a,b=rgb(x[j:]),rgb(v[j:])
                if t+j==0:Image.fromarray(b).save(root/(k+'.png'))
                rows.append([f.name,k,scores[0][j],scores[1][j],loe(a,b),(b.max(2)>=254).mean(),b.mean()/255])
        tmp=path.with_suffix('.part')
        df=pd.DataFrame(rows,columns=['image','method','niqe','brisque','loe','clip','mean'])
        assert np.isfinite(df.iloc[:,2:]).all().all(),df
        df.to_csv(tmp,index=False)
        tmp.replace(path)
        if t%30==0:print(ds,t+len(subset),'/',len(files))
    df=pd.concat([pd.read_csv(f) for f in sorted(root.glob('part*.csv'))],ignore_index=True)
    assert set(df.image)==set(f.name for f in files)
    df.to_csv(root/'scores.csv',index=False)
    collate(ds,df)
if __name__=="__main__":run(sys.argv[1])
