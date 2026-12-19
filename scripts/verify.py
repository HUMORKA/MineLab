"""Check end-to-end consistency without rerunning training."""
from pathlib import Path
import json,hashlib,csv,sys,zipfile,os
import numpy as np,pandas as pd,requests,pymupdf
from collections import Counter
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def validate_inputs():
    ids={'CUMT-BelT':'aca35092eaa9d893cbb6481091a79323e8efe027a544b34f8f24d386b5d381d6','CUMT-CMUID':'095b86a363f9e1176ba9a858928300f551de17bd3e71bacc9644280bdec36f97','CUMT-HelmeT':'443dd941879ed6af40c8e221a112e2288ccec32e854b98037038c87df9abd8c6'}
    for name,s in ids.items():
        row=json.load(open('results/audit/'+name+'.json'))
        f=Path('data/incoming')/row['name']
        assert f.stat().st_size==row['bytes'] and row['sha256']==s
        if '--hash' in sys.argv:assert digest(f)==s
    print('archives OK',len(ids))
    for m in ('Control','A','B','Full','blend'):
        assert Path('results',m+'.pt').stat().st_size>100
    assert pd.read_csv('docs/coverage.csv').Absent.sum()==0
    assert len(pd.read_csv('results/helmet2/results.csv'))==8
    assert pd.read_csv('docs/reproduction.csv')['Abs. diff'].max()<.2
    for name in ('expanded42','expanded43','expanded44','scratch'):
        a=pd.read_csv('results/expanded/'+name+'.csv')
        assert list(a.step)==list(range(1201)) and len(a.val_psnr.dropna())==5
        assert np.isfinite(a.loss.dropna()).all()
    for ds,n in [('real',100),('syn',100),('v1',15),('mine',132),('sim',100)]:
        for k in pd.read_csv('docs/'+ds+'.csv').Method:
            d=Path('results',ds,k)
            scores=pd.read_csv(d/'scores.csv')
            q=pd.read_csv(d/'iqa.csv')
            assert len(scores)==len(q)==n and scores.image.is_unique and q.image.is_unique
            assert [Path(v).stem for v in scores.image]==[Path(v).stem for v in q.image]
    print('core results OK')
def check_external():
    for ds,n in [('cmuid',599),('dshold',100)]:
        d=Path('results',ds)
        manifest=(d/'files.txt').read_text().splitlines()
        a=pd.read_csv(d/'scores.csv')
        expected=pd.read_csv(f'docs/{ds}.csv').set_index('Method')
        assert len(a)==n*9 and len(manifest)==len(set(manifest))==n
        assert not a.duplicated(['image','method']).any()
        assert a.groupby('method').size().eq(n).all() and a.groupby('image').size().eq(9).all()
        assert set(a.image)=={Path(f).name for f in manifest}
        v=a.groupby('method')[expected.columns].mean().loc[expected.index]
        assert np.allclose(v.to_numpy(),expected.to_numpy(),atol=.000051,rtol=0)
        print(ds,len(a),'verified')
    assert len(pd.read_csv('data/extra_helmet/manifest.csv'))==542
    assert len(pd.read_csv('docs/new_detection.csv'))==5
    assert len(pd.read_csv('docs/api.csv'))==6
    assert pd.read_csv('docs/api.csv').Maps.sum()==18
    assert pd.read_csv('docs/api.csv')['Det. views'].sum()==2
    print('detector and API OK')
def docs():
    for k in ('design','paper'):
        n=sum(s.startswith('= ') for s in Path('docs',k+'.txt').read_text().splitlines())
        for sub in ('','latex'):
            d=pymupdf.open(Path('docs',sub,k+'.pdf'))
            assert len(d)==n,(k,sub,len(d),n)
            assert min(len(p.get_text()) for p in d)>190
            for p in d:
                for b in p.get_text('blocks'):
                    assert b[0]>=0 and b[2]<=p.rect.width+1 and b[3]<=p.rect.height+1
            print('pdf',sub,k,n)
    for path in ['paper.pdf','design.pdf','source.zip']:
        f=Path('docs',path)
        assert f.is_file()
        a=requests.get("http://127.0.0.1:7868/reports/"+path,timeout=30)
        assert a.ok and hashlib.sha256(a.content).hexdigest()==digest(f)
    with zipfile.ZipFile('docs/source.zip') as z:
        assert z.testzip() is None
        assert all(not name.startswith(('data/','results/','sources/','logs/','.git/')) for name in z.namelist())
        for name in ['README.md','docs/paper.tex','docs/design.tex','docs/latex/design.pdf','app/ui.js','server.py','docs/cmuid.csv']:assert name in z.namelist()
    print('three downloads and source archive OK')
if __name__=='__main__':
    validate_inputs()
    if '--core' not in sys.argv:check_external();docs()
    print('CHECKS COMPLETE')
