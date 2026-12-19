"""Make a review archive on the server. Only tracked engineering files and numeric evidence."""
from pathlib import Path
import subprocess,zipfile,hashlib,json,csv,os
root=Path.cwd()
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()
def catalogue():
    paths=[*Path('results').glob('*.pt'),*Path('results/expanded').glob('*.pt'),Path('results/helmet2/weights/best.pt'),*Path('RetinexMamba/pretrained_weights').glob('*.pth'),*Path('sources/methods').glob('*.pt*'),*Path('data/incoming').glob('CUMT-*')]
    rows={str(p):sha(p) for p in sorted(paths) if p.is_file()}
    Path('docs/checksums.sha256').write_text("".join(f"{x}  {s}\n" for s,x in rows.items()))
def bundle():
    head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    files=subprocess.check_output(['git','ls-files','-z']).decode().split(chr(0))
    assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'])
    files=[Path(p) for p in files if p]
    assert not any(p.is_symlink() or p.parts[0] in ['sources','results','logs','data','wheels','RetinexMamba'] for p in files)
    dest=Path('docs/source.zip')
    primary=[(p,str(p)) for p in files]
    primary.extend((Path('docs/latex',f),'docs/latex/'+f) for f in ['paper.pdf','design.pdf'])
    evidence=['Control.csv','A.csv','B.csv','Full.csv','split.txt','speed.json','api.json','detection.json','ablate_detect.json','expanded_detection.json','new_detection.csv','helmet2/results.csv','cmuid/scores.csv','dshold/scores.csv','audit/belt_split.json','audit/new_helmet.json','audit/helmet_report.json']
    for part in ['real','mine','sim','v1','syn','expanded']:
        for f in Path('results',part).glob('**/*.csv'):
            if 'interrupted_' not in str(f):evidence.append(str(f.relative_to('results')))
    for f in Path('results').glob('*.csv'):evidence.append(f.name)
    evidence+=['audit/'+f.name for f in Path('results/audit').glob('CUMT-*.json')]
    primary.extend((Path('results',p),'evidence/'+p) for p in sorted(set(evidence)))
    with zipfile.ZipFile(dest.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        z.writestr('VERSION.txt','MineLab '+head+'\nRetinexMamba 2ba2ba54214f0762db091601c06a1de74eae98ff\n')
        for p,k in primary:
            assert p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root)
            assert p.suffix.lower() not in {'.pt','.pth','.rar','.zip','.whl','.env'}
            z.write(p,k)
    with zipfile.ZipFile(dest.with_suffix('.tmp')) as z:
        assert z.testzip() is None
        print(head,len(z.namelist()))
    dest.with_suffix('.tmp').replace(dest)
    print(dest.stat().st_size,sha(dest))
if __name__=="__main__":
    import sys
    if '--catalogue' in sys.argv:catalogue()
    else:bundle()
