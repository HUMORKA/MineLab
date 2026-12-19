"""Build the upstream-compatible tree, with fixed output names and verified inputs."""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
from collections import Counter
def install(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():assert p.read_bytes()==b,p
    else:p.write_bytes(b)
def link(p,target):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.is_symlink() or p.exists():assert p.resolve()==target.resolve(),p
    else:p.symlink_to(target.resolve(),target_is_directory=True)
def main():
    base=Path('data/paired')
    for v,signature in [(1,'47d85314b7927470cd48c97e5c1d6c896a56d6217c8e508d0736aff2d91aadcc'),(2,'9820d8b112438d94d1f5d4d25817eee618a8cf4bc63a65cd6b19f5a98c3faefa')]:
        path=Path(f'sources/verified-LOL-v{v}.zip')
        assert sha256(path.read_bytes()).hexdigest()==signature
        counts=Counter()
        with ZipFile(path) as z:
            for n in z.namelist():
                if not n.endswith('.png') or '__MACOSX' in n or '._' in n:continue
                a=Path(n)
                if v==1:
                    g,t,f=a.parts
                    target=base/'LOLv1'/dict(our485='Train',eval15='Test')[g]/dict(low='input',high='target')[t]/f
                else:
                    _,ds,split,level,f=a.parts
                    assert ds in ['Real_captured','Synthetic'] and split in ['Train','Test'] and level in ['Low','Normal']
                    target=base/'LOLv2'/ds/split/level/f
                install(target,z.read(n))
                counts[str(target.parent)]+=1
        print(counts)
        assert sum(counts.values())=={1:1000,2:3578}[v]
    tree=Path('RetinexMamba/data')
    for d in ['LOLv1','LOLv2']:link(tree/d,base/d)
    for name,source in [('Mine_Synthetic_Paired','sim'),('Real_Mine_Unpaired/CUMT-CMUID','CMUID'),('Real_Mine_Unpaired/MineHazeData','MineHazeData'),('Real_Mine_Unpaired/DsLMF_prefix','DsLMF'),('Downstream_Detection/CUMT-HelmeT','detection2')]:
        link(tree/name,Path('data',source))
    print('READY')
if __name__=='__main__':main()
