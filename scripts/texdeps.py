"""Unpack verified Ubuntu TeX packages in sources, without system installation."""
import re,sys,requests,hashlib,subprocess,concurrent.futures as cf
from pathlib import Path
dest=Path('sources/tex')
dest.mkdir(exist_ok=True)
def fetch(name):
    info=subprocess.check_output(['apt-cache','show',name],text=True).strip().split('\n\n')
    s=requests.Session()
    s.trust_env=False
    for ent in info:
        meta=dict(re.findall('^(Filename|SHA256|Size): (.+)$',ent,re.M))
        if not meta.get('Filename'):continue
        f=dest/Path(meta['Filename']).name
        for mirror in ['https://mirrors.aliyun.com/ubuntu/','https://mirrors.tuna.tsinghua.edu.cn/ubuntu/','https://archive.ubuntu.com/ubuntu/']:
            try:
                if f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest()==meta['SHA256']:return f
                with s.get(mirror+meta['Filename'],timeout=(8,45)) as r:
                    r.raise_for_status()
                    b=r.content
                    assert len(b)==int(meta['Size']) and hashlib.sha256(b).hexdigest()==meta['SHA256']
                    f.write_bytes(b)
                return f
            except Exception as e:print(name,mirror,type(e).__name__)
    print('unavailable',name)
if __name__=='__main__':
    names=sys.argv[1:] or "texlive-binaries texlive-xetex texlive-base texlive-latex-base texlive-latex-recommended texlive-lang-chinese texlive-lang-cjk libkpathsea6 libptexenc1 libsynctex2 libteckit0 libtexlua53 libtexluajit2 libzzip-0-13 libpaper1 libgraphite2-3 fonts-lmodern lmodern tex-common".split()
    with cf.ThreadPoolExecutor(4) as pool:
        for f in pool.map(fetch,names):
            if f:
                subprocess.run(['dpkg-deb','-x',str(f),str(dest)],check=True)
                print('OK',f.name)
