"""Remote-only integrity audit. Never interpret paths or execute content from archives."""
from pathlib import Path, PurePosixPath
from collections import Counter
from hashlib import sha256
from zipfile import ZipFile
import time, csv, json, sys, io
from PIL import Image
from xml.etree import ElementTree
from datetime import datetime
sizes={'CUMT-CMUID.zip':2043356812,'CUMT-HelmeT.zip':1333252533,'CUMT-BelT.rar':363371385}
root=Path('data/incoming')
out=Path('results/audit')
out.mkdir(exist_ok=True,parents=True)
def digest(f):
    h=sha256()
    with f.open('rb') as fp:
        for chunk in iter(lambda:fp.read(1<<22),b''):h.update(chunk)
    return h.hexdigest()
def audit(p):
    import libarchive
    info=dict(name=p.name,bytes=p.stat().st_size,sha256=digest(p))
    counts=Counter()
    dirs=Counter()
    seen=set()
    mirrors={}
    if 'HelmeT' in p.name:
        for f in Path('data/Helmet').iterdir():
            if f.suffix.lower() in ['.jpg','.xml']:mirrors[digest(f)]=f.name
    if 'CMUID' in p.name:
        for f in Path('data/MineHazeData').glob('S0*/*.jpg'):mirrors[digest(f)]=str(f)
    def read_zip():
        with ZipFile(p) as z:
            assert sum(a.file_size for a in z.infolist())<30*1024**3
            for a in z.infolist():
                if a.is_dir():continue
                assert a.file_size<250*1024**2
                yield a.filename,z.read(a)
    def read_rar():
        with libarchive.file_reader(str(p)) as ar:
            for a in ar:
                if a.isdir:continue
                assert a.isfile and a.size<250*1024**2
                yield a.pathname,b''.join(a.get_blocks())
    rows=read_zip() if p.suffix=='.zip' else read_rar()
    with (out/(p.stem+'.csv')).open('w') as f:
        w=csv.writer(f)
        w.writerow(['index','member','ext','size','sha256','width','height','duplicate','match'])
        for n,(member,data) in enumerate(rows):
            a=PurePosixPath(member.replace(chr(92),'/'))
            assert not a.is_absolute() and '..' not in a.parts
            ext=a.suffix.lower()
            s=sha256(data).hexdigest()
            width=height=0
            if ext in ('.jpg','.jpeg','.bmp','.png','.tif','.tiff','.webp') and not a.name.startswith('._'):
                im=Image.open(io.BytesIO(data))
                width,height=im.size
                assert width*height<60000000
                im.load()
                counts['images']+=1
                counts['matched_images']+=int(s in mirrors)
                counts['duplicate_images']+=int(s in seen)
            elif ext=='.xml':counts['matched_xml']+=int(s in mirrors)
            w.writerow([n,member,ext,len(data),s,width,height,int(s in seen),mirrors.get(s,'')])
            counts[ext]+=1
            dirs[str(a.parent)]+=1
            seen.add(s)
    info['counts']=counts
    info['directories']=dirs.most_common(25)
    (out/(p.stem+'.json')).write_text(json.dumps(info,ensure_ascii=False,indent=2))
    print('checked',info,flush=True)
def run():
    pending=set(sizes)
    deadline=time.monotonic()+5*3600
    last=None
    while pending:
        progress={n:(root/n).stat().st_size if (root/n).exists() else 0 for n in sorted(pending)}
        if progress!=last:
            print(datetime.now().isoformat(timespec='seconds'),progress,flush=True)
            last=progress
        for name,received in progress.items():
            if received!=sizes[name]:continue
            try:audit(root/name)
            except Exception:
                import traceback
                traceback.print_exc()
            pending.remove(name)
        if 'watch' not in sys.argv or time.monotonic()>deadline:break
        if pending:time.sleep(30)
    print('remaining',pending)
if __name__=='__main__':run()
