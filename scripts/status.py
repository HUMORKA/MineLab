import json, glob, zipfile
from pathlib import Path
for z in [*Path('sources').glob('*.zip'),*Path('wheels').glob('*+*.whl')]:
    print(z,z.stat().st_size,zipfile.is_zipfile(z))
    if z.suffix=='.zip' and zipfile.is_zipfile(z):
        with zipfile.ZipFile(z) as f:
            print(len(f.namelist()),f.namelist()[:5])
for f in glob.glob('sources/*.readme'):
    print(f)
    print('\n'.join(line[:145] for line in open(f) if any(x in line.lower() for x in ('download','drive.google','pan.baidu','zenodo','doi.org','}')))[:430])
