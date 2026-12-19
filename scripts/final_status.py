"""One-shot status from actual experiment files. No training decisions."""
from pathlib import Path
from datetime import datetime
import csv,json
p=Path('results/cmuid')
count=sum((sum(1 for _ in f.open())-1)//9 for f in p.glob('part*.csv'))
base=Path('data/extra_helmet/images')
print(datetime.now().isoformat(timespec='seconds'),'CMUID',count,'/ 599','new detection PNG count',min(len(list(d.glob('*.png'))) for d in base.iterdir()),'/ 542')
for f,flag in [('field','FIELD_COMPLETE'),('new_helmet','COMPLETE')]:
    s=Path('logs',f+'.log').read_text()
    print(f,'completed' if flag in s else ('error' if 'Traceback' in s else 'running or waiting'),s[-98:].strip().splitlines()[-1:] if s.strip() else '')
