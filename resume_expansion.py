from expanded import *
from shutil import copy2
def train_missing():
    samples=pool()
    lp=pyiqa.create_metric('lpips',device='cuda',as_loss=True).eval().requires_grad_(False)
    for seed in [*cfg["seeds"],None]:
        name=f'expanded{seed}' if seed else 'scratch'
        csvpath=folder/(name+'.csv')
        if csvpath.is_file():
            with csvpath.open() as f:rows=list(csv.DictReader(f))
            if len(rows)==cfg['steps']+1 and rows[-1]['val_psnr'] and (folder/(name+'.pt')).is_file():
                print('complete',name)
                continue
            backup=folder/('interrupted_'+str(len(rows)))
            backup.mkdir(exist_ok=True)
            for suffix in ('.csv','.pt'):
                f=folder/(name+suffix)
                if f.exists():copy2(f,backup/f.name)
        fit(samples,name,seed or 42,lp)
if __name__=='__main__':train_missing()
