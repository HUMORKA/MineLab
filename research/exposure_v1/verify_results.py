"""Trace every summary back to image records, not rounded presentation tables."""
from pathlib import Path
import numpy as np, pandas as pd, hashlib,json,sys
D=Path(__file__).resolve().parent
DG=D/'det'
OUT=D/'release'
OUT.mkdir(exist_ok=True)
def sha(file):return hashlib.sha256(file.read_bytes()).hexdigest()
def verify_hashes(manifest):
    for line in manifest.read_text().splitlines():
        digest,rel=line.split(maxsplit=1)
        assert sha(D/rel)==digest,rel
def cluster(k):
    return 'M'+str(int(k.split('_')[1])//100) if k.startswith('MHDD_') else k[:10]
def detect(complete=True):
    ds=pd.read_csv(DG/'results.csv',float_precision='round_trip')
    assert len(ds)==15
    for n in [480,960,1440]:
        f=DG/f'scale/{n}.csv'
        if complete:assert f.is_file()
        if f.exists():ds=pd.concat([ds,pd.read_csv(f,float_precision='round_trip')],ignore_index=True)
    assert ds.groupby('pipeline').threshold.nunique().eq(1).all()
    assert ds[ds.subset=='val'].fp100.le(5).all()
    assert ds[['pipeline','subset']].duplicated().sum()==0
    assert np.isfinite(ds.iloc[:,2:]).all().all()
    for v in ['raw','official','mix']:
        train=pd.read_csv(DG/f'fit_{v}/results.csv')
        assert len(train)==8 and np.isfinite(train).all().all()
    audit=pd.read_csv(DG/'scale/labels_audit.csv')
    assert len(audit)==542 and audit.size_match.all() and audit.n0.sum()==3622 and audit['count'].sum()==4975
    byblock=[]
    hold=[]
    size=[]
    for r in ds.itertuples():
        path=DG/'operating'/f'{r.pipeline}_{r.subset}'
        counts=pd.read_csv(str(path)+'_counts.csv').set_index('image')
        det=pd.read_csv(str(path)+'_boxes.csv',float_precision='round_trip')
        chosen=det[det.conf>=r.threshold]
        assert len(counts)==r.n=={'val':632,'test':668,'extra':542}[r.subset]
        assert counts.index.is_unique
        assert r.tp==chosen.tp.sum()==counts.tp.sum()
        assert r.fp==(1-chosen.tp).sum()==counts.fp.sum()
        assert r.small_tp==chosen.small_tp.sum()==counts.small_tp.sum()
        assert r.gt==counts['gt'].sum()=={'val':648,'test':691,'extra':3622}[r.subset]
        assert abs(r.nohelmet_recall-r.tp/r.gt)<1.e-9
        counts['block']=counts.index.map(cluster)
        groups=counts.groupby('block')[['gt','tp','fp','small_gt','small_tp']].sum()
        loo=[]
        for k,rec in groups.iterrows():
            n=(counts.block==k).sum()
            byblock.append([r.pipeline,r.subset,k,n,*rec.values])
            if rec['gt']<r.gt:loo.append((r.tp-rec.tp)/(r.gt-rec['gt']))
        if r.subset=='extra':
            for label,mask in [('M53',counts.block=='M53'),('rest',counts.block!='M53')]:
                z=counts.loc[mask,['gt','tp','fp']].sum()
                hold.append([r.pipeline,label,int(mask.sum()),int(z['gt']),int(z.tp),int(z.fp),z.tp/z['gt'],100*z.fp/mask.sum()])
        size.append([r.pipeline,r.subset,r.gt,r.small_gt,r.small_tp,r.small_recall,(r.tp-r.small_tp)/(r.gt-r.small_gt),min(loo),max(loo)])
    pd.DataFrame(byblock,columns='pipeline subset block n gt tp fp small_gt small_tp'.split()).to_csv(OUT/'blocks.csv',index=False)
    pd.DataFrame(hold,columns='pipeline block n gt tp fp recall fp100'.split()).to_csv(OUT/'concentration.csv',index=False)
    pd.DataFrame(size,columns='pipeline subset gt small_gt small_tp small_recall larger_recall omit_min omit_max'.split()).to_csv(OUT/'sensitivity.csv',index=False)
    ds.to_csv(OUT/'detectors.csv',index=False)
    print('verified detector conditions',len(ds),'x image records, including FP and TP')
    print(pd.read_csv(OUT/'concentration.csv').round(5).to_string(index=False))
def enhance(complete=True):
    stages=[(D,4,1200),(D/'r5',5,1200),(D/'r6',2,150),(D/'r7',1,1200)]
    tables=[]; scores=[]; logs=[]; curve=[]; nstep=0
    for d,n,steps in stages:
        if not complete and not (d/'sim_delta.csv').exists():continue
        p=pd.read_csv(d/'picks.csv')
        assert len(p)==6*n and set(p.seed)=={42,43,44}
        for row in p.itertuples():
            assert row.sha256==sha(d/f's{row.seed}/{row.group}_{row.step}.pt')
        for seed in [42,43,44]:
            f=d/f's{seed}'
            train=pd.read_csv(f/'loss.csv')
            if 'group' not in train:train['group']='R7'
            assert np.isfinite(train.drop(columns='group')).all().all()
            assert len(train)==n*steps and not train.duplicated(['step','group']).any()
            assert train.groupby('group').step.nunique().eq(steps).all()
            nstep+=len(train)
            val=pd.read_csv(f/'validation.csv')
            assert val.groupby(['group','step']).image.nunique().eq(68).all()
            s=pd.read_csv(f/'summary.csv')
            for k,a in s.groupby('group'):
                loss=train.query('group==@k').loss
                logs.append([k,seed,steps,loss.iloc[:min(50,steps)].mean(),loss.iloc[-50:].mean(),a.psnr.max()])
                for rule,key in [('robust','worst'),('mean','psnr')]:
                    w=a.sort_values([key,'lpips','step'],ascending=[False,True,True]).iloc[0]
                    pick=p[(p.group==k)&(p.seed==seed)&(p.rule==rule)].iloc[0]
                    assert w.step==pick.step and abs(w.psnr-pick.val_psnr)<.00001
            s['seed']=seed
            curve.append(s)
        tables.append(p)
        for ds in ['real','sim']:
            data=pd.read_csv(d/f'{ds}_scores.csv')
            r0=data[data.model=='R0'].set_index('image')
            assert data.groupby('model').image.nunique().eq(100).all()
            assert not data.duplicated(['image','model']).any()
            z=pd.read_csv(d/f'{ds}_delta.csv')
            for r in z.itertuples():
                subset=p[(p.group==r.group)&(p.rule==r.rule)]
                vals=[]
                for rec in subset.itertuples():
                    arr=data[data.model==rec.model].set_index('image').loc[r0.index]
                    vals.append((arr.bias.abs() if r.metric=='abs_bias' else arr[r.metric]).values)
                assert abs(np.mean(vals)-r.mean)<1.e-9 and abs(np.std(np.mean(vals,axis=1),ddof=1)-r.sd)<1.e-9
            scores.append(z)
    allp=pd.concat(tables,ignore_index=True)
    a=pd.concat(scores,ignore_index=True)
    allp.to_csv(OUT/'picks.csv',index=False)
    a.to_csv(OUT/'effects.csv',index=False)
    pd.concat(curve).to_csv(OUT/'curves.csv',index=False)
    pd.DataFrame(logs,columns='group seed steps loss_first50 loss_last50 peak_val'.split()).to_csv(OUT/'training.csv',index=False)
    print('checked steps',nstep,'fits',len(logs),'nonzero robust selections',sum((allp.rule=='robust')&(allp.step>0)))
    if complete:assert len(logs)==36 and nstep==36900
    print(a.query("dataset=='real' and metric=='psnr' and rule=='mean'").round(6).to_string(index=False))
if __name__=='__main__':
    full='--partial' not in sys.argv
    verify_hashes(D/'protected.sha256')
    verify_hashes(D/'r5/sources.sha256')
    verify_hashes(DG/'trained.sha256')
    detect(full)
    enhance(full)
    print('CHECKS PASSED',full)
