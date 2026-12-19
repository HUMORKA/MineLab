"""R6 uses paired replay and masked teacher consistency. No tuning on mine holdout."""
from runner import *
from paired_eval import summarize_test,evaluate
P=D/'r6'
MINE=ROOT/'data/MineHazeData'
ARMS=['R6fix','R6ema']
def mine_path(scenes):return [p for s in scenes for p in sorted((MINE/s).glob('*.jpg'))]
def mine_img(p,res):return F.interpolate(read(p).float()/255,res,mode='bilinear',align_corners=False)
def init(k,seed,b):
    m=Branch('R3',b,seed)
    m.k=k
    return m
def one(seed,tr,unlab,b,lp,cache,names,tier,ref):
    f=P/f's{seed}'
    f.mkdir(exist_ok=True)
    if (f/'selection.json').exists():return
    models=[init(k,seed,b) for k in ARMS]
    teachers=[copy.deepcopy(m).requires_grad_(False).eval() for m in models]
    opts=[torch.optim.AdamW(m.parameters(),lr=2e-5,weight_decay=1e-4) for m in models]
    random.seed(seed)
    torch.manual_seed(seed)
    records=[]
    with (f/'loss.csv').open('w') as fp:
        w=csv.writer(fp)
        w.writerow('step group loss supervised consistency reliable'.split())
        for i in range(151):
            if i:
                x,y=batch(tr,2,128)
                x,y=x.float()/255,y.float()/255
                u,_=batch(unlab,2,128)
                weak=u.flip(3)
                noisy=(u+.008*torch.randn_like(u)).clamp(0,1)
                t=b(torch.cat([x,noisy,weak]))
                strong=tuple(v[:4] for v in t)
                wt=tuple(v[4:] for v in t)
                for j,(m,teacher,opt) in enumerate(zip(models,teachers,opts)):
                    with torch.no_grad():
                        target=teacher(wt).flip(3)
                        lum=u.mean(1,True)
                        valid=(lum>.02)&(u.amax(1,True)<.95)&((strong[-1][2:]-target).abs().mean(1,True)<.06)
                    z=m(strong)
                    e=z[:2]-y
                    sup=(e.square()+1e-6).sqrt().mean()+.05*torch.fft.rfft2(e,norm='ortho').abs().mean()+.02*lp(z[:2],y)
                    consist=((z[2:]-target).abs()*valid).sum()/(3*valid.sum().clamp_min(1))
                    loss=sup+.5*consist
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    if j:
                        with torch.no_grad():
                            for a,g in zip(teacher.parameters(),m.parameters()):a.lerp_(g,.01)
                    w.writerow([i,m.k,float(loss),float(sup),float(consist),float(valid.float().mean())])
            if i%50==0:
                for m in models:torch.save(m.state_dict(),f/f'{m.k}_{i}.pt')
                r=validation(models,cache,lp,names,tier,i,ref)
                if i==0:r['delta']=0.
                records.append(r)
                df=pd.concat(records,ignore_index=True)
                df.to_csv(f/'validation.csv',index=False)
                s=summarize(df)
                s.to_csv(f/'summary.csv',index=False)
                print(seed,time.asctime(),s.tail(1).round(7).to_string(index=False),flush=True)
    assert df.shape[0]==68*2*4 and np.isfinite(df.psnr).all()
    (f/'selection.json').write_text(json.dumps(selection(s),indent=2))
    print('R6 SELECTED',seed,selection(s),flush=True)
def fit():
    a=mine_path(['S01','S02','S03'])
    h=mine_path(['S04','S05'])
    assert len(a)==168 and len(h)==132 and not {sha(p) for p in a}&{sha(p) for p in h}
    unl=[(x,x) for x in [mine_img(p,(256,384)) for p in a]]
    tr,va,_,names,tier,q=prepare()
    lp=pyiqa.create_metric('lpips',device='cuda',as_loss=True).eval().requires_grad_(False)
    b=Frozen()
    cache=build_cache(b,va)
    ref=pd.read_csv(D/'r0.csv').set_index('image').loc[names].psnr.to_numpy()
    for seed in C['seeds']:one(seed,tr,unl,b,lp,cache,names,tier,ref)
    print('R6 TRAINING COMPLETE',time.asctime(),flush=True)
def loaded(b,k,seed,i):
    m=init(k,seed,b)
    m.load_state_dict(torch.load(P/f's{seed}'/f'{k}_{i}.pt',weights_only=True,map_location='cpu'))
    return m.eval()
@torch.no_grad()
def mine_eval(b):
    files=mine_path(['S04','S05'])
    models={'R0':Branch('R0',b,42)}
    for seed in C['seeds']:
        for k in ARMS:models[f'{k}_{seed}']=loaded(b,k,seed,150)
    metrics=[pyiqa.create_metric(k,device='cuda').eval() for k in ('niqe','brisque')]
    records=[]
    for n in range(0,len(files),2):
        paths=files[n:n+2]
        x=torch.cat([mine_img(p,(320,480)) for p in paths])
        t=b(x)
        for label,m in models.items():
            y=(255*m(t)).round()/255
            niq,bri=[metric(y).reshape(-1) for metric in metrics]
            a=torch.stack([niq,bri,mean(y),mean((y-t[-1]).abs())],1).cpu().numpy()
            for p,row in zip(paths,a):records.append([label,p.parent.name,p.name,*row])
        if n%30==0:print('mine',n,time.asctime())
    df=pd.DataFrame(records,columns='model scene image niqe brisque intensity abs_change_vs_float'.split())
    assert len(df)==132*7 and np.isfinite(df.iloc[:,3:]).all().all()
    df.to_csv(P/'mine.csv',index=False)
    summary=df.groupby('model')[['niqe','brisque','intensity','abs_change_vs_float']].mean()
    print(summary.to_string())
    summary.to_csv(P/'mine_summary.csv')
def test():
    b=Frozen()
    models={'R0':Branch('R0',b,42).eval()}
    rows=[]
    for seed in C['seeds']:
        f=P/f's{seed}'
        s=pd.read_csv(f/'summary.csv')
        sel=json.loads((f/'selection.json').read_text())
        for k in ARMS:
            for rule,i in sel[k].items():
                name=f'{k}_{seed}_{i}' if i else 'R0'
                if name not in models:models[name]=loaded(b,k,seed,i)
                a=s[s.group.eq(k)&s.step.eq(i)].iloc[0]
                rows.append([k,seed,rule,i,name,a.psnr,a.lpips,a.dark,a.mid,a.bright,a.worst,sha(f/f'{k}_{i}.pt')])
    picks=pd.DataFrame(rows,columns='group seed rule step model val_psnr val_lpips dark mid bright worst sha256'.split())
    picks.to_csv(P/'picks.csv',index=False)
    lp=pyiqa.create_metric('lpips',device='cuda').eval().requires_grad_(False)
    for ds in ['real','sim']:
        z=evaluate(ds,b,models,lp,P)
        summarize_test(ds,z,picks,P)
    mine_eval(b)
    print('R6 EVALUATION COMPLETE',time.asctime())
if __name__=='__main__':
    torch.set_num_threads(3)
    fit()
    torch.cuda.empty_cache()
    test()
