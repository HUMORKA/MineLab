"""Secondary inference analysis of learned mapping residuals. No target used in forward."""
from runner import *
from paired_eval import evaluate,summarize_test
TD=D/'detail'
TYPES=['DC','HF17']
class Filtered(nn.Module):
    def __init__(self,branch,typ):
        super().__init__()
        self.mapping=branch.mapping
        self.k=typ
    def forward(self,t):
        x,f,s,base=t
        u=(self.mapping(f)+s)[:,:,:x.shape[-2],:x.shape[-1]].clamp(0,1)
        delta=u-base
        if self.k=='DC':low=delta.mean((2,3),keepdim=True)
        else:low=F.avg_pool2d(delta,17,1,8,count_include_pad=False)
        return (base+(delta-low)).clamp(0,1)
def candidate(b,typ,seed,i):
    return Filtered(load_branch(b,'R1',seed,i),typ).eval()
def valdata(b):
    names=pd.read_csv(D/'manifest.csv').query("subset=='validation'").image.to_list()
    cuts=json.loads((D/'meta.json').read_text())['thresholds']
    batches=[]
    tier=[]
    for i in range(0,len(names),2):
        x=torch.cat([read(REAL/'Train/Low'/p) for p in names[i:i+2]])
        y=torch.cat([read(REAL/'Train/Normal'/p.replace('low','normal')) for p in names[i:i+2]])
        tier.extend(np.searchsorted(cuts,y.sum((1,2,3)).cpu().numpy()/y[0].numel()/255))
        t=b(x.float()/255)
        batches.append((tuple(q.cpu() for q in t),y.float().cpu()/255))
    assert list(np.bincount(tier))==[23,20,25]
    return names,tier,batches
class Batches:
    def __init__(self,cache):self.cache=cache
    def __iter__(self):
        for t,y in self.cache:yield tuple(q.cuda() for q in t),y.cuda()
def select(b,lp):
    names,tier,vals=valdata(b)
    a=pd.read_csv(D/'r0.csv').set_index('image').loc[names].psnr.to_numpy()
    summaries=[]
    for seed in C['seeds']:
        rec=[]
        for i in range(0,1201,300):
            models=[candidate(b,k,seed,i) for k in TYPES]
            r=validation(models,Batches(vals),lp,names,tier,i,a)
            if i==0:r['delta']=0.
            rec.append(r)
        df=pd.concat(rec,ignore_index=True)
        df.to_csv(TD/f'validation_{seed}.csv',index=False)
        s=summarize(df)
        s['seed']=seed
        summaries.append(s)
        print(s[['seed','group','step','psnr','lpips','dark','mid','bright','worst']].round(6).to_string(index=False),flush=True)
    allval=pd.concat(summaries,ignore_index=True)
    allval.to_csv(TD/'summary.csv',index=False)
    rows=[]
    for seed,s in allval.groupby('seed'):
        for k,rules in selection(s).items():
            for rule,i in rules.items():
                label=f'{k}_{seed}_{i}' if i else 'R0'
                r=s[s.group.eq(k)&s.step.eq(i)].iloc[0]
                rows.append([k,seed,rule,i,label,r.psnr,r.lpips,r.dark,r.mid,r.bright,r.worst,sha(D/f's{seed}/R1_{i}.pt')])
    ch=pd.DataFrame(rows,columns='group seed rule step model val_psnr val_lpips dark mid bright worst sha256'.split())
    ch.to_csv(TD/'picks.csv',index=False)
    print('SELECTED',ch.iloc[:,:6].to_string(index=False),flush=True)
    return ch
def main():
    torch.set_num_threads(3)
    b=Frozen()
    lp=pyiqa.create_metric('lpips',device='cuda').eval().requires_grad_(False)
    ch=select(b,lp)
    models={'R0':Branch('R0',b,42).eval()}
    for r in ch.itertuples():
        if r.model not in models:models[r.model]=candidate(b,r.group,r.seed,r.step)
    for ds in ['real','sim']:
        vals=evaluate(ds,b,models,lp,TD)
        summarize_test(ds,vals,ch,TD)
    print('DETAIL COMPLETE',time.asctime())
if __name__=='__main__':main()
