"""Image-level exposure diagnostic. Regression only sees the training manifest."""
from runner import *
from paired_eval import evaluate
OUT=D/'frame'
def feature(fr):
    x,_,_,y=fr
    parts=[]
    for z in (x,y):
        v=z.mean(1,True)
        local=F.avg_pool2d(v,3,1,1,count_include_pad=False)
        blur=F.avg_pool2d(v,16,16,ceil_mode=True,count_include_pad=False)
        tile=blur.flatten(1)
        q=torch.quantile(tile,z.new_tensor([.02,.1,.25,.5,.75,.9,.98]),dim=1).T
        parts.extend([z.mean((2,3)),z.std((2,3)),q,mean((v-local).abs())[:,None],
                      v.flatten(1).clamp_min(.002).log().mean(1,keepdim=True),
                      z.amax(1).flatten(1).mean(1,keepdim=True),
                      tile.std(1,keepdim=True),mean((v<.04).float())[:,None],
                      mean((v>.85).float())[:,None]])
    return torch.cat(parts,dim=1).double()
def gate(y):
    return (4*y.mean(1,True)*(1-y.amax(1,True))).clamp(.0,1.)
def response(t,y):
    pred=t[-1]
    w=gate(pred)
    return (mean((y-pred)*w)/(mean(w.square())+1.e-6)).clamp(-.20,.20)
class Frame(nn.Module):
    def __init__(self,params):
        super().__init__()
        for name,x in params.items():self.register_buffer(name,x)
    def forward(self,t):
        x=feature(t)
        shift=(((x-self.mu)/self.sd)@self.beta+self.bias).float().clamp(-.08,.08)*self.strength
        return (t[-1]+shift[:,None,None,None]*gate(t[-1])).clamp(0,1)
def read_pairs(nms):
    x=torch.cat([read(REAL/'Train/Low'/p) for p in nms]).float()/255
    y=torch.cat([read(REAL/'Train/Normal'/p.replace('low','normal')) for p in nms]).float()/255
    return x,y
@torch.no_grad()
def train_features(b):
    fit=pd.read_csv(D/'manifest.csv').query("subset=='fit'").image.to_list()
    assert len(fit)==621
    chunks=[]
    for i in range(0,len(fit),3):
        file=OUT/f'chunk{i:03}.npz'
        if not file.exists():
            x,y=read_pairs(fit[i:i+3])
            t=b(x)
            v=torch.cat([feature(t),response(t,y)[:,None]],dim=1)
            np.savez(file,name=fit[i:i+3],values=v.cpu().numpy())
        a=np.load(file)
        assert list(a['name'])==fit[i:i+3]
        chunks.append(a['values'])
        if i%60==0:print('frame',i+3,'of',len(fit),time.asctime(),flush=True)
    arr=np.concatenate(chunks)
    assert np.isfinite(arr).all() and len(arr)==621
    np.savez(OUT/'fit.npz',name=fit,values=arr)
    print('FEATURES COMPLETE',arr.shape,time.asctime())
if __name__=='__main__':
    torch.set_num_threads(3)
    train_features(Frozen())
