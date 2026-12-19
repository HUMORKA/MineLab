"""Matched preprocessing with a held-out operational confidence threshold for each pipeline."""
from pathlib import Path
import os,sys,yaml,json,math,time,hashlib
os.environ['YOLO_OFFLINE']='true'
os.environ['WANDB_MODE']='disabled'
os.environ['YOLO_VERBOSE']='False'
import numpy as np, pandas as pd, torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.metrics import box_iou
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
DG=D/'det'
BASE=ROOT/'sources/yolov8n.pt'
K={'val':632,'test':668,'extra':542}
PIPE={'D0':('raw','raw'),'D1':('raw','official'),'D2':('official','official'),'D3raw':('mix','raw'),'D3enh':('mix','official')}
def make_cfg(train,view,test='test'):
    cfg=DG/f'{train}_{view}_{test}.yaml'
    cfg.write_text(yaml.safe_dump(dict(path=str(DG),train='images/train_'+train,val='images/val_'+view,test='images/'+test+'_'+view,names=['no-helmet','helmet'])))
    return str(cfg)
def train(v):
    assert hashlib.sha256(BASE.read_bytes()).hexdigest()=='f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36'
    name='fit_'+v
    run=DG/name
    if (run/'complete.txt').exists():
        assert (run/'weights/best.pt').is_file()
        return
    print('Training',name,time.asctime(),flush=True)
    model=YOLO(str(BASE))
    model.train(data=make_cfg(v,v),epochs=8,batch=12,imgsz=480,seed=42,device=0,workers=2,amp=False,plots=False,project=str(DG),name=name,exist_ok=True,close_mosaic=3,verbose=False,cache=False)
    assert (run/'weights/best.pt').is_file()
    df=pd.read_csv(run/'results.csv')
    assert len(df)==8 and np.isfinite(df).all().all()
    (run/'complete.txt').write_text(time.asctime())
    print('TRAINED',v,time.asctime(),flush=True)
class Validator(DetectionValidator):
    def update_metrics(self,preds,batch):
        super().update_metrics(preds,batch)
        for i,p in enumerate(preds):
            row=self._prepare_batch(i,batch)
            gt=row['bbox'][row['cls']==0]
            size=(gt[:,2:]-gt[:,:2]).prod(1).cpu().numpy()*(480/max(row["ori_shape"]))**2
            q=self._prepare_pred(p[p[:,5]==0],row)
            q=q[q[:,4].argsort(descending=True)]
            conf=q[:,4].cpu().numpy()
            overlaps=box_iou(q[:,:4],gt).cpu().numpy()
            used=np.zeros(len(gt),dtype=bool)
            name=Path(batch['im_file'][i]).stem
            self.frames.append((name,len(gt),int((size<1024).sum())))
            for j,c in enumerate(conf):
                ix=-1
                if len(gt):
                    scores=overlaps[j].copy()
                    scores[used]=-1
                    if scores.max()>=.5:
                        ix=int(scores.argmax())
                        used[ix]=True
                self.ds.append((name,float(c),int(ix>=0),int(ix>=0 and size[ix]<1024)))
def infer(m,v,split,runid,imgsz=480,bs=8):
    folder=DG/'operating'
    folder.mkdir(exist_ok=True)
    pref=folder/f'{runid}_{split}'
    if pref.with_suffix('.json').exists():
        return pd.read_csv(str(pref)+'_frames.csv'),pd.read_csv(str(pref)+'_boxes.csv',float_precision='round_trip'),json.loads(pref.with_suffix('.json').read_text())
    validator=[]
    def build(**kw):
        obj=Validator(**kw)
        obj.ds=[]
        obj.frames=[]
        validator.append(obj)
        return obj
    model=YOLO(str(DG/('fit_'+m)/'weights/best.pt'))
    score=model.val(validator=build,data=make_cfg(m,v,split if split!='val' else 'test'),split='val' if split=='val' else 'test',imgsz=imgsz,device=0,batch=bs,workers=0,plots=False,verbose=False,project=str(DG/'eval'),name=runid+'_'+split,exist_ok=True,conf=.001,iou=.7)
    metrics={'map50':float(score.box.map50),'map':float(score.box.map),'recall':float(score.box.mr),'nohelmet_ap':float(score.box.maps[0]),'nohelmet_ap50':float(score.box.ap50[0]),'detector_ms':float(score.speed['inference'])}
    frames=pd.DataFrame(validator[0].frames,columns=['image','gt','small_gt'])
    boxes=pd.DataFrame(validator[0].ds,columns=['image','conf','tp','small_tp'])
    assert frames.image.is_unique and len(frames)==K[split],(split,len(frames))
    assert frames['gt'].sum()==dict(val=648,test=691,extra=3622)[split]
    frames.to_csv(str(pref)+'_frames.csv',index=False)
    boxes.to_csv(str(pref)+'_boxes.csv',index=False)
    pref.with_suffix('.json').write_text(json.dumps(metrics,indent=2))
    return frames,boxes,metrics
def cutoff(fr,boxes):
    ids=boxes.loc[boxes.tp.eq(0),'conf'].sort_values(ascending=False).to_numpy()
    budget=int(len(fr)*.05)
    return float(np.nextafter(float(ids[budget]),np.inf)) if len(ids)>budget else .001
def collect(tag,part,fr,boxes,metrics,thresh):
    keep=boxes[boxes.conf>=thresh].copy()
    keep['fp']=1-keep.tp
    a=fr.set_index('image').join(keep.groupby('image')[['tp','small_tp','fp']].sum()).fillna(0)
    assert (a.tp<=a['gt']).all() and (a.small_tp<=a.small_gt).all()
    a.to_csv(DG/'operating'/f'{tag}_{part}_counts.csv')
    b=a.sum()
    if part=='val':assert 100*b.fp/len(fr)<=5
    return dict(pipeline=tag,subset=part,**metrics,threshold=thresh,fp100=100*b.fp/len(fr),nohelmet_recall=b.tp/b['gt'],small_recall=b.small_tp/max(b.small_gt,1),n=len(fr),gt=int(b['gt']),tp=int(b.tp),fp=int(b.fp),small_gt=int(b.small_gt),small_tp=int(b.small_tp))
def main():
    torch.set_num_threads(4)
    for view in ['raw','official','mix']:
        train(view)
        torch.cuda.empty_cache()
    rows=[]
    fixed={}
    for tag,(m,v) in PIPE.items():
        fr,boxes,metrics=infer(m,v,'val',tag)
        fixed[tag]=cutoff(fr,boxes)
        rows.append(collect(tag,'val',fr,boxes,metrics,fixed[tag]))
    (DG/'thresholds.json').write_text(json.dumps(fixed,indent=2))
    for split in ['test','extra']:
        for tag,(m,v) in PIPE.items():
            fr,boxes,metrics=infer(m,v,split,tag)
            rows.append(collect(tag,split,fr,boxes,metrics,fixed[tag]))
            print('assessed',tag,split,time.asctime(),flush=True)
            pd.DataFrame(rows).to_csv(DG/'results.csv',index=False)
    print(pd.DataFrame(rows).round(5).to_string(index=False),flush=True)
    print('DETECTION COMPLETE',time.asctime(),flush=True)
if __name__=='__main__':main()
