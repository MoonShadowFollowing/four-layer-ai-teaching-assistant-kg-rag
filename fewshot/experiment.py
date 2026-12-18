"""ResNet12 / full second-order MAML / inductive feature calibration.

Real experiment: data/{train,val,test}/{class_id}/*.jpg with disjoint classes.
Smoke mode is synthetic tensor data, never mini-ImageNet evidence.
"""
import argparse,copy,json,math,random,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call

ROOT=Path(__file__).resolve().parent
class Block(nn.Module):
    def __init__(self,a,b):
        super().__init__(); self.body=nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.LeakyReLU(.1),nn.Conv2d(b,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.LeakyReLU(.1),nn.Conv2d(b,b,3,padding=1,bias=False),nn.GroupNorm(4,b));self.skip=nn.Conv2d(a,b,1,bias=False)
    def forward(self,x):return F.max_pool2d(F.leaky_relu(self.body(x)+self.skip(x),.1),2)
class ResNet12(nn.Module):
    def __init__(self,classes=5,width=16):
        super().__init__(); widths=[width,width*2,width*4,width*8];self.encoder=nn.Sequential(*[Block(a,b)for a,b in zip([3]+widths[:-1],widths)]);self.head=nn.Linear(widths[-1],classes)
    def features(self,x):return self.encoder(x).mean((2,3))
    def forward(self,x):return self.head(self.features(x))

class Data:
    def __init__(self,path,smoke=False,size=84):
        self.smoke=smoke;self.size=size;self.splits={}
        if smoke:
            self.splits={s:{f'{s}_{i}':None for i in range(6)} for s in ('train','val','test')};return
        for s in ('train','val','test'):
            folder=Path(path)/s
            self.splits[s]={c.name:sorted(f for f in c.iterdir() if f.suffix.lower() in ('.jpg','.jpeg','.png'))for c in sorted(folder.iterdir())if c.is_dir()}
            if not self.splits[s]:raise ValueError('Empty split '+s)
        sets=[set(self.splits[s])for s in ('train','val','test')]
        if any(sets[i]&sets[j]for i in range(3)for j in range(i)):raise ValueError('Class identifiers overlap between splits')
    def image(self,path,rng):
        if self.smoke:return torch.randn(3,self.size,self.size,generator=torch.Generator().manual_seed(rng.randrange(2**31)))
        with Image.open(path)as im: a=np.array(im.convert('RGB').resize((self.size,self.size)),dtype=np.float32).copy()/255
        return (torch.from_numpy(a).permute(2,0,1)-.5)/.5
    def episode(self,split,ways,shots,queries,seed,device):
        rng=random.Random(seed);classes=rng.sample(list(self.splits[split]),ways);sx=[];qx=[]
        for c in classes:
            files=[None]*(shots+queries) if self.smoke else rng.sample(self.splits[split][c],shots+queries)
            imgs=[self.image(f,rng)for f in files];sx.extend(imgs[:shots]);qx.extend(imgs[shots:])
        return torch.stack(sx).to(device),torch.arange(ways,device=device).repeat_interleave(shots),torch.stack(qx).to(device),torch.arange(ways,device=device).repeat_interleave(queries)
    def batch(self,batch,seed,device):
        rng=random.Random(seed);classes=list(self.splits['train']);xs=[];ys=[]
        for _ in range(batch):
            i=rng.randrange(len(classes));files=self.splits['train'][classes[i]];xs.append(self.image(None if self.smoke else rng.choice(files),rng));ys.append(i)
        return torch.stack(xs).to(device),torch.tensor(ys,device=device)

def maml(model,sx,sy,qx,steps,lr,training):
    params=dict(model.named_parameters())
    for _ in range(steps):
        loss=F.cross_entropy(functional_call(model,params,(sx,)),sy)
        grads=torch.autograd.grad(loss,tuple(params.values()),create_graph=training)
        params={k:v-lr*g for (k,v),g in zip(params.items(),grads)}
    return functional_call(model,params,(qx,))

def calibration(support,query,reference,alpha):
    # Support-only statistics; query labels/statistics are never used.
    mu=support.mean(0);var=support.var(0,unbiased=False).clamp_min(1e-5)
    ref_mu,ref_var=reference
    target_mu=(1-alpha)*mu+alpha*ref_mu;target_var=(1-alpha)*var+alpha*ref_var
    transform=lambda z:(z-target_mu)/target_var.clamp_min(1e-5).sqrt()
    return transform(support),transform(query)

def proto(support,sy,query,ways,adaptive=False):
    centers=torch.stack([support[sy==c].mean(0)for c in range(ways)])
    if adaptive:
        # Reweight labeled support only: inductive, no query pseudo labels.
        for _ in range(3):
            updated=[]
            for c in range(ways):
                z=support[sy==c];weights=F.softmax(-((z-centers[c])**2).mean(1),dim=0);updated.append((weights[:,None]*z).sum(0))
            centers=.5*centers+.5*torch.stack(updated)
    return -torch.cdist(query,centers).square()/support.shape[1]

def alignment(a,b):return (a.mean(0)-b.mean(0)).square().mean()+(a.var(0,unbiased=False)-b.var(0,unbiased=False)).square().mean()
def reference_stats(model,data,args,device):
    with torch.no_grad():
        feats=torch.cat([model.features(data.batch(args.batch,7000+i,device)[0])for i in range(args.stat_batches)])
    return feats.mean(0),feats.var(0,unbiased=False).clamp_min(1e-5)

def evaluate(base,meta,data,args,device,reference,split,shots,episodes,alpha):
    rows={n:[]for n in ['ResNet12_linear','ResNet12_proto','MAML','calibration','prototype_update','calibration_plus_update']}
    for i in range(episodes):
        sx,sy,qx,qy=data.episode(split,args.ways,shots,args.queries,90000+i,device)
        with torch.no_grad():zs=base.features(sx);zq=base.features(qx)
        # Ordinary backbone + support-trained linear head.
        torch.manual_seed(500+i);head=nn.Linear(zs.shape[1],args.ways).to(device);opt=torch.optim.SGD(head.parameters(),lr=.1)
        for _ in range(args.head_steps):opt.zero_grad();F.cross_entropy(head(zs),sy).backward();opt.step()
        pred={'ResNet12_linear':head(zq).detach(),'ResNet12_proto':proto(zs,sy,zq,args.ways)}
        pred['MAML']=maml(meta,sx,sy,qx,args.inner_steps,args.inner_lr,False).detach()
        cs,cq=calibration(zs,zq,reference,alpha)
        pred.update(calibration=proto(cs,sy,cq,args.ways),prototype_update=proto(zs,sy,zq,args.ways,True),calibration_plus_update=proto(cs,sy,cq,args.ways,True))
        for name,logits in pred.items():rows[name].append(float((logits.argmax(1)==qy).float().mean()))
    return {name:{'accuracy':float(np.mean(v)),'ci95_normal_approx':float(1.96*np.std(v,ddof=1)/math.sqrt(len(v)))if len(v)>1 else None,'episode_accuracy':v}for name,v in rows.items()}

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--smoke',action='store_true');p.add_argument('--steps',type=int,default=5000);p.add_argument('--episodes',type=int,default=600);p.add_argument('--ways',type=int,default=5);p.add_argument('--queries',type=int,default=15);p.add_argument('--width',type=int,default=16);p.add_argument('--batch',type=int,default=32);p.add_argument('--inner-steps',type=int,default=3);p.add_argument('--inner-lr',type=float,default=.01);p.add_argument('--head-steps',type=int,default=50);p.add_argument('--stat-batches',type=int,default=20);p.add_argument('--align-weight',type=float,default=.01);p.add_argument('--out',default='results');a=p.parse_args()
    torch.manual_seed(20261118);random.seed(20261118);np.random.seed(20261118);torch.set_num_threads(2)
    if a.smoke:a.steps=1;a.episodes=2;a.queries=2;a.ways=3;a.width=4;a.batch=6;a.inner_steps=1;a.head_steps=2;a.stat_batches=2
    device=torch.device('cuda'if torch.cuda.is_available()else'cpu');data=Data(a.data,a.smoke,32 if a.smoke else 84)
    base=ResNet12(len(data.splits['train']),a.width).to(device);meta=ResNet12(a.ways,a.width).to(device)
    bo=torch.optim.Adam(base.parameters(),lr=.001);mo=torch.optim.Adam(meta.parameters(),lr=.001);losses=[]
    start=time.perf_counter()
    for i in range(a.steps):
        x,y=data.batch(a.batch,i,device);z=base.features(x);augment=base.features((x+.05*torch.randn_like(x)).clamp(-1,1));ce=F.cross_entropy(base.head(z),y);align=alignment(z,augment);loss=ce+a.align_weight*align;bo.zero_grad();loss.backward();bo.step()
        sx,sy,qx,qy=data.episode('train',a.ways,1,a.queries,10000+i,device);ml=F.cross_entropy(maml(meta,sx,sy,qx,a.inner_steps,a.inner_lr,True),qy);mo.zero_grad();ml.backward();mo.step();losses.append({'step':i,'ce':float(ce.detach()),'alignment':float(align.detach()),'maml_query_loss':float(ml.detach())})
        if (i+1)%50==0:print('training',i+1,'/',a.steps,'CE',round(losses[-1]['ce'],4),'MAML',round(losses[-1]['maml_query_loss'],4),flush=True)
    base.eval();meta.eval();ref=reference_stats(base,data,a,device)
    # Tune calibration only on validation, never on test.
    val={};
    for alpha in (0,.25,.5,.75):val[alpha]=evaluate(base,meta,data,a,device,ref,'val',1,min(a.episodes,40),alpha)['calibration_plus_update']['accuracy']
    alpha=max(val,key=val.get);results={str(shots):evaluate(base,meta,data,a,device,ref,'test',shots,a.episodes,alpha)for shots in (1,5)}
    out=ROOT/a.out;out.mkdir(parents=True,exist_ok=True)
    report={'dataset':'SYNTHETIC_SMOKE_NOT_MINI_IMAGENET'if a.smoke else 'USER_SUPPLIED_CLASS_FOLDERS_VERIFY_PROVENANCE','device':str(device),'config':vars(a),'selected_alpha':alpha,'validation_alpha_scores':val,'results':results,'losses':losses,'elapsed_seconds':time.perf_counter()-start,'parameters':sum(p.numel()for p in base.encoder.parameters()),'limitations':['GroupNorm and narrow channels differ from common BatchNorm ResNet12 protocols','1-shot support-only prototype update is identity','all feature ablations share alignment-trained backbone; zero-alignment requires separate training run','MAML trains 1-shot tasks; 5-shot is cross-shot evaluation','mini-ImageNet authenticity and canonical split counts must be checked separately']}
    (out/'experiment.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if not a.smoke:
        torch.save({'state':base.cpu().state_dict(),'width':a.width,'classes':len(data.splits['train']),'reference':[t.cpu()for t in ref]},out/'backbone.pt')
        torch.save({'state':meta.cpu().state_dict(),'width':a.width,'ways':a.ways},out/'maml.pt')
    # Portable feature backbone is an export candidate, not a verified device deployment.
    wrapped=nn.Sequential(base.encoder.cpu(),nn.AdaptiveAvgPool2d(1),nn.Flatten()).eval()
    torch.jit.trace(wrapped,torch.zeros(1,3,32 if a.smoke else 84,32 if a.smoke else 84)).save(str(out/'feature_backbone.torchscript'))
    print(json.dumps({k:report[k]for k in ['dataset','device','elapsed_seconds','parameters','selected_alpha']}))
if __name__=='__main__':main()
