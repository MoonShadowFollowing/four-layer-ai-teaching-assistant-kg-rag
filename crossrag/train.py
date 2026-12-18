"""Real CPU contrastive training on self-authored pairs; no test labels used."""
import json,random,time
import torch
import torch.nn.functional as F
from pathlib import Path
from seed_data import make
from engine import tokens
R=Path(__file__).resolve().parent
def main():
 make(R);torch.set_num_threads(2);torch.manual_seed(42);random.seed(42)
 data=json.loads((R/'corpus.json').read_text(encoding='utf-8'));docs=data['documents'];clean=[d for d in docs if d['quality']==1];train=[q for q in data['questions'] if q['split']=='train'];vocab=sorted(set(t for s in [q['text'] for q in train]+[d['text'] for d in docs]+[d['claim'] for d in clean] for t in tokens(s)));ix={t:i for i,t in enumerate(vocab)}
 emb=torch.nn.Embedding(len(vocab),32);opt=torch.optim.AdamW(emb.parameters(),lr=.025,weight_decay=.005)
 def encode(ss):
  return F.normalize(torch.stack([emb(torch.tensor([ix[t] for t in tokens(s) if t in ix])).mean(0) for s in ss]),dim=1)
 ids=[d['id'] for d in docs];targets=torch.tensor([ids.index(q['relevant']) for q in train]);history=[];start=time.perf_counter()
 for step in range(320):
  q=encode([q['text'] for q in train]);d=encode([d['text'] for d in docs]);retr=F.cross_entropy(q@d.T/.12,targets)
  c=encode([d['claim'] for d in clean]);e=encode([d['text'] for d in clean]);pos=(c*e).sum(1);neg=(c*e.roll(1,0)).sum(1);fact=F.relu(.3-pos+neg).mean();loss=retr+.3*fact
  opt.zero_grad();loss.backward();opt.step()
  if step%20==0 or step==319:history.append(dict(step=step+1,retrieval_loss=float(retr.detach()),fact_margin_loss=float(fact.detach())))
 weights=emb.weight.detach().tolist();model=dict(dim=32,seed=42,embeddings={t:[round(x,7) for x in weights[i]] for t,i in ix.items()},retrieval_threshold=.3,fact_threshold=.25,history=history,seconds=time.perf_counter()-start,architecture='Shared mean-pooled token embedding; trained from scratch, not a pretrained multilingual transformer')
 (R/'encoder.json').write_text(json.dumps(model),encoding='utf-8')
 from engine import Engine
 en=Engine();val=[q for q in data['questions'] if q['split']=='validation'];scores=[]
 for threshold in [.2,.3,.4,.5,.6,.7]:
  hit=0
  for q in val:
   r=en.rank(q['text'])[0];pred=r['id'] if r['dense']>=threshold else None;hit+=pred==q['relevant']
  scores.append((hit,threshold))
 model['retrieval_threshold']=max(scores)[1];model['validation_scores']=scores
 (R/'encoder.json').write_text(json.dumps(model),encoding='utf-8');print('Trained shared encoder',len(vocab),'tokens; threshold',model['retrieval_threshold'])
if __name__=='__main__':main()
