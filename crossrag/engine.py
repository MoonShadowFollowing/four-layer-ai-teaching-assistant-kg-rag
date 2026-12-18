"""Dependency-free inference. Small trained shared encoder, not a pretrained LLM."""
import json,math,re,os,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent
STOP=set('ni kwa ya wa na nini gani vipi je katika hii upi kiasi cha za la a the of and to in an its is as that can using through before'.split())
def tokens(s):return [t for t in re.findall(r'[a-z0-9]+',s.lower()) if t not in STOP]
def norm(v):
 d=math.sqrt(sum(x*x for x in v))
 return [x/d for x in v] if d else v
def dot(a,b):return sum(x*y for x,y in zip(a,b))
class Engine:
 def __init__(self):
  self.data=json.loads((ROOT/'corpus.json').read_text(encoding='utf-8'));self.docs=self.data['documents'];self.model=json.loads((ROOT/'encoder.json').read_text());self.emb=self.model['embeddings'];self.dim=self.model['dim']
 def encode(self,s):
  vec=[self.emb[t] for t in tokens(s) if t in self.emb]
  return norm([sum(v[j] for v in vec)/max(1,len(vec)) for j in range(self.dim)])
 def lexical(self,q,d):
  a=set(tokens(q));b=set(tokens(d['title']+' '+d['text']));return len(a&b)/max(1,math.sqrt(len(a)*len(b)))
 def rank(self,q,method='hybrid',k=5):
  v=self.encode(q);rows=[]
  for d in self.docs:
   dense=dot(v,self.encode(d['text']));lex=self.lexical(q,d)
   rows.append(dict(**d,dense=dense,lexical=lex,score=lex if method=='lexical' else dense))
  if method=='hybrid':
   # Dense candidate generation; subsequent quality-aware contrastive score reranks only these candidates.
   rows=sorted(rows,key=lambda r:(-r['dense'],r['id']))[:8]
   for r in rows:r['score']=.85*r['dense']+.1*r['lexical']+.05*r['quality']
  return sorted(rows,key=lambda r:(-r['score'],r['id']))[:k]
 def check(self,claim,evidence):
  if not claim.strip():return dict(status='no_claim',score=0,issues=['没有待校验文本'])
  sim=dot(self.encode(claim),self.encode(evidence));nums=set(re.findall(r'\d+',claim));allowed=set(re.findall(r'\d+',evidence))
  neg=lambda x:bool(set(tokens(x))&{'not','never','no','cannot'})
  issues=[]
  if nums-allowed:issues.append('证据未出现的数字：'+','.join(sorted(nums-allowed)))
  if neg(claim)!=neg(evidence):issues.append('否定极性不同，需人工确认')
  known=sum(t in self.emb for t in tokens(claim))/max(1,len(tokens(claim)))
  if known<.5:issues.append('大量词语超出训练词表')
  if sim<self.model['fact_threshold']:issues.append('语义支持分不足')
  return dict(status='risk' if issues else 'supported_candidate',score=sim,issues=issues,meaning='相似度是支持线索，不等于事实正确概率')
 def query(self,q,method='hybrid',draft='',use_llm=False):
  if not isinstance(q,str) or not 1<=len(q.strip())<=1000:raise ValueError('请输入1至1000字的问题')
  if not isinstance(method,str) or method not in {'hybrid','dense','lexical'}:raise ValueError('未知检索方法')
  rows=self.rank(q,method);best=rows[0];accepted=best['dense']>=self.model['retrieval_threshold'] if method!='lexical' else best['lexical']>0
  evidence=best['text'] if accepted else '';answer=evidence or '知识库证据不足，请补充资料或换一种问法。'
  mode='证据摘录（未调用LLM）';warning=''
  if use_llm and accepted:
   model=os.environ.get('RAG_OLLAMA_MODEL','')
   if not model:warning='尚未配置RAG_OLLAMA_MODEL；保留证据摘录模式，不冒充LLM输出。'
   else:
    prompt='Answer the question concisely in one or two English sentences using ONLY the supplied evidence. Do not add external numbers or facts. If the evidence is insufficient, reply "unknown".\nQuestion: '+q+'\nEvidence: '+evidence
    try:
     payload={'model':model,'prompt':prompt,'stream':False,'think':False,'options':{'temperature':0,'seed':42,'num_predict':512}}
     req=urllib.request.Request('http://127.0.0.1:11434/api/generate',json.dumps(payload).encode(),{'Content-Type':'application/json'})
     with urllib.request.urlopen(req,timeout=180) as r:
      raw_resp=json.load(r)['response']
      if '</think>' in raw_resp:raw_resp=raw_resp.split('</think>')[-1]
      answer=re.sub(r'<think>.*','',raw_resp,flags=re.S).strip()
     mode='本机Ollama模型 '+model
    except Exception as e:warning='本机模型不可用，已回退证据摘录：'+type(e).__name__
  if not isinstance(draft,str):raise ValueError('请填写英文草稿')
  candidate=draft.strip() or answer
  check=self.check(candidate,evidence) if accepted else dict(status='insufficient_evidence',score=0,issues=['检索证据不足，拒绝自动断言'])
  if accepted:
   check=self.review_sentences(candidate,evidence)
  corrected=answer if check['status']=='supported_candidate' and not draft else evidence or '证据不足，暂不回答。'
  return dict(question=q,method=method,results=rows,accepted=accepted,answer=answer,mode=mode,warning=warning,draft=candidate,check=check,corrected=corrected,citation=best['id'] if accepted else None)

 def review_sentences(self,claim,evidence):
  result=self.check(claim,evidence)
  parts=[s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+',claim) if s.strip()]
  result['sentences']=[]
  for i,s in enumerate(parts,1):
   r=self.check(s,evidence)
   v=self.encode(s)
   nearest=max((dot(v,self.encode(d['text'])),d['id']) for d in self.docs if d['quality']==1)
   if nearest[0]>.65 and nearest[0]>r['score']+.12:
    r['issues'].append('更接近另一篇文档 '+nearest[1])
    r['status']='risk'
    if len(parts)==1:
     result['issues']=r['issues']
     result['status']='risk'
   result['sentences'].append(dict(text=s,**r))
   if len(parts)>1 and r['issues']:
    result['issues'].append(f'第{i}句 '+ '、'.join(r['issues']))
    result['status']='risk'
  return result
