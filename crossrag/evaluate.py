import json
from pathlib import Path
from engine import Engine
def main():
 en=Engine();tests=[q for q in en.data['questions'] if q['split']=='test'];answerable=[q for q in tests if q['answerable']];rows={};failures=[]
 for method in ['lexical','dense','hybrid']:
  correct=recall=answered=unsupported=0;traces=[]
  for q in tests:
   r=en.query(q['text'],method);correct+=r['citation']==q['relevant'];answered+=r['accepted'];unsupported+=r['accepted'] and r['citation']!=q['relevant'];recall+=q['answerable'] and any(d['id']==q['relevant'] for d in r['results'][:3]);traces.append(dict(id=q['id'],gold=q['relevant'],pred=r['citation'],accepted=r['accepted']))
   if r['citation']!=q['relevant']:failures.append(dict(method=method,question=q['text'],gold=q['relevant'],pred=r['citation'],reason='闭集小词表语义表示或拒答阈值失败'))
  rows[method]=dict(answer_accuracy=correct/len(tests),recall_at_3=recall/len(answerable),coverage=answered/len(tests),unsupported_proxy=unsupported/max(1,answered),n=len(tests),answerable_n=len(answerable),traces=traces)
 cases=[]
 for d in [x for x in en.docs if x['quality']==1]:
  for label,c in [('positive',d['claim']),('number',d['text']+' This method needs 9999 examples.'),('unrelated',next(x['claim'] for x in en.docs if x['quality']==1 and x['id']!=d['id']))]:cases.append(dict(doc=d['id'],kind=label,claim=c,result=en.check(c,d['text'])))
 fact_accuracy=sum((c['result']['status']=='supported_candidate')==(c['kind']=='positive') for c in cases)/len(cases)
 out=dict(status='REAL_SMALL_ENCODER_TRAINING_SELF_AUTHORED_TEACHING_DATA_NOT_LLM_BENCHMARK',metrics=rows,failures=failures,consistency=dict(n=len(cases),accuracy=fact_accuracy,cases=cases),native_llm=dict(status='NOT_RUN_NO_CONFIGURED_LLM',accuracy=None,hallucination_rate=None),limits=['Question paraphrases split within the same concepts; no unseen-topic evaluation','Swahili has not received native-speaker review','Evidence extraction is not LLM generation','Unsupported proxy measures wrong-document answers, not open-world factual hallucinations','Quality values are manually supplied source metadata','Small dataset; single seed; no significance claims'])
 (Path(__file__).resolve().parent/'results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({m:{k:v for k,v in x.items() if k!='traces'} for m,x in rows.items()},ensure_ascii=False));print('Consistency',fact_accuracy)
if __name__=='__main__':main()
