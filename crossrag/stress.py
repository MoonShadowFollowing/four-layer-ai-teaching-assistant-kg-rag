from pathlib import Path
import json
C=Path(__file__).resolve().parent
from engine import Engine
e=Engine()
# Fresh tests use controlled edits of previously indexed evidence.
rows=[]
docs=[d for d in e.docs if d['quality']==1]
for i,d in enumerate(docs):
 for tag,claim in [('原文',d['text']),('数字',d['text']+' It requires 37 documents.'),('否定',d['text']+' This is not true.'),('错配',docs[(i+3)%12]['text']),('混合',d['text']+' '+docs[(i+3)%12]['text'])]:
  r=e.check(claim,d['text'])
  rows.append(dict(id=d['id'],kind=tag,claim=claim,flag=r['status']=='risk',sentence_flag=e.review_sentences(claim,d['text'])['status']=='risk',issues=r['issues']))
counts={tag:sum(r['flag'] for r in rows if r['kind']==tag) for tag in dict.fromkeys(r['kind'] for r in rows)}
after={k:sum(r['sentence_flag'] for r in rows if r['kind']==k) for k in counts}
print(counts,after)
(C/'stress.json').write_text(json.dumps(dict(counts=counts,after=after,rows=rows),ensure_ascii=False,indent=2),encoding='utf8')
