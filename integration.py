"""Bridge the previous risk reasoner and graph search using the original knowledge file."""
import itertools, json, random, time
from collections import defaultdict
from pathlib import Path
from legacy.hybrid_reasoner import UNITS, StudentFrame, hybrid_infer, prerequisite_chain
from search import run as engine

ROOT=Path(__file__).resolve().parent

def graph():
    adj=defaultdict(list); triples=set()
    for uid,u in UNITS.items():
        for parent in u['prerequisites']:
            triples.add((uid,'前置知识',parent)); triples.add((parent,'后续课程',uid))
    for a,b in itertools.combinations(UNITS,2):
        if set(UNITS[a]['prerequisites']) & set(UNITS[b]['prerequisites']):
            triples.add((a,'相关课程',b)); triples.add((b,'相关课程',a))
    for a,r,b in sorted(triples): adj[a].append((r,b))
    return adj,sorted(triples)

def questions():
    adj,triples=graph(); qs=[]
    for source in UNITS:
        for hops in (2,3,4):
            for relations in itertools.product(('前置知识','后续课程'),repeat=hops):
                q={'id':f'course-{len(qs)}','start':source,'relations':list(relations),'hops':hops,
                   'text':UNITS[source]['name']+' 沿 '+ ' → '.join(relations)+' 可以到达哪个知识点？'}
                frontier=[([source],[])]
                for _ in range(hops): frontier=[child for p in frontier for child in engine.children(q,p,adj)]
                answers=sorted({p[0][-1] for p in frontier if engine.terminal(q,p)})
                if answers: q['answers']=answers; qs.append(q)
    # Transductive split by source entities; no synthetic copies.
    for q in qs: q['split']='validation' if q['start'] in ('training','rag') else ('test' if q['start'] in ('agent','rl') else 'train')
    return qs

def load_model():
    out=ROOT/'results'; model=engine.ValueModel(); w=[1,1,1,0]
    if (out/'classifier.json').exists(): model.w=json.loads((out/'classifier.json').read_text(encoding='utf-8'))['weights']
    if (out/'ga_weights.json').exists(): w=json.loads((out/'ga_weights.json').read_text(encoding='utf-8'))
    return model,w

def run_query(q,method='hybrid',budget=160,use_llm=False):
    if method not in ('bfs','astar','ga','ml','mcts','hybrid'): raise ValueError('不支持的搜索算法')
    adj,_=graph(); model,w=load_model()
    config={'method':method if method in ('bfs','mcts') else 'astar','budget':budget}
    if method in ('ga','hybrid','ml'): config['weights']=w
    if method in ('ml','hybrid'): config.update(weights=list(w[:3])+[1.0],model=model)
    if method=='hybrid': config.update(expert=True)
    judge=engine.LLMJudge() if use_llm else None
    if judge: config['judge']=judge
    start=time.perf_counter(); result=engine.search(q,adj,**config); result['ms']=(time.perf_counter()-start)*1000
    for entry in result['trace']:
        path=(entry['nodes'],entry['relations'])
        entry['candidates']=[] if engine.terminal(q,path) else [
            {'nodes':c[0],'relations':c[1],
             'pruned':method=='hybrid' and c[1][-1]!=q['relations'][len(path[1])]}
            for c in engine.children(q,path,adj)]
    result['node_names']=[UNITS[x]['name'] for x in result['path'][0]] if result['path'] else []
    if judge: result['llm']={'calls':judge.calls,'failed':judge.rejected,'evaluations':list(judge.cache.values())}
    return result

def recommend(payload):
    values={k:payload[k] for k in ('target','score','attendance','assignment','study_hours','prerequisite_ratio') if k in payload}
    s=StudentFrame(**values); previous=hybrid_infer(s)
    next_id=previous['path']['next_unit']; chains=prerequisite_chain(s.target)
    paths=[]
    if next_id==s.target: paths=[{'nodes':[s.target],'relations':[],'note':'已达到目标，无需跨课程跳转'}]
    else:
        for hops in range(1,len(UNITS)):
            q={'id':'personal-path','start':next_id,'goal':s.target,'hops':hops,'relations':['后续课程']*hops,
               'text':f'从{UNITS[next_id]["name"]}到{UNITS[s.target]["name"]}的先修依赖路径'}
            r=run_query(q,payload.get('method','hybrid'),use_llm=bool(payload.get('use_llm',False)))
            if r['path']:
                paths=[{'nodes':r['path'][0],'relations':r['path'][1],'search':r}]; break
    # A path is an explanatory dependency chain, not a complete prerequisite schedule.
    schedule=previous['path']['missing']+[s.target]
    return {'previous':previous,'dependency_path':paths,'learning_schedule':schedule,
            'schedule_names':[UNITS[u]['name'] for u in schedule],
            'mastery_assumption':'沿用上一版：按前置比例估算已掌握的拓扑前缀，不代表逐知识点测评',
            'scope':'搜索链解释一条依赖；完整学习清单保留全部未掌握的前置课程，避免遗漏多前置要求'}

def experiment():
    out=ROOT/'results'; out.mkdir(exist_ok=True)
    save=lambda name,data:(out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    qs=questions(); adj,triples=graph(); save('knowledge_graph.json',{'entities':list(UNITS.values()),'triples':triples,'source':'legacy/knowledge.json 原项目10个课程，前置关系、反向后续关系和共享先修相关关系'})
    save('questions.json',qs)
    train=[q for q in qs if q['split']=='train']; val=[q for q in qs if q['split']=='validation']; test=[q for q in qs if q['split']=='test']
    model=engine.ValueModel(); samples=[]; rng=random.Random(engine.SEED)
    for q in train:
        for _ in range(20):
            p=([q['start']],[])
            for _ in range(q['hops']):
                opts=engine.children(q,p,adj)
                if not opts: break
                p=rng.choice(opts); candidates=[p]
                for _ in range(q['hops']-len(p[1])): candidates=[c for prefix in candidates for c in engine.children(q,prefix,adj)]
                y=int(any(engine.terminal(q,c) for c in candidates)); samples.append((engine.features(q,p),y))
    model.fit(samples); save('classifier.json',{'weights':model.w,'sample_count':len(samples),'labels':'沿实际图搜索验证该路径前缀是否存在满足关系序列的终局'})
    weights,history=engine.optimize(val,adj,model); save('ga_weights.json',weights); save('ga_history.json',history)
    config={'BFS':dict(method='bfs'),'A*_manual':dict(method='astar'),'A*_GA':dict(method='astar',weights=weights),
        'A*_GA_ML':dict(method='astar',weights=list(weights[:3])+[1],model=model),
        'Hybrid':dict(method='astar',weights=list(weights[:3])+[1],model=model,expert=True),'MCTS':dict(method='mcts')}
    summary={}; raw={}; failures=[]
    for name,kw in config.items():
        summary[name],raw[name]=engine.metrics(test,adj,**kw)
        for q in test:
            r=engine.search(q,adj,**kw)
            if not r['path']: failures.append({'method':name,'question':q,'trace':r}); break
    # Controlled low-budget stress test is separate from the default comparison.
    stress={name:engine.metrics(test,adj,**dict(kw,budget=8))[0] for name,kw in config.items()}
    for name,kw in config.items():
        for q in test:
            r=engine.search(q,adj,**dict(kw,budget=8))
            if not r['path']: failures.append({'method':name,'budget':8,'question':q,'trace':r}); break
    save('metrics.json',summary); save('stress_budget8.json',stress); save('per_question.json',raw); save('failures.json',failures)
    sample=recommend({'target':'agent','score':42,'attendance':62,'assignment':50,'study_hours':2,'prerequisite_ratio':.35})
    save('continuity_demo.json',sample)
    report=['# 学习风险融合推理与知识图谱多跳搜索实验报告',
        '## 承接内容','本次直接复用上一版hybrid_reasoner.py与knowledge.json，文件逐字复制留存在legacy目录。41条规则、贝叶斯网络、Mamdani模糊推理、融合权重和前置门控均保留。新模块读取同一份10课程知识库，将原先的固定拓扑前缀补学建议连接到搜索模块。前端保留原来的学生输入与四模型结果，并统一调用Python风险引擎，消除了旧网页简化规则与Python规则不一致的问题。',
        '## 从输入到推荐','学生状态首先交给旧融合引擎，输出风险与下一补学点；随后从该点沿真实后续课程边搜索到目标。返回的依赖链只解释一条路径，完整学习清单仍依据原图的全部先修关系生成。例如模型训练同时需要模型搭建和预训练，不能把单条搜索路径误当作全部课程清单。前置比例沿用旧版的前缀估计，后续应替换为逐知识点测评。',
        '## 状态空间与算法','状态为实体路径和关系前缀，动作是图上实际存在且未造成路径内重复的出边。问答终止要求2至4跳及关系序列匹配；个性化推荐额外要求末端为用户指定目标。答案仅取搜索路径末端，标准答案不输入搜索内核。BFS按层展开；A*按g+h优先队列；MCTS使用UCT选择、随机扩展、随机模拟、奖励回传。固定预算160，压力测试预算8。MCTS模拟开销不计入扩展数，耗时补充反映其成本。',
        '## 数据与划分',f'图谱来自原项目，不再使用d前缀合成副本。共{len(UNITS)}实体、{len(triples)}有向关系。共享直接前置的课程增加相关关系，仅作干扰，不改变先修语义。问题由实际图路径枚举并独立收集合法末端，共{len(qs)}题，训练{len(train)}、验证{len(val)}、测试{len(test)}。按起始实体划分，图谱始终共享，属于传导式评测；模板组合有重合，不能宣称跨图泛化。',
        '## GA与机器学习','启发函数包含剩余深度、关系不匹配比例、末关系不匹配和1减路径价值。GA种群12、7代、精英4、交叉及高斯变异，适应度为100乘验证成功率减平均扩展数除以100，使用完整验证集。纯GA不启用学习补项；学习消融固定其权重为1。逻辑回归在训练查询随机前缀上学习，标签由图上是否存在合法延续验证，不使用测试答案。专家规则拒绝不匹配关系和循环。启发函数不保证可采纳，不宣称A*最优性。',
        '## 默认预算实验','|方法|准确率|平均扩展|成功跳数|冗余比例|毫秒|','|---|---:|---:|---:|---:|---:|']
    for name,m in summary.items(): report.append(f'|{name}|{m["accuracy"]:.3f}|{m["expanded"]:.2f}|{m["steps_success_only"]}|{m["redundancy"]:.3f}|{m["ms"]:.3f}|')
    report+=['## 预算8压力实验','|方法|准确率|平均扩展|','|---|---:|---:|']
    for name,m in stress.items(): report.append(f'|{name}|{m["accuracy"]:.3f}|{m["expanded"]:.2f}|')
    report+=['## 收益与失败分析','启发式对关系前缀排序，避免盲目访问无关边；专家在生成时剪枝。原图规模小，手工启发式可能已达到性能平台。应根据表格判断GA是否改善，不能以复杂度代替收益。路径价值不仅取决于关系匹配，还可能因图上无后续边而失败，分类器的训练标签检查真实延续。冗余为重复访问相同末端与关系前缀占比；成功跳数仅对成功题平均，容易受到失败分布影响。默认与压力实验不可混合比较。实际失败路径保存在failures.json。小样本、单MCTS种子和共享图结构限制结论可靠性。',
        '## LLM节点辅助','接口复用search/run.py中的LLMJudge，只允许返回legal、reward、explanation；拒绝额外字段、越界和非有限评分。输入不含标准答案。图边由程序产生，终局由程序核验；LLM否定合法分支仍可能造成漏搜，接口失败回退中性值并计入审计。默认未调用真实模型，不报告虚构的LLM收益。启用需要三个LLM环境变量；网页不会自动发起模型调用。',
        '## 承接示例',f'高风险Agent样本融合风险为{sample["previous"]["hybrid"]["risk_score"]:.4f}；完整补学清单为'+ ' → '.join(sample['schedule_names'])+'。依赖链与清单分开展示，旧风险结论保持一致。',
        '## 复现与后续工作','python integration.py生成docs/实验报告.md与results下的JSON数据；python test_integration.py验证旧新结果一致和先修清单正确；python app.py启动网页。后续应增加课程与人工多跳题、逐单元掌握度、MCTS多种子统计和真实LLM受控实验。数学证明中终局应交给证明检查器，规划中由动作前置与效果约束验证。']
    docs=ROOT/'docs'; docs.mkdir(exist_ok=True)
    (docs/'实验报告.md').write_text('\n\n'.join(report),encoding='utf-8')
    print(json.dumps({'questions':len(qs),'split':[len(train),len(val),len(test)],'metrics':summary},ensure_ascii=False,indent=2))

if __name__=='__main__': experiment()
