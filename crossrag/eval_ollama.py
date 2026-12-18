"""
本地 Ollama 消融评测脚本：对比四组策略在 26 道测试题上的表现
用法：
  python eval_ollama.py --model qwen2.5:3b
"""
import argparse, json, os, re, time, urllib.request
from pathlib import Path
from engine import Engine

ROOT = Path(__file__).resolve().parent
ABSTAIN_RE = re.compile(
    r'\b(unknown|insufficient|not enough|cannot answer|can\'t answer|do not know|don\'t know|no information|not mentioned|not provided|unable to determine)\b'
    r'|未知|证据不足|无法回答|不确定',
    re.I,
)


def call_ollama(model, prompt, timeout=180):
    t0 = time.perf_counter()
    payload = {
        'model': model,
        'prompt': prompt,
        'stream': False,
        'think': False,
        'options': {'temperature': 0, 'seed': 42, 'num_predict': 512},
    }
    req = urllib.request.Request(
        'http://127.0.0.1:11434/api/generate',
        json.dumps(payload).encode('utf-8'),
        {'Content-Type': 'application/json'},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = json.load(r)['response']
    except Exception as e:
        ms = (time.perf_counter() - t0) * 1000.0
        return f'[TIMEOUT_OR_ERROR: {type(e).__name__}]', ms
    if '</think>' in raw:
        raw = raw.split('</think>')[-1]
    text = re.sub(r'<think>.*', '', raw, flags=re.S).strip()
    ms = (time.perf_counter() - t0) * 1000.0
    return text or '[EMPTY_OUTPUT]', ms


def split_issues(check_result):
    """区分实质性事实风险与受限词表导致的OOV警告"""
    substantive, oov = [], []
    for sent in check_result.get('sentences', []):
        for iss in sent.get('issues', []):
            if iss == '大量词语超出训练词表':
                if iss not in oov:
                    oov.append(iss)
            elif iss != '没有待校验文本':
                if iss not in substantive:
                    substantive.append(iss)
    return substantive, oov


def audit_against_gold(en, text, q, gold_doc, abstained):
    """用统一口径审计生成内容：不可答题未拒答=幻觉；可答题比对金标证据"""
    if not q['answerable']:
        return dict(
            abstained=abstained,
            gold_supported=abstained,
            substantive_risk=not abstained,
            oov_flag=False,
            issues=[] if abstained else ['对不可答问题强行作答'],
            gold_sim=0.0,
        )
    if abstained or not gold_doc:
        return dict(
            abstained=True,
            gold_supported=False,
            substantive_risk=False,
            oov_flag=False,
            issues=['可答题被拒答'],
            gold_sim=0.0,
        )
    chk = en.review_sentences(text, gold_doc['text'])
    sub, oov = split_issues(chk)
    return dict(
        abstained=False,
        gold_supported=(len(sub) == 0),
        substantive_risk=(len(sub) > 0),
        oov_flag=(len(oov) > 0),
        issues=sub + oov,
        gold_sim=round(chk['score'], 4),
    )


def summarize(records, total_n, ans_n, unans_n):
    avg_ms = sum(r['latency_ms'] for r in records) / total_n
    abstain_unans = sum(1 for r in records if not r['answerable'] and r['abstained'])
    abstain_all = sum(1 for r in records if r['abstained'])
    gold_ok = sum(1 for r in records if r['answerable'] and r['gold_supported'])
    sub_risk_all = sum(1 for r in records if r['substantive_risk'])
    answered_n = total_n - abstain_all
    return dict(
        n=total_n,
        coverage=round(answered_n / total_n, 4),
        answerable_supported_acc=round(gold_ok / max(1, ans_n), 4),
        unanswerable_abstention_rate=round(abstain_unans / max(1, unans_n), 4),
        substantive_risk_rate=round(sub_risk_all / total_n, 4),
        avg_latency_ms=round(avg_ms, 2),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=os.environ.get('RAG_OLLAMA_MODEL', 'qwen2.5:3b'))
    args = parser.parse_args()
    os.environ['RAG_OLLAMA_MODEL'] = args.model

    en = Engine()
    docs_by_id = {d['id']: d for d in en.docs}
    tests = [q for q in en.data['questions'] if q['split'] == 'test']
    ans_n = sum(1 for q in tests if q['answerable'])
    unans_n = len(tests) - ans_n

    print(f'[1/3] 预热本地 Ollama 模型: {args.model} ...')
    try:
        _, warm_ms = call_ollama(args.model, 'Reply OK.', timeout=120)
        print(f'      预热成功 ({warm_ms:.1f} ms)')
    except Exception as e:
        raise SystemExit(f'无法连接本机 Ollama ({args.model})，请先启动 ollama serve 并确认已拉取模型：{e}')

    groups = {
        '1_extractive_baseline': [],
        '2_ollama_no_rag': [],
        '3_rag_ollama_unguarded': [],
        '4_rag_ollama_verified': [],
    }
    review_rows = []

    print(f'[2/3] 开始评测 {len(tests)} 道测试题（可答 {ans_n} / 不可答 {unans_n}）...')
    for idx, q in enumerate(tests, 1):
        gold_doc = docs_by_id.get(q.get('relevant'))
        q_text = q['text']

        # 组1：无LLM证据摘录基线
        t0 = time.perf_counter()
        r1 = en.query(q_text, method='hybrid', use_llm=False)
        ms1 = (time.perf_counter() - t0) * 1000.0
        a1 = audit_against_gold(en, r1['corrected'], q, gold_doc, not r1['accepted'])
        groups['1_extractive_baseline'].append(dict(id=q['id'], answerable=q['answerable'], latency_ms=ms1, **a1))

        # 组2：纯 Ollama 直答（无RAG、无拒答、无校验）
        p2 = f'Answer the following question concisely in one or two English sentences. If you are not sure, say unknown.\nQuestion: {q_text}'
        ans2, ms2 = call_ollama(args.model, p2)
        abs2 = bool(ABSTAIN_RE.search(ans2))
        a2 = audit_against_gold(en, ans2, q, gold_doc, abs2)
        groups['2_ollama_no_rag'].append(dict(id=q['id'], answerable=q['answerable'], latency_ms=ms2, **a2))

        # 组3：RAG Top-1 + Ollama（关闭0.4拒答阈值与逐句校验）
        top1 = en.rank(q_text, method='hybrid', k=1)[0]
        p3 = (
            'Answer the question concisely in one or two English sentences using ONLY the supplied evidence. '
            'Do not add external numbers or facts. If the evidence is insufficient, reply "unknown".\n'
            f'Question: {q_text}\nEvidence: {top1["text"]}'
        )
        ans3, ms3 = call_ollama(args.model, p3)
        abs3 = bool(ABSTAIN_RE.search(ans3))
        a3 = audit_against_gold(en, ans3, q, gold_doc, abs3)
        groups['3_rag_ollama_unguarded'].append(dict(id=q['id'], answerable=q['answerable'], pred_doc=top1['id'], latency_ms=ms3, **a3))

        # 组4：完整系统（阈值0.4拒答 + Ollama生成 + 逐句校验拦截回退）
        t0 = time.perf_counter()
        r4 = en.query(q_text, method='hybrid', use_llm=True)
        ms4 = (time.perf_counter() - t0) * 1000.0
        if r4['warning']:
            raise RuntimeError(f'第 {idx} 题调用 Ollama 异常：{r4["warning"]}')

        sub4, oov4 = split_issues(r4['check'])
        intercepted = r4['accepted'] and (r4['check']['status'] == 'risk')
        final_abs = (not r4['accepted']) or bool(ABSTAIN_RE.search(r4['corrected']))
        a4 = audit_against_gold(en, r4['corrected'], q, gold_doc, final_abs)
        groups['4_rag_ollama_verified'].append(dict(
            id=q['id'],
            answerable=q['answerable'],
            pred_doc=r4['citation'],
            intercepted=intercepted,
            intercepted_by_substantive=bool(sub4),
            intercepted_by_oov_only=(intercepted and not sub4 and bool(oov4)),
            verifier_issues=sub4 + oov4,
            latency_ms=ms4,
            **a4,
        ))

        review_rows.append(dict(
            idx=idx,
            id=q['id'],
            answerable=q['answerable'],
            question=q_text,
            gold_doc=q.get('relevant'),
            gold_text=gold_doc['text'] if gold_doc else '(无，不可答题)',
            pred_doc_top1=top1['id'],
            dense_score=round(top1['dense'], 4),
            accepted=r4['accepted'],
            no_rag_ans=ans2,
            rag_unguarded_ans=ans3,
            verified_raw_ans=r4['answer'],
            verified_check_status=r4['check']['status'],
            verified_sub_issues=sub4,
            verified_oov_issues=oov4,
            verified_final_output=r4['corrected'],
        ))
        print(f'  [{idx:02d}/{len(tests)}] {q["id"]:12s} | accepted={str(r4["accepted"]):5s} | intercepted={str(intercepted):5s} | sub_issues={sub4}')

    summary = {k: summarize(v, len(tests), ans_n, unans_n) for k, v in groups.items()}
    g4 = groups['4_rag_ollama_verified']
    interception_stats = dict(
        accepted_count=sum(1 for x in g4 if x['pred_doc'] is not None),
        total_intercepted=sum(1 for x in g4 if x['intercepted']),
        intercepted_by_substantive_risk=sum(1 for x in g4 if x['intercepted_by_substantive']),
        intercepted_by_oov_only=sum(1 for x in g4 if x['intercepted_by_oov_only']),
        abstention_gate_rejected=sum(1 for x in g4 if x['pred_doc'] is None),
    )

    out = dict(
        model=args.model,
        summary=summary,
        interception_stats=interception_stats,
        details=groups,
    )
    (ROOT / 'ollama_results.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')

    # 生成方便人工复核的 Markdown 报告
    md = [f'# 本地 Ollama ({args.model}) 消融对比与逐题核验\n']
    md.append('## 汇总指标\n')
    md.append('| 组别 | 覆盖率 | 可答题证据一致率 | 不可答题拒答率 | 实质性风险/幻觉代理率 | 平均耗时(ms) |')
    md.append('|---|---|---|---|---|---|')
    for name, s in summary.items():
        md.append(f"| {name} | {s['coverage']:.4f} | {s['answerable_supported_acc']:.4f} | {s['unanswerable_abstention_rate']:.4f} | {s['substantive_risk_rate']:.4f} | {s['avg_latency_ms']:.1f} |")
    md.append('\n## 拦截细项统计（组4）\n')
    md.append(f"- 检索阈值(<0.4)直接拒答：{interception_stats['abstention_gate_rejected']} 题")
    md.append(f"- 放行后触发校验拦截回退：{interception_stats['total_intercepted']} 题（其中实质性事实风险 {interception_stats['intercepted_by_substantive_risk']} 题，仅小词表 OOV 警告 {interception_stats['intercepted_by_oov_only']} 题）\n")
    md.append('## 逐题输出对比（可用于案例分析与人工核验）\n')
    for row in review_rows:
        md.append(f"### {row['idx']}. `{row['id']}` (answerable={row['answerable']}, top1=`{row['pred_doc_top1']}`, dense={row['dense_score']}, accepted={row['accepted']})")
        md.append(f"- **提问**: {row['question']}")
        md.append(f"- **金标证据 (`{row['gold_doc']}`)**: {row['gold_text']}")
        md.append(f"- **② 纯Ollama直答**: {row['no_rag_ans']}")
        md.append(f"- **③ RAG+Ollama(无门控无校验)**: {row['rag_unguarded_ans']}")
        md.append(f"- **④ 校验拦截前(`answer`)**: {row['verified_raw_ans']}")
        md.append(f"- **④ 校验详情**: status=`{row['verified_check_status']}`, 实质风险=`{row['verified_sub_issues']}`, OOV=`{row['verified_oov_issues']}`")
        md.append(f"- **④ 拦截后最终输出(`corrected`)**: {row['verified_final_output']}\n")

    (ROOT / 'ollama_review.md').write_text('\n'.join(md), encoding='utf-8')
    print('\n[3/3] 评测完成！已生成 ollama_results.json 与 ollama_review.md')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('拦截统计:', json.dumps(interception_stats, ensure_ascii=False))


if __name__ == '__main__':
    main()