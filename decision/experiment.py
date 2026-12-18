"""决策层离线实验：固定种子模拟数据集、四路推理对比与条件索引效率基准。`n`n输出写入仓库根目录 results/，字段与课程报告表 3-1、表 3-2 一一对应。`n"""
from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from time import perf_counter

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from legacy.hybrid_reasoner import StudentFrame, bayesian_infer, deterministic_infer, fuzzy_infer, hybrid_infer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT.parent / "results"
SEED = 20261026


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def generate_dataset(n=600):
    rng = random.Random(SEED)
    rows = []
    targets = ["transformer", "llm", "training", "rag", "agent", "rl"]
    for sid in range(1, n + 1):
        score = clamp(rng.gauss(70, 15), 20, 100)
        attendance = clamp(rng.gauss(84, 11), 40, 100)
        assignment = clamp(0.45 * score + rng.gauss(42, 13), 20, 100)
        study = clamp(rng.gauss(5.8 + (score-70)/18, 2.4), 0, 15)
        prereq = clamp(rng.gauss(0.74 + (score-70)/180, .17), 0.10, 1.0)
        target = rng.choice(targets)
        # 隐含生成机制只用于构造可复现实验标签，模型看不到该公式。
        z = (-0.8 + 0.050*(65-score) + 0.040*(78-attendance) +
             0.035*(68-assignment) + 0.22*(4.5-study) + 2.0*(0.68-prereq))
        probability = 1 / (1 + math.exp(-z))
        label = int(rng.random() < probability)
        rows.append({
            "student_id": sid, "target": target, "score": round(score, 2),
            "attendance": round(attendance, 2), "assignment": round(assignment, 2),
            "study_hours": round(study, 2), "prerequisite_ratio": round(prereq, 4),
            "high_risk": label,
        })
    return rows


def frame(row):
    return StudentFrame(row["target"], float(row["score"]), float(row["attendance"]),
                        float(row["assignment"]), float(row["study_hours"]),
                        float(row["prerequisite_ratio"]))


def metrics(labels, scores, elapsed_ms):
    preds = [int(x >= .65) for x in scores]
    tp = sum(p == y == 1 for p, y in zip(preds, labels))
    tn = sum(p == y == 0 for p, y in zip(preds, labels))
    fp = sum(p == 1 and y == 0 for p, y in zip(preds, labels))
    fn = sum(p == 0 and y == 1 for p, y in zip(preds, labels))
    accuracy = (tp+tn)/len(labels)
    precision = tp/(tp+fp) if tp+fp else 0
    recall = tp/(tp+fn) if tp+fn else 0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1,
            "avg_time_ms": elapsed_ms/len(labels), "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def evaluate(rows):
    funcs = {
        "确定性规则": lambda s: deterministic_infer(s)["risk_score"],
        "贝叶斯网络": lambda s: bayesian_infer(s)["risk_score"],
        "模糊推理": lambda s: fuzzy_infer(s)["risk_score"],
        "混合推理": lambda s: hybrid_infer(s)["hybrid"]["risk_score"],
    }
    labels = [int(r["high_risk"]) for r in rows]
    result = {}
    for name, fn in funcs.items():
        start = perf_counter()
        scores = [fn(frame(r)) for r in rows]
        result[name] = metrics(labels, scores, (perf_counter()-start)*1000)
    return result


def noisy_rows(rows, seed=SEED+1):
    rng = random.Random(seed)
    out=[]
    for r in rows:
        x=dict(r)
        x["score"] = clamp(float(r["score"])+rng.gauss(0,8),0,100)
        x["attendance"] = clamp(float(r["attendance"])+rng.gauss(0,6),0,100)
        x["assignment"] = clamp(float(r["assignment"])+rng.gauss(0,8),0,100)
        x["study_hours"] = clamp(float(r["study_hours"])+rng.gauss(0,1.5),0,15)
        x["prerequisite_ratio"] = clamp(float(r["prerequisite_ratio"])+rng.gauss(0,.10),0,1)
        out.append(x)
    return out


def benchmark_rules(rows, repeat=80):
    frames=[frame(r) for r in rows]
    results={}
    reference=None
    for optimized, name in [(False,"逐条扫描"),(True,"条件索引")]:
        start=perf_counter(); checks=0; signatures=[]
        for _ in range(repeat):
            for s in frames:
                value=deterministic_infer(s, optimized=optimized)
                checks += value["checks"]
                if len(signatures)<len(frames): signatures.append((value["risk_level"],tuple(sorted(value["matched_rules"]))))
        elapsed=(perf_counter()-start)*1000
        if reference is None: reference=signatures
        else: assert signatures==reference
        results[name]={"total_ms":elapsed,"avg_checks":checks/(repeat*len(frames)),"repeat":repeat}
    results["加速比"]={"value":results["逐条扫描"]["total_ms"]/results["条件索引"]["total_ms"]}
    return results


def write_csv(path, rows, fields):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)


def svg_bar(path, title, labels, values, suffix="%", color="#2F6BFF", ymax=100):
    width,height=900,470; left,top,right,bottom=90,70,40,80
    plot_w=width-left-right; plot_h=height-top-bottom
    gap=plot_w/len(values); bar_w=gap*.52
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="{left}" y="36" font-family="Microsoft YaHei" font-size="25" font-weight="700" fill="#102A43">{title}</text>']
    for t in range(0,ymax+1,20):
        y=top+plot_h*(1-t/ymax)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#DFE7F1"/>')
        parts.append(f'<text x="{left-14}" y="{y+5:.1f}" text-anchor="end" font-family="Microsoft YaHei" font-size="14" fill="#64748B">{t}</text>')
    for i,(lab,val) in enumerate(zip(labels,values)):
        x=left+gap*i+(gap-bar_w)/2; h=plot_h*val/ymax; y=top+plot_h-h
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" rx="6" fill="{color}"/>')
        parts.append(f'<text x="{x+bar_w/2:.1f}" y="{y-10:.1f}" text-anchor="middle" font-family="Microsoft YaHei" font-size="17" font-weight="700" fill="#102A43">{val:.1f}{suffix}</text>')
        parts.append(f'<text x="{x+bar_w/2:.1f}" y="{height-39}" text-anchor="middle" font-family="Microsoft YaHei" font-size="16" fill="#334155">{lab}</text>')
    parts.append('</svg>'); path.write_text("".join(parts),encoding="utf-8")


def main():
    DATA.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
    rows=generate_dataset()
    write_csv(DATA/"students.csv",rows,list(rows[0]))
    clean=evaluate(rows); noise=evaluate(noisy_rows(rows)); opt=benchmark_rules(rows)
    metric_rows=[]
    for name,m in clean.items(): metric_rows.append({"model":name,**{k:round(v,6) for k,v in m.items()}})
    write_csv(RESULTS/"model_metrics.csv",metric_rows,list(metric_rows[0]))
    noise_rows=[{"model":k,"clean_accuracy":round(clean[k]["accuracy"],6),"noisy_accuracy":round(v["accuracy"],6),"drop":round(clean[k]["accuracy"]-v["accuracy"],6)} for k,v in noise.items()]
    write_csv(RESULTS/"noise_metrics.csv",noise_rows,list(noise_rows[0]))
    write_csv(RESULTS/"rule_optimization.csv",[
        {"method":"逐条扫描",**{k:round(v,6) for k,v in opt["逐条扫描"].items()}},
        {"method":"条件索引",**{k:round(v,6) for k,v in opt["条件索引"].items()}},
    ],["method","total_ms","avg_checks","repeat"])
    summary={"seed":SEED,"sample_size":len(rows),"positive_rate":sum(r["high_risk"] for r in rows)/len(rows),"clean":clean,"noise":noise,"optimization":opt,
             "disclosure":"全部样本为固定随机种子生成的模拟数据，只验证算法行为。"}
    (RESULTS/"experiment_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    labels=list(clean); svg_bar(RESULTS/"model_accuracy.svg","四种方法在模拟测试集上的准确率",labels,[clean[x]["accuracy"]*100 for x in labels])
    svg_bar(RESULTS/"noise_accuracy.svg","加入观测噪声后的准确率",labels,[noise[x]["accuracy"]*100 for x in labels],color="#11A683")
    svg_bar(RESULTS/"rule_checks.svg","规则匹配平均检查次数",["逐条扫描","条件索引"],[opt["逐条扫描"]["avg_checks"],opt["条件索引"]["avg_checks"]],suffix="",color="#F59E4A",ymax=50)
    print(json.dumps({"samples":len(rows),"positive_rate":summary["positive_rate"],"accuracy":{k:round(v["accuracy"],3) for k,v in clean.items()},"noise_accuracy":{k:round(v["accuracy"],3) for k,v in noise.items()},"speedup":round(opt["加速比"]["value"],2)},ensure_ascii=False,indent=2))


if __name__ == "__main__": main()
