"""规则、贝叶斯网络和 Mamdani 模糊推理的学习风险系统。

仅使用 Python 标准库。模型参数用于课程实验，不代表真实教学结论。
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable

ROOT = Path(__file__).resolve().parent
UNITS = {u["id"]: u for u in json.loads((ROOT / "knowledge.json").read_text(encoding="utf-8"))["units"]}


@dataclass(frozen=True)
class StudentFrame:
    target: str = "agent"
    score: float = 68.0
    attendance: float = 82.0
    assignment: float = 74.0
    study_hours: float = 5.0
    prerequisite_ratio: float = 0.70


@dataclass(frozen=True)
class Rule:
    rid: str
    name: str
    token: str
    risk: str
    predicate: Callable[[StudentFrame], bool]
    reason: str


RULES = [
    Rule("D1", "严重前置缺口", "prereq_gap", "high", lambda s: s.prerequisite_ratio < 0.50, "前置知识掌握率低于 50%"),
    Rule("D2", "一般前置缺口", "prereq_gap", "medium", lambda s: 0.50 <= s.prerequisite_ratio < 0.80, "前置知识掌握率低于 80%"),
    Rule("D3", "测验成绩过低", "score_low", "high", lambda s: s.score < 50, "测验成绩低于 50 分"),
    Rule("D4", "成绩与作业双低", "score_low", "high", lambda s: s.score < 60 and s.assignment < 60, "成绩与作业完成率同时低于 60"),
    Rule("D5", "出勤不足", "attendance_low", "high", lambda s: s.attendance < 70, "出勤率低于 70%"),
    Rule("D6", "作业完成不足", "assignment_low", "medium", lambda s: s.assignment < 60, "作业完成率低于 60%"),
    Rule("D7", "学习投入不足", "study_low", "medium", lambda s: s.study_hours < 3, "每周学习时间少于 3 小时"),
    Rule("D8", "高表现学习者", "high_performance", "low", lambda s: s.score >= 85 and s.attendance >= 90 and s.assignment >= 85, "成绩、出勤和作业均处于高水平"),
    Rule("D9", "稳定推进", "steady", "low", lambda s: s.score >= 70 and s.prerequisite_ratio >= 0.80, "成绩不低于 70 且前置知识较完整"),
    Rule("D10", "高难目标预警", "hard_target", "medium", lambda s: UNITS[s.target]["difficulty"] >= 4 and s.score < 70, "高难目标下成绩低于 70"),
    Rule("D11", "参与度良好", "engagement_good", "low", lambda s: s.attendance >= 85 and s.assignment >= 80, "出勤与作业完成情况良好"),
]
# 每个知识单元配置三条目标相关规则。未优化引擎必须扫描全部目标规则，
# 条件索引只取当前目标对应的分组，用于演示搜索空间剪枝。
for _uid, _unit in UNITS.items():
    _difficulty = _unit["difficulty"]
    RULES.extend([
        Rule(f"T-{_uid}-H", f"{_unit['name']}低分预警", f"target:{_uid}", "high",
             lambda s, uid=_uid, d=_difficulty: s.target == uid and s.score < 48 + 2*d,
             f"目标为{_unit['name']}且成绩低于难度阈值"),
        Rule(f"T-{_uid}-M", f"{_unit['name']}前置预警", f"target:{_uid}", "medium",
             lambda s, uid=_uid: s.target == uid and s.prerequisite_ratio < .70,
             f"目标为{_unit['name']}且前置掌握率低于 70%"),
        Rule(f"T-{_uid}-L", f"{_unit['name']}稳健推进", f"target:{_uid}", "low",
             lambda s, uid=_uid, d=_difficulty: s.target == uid and s.score >= 78 + d,
             f"目标为{_unit['name']}且成绩达到难度阈值"),
    ])
RULE_INDEX: dict[str, list[Rule]] = {}
for _rule in RULES:
    RULE_INDEX.setdefault(_rule.token, []).append(_rule)
SEVERITY = {"low": 0, "medium": 1, "high": 2}
DET_SCORE = {"low": 0.22, "medium": 0.56, "high": 0.88}


def validate(s: StudentFrame) -> None:
    if s.target not in UNITS:
        raise ValueError("目标知识点不存在")
    for name in ("score", "attendance", "assignment"):
        if not 0 <= getattr(s, name) <= 100:
            raise ValueError(f"{name} 应在 0 到 100 之间")
    if not 0 <= s.study_hours <= 30 or not 0 <= s.prerequisite_ratio <= 1:
        raise ValueError("学习时间或前置知识掌握率超出范围")


def _active_tokens(s: StudentFrame) -> list[str]:
    tokens = []
    if s.prerequisite_ratio < 0.80: tokens.append("prereq_gap")
    if s.score < 60: tokens.append("score_low")
    if s.attendance < 70: tokens.append("attendance_low")
    if s.assignment < 60: tokens.append("assignment_low")
    if s.study_hours < 3: tokens.append("study_low")
    if s.score >= 85 and s.attendance >= 90 and s.assignment >= 85: tokens.append("high_performance")
    if s.score >= 70 and s.prerequisite_ratio >= 0.80: tokens.append("steady")
    if UNITS[s.target]["difficulty"] >= 4 and s.score < 70: tokens.append("hard_target")
    if s.attendance >= 85 and s.assignment >= 80: tokens.append("engagement_good")
    tokens.append(f"target:{s.target}")
    return tokens


def deterministic_infer(s: StudentFrame, optimized: bool = True) -> dict:
    validate(s)
    if optimized:
        candidates = [rule for token in _active_tokens(s) for rule in RULE_INDEX.get(token, ())]
    else:
        candidates = RULES
    matched = [r for r in candidates if r.predicate(s)]
    if matched:
        level = max((r.risk for r in matched), key=lambda x: SEVERITY[x])
    else:
        level = "medium"
    trace = [f"检查规则 {r.rid}: {r.reason}，结论为 {r.risk}" for r in matched]
    if not trace:
        trace = ["没有规则满足，使用中风险默认结论"]
    return {
        "risk_level": level,
        "risk_score": DET_SCORE[level],
        "matched_rules": [r.rid for r in matched],
        "checks": len(candidates),
        "trace": trace,
    }


BN_PRIOR = 0.35
BN_CPT = {
    "score_low": (0.78, 0.22),
    "attendance_low": (0.62, 0.18),
    "assignment_low": (0.70, 0.20),
    "study_low": (0.58, 0.30),
    "prerequisite_gap": (0.68, 0.24),
}


def _bn_evidence(s: StudentFrame) -> dict[str, bool]:
    return {
        "score_low": s.score < 65,
        "attendance_low": s.attendance < 80,
        "assignment_low": s.assignment < 70,
        "study_low": s.study_hours < 5,
        "prerequisite_gap": s.prerequisite_ratio < 0.80,
    }


def bayesian_infer(s: StudentFrame, prior: float = BN_PRIOR) -> dict:
    """朴素贝叶斯网络的精确后验计算，Risk 是五个证据节点的父节点。"""
    validate(s)
    evidence = _bn_evidence(s)
    like_risk, like_safe = prior, 1 - prior
    trace = [f"先验 P(HighRisk)={prior:.3f}"]
    for key, observed in evidence.items():
        p1, p0 = BN_CPT[key]
        like_risk *= p1 if observed else 1 - p1
        like_safe *= p0 if observed else 1 - p0
        trace.append(f"证据 {key}={int(observed)}，似然分别为 {p1 if observed else 1-p1:.2f} 与 {p0 if observed else 1-p0:.2f}")
    posterior = like_risk / (like_risk + like_safe)
    return {"risk_score": posterior, "risk_level": level_of(posterior), "evidence": evidence, "trace": trace + [f"归一化后 P(HighRisk|e)={posterior:.3f}"]}


def tri(x: float, a: float, b: float, c: float) -> float:
    if x <= a or x >= c: return 0.0
    if x == b: return 1.0
    return (x-a)/(b-a) if x < b else (c-x)/(c-b)


def trap(x: float, a: float, b: float, c: float, d: float) -> float:
    if x < a or x > d: return 0.0
    if b <= x <= c: return 1.0
    if x < b: return 1.0 if b == a else (x-a)/(b-a)
    return 1.0 if d == c else (d-x)/(d-c)


def fuzzy_infer(s: StudentFrame) -> dict:
    """Mamdani max-min 推理，使用离散重心法解模糊。"""
    validate(s)
    m = {
        "score_low": trap(s.score, 0, 0, 50, 70),
        "score_mid": tri(s.score, 55, 72, 88),
        "score_high": trap(s.score, 78, 90, 100, 100),
        "attendance_low": trap(s.attendance, 0, 0, 65, 80),
        "attendance_high": trap(s.attendance, 82, 92, 100, 100),
        "assignment_low": trap(s.assignment, 0, 0, 55, 72),
        "assignment_high": trap(s.assignment, 78, 90, 100, 100),
        "study_low": trap(s.study_hours, 0, 0, 2, 5),
        "study_high": trap(s.study_hours, 6, 9, 15, 15),
        "prereq_low": trap(s.prerequisite_ratio, 0, 0, .45, .75),
        "prereq_high": trap(s.prerequisite_ratio, .72, .90, 1, 1),
    }
    activations = {
        "high": max(m["score_low"], m["attendance_low"], m["assignment_low"], m["prereq_low"]),
        "medium": max(min(m["score_mid"], 1-m["prereq_low"]), min(m["study_low"], 1-m["score_high"])),
        "low": max(min(m["score_high"], m["attendance_high"]), min(m["assignment_high"], m["prereq_high"], m["study_high"])),
    }
    numerator = denominator = 0.0
    for x in range(101):
        low = trap(x, 0, 0, 22, 45)
        medium = tri(x, 30, 52, 74)
        high = trap(x, 60, 78, 100, 100)
        mu = max(min(activations["low"], low), min(activations["medium"], medium), min(activations["high"], high))
        numerator += x * mu
        denominator += mu
    score = (numerator / denominator / 100) if denominator else 0.5
    return {
        "risk_score": score,
        "risk_level": level_of(score),
        "memberships": {k: round(v, 4) for k, v in m.items()},
        "activations": {k: round(v, 4) for k, v in activations.items()},
        "trace": [f"高风险激活度={activations['high']:.3f}", f"中风险激活度={activations['medium']:.3f}", f"低风险激活度={activations['low']:.3f}", f"重心法得到风险分数={score:.3f}"],
    }


def level_of(score: float) -> str:
    return "high" if score >= 0.65 else "medium" if score >= 0.40 else "low"


def prerequisite_chain(target: str) -> list[str]:
    ordered: list[str] = []
    visiting: set[str] = set()
    def visit(node: str) -> None:
        if node in visiting: raise ValueError("知识库存在环")
        visiting.add(node)
        for parent in UNITS[node]["prerequisites"]:
            visit(parent)
            if parent not in ordered: ordered.append(parent)
        visiting.remove(node)
    visit(target)
    return ordered


def path_advice(s: StudentFrame) -> dict:
    chain = prerequisite_chain(s.target)
    mastered_count = min(len(chain), round(len(chain) * s.prerequisite_ratio))
    missing = chain[mastered_count:]
    if missing:
        next_id = missing[0]
        action = f"先补齐 {UNITS[next_id]['name']}，再继续 {UNITS[s.target]['name']}"
    elif s.score < 60 and UNITS[s.target]["prerequisites"]:
        next_id = UNITS[s.target]["prerequisites"][0]
        action = f"复习直接前置知识 {UNITS[next_id]['name']} 后重新测试"
    else:
        next_id = s.target
        action = f"学习 {UNITS[s.target]['name']}，并完成{'综合任务' if s.score >= 85 else '基础练习'}"
    return {"next_unit": next_id, "next_name": UNITS[next_id]["name"], "missing": missing, "action": action}


def hybrid_infer(s: StudentFrame) -> dict:
    det = deterministic_infer(s, optimized=True)
    bayes = bayesian_infer(s)
    fuzzy = fuzzy_infer(s)
    raw = 0.20 * det["risk_score"] + 0.45 * bayes["risk_score"] + 0.35 * fuzzy["risk_score"]
    gate = s.prerequisite_ratio < 0.50
    score = max(raw, 0.70) if gate else raw
    path = path_advice(s)
    return {
        "student": asdict(s), "deterministic": det, "bayesian": bayes, "fuzzy": fuzzy,
        "hybrid": {"risk_score": score, "risk_level": level_of(score), "raw_score": raw, "prerequisite_gate": gate},
        "path": path,
        "trace": [
            f"规则风险={det['risk_score']:.3f}，权重 0.20",
            f"贝叶斯风险={bayes['risk_score']:.3f}，权重 0.45",
            f"模糊风险={fuzzy['risk_score']:.3f}，权重 0.35",
            f"加权风险={raw:.3f}" + ("，前置缺口门控提升到 0.700" if gate and raw < 0.70 else ""),
            f"最终等级={level_of(score)}，建议={path['action']}",
        ],
    }


def timed_call(fn: Callable, *args, repeat: int = 1) -> tuple[object, float]:
    start = perf_counter()
    value = None
    for _ in range(repeat): value = fn(*args)
    return value, (perf_counter() - start) * 1000 / repeat


if __name__ == "__main__":
    sample = StudentFrame(target="agent", score=58, attendance=76, assignment=62, study_hours=3.5, prerequisite_ratio=.55)
    print(json.dumps(hybrid_infer(sample), ensure_ascii=False, indent=2))
