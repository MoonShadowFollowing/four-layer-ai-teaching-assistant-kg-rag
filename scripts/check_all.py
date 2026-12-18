"""一次跑完所有不依赖 torch 的检查（CI 与发布前自检用）。

步骤：
  1. 编译全部 Python 源文件（语法检查）
  2. 单元/集成测试：crossrag、search、legacy、test_integration
  3. 重算结果：integration.py、decision/experiment.py、crossrag/evaluate.py、crossrag/stress.py
  4. 重画图表：scripts/figures.py、scripts/architecture.py
  5. 核对关键数字与产物

用法：
    python scripts/check_all.py            # 全部执行
    python scripts/check_all.py --fast     # 跳过第 3 步的重算，只跑测试与核对

任何一步失败都以非零退出码结束。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
FAILED: list[str] = []
STEPS = 0


def log(msg: str) -> None:
    print(msg, flush=True)


def run(label: str, args: list[str], cwd: Path | None = None) -> None:
    global STEPS
    STEPS += 1
    log(f"[{STEPS:02d}] {label}")
    proc = subprocess.run(
        [PY, *args],
        cwd=str(cwd or ROOT),
        env=ENV,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        FAILED.append(label)
        log(f"     FAILED (exit {proc.returncode})")
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-12:]
        for line in tail:
            log("     | " + line)
    else:
        log("     ok")


def compile_all() -> None:
    global STEPS
    STEPS += 1
    log(f"[{STEPS:02d}] 编译全部 Python 源文件")
    bad: list[str] = []
    for path in sorted(ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        try:
            compile(path.read_text(encoding="utf-8-sig"), str(path), "exec")
        except SyntaxError as exc:
            bad.append(f"{path.relative_to(ROOT)}: {exc}")
    if bad:
        FAILED.append("compileall")
        for line in bad:
            log("     | " + line)
    else:
        log("     ok")


def load(*parts: str):
    return json.loads(ROOT.joinpath(*parts).read_text(encoding="utf-8"))


def close(actual: float, expected: float, tol: float = 1e-6) -> bool:
    return abs(float(actual) - float(expected)) <= tol


def check_numbers() -> None:
    global STEPS
    STEPS += 1
    log(f"[{STEPS:02d}] 核对关键数字与产物")
    problems: list[str] = []

    m = load("results", "metrics.json")
    for name, expanded in (
        ("BFS", 21.1875),
        ("A*_manual", 5.1875),
        ("A*_GA", 4.1875),
        ("A*_GA_ML", 4.625),
        ("Hybrid", 4.625),
        ("MCTS", 36.625),
    ):
        if name not in m:
            problems.append(f"metrics.json 缺少 {name}")
            continue
        if not close(m[name]["expanded"], expanded):
            problems.append(f"{name} 平均扩展 {m[name]['expanded']} != {expanded}")
        if not close(m[name]["accuracy"], 1.0):
            problems.append(f"{name} 准确率 {m[name]['accuracy']} != 1.0")

    s = load("results", "stress_budget8.json")
    if not close(s["BFS"]["expanded"], 7.5):
        problems.append(f"压力预算下 BFS 扩展 {s['BFS']['expanded']} != 7.5")

    d = load("results", "experiment_summary.json")
    if d.get("sample_size") != 600:
        problems.append("决策层样本数不是 600")
    for name, acc in (
        ("确定性规则", 0.7267),
        ("贝叶斯网络", 0.7700),
        ("模糊推理", 0.5533),
        ("混合推理", 0.7350),
    ):
        got = d.get("clean", {}).get(name, {}).get("accuracy")
        if got is None or not close(got, acc, 1e-4):
            problems.append(f"决策层 {name} 准确率 {got} != {acc}")

    cr = load("crossrag", "results.json")
    met = cr["metrics"]
    if not close(met["lexical"]["answer_accuracy"], 0.5, 1e-6):
        problems.append("词项检索准确率不是 0.5000")
    if not close(met["dense"]["answer_accuracy"], 0.8846153846153846):
        problems.append("编码检索准确率不是 0.8846")
    if not close(met["hybrid"]["recall_at_3"], 0.9583333333333334):
        problems.append("重排检索 Recall@3 不是 0.9583")
    if not close(cr["consistency"]["accuracy"], 35 / 36):
        problems.append(f"一致性不是 35/36，而是 {cr['consistency']['accuracy']}")

    st = load("crossrag", "stress.json")
    for kind, hit in st["after"].items():
        expected = 0 if kind == "原文" else 12
        if hit != expected:
            problems.append(f"压力用例「{kind}」逐句命中 {hit} != {expected}")

    for svg in (
        "model_accuracy",
        "noise_accuracy",
        "rule_checks",
        "search_expansions",
        "stress_detection",
        "ollama_ablation",
        "fewshot_accuracy",
    ):
        path = ROOT / "results" / f"{svg}.svg"
        if not path.exists() or path.stat().st_size < 400:
            problems.append(f"缺少图表 {path.name}")
        elif "<svg" not in path.read_text(encoding="utf-8")[:200]:
            problems.append(f"{svg}.svg 不是合法 SVG")

    if not (ROOT / "docs" / "figures" / "architecture.svg").exists():
        problems.append("缺少 docs/figures/architecture.svg")
    if not (ROOT / "docs" / "实验报告.md").exists():
        problems.append("缺少 docs/实验报告.md")

    if problems:
        FAILED.append("关键数字")
        for line in problems:
            log("     | " + line)
    else:
        log("     ok")


def main() -> int:
    fast = "--fast" in sys.argv
    log(f"Python {sysconfig.get_python_version()}  root={ROOT}")

    compile_all()

    run("crossrag 自测", ["crossrag/test_crossrag.py"])
    run("搜索层自测", ["search/test_search.py"])
    run("旧风险引擎自测", ["legacy/test_system.py"])
    run("集成测试（含 HTTP 冒烟）", ["test_integration.py"])

    if not fast:
        run("重算搜索层结果", ["integration.py"])
        run("重算决策层结果", ["decision/experiment.py"])
        run("重算跨语言检索结果", ["crossrag/evaluate.py"])
        run("重算压力用例", ["crossrag/stress.py"])

    run("重画图表", ["scripts/figures.py"])
    run("重画架构图", ["scripts/architecture.py"])

    check_numbers()

    log("")
    if FAILED:
        log(f"失败 {len(FAILED)} 项：" + "、".join(FAILED))
        return 1
    log(f"全部通过（{STEPS} 步）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
