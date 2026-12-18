"""HTTP 冒烟检查：真起一个服务，逐条打接口，失败即非零退出。

用法：
    python scripts/smoke_http.py                # 自动起服务（默认端口 8792）并检查
    python scripts/smoke_http.py --port 8800
    python scripts/smoke_http.py --base http://127.0.0.1:8766 --no-spawn   # 检查已在运行的服务

覆盖：静态白名单、图表路由与目录穿越、8 个 GET 接口、4 个 POST 接口、请求体上限。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
STATUSES = {"risk", "supported_candidate", "insufficient_evidence"}


def wait_ready(base: str, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(base + "/api/health", timeout=1) as r:
                r.read()
            return
        except Exception:
            time.sleep(0.25)
    raise SystemExit("服务未在预期时间内就绪：" + base)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8792)
    ap.add_argument("--base")
    ap.add_argument("--no-spawn", action="store_true")
    args = ap.parse_args()

    base = args.base or f"http://127.0.0.1:{args.port}"
    proc = None
    if not args.no_spawn:
        proc = subprocess.Popen(
            [PY, "app.py", "--no-browser", "--port", str(args.port)],
            cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
        )
        wait_ready(base)

    failures: list[str] = []

    def record(name: str, good: bool, detail: str = "") -> None:
        print(f"{'OK  ' if good else 'BAD '} {name}{('  ' + detail) if detail else ''}", flush=True)
        if not good:
            failures.append(name)

    def get(path: str):
        try:
            with urllib.request.urlopen(base + path, timeout=15) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def post(path: str, payload: dict):
        req = urllib.request.Request(
            base + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        for path, minimum in (
            ("/", 5000), ("/style.css", 2000), ("/integrated.js", 5000),
            ("/crossrag.html", 5000), ("/fewshot.html", 3000), ("/fewshot-real.html", 1000),
        ):
            status, body = get(path)
            record(f"GET {path}", status == 200 and len(body) >= minimum, f"{status} {len(body)}B")

        status, body = get("/figures/search_expansions.svg")
        record("GET /figures/search_expansions.svg", status == 200 and body.startswith(b"<svg"), f"{status} {len(body)}B")

        status, _ = get("/figures/../app.py")
        record("GET /figures/../app.py 应 404", status == 404, str(status))

        status, raw = get("/api/health")
        health = json.loads(raw)
        missing = [k for k, v in health["artifacts"].items() if not v["exists"]]
        record("GET /api/health", status == 200 and health["status"] == "ok" and not missing,
               f"questions={health['questions']} docs={health['docs']} missing={missing}")

        for api in ("/api/decision", "/api/experiments", "/api/questions", "/api/continuity",
                    "/api/crossrag/data", "/api/crossrag/results", "/api/crossrag/stress",
                    "/api/crossrag/ollama"):
            status, raw = get(api)
            payload = json.loads(raw)
            record(f"GET {api}", status == 200 and bool(payload))

        status, infer = post("/api/infer", {"target": "agent", "score": 42, "attendance": 62, "assignment": 50,
                                            "study_hours": 2, "prerequisite_ratio": 0.35})
        record("POST /api/infer", status == 200 and all(k in infer for k in
               ("previous", "dependency_path", "learning_schedule", "scope")),
               f"level={infer.get('previous', {}).get('hybrid', {}).get('risk_level')}")

        status, search = post("/api/search", {"question_id": "course-0", "method": "hybrid", "budget": 160})
        res = search.get("result", {})
        record("POST /api/search", status == 200 and bool(res.get("path")) and res.get("expanded", 0) > 0,
               f"expanded={res.get('expanded')} path={len(res.get('path') or [])}")

        status, low = post("/api/search", {"question_id": "course-0", "budget": 8})
        record("POST /api/search 预算 8", status == 200 and "result" in low, f"expanded={low.get('result', {}).get('expanded')}")

        status, err = post("/api/search", {"question_id": "course-0", "use_llm": True})
        record("POST /api/search use_llm 无配置应 400", status == 400 and "error" in err, str(err.get("error"))[:40])

        status, q = post("/api/crossrag/query", {"question": "Nini maana ya RAG?", "method": "hybrid", "draft": ""})
        check = q.get("check") or {}
        record("POST /api/crossrag/query",
               status == 200 and bool(q.get("answer")) and check.get("status") in STATUSES and bool(check.get("sentences")),
               f"accepted={q.get('accepted')} status={check.get('status')} sentences={len(check.get('sentences') or [])}")

        status, bad = post("/api/crossrag/query", {"question": "Nini maana ya RAG?", "method": "hybrid",
                                                   "draft": "RAG ni mfumo wa 2030 wa akili bandia."})
        bcheck = bad.get("check") or {}
        record("POST /api/crossrag/query 注入错误数字应触发风险",
               status == 200 and bcheck.get("status") == "risk",
               f"accepted={bad.get('accepted')} status={bcheck.get('status')}")

        status, _ = post("/api/crossrag/query", {"question": "x" * 20000})
        record("POST 超长请求体应 400", status == 400, str(status))
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    print()
    if failures:
        print(f"FAIL {len(failures)} 项：" + "、".join(failures))
        return 1
    print("PASS 全部接口检查通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
