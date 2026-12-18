from hybrid_reasoner import StudentFrame, bayesian_infer, deterministic_infer, fuzzy_infer, hybrid_infer, prerequisite_chain


def close(a, b, eps=1e-9):
    assert abs(a-b) < eps, (a, b)


def main():
    assert prerequisite_chain("agent") == ["nlp", "attention", "transformer", "pretrain", "llm", "rag"]
    samples = [
        StudentFrame(score=42, attendance=62, assignment=50, study_hours=2, prerequisite_ratio=.35),
        StudentFrame(score=67, attendance=82, assignment=73, study_hours=5, prerequisite_ratio=.72),
        StudentFrame(score=91, attendance=96, assignment=93, study_hours=10, prerequisite_ratio=.96),
    ]
    expected_det = ["high", "medium", "low"]
    expected_hybrid = ["high", "low", "low"]
    for s, exp_det, exp_hybrid in zip(samples, expected_det, expected_hybrid):
        base = deterministic_infer(s, optimized=False)
        fast = deterministic_infer(s, optimized=True)
        assert base["risk_level"] == fast["risk_level"] == exp_det
        assert set(base["matched_rules"]) == set(fast["matched_rules"])
        assert 0 <= bayesian_infer(s)["risk_score"] <= 1
        assert 0 <= fuzzy_infer(s)["risk_score"] <= 1
        result = hybrid_infer(s)
        assert result["hybrid"]["risk_level"] == exp_hybrid
        assert result["path"]["next_name"]
    gate = hybrid_infer(StudentFrame(score=90, attendance=95, assignment=95, study_hours=10, prerequisite_ratio=.30))
    assert gate["hybrid"]["prerequisite_gate"] is True
    assert gate["hybrid"]["risk_score"] >= .70
    middle = hybrid_infer(StudentFrame(score=70, attendance=75, assignment=65, study_hours=4, prerequisite_ratio=.85))
    assert middle["hybrid"]["risk_level"] == "medium"
    close(sum((.20, .45, .35)), 1.0)
    print("通过：知识链、规则等价性、贝叶斯、模糊、融合门控共 18 项断言。")


if __name__ == "__main__":
    main()
