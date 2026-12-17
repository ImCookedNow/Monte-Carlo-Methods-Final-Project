"""collect 的离线测试：用按 lm-eval 落盘格式构造的合成日志，检验解析与合并逻辑。"""

import json

import numpy as np
import pytest

from src.mfmc import collect

DATE_ID = "2026-12-02T10-00-00"
MODEL_DIR = "Qwen_Qwen2.5-0.5B"  # lm-eval 在 output_path 下再建一层以模型名命名的目录


def sample(subject: str, doc_id: int, ll: list[float], answer: int) -> dict:
    """按 lm-eval 0.4.13 写出的逐题记录构造一条样本。"""
    pred = int(np.argmax(ll))
    return {
        "doc_id": doc_id,
        "doc": {"question": "q", "subject": subject, "choices": ["a", "b", "c", "d"], "answer": answer},
        "target": str(answer),
        "arguments": {f"gen_args_{k}": {"arg_0": "ctx", "arg_1": f" {choice}"} for k, choice in enumerate("ABCD")},
        "resps": [[[x, False]] for x in ll],
        "filtered_resps": [[x, False] for x in ll],
        "filter": "none",
        "metrics": ["acc", "acc_norm"],
        "doc_hash": "h",
        "prompt_hash": "h",
        "target_hash": "h",
        "acc": float(pred == answer),
        "acc_norm": float(pred == answer),
    }


def write_run(root, samples: list[dict], aggregate: dict[str, float] | None = None, task: str = "mmlu") -> None:
    inner = root / MODEL_DIR
    inner.mkdir(parents=True)
    (root / collect.META_FILE).write_text(
        json.dumps({"model": "qwen2.5-0.5b", "task": task}), encoding="utf-8"
    )
    if aggregate is None:  # 默认与逐题结果一致的汇总
        aggregate = {}
        for s in samples:
            aggregate.setdefault(s["doc"]["subject"], []).append(s["acc"])
        aggregate = {k: float(np.mean(v)) for k, v in aggregate.items()}
    results = {"results": {f"mmlu_{k}": {"acc,none": v} for k, v in aggregate.items()}}
    (inner / f"results_{DATE_ID}.json").write_text(json.dumps(results), encoding="utf-8")

    by_subject: dict[str, list[dict]] = {}
    for s in samples:
        by_subject.setdefault(s["doc"]["subject"], []).append(s)
    for subject, items in by_subject.items():
        with open(inner / f"samples_mmlu_{subject}_{DATE_ID}.jsonl", "w", encoding="utf-8") as f:
            for s in items:
                f.write(json.dumps(s) + "\n")


def two_subjects() -> list[dict]:
    return [
        sample("algebra", 0, [-1.0, -2.0, -0.5, -3.0], 2),  # 对
        sample("algebra", 1, [-0.1, -2.0, -3.0, -4.0], 3),  # 错
        sample("biology", 0, [-4.0, -1.0, -2.0, -3.0], 1),  # 对
    ]


def test_parse_run_builds_the_truth_table(tmp_path):
    write_run(tmp_path, two_subjects())
    df = collect.parse_run(tmp_path, None)

    assert list(df.columns) == [
        "question_id", "subject", "doc_id", "model", "correct", "pred", "answer", "p_correct", "ll",
    ]
    assert df["question_id"].tolist() == ["algebra/0", "algebra/1", "biology/0"]
    assert df["model"].unique().tolist() == ["qwen2.5-0.5b"]
    assert df["correct"].tolist() == [1, 0, 1]
    assert df["pred"].tolist() == [2, 0, 1]

    ll = np.array([-1.0, -2.0, -0.5, -3.0])
    p = np.exp(ll - ll.max())
    p /= p.sum()
    assert df["p_correct"].iloc[0] == pytest.approx(p[2])
    assert df["ll"].iloc[0] == ll.tolist()


def test_parse_run_rejects_a_mismatch_with_the_aggregate(tmp_path):
    samples = two_subjects()
    write_run(tmp_path, samples, aggregate={"algebra": 1.0, "biology": 1.0})  # algebra 应为 0.5
    with pytest.raises(ValueError, match="汇总"):
        collect.parse_run(tmp_path, None)


def test_parse_run_rejects_inconsistent_records(tmp_path):
    samples = two_subjects()
    samples[0]["acc"] = 0.0  # resps 显示答对，acc 却是 0
    write_run(tmp_path, samples)
    with pytest.raises(ValueError, match="不一致"):
        collect.parse_run(tmp_path, None)


def test_parse_run_checks_a_single_subject_task(tmp_path):
    """只跑一个学科的任务（如 mmlu_algebra）时，汇总里的键名就是任务名本身。"""
    samples = [s for s in two_subjects() if s["doc"]["subject"] == "algebra"]
    write_run(tmp_path, samples, task="mmlu_algebra")
    assert len(collect.parse_run(tmp_path, None)) == 2

    write_run(tmp_path / "wrong", samples, aggregate={"algebra": 1.0}, task="mmlu_algebra")
    with pytest.raises(ValueError, match="汇总"):
        collect.parse_run(tmp_path / "wrong", None)


def test_build_merges_runs_and_rejects_duplicates(tmp_path, capsys):
    first, second = tmp_path / "first", tmp_path / "second"
    write_run(first, two_subjects())
    write_run(second, two_subjects())
    for path in (first, second):
        (path / collect.META_FILE).write_text(
            json.dumps({"model": path.name, "task": "mmlu"}), encoding="utf-8"
        )
    out = tmp_path / "truth_table.parquet"

    collect.main(["build", str(first), str(second), "--out", str(out)])
    table = collect.pd.read_parquet(out)
    assert len(table) == 6 and table["model"].nunique() == 2
    assert table.duplicated(["question_id", "model"]).sum() == 0

    with pytest.raises(SystemExit, match="重复"):
        collect.main(["build", str(first), str(first), "--out", str(out)])


@pytest.mark.parametrize(
    ("budget", "total", "used", "expected"),
    [
        (34, 40, None, "0.85"),  # 14B 在 40GB 的卡上
        (4, 40, None, "0.10"),  # 0.5B 在 40GB 的卡上
        (21, 24, None, "0.88"),  # 7B 在 24GB 的卡上
        (34, 24, None, "0.90"),  # 14B 在 24GB 的卡上放不下，取上限，让 vLLM 去报显存不足
        (None, 40, None, None),
        (4, None, None, None),
        (34, 40, 7.1, "0.80"),  # 共用的卡：别的进程占了 7.1GB，只按剩余的算
        (34, 40, 0.5, "0.85"),  # 基本没人占时和原来一样
        (4, 40, 30.0, "0.10"),  # 剩余显存不影响小模型
    ],
)
def test_vllm_memory_utilization(budget, total, used, expected):
    assert collect.vllm_memory_utilization(budget, total, used) == expected


def test_gpu_stats_gib_parses_csv(monkeypatch):
    """nvidia-smi 的 CSV 输出是 "40960, 6863"：逗号不能跟着数字进 float()。"""

    class Fake:
        stdout = "40960, 6863\n"

    monkeypatch.setattr(collect.subprocess, "run", lambda *a, **k: Fake())
    assert collect.gpu_stats_gib() == (40.0, 6863 / 1024)
