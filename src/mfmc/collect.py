"""E0 的数据管线：跑评测、解析逐题日志、生成真值表。

先激活环境，再在项目根目录下运行：

    # 跑一个模型。A100 服务器上用 --backend vllm；本地小模型测试用 hf。
    python -m src.mfmc.collect run --model qwen2.5-0.5b --backend vllm

    # 把若干次运行合并成真值表（长表，一行是"一道题 × 一个模型"）。
    python -m src.mfmc.collect build data/raw/<运行目录> [data/raw/<另一个目录> ...]

模型清单在 configs/models.yaml。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import config

MODELS_FILE = config.ROOT / "configs" / "models.yaml"
META_FILE = "run_meta.json"
DEFAULT_TRUTH_TABLE = config.DATA_DIR / "truth_table.parquet"

# 各后端的默认模型参数，可用 --model-arg 覆盖。
BACKEND_DEFAULTS = {
    "vllm": {"dtype": "bfloat16", "max_model_len": "2048"},
    "hf": {"dtype": "auto"},
}


def load_models(path: Path = MODELS_FILE) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["models"]


def fetch_n_params(repo: str, fallback: float) -> tuple[float, str]:
    """向 Hugging Face 查询模型的精确参数量（单位：十亿），查不到时用清单里的标称值。"""
    try:
        from huggingface_hub import HfApi

        total = HfApi().model_info(repo, timeout=10).safetensors.total
        if total:
            return total / 1e9, "hf_api"
    except Exception as e:  # 断网、镜像不支持、预下载的本地路径等情形
        print(f"查询 {repo} 的参数量失败（{type(e).__name__}），改用标称值 {fallback}", file=sys.stderr)
    return fallback, "models.yaml"


def parse_model_args(items: list[str]) -> dict:
    out = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--model-arg 应形如 KEY=VALUE，收到 {item!r}")
        key, value = item.split("=", 1)
        out[key] = value
    return out


def gpu_stats_gib() -> tuple[float, float] | None:
    """整卡显存和已被占用的显存（GiB）。没有 nvidia-smi 时返回 None。"""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout.replace(",", " ").split()
        return float(out[0]) / 1024, float(out[1]) / 1024 if len(out) > 1 else 0.0
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def vllm_memory_utilization(
    budget_gb: float | None, total_gib: float | None, used_gib: float | None = None, buffer_gib: float = 1.0
) -> str | None:
    """把"这个模型需要多少 GB 显存"换算成 vLLM 的占整卡比例，上限 0.9。

    vLLM 默认预留整卡的 90%，在共用的 GPU 上会挤到别人，小模型也用不着这么多。
    给了 used_gib（其它进程已占的显存）时，上限再收紧到"剩余显存减一个安全
    余量"，否则启动时可能因为差几十 MB 被别的进程顶死。信息不足时返回
    None，交给 vLLM 的默认值。
    """
    if not budget_gb or not total_gib:
        return None
    caps = [0.9, budget_gb / total_gib]
    if used_gib is not None:
        caps.append(max(0.0, total_gib - used_gib - buffer_gib) / total_gib)
    return f"{min(caps):.2f}"


def cmd_run(args: argparse.Namespace) -> None:
    models = load_models()
    if args.model not in models:
        raise SystemExit(f"未知的模型 {args.model!r}，可选：{', '.join(models)}")
    spec = models[args.model]

    out = Path(args.out) if args.out else config.RAW_DIR / f"{args.model}_{datetime.now():%Y%m%d-%H%M%S}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} 不是空目录。为避免多次运行的结果混在一起，请换一个目录。")

    model_args = {
        "pretrained": spec["repo"],
        **BACKEND_DEFAULTS[args.backend],
        **parse_model_args(args.model_arg),
    }
    if args.backend == "vllm" and "gpu_memory_utilization" not in model_args:
        stats = gpu_stats_gib()
        utilization = vllm_memory_utilization(
            spec.get("gpu_memory_budget_gb"),
            stats[0] if stats else None,
            stats[1] if stats else None,
        )
        if utilization:
            model_args["gpu_memory_utilization"] = utilization
    cmd = [
        sys.executable, "-m", "lm_eval",
        "--model", args.backend,
        "--model_args", ",".join(f"{k}={v}" for k, v in model_args.items()),
        "--tasks", args.task,
        "--num_fewshot", str(args.fewshot),
        "--batch_size", args.batch_size,
        "--seed", "0,1234,1234",
        "--log_samples",
        "--output_path", str(out),
    ]
    if args.limit is not None:
        cmd += ["--limit", str(args.limit)]

    if args.offline:
        n_params, source = spec["n_params"], "models.yaml"
    else:
        n_params, source = fetch_n_params(spec["repo"], spec["n_params"])
    meta = {
        "model": args.model,
        "repo": spec["repo"],
        "backend": args.backend,
        "task": args.task,
        "fewshot": args.fewshot,
        "limit": args.limit,
        "batch_size": args.batch_size,
        "offline": args.offline,
        "model_args": model_args,
        "n_params_billion": n_params,
        "n_params_source": source,
        "started": datetime.now().isoformat(timespec="seconds"),
        "command": cmd,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / META_FILE).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("运行：", " ".join(cmd), flush=True)
    # lm-eval 的输出含大量非 GBK 字符，Windows 上重定向到管道时需要显式指定 UTF-8。
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    if args.offline:
        env["HF_HUB_OFFLINE"] = "1"
    subprocess.run(cmd, check=True, env=env)
    print(f"\n完成。生成真值表：python -m src.mfmc.collect build {out}")


def parse_run(run_dir: Path, model: str | None) -> pd.DataFrame:
    """把一次运行的逐题日志解析成长表；顺带与 lm-eval 的汇总结果核对。"""
    meta_path = run_dir / META_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"model": model}
    if not meta.get("model"):
        raise SystemExit(f"{run_dir} 里没有 {META_FILE}，请写成 {run_dir}=<模型名>。")

    results_files = sorted(run_dir.rglob("results_*.json"))
    if not results_files:
        raise SystemExit(f"{run_dir} 里找不到 results_*.json，评测可能没有跑完。")
    if len(results_files) > 1:
        print(f"警告：{run_dir} 里有 {len(results_files)} 次运行的结果，取最新的一次。", file=sys.stderr)
    results_file = results_files[-1]
    date_id = results_file.name[len("results_") : -len(".json")]
    results = json.loads(results_file.read_text(encoding="utf-8"))

    sample_files = sorted(run_dir.rglob(f"samples_*_{date_id}.jsonl"))
    if not sample_files:
        raise SystemExit(f"{run_dir} 里找不到 samples_*_{date_id}.jsonl，需要加 --log_samples 运行。")

    rows = []
    for path in sample_files:
        with open(path, encoding="utf-8") as f:
            for line in f:
                s = json.loads(line)
                ll = np.array([float(r[0][0]) for r in s["resps"]])  # 各选项的 log-likelihood，顺序为 A、B、C、D
                doc = s["doc"]
                answer, pred = int(doc["answer"]), int(np.argmax(ll))
                if int(s["acc"]) != int(pred == answer):
                    raise ValueError(f"{path} 的 doc {s['doc_id']}：acc 与 resps 不一致。")
                p = np.exp(ll - ll.max())
                p /= p.sum()
                rows.append(
                    {
                        "question_id": f"{doc['subject']}/{s['doc_id']}",
                        "subject": doc["subject"],
                        "doc_id": int(s["doc_id"]),
                        "model": meta["model"],
                        "correct": int(s["acc"]),
                        "pred": pred,
                        "answer": answer,
                        "p_correct": float(p[answer]),
                        "ll": ll.tolist(),
                    }
                )
    if not rows:
        raise SystemExit(f"{run_dir} 的逐题日志是空的。")

    df = pd.DataFrame(rows)
    for col in ("correct", "pred", "answer"):
        df[col] = df[col].astype("int8")

    # 与 lm-eval 自己汇总的各学科准确率比较。整组运行时键名是 mmlu_<学科>；
    # 只跑单个学科的任务时键名就是任务名本身，所以按后缀匹配。
    prefix = meta.get("task", "mmlu")
    aggregate = results.get("results", {})
    worst = 0.0
    for subject, acc in df.groupby("subject")["correct"].mean().items():
        keys = [k for k in aggregate if k == f"{prefix}_{subject}" or k.endswith(f"_{subject}")]
        if len(keys) == 1:
            worst = max(worst, abs(aggregate[keys[0]].get("acc,none", acc) - acc))
    if worst > 1e-6:
        raise ValueError(f"{run_dir}：逐题结果算出的准确率与 lm-eval 的汇总不一致，最大相差 {worst:.2e}。")
    return df


def cmd_build(args: argparse.Namespace) -> None:
    frames = []
    for item in args.runs:
        run_dir, _, model = item.partition("=")
        df = parse_run(Path(run_dir), model or None)
        print(f"{run_dir}：模型 {df['model'].iloc[0]}，{len(df)} 题，准确率 {df['correct'].mean():.4f}")
        frames.append(df)

    table = pd.concat(frames, ignore_index=True)
    if table.duplicated(["question_id", "model"]).any():
        raise SystemExit("真值表里有重复的（题目，模型）组合，同一个模型可能被收进了两次。")

    question_sets = table.groupby("model")["question_id"].agg(set)
    if len({frozenset(s) for s in question_sets}) > 1:
        print("警告：各模型的题目集合不一致。", file=sys.stderr)
        for name, s in question_sets.items():
            print(f"  {name}: {len(s)} 题", file=sys.stderr)

    table = table.sort_values(["question_id", "model"]).reset_index(drop=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    print(f"\n已写入 {out}（{len(table)} 行，{table['model'].nunique()} 个模型）")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="跑一个模型的评测")
    run.add_argument("--model", required=True, help="configs/models.yaml 里的模型名")
    run.add_argument("--backend", choices=sorted(BACKEND_DEFAULTS), default="vllm")
    run.add_argument("--task", default="mmlu")
    run.add_argument("--fewshot", type=int, default=5)
    run.add_argument("--limit", type=int, default=None, help="每个学科只取前 N 题，用于冒烟测试")
    run.add_argument("--batch-size", dest="batch_size", default="auto")
    run.add_argument("--model-arg", dest="model_arg", action="append", default=[], metavar="KEY=VALUE")
    run.add_argument("--out", default=None, help="输出目录，默认为 data/raw/<模型名>_<时间>")
    run.add_argument(
        "--offline", action="store_true", help="完全不访问网络；模型和数据集必须已经在缓存里。镜像限流（HTTP 429）时用"
    )
    run.set_defaults(func=cmd_run)

    build = sub.add_parser("build", help="把运行目录合并成真值表")
    build.add_argument("runs", nargs="+", metavar="运行目录[=模型名]")
    build.add_argument("--out", default=str(DEFAULT_TRUTH_TABLE))
    build.set_defaults(func=cmd_build)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
