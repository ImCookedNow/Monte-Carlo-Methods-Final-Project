"""真值表 → 有限总体。

E1–E7 的模拟实验不直接碰评测日志：先用这里把 `data/truth_table.parquet`
（collect build 的长表产出）读成按题目对齐的总体数组，实验代码只跟数组
打交道。字段定义见规划 6.2。

正式真值表就绪之前，用 make_synthetic 造合成总体开发和测试（组员材料 6.4）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DATA_DIR

DEFAULT_TRUTH_TABLE = DATA_DIR / "truth_table.parquet"

REQUIRED_COLUMNS = [
    "question_id", "subject", "doc_id", "model", "correct", "pred", "answer", "p_correct",
]

# MMLU 的 57 个学科 → 四大类，取自 lm-eval 的任务分组（mmlu_stem 等）。
# E1b 在预算不足"学科数 × 2"时改按四大类分层（规划 E1b）。
MMLU_CATEGORY = {
    "abstract_algebra": "STEM",
    "anatomy": "STEM",
    "astronomy": "STEM",
    "business_ethics": "其他",
    "clinical_knowledge": "其他",
    "college_biology": "STEM",
    "college_chemistry": "STEM",
    "college_computer_science": "STEM",
    "college_mathematics": "STEM",
    "college_medicine": "其他",
    "college_physics": "STEM",
    "computer_security": "STEM",
    "conceptual_physics": "STEM",
    "econometrics": "社科",
    "electrical_engineering": "STEM",
    "elementary_mathematics": "STEM",
    "formal_logic": "人文",
    "global_facts": "其他",
    "high_school_biology": "STEM",
    "high_school_chemistry": "STEM",
    "high_school_computer_science": "STEM",
    "high_school_european_history": "人文",
    "high_school_geography": "社科",
    "high_school_government_and_politics": "社科",
    "high_school_macroeconomics": "社科",
    "high_school_mathematics": "STEM",
    "high_school_microeconomics": "社科",
    "high_school_physics": "STEM",
    "high_school_psychology": "社科",
    "high_school_statistics": "STEM",
    "high_school_us_history": "人文",
    "high_school_world_history": "人文",
    "human_aging": "其他",
    "human_sexuality": "社科",
    "international_law": "人文",
    "jurisprudence": "人文",
    "logical_fallacies": "人文",
    "machine_learning": "STEM",
    "management": "其他",
    "marketing": "其他",
    "medical_genetics": "其他",
    "miscellaneous": "其他",
    "moral_disputes": "人文",
    "moral_scenarios": "人文",
    "nutrition": "其他",
    "philosophy": "人文",
    "prehistory": "人文",
    "professional_accounting": "其他",
    "professional_law": "人文",
    "professional_medicine": "其他",
    "professional_psychology": "社科",
    "public_relations": "社科",
    "security_studies": "社科",
    "sociology": "社科",
    "us_foreign_policy": "社科",
    "virology": "其他",
    "world_religions": "人文",
}


@dataclass(frozen=True)
class Population:
    """一个题库上的有限总体。

    correct / p_correct 的各模型数组按同一题目顺序对齐；题目先按学科再按
    题号排，同学科的题目连成一块，方便分层。
    """

    question_id: np.ndarray  # (N,)
    subject: np.ndarray  # (N,)
    correct: dict[str, np.ndarray]  # 模型 -> Y (N,)，0/1
    p_correct: dict[str, np.ndarray]  # 模型 -> 正确选项的 softmax 概率 (N,)
    N: int

    @property
    def models(self) -> tuple[str, ...]:
        return tuple(self.correct)

    def y(self, model: str) -> np.ndarray:
        return self.correct[model]

    def p(self, model: str) -> np.ndarray:
        return self.p_correct[model]

    def theta(self, model: str) -> float:
        """全量准确率 θ_M（oracle 值，规划 2.1）。"""
        return float(self.correct[model].mean())

    def s2(self, model: str) -> float:
        """总体方差 S² = Σ(Y−θ)²/(N−1)（规划 2.3）。"""
        return float(self.correct[model].var(ddof=1))

    def rho(self, model_a: str, model_b: str) -> float:
        """题目级相关 Corr(Y_a, Y_b)（规划 2.3）。"""
        return float(np.corrcoef(self.correct[model_a], self.correct[model_b])[0, 1])

    def beta_star(self, target: str, aux: str) -> float:
        """最优系数 β* = Cov(Y_H, Y_L)/Var(Y_L)（规划 3.3a）。"""
        cov = np.cov(self.correct[target], self.correct[aux], ddof=1)[0, 1]
        return float(cov / self.correct[aux].var(ddof=1))

    def category(self) -> np.ndarray:
        """每题的四大类（E1b 的粗分层）。学科不在映射表里时报错。"""
        unknown = sorted({s for s in self.subject if s not in MMLU_CATEGORY})
        if unknown:
            raise ValueError(f"这些学科不在 MMLU_CATEGORY 里：{unknown}")
        return np.array([MMLU_CATEGORY[s] for s in self.subject], dtype=object)

    def strata(self, by: str, g_model: str | None = None, K: int = 4) -> list[np.ndarray]:
        """按 by 分层，返回每层包含的题目索引列表。

        by="subject"：按学科（E1b）。
        by="category"：按四大类（E1b 的粗分层）。
        by="g"：按 g_model 的 p_correct 分 K 箱（E1c）。分箱按名次而不是数值，
        p 相同的题目会被拆到相邻箱，保证各箱大致等大。
        """
        if by == "g":
            if g_model is None:
                raise ValueError("按 g 分箱需要指定用哪个模型的 p_correct")
            order = np.argsort(self.p(g_model), kind="stable")
            return [np.sort(part) for part in np.array_split(order, K)]
        key = self.subject if by == "subject" else self.category()
        names = sorted(set(key.tolist()))
        return [np.flatnonzero(key == name) for name in names]


def load_population(path=DEFAULT_TRUTH_TABLE, models: list[str] | None = None) -> Population:
    """读真值表，整理成 Population。

    校验：字段齐全、没有重复的（题目，模型）组合、各模型的题目集合一致。
    """
    df = pd.read_parquet(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"真值表缺字段：{missing}")
    if df.duplicated(["question_id", "model"]).any():
        raise ValueError("真值表里有重复的（题目，模型）组合")

    avail = list(df["model"].unique())
    sel = list(models) if models else avail
    unknown = [m for m in sel if m not in avail]
    if unknown:
        raise ValueError(f"真值表里没有这些模型：{unknown}")

    base = df[df["model"] == sel[0]].sort_values(["subject", "doc_id"], kind="stable")
    qids = base["question_id"].to_numpy()
    correct, p_correct = {}, {}
    for m in sel:
        sub = df[df["model"] == m].set_index("question_id")
        if set(sub.index) != set(qids):
            diff = set(sub.index).symmetric_difference(set(qids))
            raise ValueError(f"模型 {m} 的题目集合与其他模型不一致（相差 {len(diff)} 题）")
        sub = sub.loc[qids]
        correct[m] = sub["correct"].to_numpy(dtype=float)
        p_correct[m] = sub["p_correct"].to_numpy(dtype=float)

    return Population(
        question_id=qids,
        subject=base["subject"].to_numpy(),
        correct=correct,
        p_correct=p_correct,
        N=len(qids),
    )


def make_synthetic(
    rng: np.random.Generator,
    N: int = 20_000,
    n_subjects: int = 12,
    p_L: float = 0.65,
    p_H: float = 0.8,
    rho: float = 0.6,
    subject_effect: float = 0.0,
) -> Population:
    """造一个合成总体，在正式真值表就绪前开发与测试实验代码。

    模型叫 "H"（目标）和 "L"（辅助），字段和真值表一致。二值的 Y_L、Y_H 由
    条件概率构造，边缘是 (p_L, p_H)、题目级相关是 rho；p_correct 是各自
    Y 的"软"版本。rho 超过二值上限（规划 3.3e，p_L=0.65、p_H=0.8 时约
    0.68）时报错。

    subject_effect > 0 时给每个学科加一个难度偏移（正态，标准差就是它），
    分层实验才有层间方差可赚；此时实现的边缘和相关会略微偏离目标值。
    """
    s_L, s_H = np.sqrt(p_L * (1 - p_L)), np.sqrt(p_H * (1 - p_H))
    rho_max = (min(p_L, p_H) - p_L * p_H) / (s_L * s_H)
    p11 = p_L * p_H + rho * s_L * s_H  # P(Y_L=1, Y_H=1)
    p1, p0 = p11 / p_L, (p_H - p11) / (1 - p_L)  # P(Y_H=1 | Y_L=1/0)
    if not 0 <= p1 <= 1 or not 0 <= p0 <= 1:
        raise ValueError(f"(p_L={p_L}, p_H={p_H}, rho={rho}) 实现不了；rho 的上限是 {rho_max:.3f}")

    # 学科块：大小不均（Dirichlet），同一学科的题目连在一起。
    sizes = rng.multinomial(N, rng.dirichlet(np.ones(n_subjects) * 2.0))
    subject = np.repeat(np.array([f"subject_{i:02d}" for i in range(n_subjects)], dtype=object), sizes)
    starts = np.concatenate([[0], np.cumsum(sizes)])
    question_id = np.empty(N, dtype=object)
    for i in range(n_subjects):
        question_id[starts[i] : starts[i + 1]] = [f"subject_{i:02d}/{j}" for j in range(sizes[i])]

    y_L = (rng.random(N) < p_L).astype(float)
    base_p = np.where(y_L == 1, p1, p0)
    if subject_effect > 0:
        shift = np.repeat(rng.normal(0.0, subject_effect, n_subjects), sizes)
        base_p = np.clip(base_p + shift, 0.02, 0.98)
    y_H = (rng.random(N) < base_p).astype(float)

    # 两个模型的 p_correct 分别与各自的 Y 相关
    p_L_cont = np.clip(0.6 * y_L + 0.4 * rng.random(N), 0.01, 0.99)
    p_H_cont = np.clip(0.6 * y_H + 0.4 * rng.random(N), 0.01, 0.99)

    return Population(
        question_id=question_id,
        subject=subject,
        correct={"L": y_L, "H": y_H},
        p_correct={"L": p_L_cont, "H": p_H_cont},
        N=N,
    )
