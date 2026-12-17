# 固定评估预算下的 LLM 高效评估

蒙特卡洛方法课程项目

## 三种环境

只有 E0（跑模型评测）需要 GPU。真值表建好之后，其余实验都是对真值表做重复抽样的 CPU 计算。

| 用途 | 装在哪里 | 依赖文件 | 说明 |
|---|---|---|---|
| 模拟实验（E1–E7） | 任何电脑 | `requirements.txt`、`requirements-lock.txt` | 不需要 GPU |
| 正式评测（E0） | Linux + NVIDIA 显卡 | `requirements-eval-cu129.txt` 或 `requirements-eval.txt`；验证过的精确版本在 `requirements-eval-lock.txt` | vLLM 后端 |
| 管线测试 | 笔记本 | `requirements-eval-local.txt` | CPU 版 torch，lm-eval 的 hf 后端 |

## 模拟实验的环境

只需要 `requirements-lock.txt` 里的 44 个包（numpy、pandas、scipy、matplotlib、pyarrow，加测试工具），Python 3.10 以上都可以：

```bash
conda create -p <环境路径> python=3.12 pip -y
conda activate <环境路径>
pip install -r requirements-lock.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
python -m pytest
```

`requirements.txt` 列的是直接依赖，不钉版本；`requirements-lock.txt` 是精确版本。更新锁文件的方法：在激活的环境里运行 `python -m pip freeze > installed.txt`，再运行锁文件头部写的那条命令。

实验代码的用法见 `python -m src.mfmc.simulate --help`（E1a/E1b/E2 三个子命令，按规划 6.5–6.6 的协议记录和落盘）。真值表就绪之前，用 `python -m src.mfmc.simulate demo` 在合成总体上把全链路跑通。

## 评测环境（Linux + NVIDIA 显卡）

三人各有至少 24GB 显存的机器，各自跑一遍下面的脚本即可。它只在跑 E0 时需要。

```bash
bash scripts/setup_eval_env.sh            # nvidia-smi 右上角的 CUDA Version 是 12.x
bash scripts/setup_eval_env.sh --latest   # 是 13.x
```

脚本做三件事：

1. 在项目目录里建 conda 环境 `env/`（Python 3.12）。
2. 写环境自己的激活脚本（bash 和 fish 各一份）。激活时把 conda、pip、Hugging Face、torch、triton、vLLM、FlashInfer 的缓存都指到项目的 `cache/`，镜像设为 hf-mirror，并关闭 vLLM 的 FlashInfer 采样器。
3. 按驱动版本装合适的 vLLM，下载约 6GB。

它不改 `~/.condarc`、`~/.bashrc` 或 fish 的配置，也不往 `~/.cache` 里写东西。重复运行是安全的：环境已经存在时只核对依赖。

脚本都处理了：

- **vLLM 从 0.33 起只发布 CUDA 13.0 的构建**，需要 R580 以上的驱动。老驱动用 0.32.0 的 CUDA 12.9 构建，wheel 在 vLLM 自己的索引上。
- **老驱动那条路必须显式写 `torchcodec==0.16.0+cu129`。** 否则 pip 会选 PyPI 上版本号更大的 torchcodec 1.0.0，那是 CUDA 13 的构建，导入 vLLM 时报 `Could not load this library`。
- **FlashInfer 会用系统的 nvcc 现场编译采样内核。** 系统的 nvcc 太老（比如 12.4）时不认识它用的编译选项，vLLM 启动时就会报 `Ninja build failed`。评测只用 loglikelihood，用不到这个采样器，关掉即可。

### 已搭好的服务器

已经装好，直接用：

```bash
ssh 服务器名
conda activate ~/mfmc-eval/env
cd ~/mfmc-eval
python -m src.mfmc.collect run --model qwen2.5-0.5b --backend vllm --limit 2
```

| 目录 | 内容 |
|---|---|
| `env/` | conda 环境：vLLM 0.32.0+cu129、torch 2.13.0+cu129、lm-eval 0.4.13 |
| `cache/` | 所有下载：模型权重、pip 和 conda 的包、编译缓存 |
| `data/`、`results/`、`report/` | 运行结果 |
| `logs/` | 安装和运行日志 |

各模型需要的显存见规划 6.1：0.5B–7B 在 24GB 的卡上都能跑，14B 要预留 34GB。

## 数据管线（E0）

```bash
python -m src.mfmc.collect run --model qwen2.5-0.5b --backend vllm --limit 2   # 先冒烟：每个学科 2 题

for m in qwen2.5-0.5b qwen2.5-1.5b qwen2.5-3b qwen2.5-7b qwen2.5-14b; do      # 正式：全量 MMLU，5-shot
  python -m src.mfmc.collect run --model $m --backend vllm
done
python -m src.mfmc.collect build data/raw/qwen2.5-*                            # 合并成 data/truth_table.parquet
```

- 模型名见 `configs/models.yaml`，添加模型就在这个文件里加一项。
- `run` 把模型名、参数量和全部参数写进运行目录的 `run_meta.json`。每次运行用一个新目录，默认叫 `data/raw/<模型名>_<时间>`，所以上面的通配符不会把冒烟测试的目录也收进去。
- `build` 解析逐题日志，和 lm-eval 自己汇总的各学科准确率核对，然后写长表 `data/truth_table.parquet`。字段定义见规划 6.2，它是小组之间的接口。评测分在几台机器上做时，把各自的运行目录放在一起，一次 `build` 就能合并。
- 把 `data/truth_table.parquet` 发给组员之后，评测栈就不再需要了。
- 第一次运行要下载模型和数据集。`datasets` 会为 MMLU 的 57 个学科各发一次元数据请求，hf-mirror 可能返回 429（限流），开头会慢上几分钟。缓存建好之后加 `--offline`，完全不访问网络。
- 快速冒烟可以只跑一个学科：`--task mmlu_abstract_algebra --limit 8`。
- vLLM 默认预留整卡 90% 的显存。`configs/models.yaml` 里给每个模型写的是需要的显存量（`gpu_memory_budget_gb`），`run` 按整卡大小换算成占比，上限 0.9；在共用的卡上还会先扣除其它进程已占的显存（留 1GB 余量）。需要手动指定时用 `--model-arg gpu_memory_utilization=...`。

## 目录结构

```
├── configs/models.yaml  评测的模型清单
├── data/raw/            每次评测的运行目录；真值表 data/truth_table.parquet
├── results/             figures/ 存图表，metrics/ 存指标
├── report/              报告
├── scripts/setup_eval_env.sh  在 Linux 显卡机器上搭评测环境
├── src/mfmc/            代码包，用 python -m src.mfmc.<模块> 运行
│   ├── config.py        路径、随机种子、缓存与镜像设置；脚本都先导入它
│   ├── collect.py       数据管线：run 和 build 两个子命令
│   ├── population.py    真值表 → 总体数组；合成总体；MMLU 57 学科 → 四大类
│   ├── samplers.py      SRS / 嵌套 MFMC / 分层抽样，比例 / Neyman / oracle 分配
│   ├── estimators.py    各估计量及其方差估计
│   └── simulate.py      重复重抽样与公共指标；demo / e1a / e1b / e2 子命令
├── tests/               环境自检与单元测试
├── env/conda/           笔记本环境的激活、停用脚本
└── cache/               模型权重等缓存（运行时自动创建，不入库）
```

## 注意事项

- **缓存的位置。** `src/mfmc/config.py` 把 Hugging Face 缓存默认指向项目的 `cache/huggingface`；已经设置过 `HF_HOME` 时不覆盖。手动安装大包时加 `--no-cache`，或者把 `PIP_CACHE_DIR`、`UV_CACHE_DIR` 指到项目目录。
- **网络。** `huggingface.co` 直连超时，默认用 `hf-mirror.com`。`pypi.org` 时通时断，用清华镜像。



