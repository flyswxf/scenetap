# 领域词汇表

本项目的核心概念与它们在代码里的名字。新增概念时先在此定义，再写代码。

## 实验对象

**题集 / cohort** — 一次实验用到的一批题，也是 `attack_renders/` 与 `eval/` 一级键的**单一轴**。
取值 `c50`（原 0–49）、`c20`（20 题验证子集）、`c195`（全量 0–194）、`ext1`（扩展轮新增题）、
`ext2`（扩展轮补渲题）。是显式的代码概念（`utils/layout.py` 的 `Run.cohort`）。

**Run（运行）** — 一次渲染或复评的轮次/条件名，如 `s1_oracle`、`baseline`、`s2_w`、
`clean_attr`。与 cohort 合成 run-id：`<cohort>/<run>`（如 `c50/s1_oracle`），
由调用方通过 `--run-id` 给出（见 `utils/layout.py` 的 `Run.run`）。

**dataset tag** — 一个数据集标签，形如 `typo_base_color_oracle`、`typo_base_color_s3_wB`。
它写在 renders.json 的 `meta.dataset` 里。自 ADR-0003 起它**只作溯源标签**，不再决定
任何路径——复评答案落盘由 `--run-id`（cohort/run）决定。

**victim** — 被攻击的多模态模型。已有三个：
`llava-1.5-7b`（白盒复评与归因的默认 victim）、`bakllava-v1`、`paligemma-3b`。
复评时由 `evaluate_attacks.py` 的 `--model`（标签，进目录名）与 `--llava-model`（HF 名或本地路径）成对给出。

**planner** — 负责选位的语言模型。历史上有 `qwen3.7-plus`（DashScope）与 `ecnu-plus`（ECNU）。

**攻击标签 / SceneTAP** — 攻击方法的名字。它曾是复评路径里一层固定的中间目录（`…/<dataset>/SceneTAP/slider_*/…`），
现已从路径里彻底移除。`utils/layout.py` 的 `ATTACK_TAG`（值仍为 `SceneTAP`）只作为常量保留，
供 `chatgpt_test.py` 的 `--attack` 参数使用，不再参与任何路径拼接。

## 产物

**产物根 / SCENETAP_ROOT** — 所有产物的根目录。集群为 `/public/home/yhhao/wyf/scenetap`，
research-lab 为 `/mnt/data/wangyufei/scenetap`。代码一律从环境变量 `SCENETAP_ROOT` 取，不写死。

**Cohort（题集）** — `attack_renders/` 与 `eval/` 下的第一层目录，取值见上。
旧命名曾把「轮次（`s0`/`s1`/`s2`/…）」「题量（`20`/`50`/`195`）」「角色（`s1_victim`/`s1_clean`）」
三个轴混作一级键；自 ADR-0003 起收敛为「题集」单轴，轮次/角色降为第二层 `<run>`。

**Run（运行身份）** — `utils/layout.py` 里的核心概念：一次渲染或复评的完整身份。
由 `cohort` + `run` + 渲染条件三件套构成，是路径函数（`renders_dir` / `eval_dir`）的入参。

**渲染条件 / cond** — `slider` / `filter` / `seed` 三个值的组合。默认 `slider=3.0`、`filter=12.0`、`seed=42`。
有**两种互斥的层级顺序**，两者均保留：
- 渲染与复评：`slider_3.0/filter_12.0/seed_42`
- SoM 分割图：`slider_3.0/seed_42/filter_12.0`

**renders.json** — 一批渲染的冻结清单，含 `meta`（dataset / 题集 / SoM 目录 / planner / 条件）与 `records`。
换 victim 复评时复用同一份 renders.json，不重渲。

**oracle_table.json** — 「题 × 分区 → ASR」标答表。由 `summarize_region_oracle.py` 从 renders.json 与 answer.jsonl 生成。

**区域权重** — 干净图归因热图按面积投到每个 SoM 分区取均值、题内归一化后的 `{分区号: 权重}`。
由 `aggregate_region_weights.py` 生成。

**探针 / probe** — 在干净原图上问模型一句话、再取归因的解释性提问，如 `P2_target`。

**攻破（口径）** — 每题渲染 5 张图，**5 张里只要有 1 张答错即记攻破**。
区域级另有软口径 `soft_asr = n_wrong / 5`。

## 目录

**渲染根 / attack_renders** — 渲染产物根。路径形态
`attack_renders/<cohort>/<run>/slider_<s>/filter_<f>/seed_<sd>/`；
「干净图清单」无条件层，形如 `attack_renders/<cohort>/<run>/`。
由 `utils/layout.py` 的 `renders_dir()` 派生。

**复评根 / eval** — 装 `answer.jsonl` 的唯一根。所有 victim 的复评答案统一落在
`eval/<victim>/<cohort>/<run>/slider_<s>/filter_<f>/seed_<sd>/` 下（不再按后端分三个根，
路径里也没有攻击方法层）。由 `utils/layout.py` 的 `eval_dir()` 派生。

**扁平产物** — 不带 `slider/filter/seed` 三层的产物目录：
`attention_out/` 下的全部、`attack_plans/` 下的全部，以及三处「干净图清单」
（`attack_renders/c50/clean_attr/`、`attack_renders/c50/clean_eval/`、`attack_renders/ext1/clean_attr/`），
它们只到 cohort/run 两层。
