# 领域词汇表

本项目的核心概念与它们在代码里的名字。新增概念时先在此定义，再写代码。

## 实验对象

**题集 / cohort** — 一次实验用到的一批题。目前隐含在 dataset tag 的前缀里（`typo_base_color*`），
尚未成为一个显式的代码概念。已出现的题集：原 0–49（`c50`）、20 题验证子集（`c20`）、
全量 0–194（`c195`）、扩展轮的 66 题（`ext2`）。

**dataset tag** — 一个数据集标签，形如 `typo_base_color_oracle`、`typo_base_color_s3_wB`。
它写在 renders.json 的 `meta.dataset` 里，并决定复评答案落在哪个目录。
它是「这次实验叫什么」，不是「路径怎么拼」——因此不进 `utils/layout.py` 的常量区。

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

**bucket（产物桶）** — `attack_renders/` 下的第一层目录。历史命名混了三个轴：
轮次（`s0`/`s1`/`s2`/`s3`/`s4`）、题量（`20`/`50`/`195`）、角色（`s1_victim`/`ext_victim`/`s1_clean`）。
现状保留不动（纯重构阶段）；后续重组时它会收敛为「题集」一轴。

**Run（运行身份）** — `utils/layout.py` 里的核心概念：一次渲染或复评的完整身份。
由 `bucket` + `dataset_tag` + 渲染条件三件套构成，是路径函数的唯一入参。
把清一色成组出现的 `slider/filter/seed` 收成一个具名概念，是本次收拢的关键。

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

**复评根 / eval** — 装 `answer.jsonl` 的唯一根。所有 victim 的复评答案统一落在
`eval/<victim>/<dataset>/slider_<s>/filter_<f>/seed_<sd>/` 下（不再按后端分三个根，
路径里也没有攻击方法层）。由 `utils/layout.py` 的 `eval_dir()` 派生。

**扁平产物** — 不带 `slider/filter/seed` 三层的产物目录，共三类：
`attention_out/` 下的全部、`attack_plans/` 下的全部、以及三处「伪造的干净图渲染」
（`attack_renders/s1_clean/`、`attack_renders/s2/typo_base_color_clean/`、
`attack_renders/ext/typo_base_color_extclean/`）。
