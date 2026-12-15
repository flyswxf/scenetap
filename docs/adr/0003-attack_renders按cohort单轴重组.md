# ADR-0003：attack_renders/ 按 cohort 单轴重组

- 状态：Accepted（2026-12-15）
- 相关：`utils/layout.py`、`GLOSSARY.md`、`docs/adr/0001-产物路径单一派生模块.md`、`docs/adr/0002-复评根收拢为单一eval.md`
- 代号：C2-A（仅代码侧；搬目录由后续独立任务 C4 执行）

## 背景

ADR-0001 把「路径怎么拼」收拢到了 `utils/layout.py`，但保留了磁盘上 `attack_renders/`
的一级键命名。该一级键把**三个正交的轴**混在了同一层：

- 轮次：`s0` / `s1` / `s2` / `s3` / `s4`
- 题量：`20` / `50` / `195`
- 角色：`s1_victim` / `ext_victim` / `s1_clean`

由此产生的结构性问题：

1. `s2` / `s3` / `s4` 并不是独立 cohort，而是 `c50` 这批题上的不同 planner 臂——
   一级键把「题集」和「轮次」压在同一层，无法按题集扫描。
2. `20` / `50` / `195` 是题量，`ext` / `ext2` 是题集（分组），与轮次混放，命名体系不统一。
3. `eval/` 的二级键沿用 `meta.dataset`（如 `typo_base_color_s1`）。dataset tag 是「这次实验叫什么」，
   不是路径维度；把它当路径层，等于把轮次/题量揉进了目录名。
4. 于是「复评答案落在哪」由 `evaluate_attacks.py` 从 `meta.dataset` 反推，调用方无法显式指定，
   换 tag 就得跟着改路径。

## 决定

1. **`attack_renders/` 一级键收敛为单一 cohort 轴**，二级键是 run 名：
   `attack_renders/<cohort>/<run>/[<cond>/]`，`<cohort> ∈ {c50, c20, c195, ext1, ext2}`，
   `<run>` 是轮次/条件名（`s0_oracle` / `s1_oracle` / `baseline` / `s2_w` / `clean_attr` …）。
   干净图清单无条件层，只到 `<cohort>/<run>`。
2. **`eval/` 同步为** `eval/<victim>/<cohort>/<run>/<cond>/`；`victim` 单独作参数，不再放进 Run。
3. `utils/layout.py` 的 `Run` 字段由 `bucket` / `dataset_tag` **改名为** `cohort` / `run`；
   `renders_dir(run[, cond, override])`、`eval_dir(victim, run[, override])`、
   `answer_file(victim, run[, override])` 按新形态派生。`som_dir()` / `attn_dir()` / `plans_dir()` /
   `tables_dir()` / `logs_dir()` 与 `shell_vars()` 键名保持不变。
4. **`meta.dataset` 降级为纯溯源标签**：判分协议仍读它，但它不再驱动任何路径。
   复评落盘位置改由 `evaluate_attacks.py` 的新参数 `--run-id <cohort>/<run>`（必填）给出；
   `slider/filter/seed` 仍从 renders 的 meta 取。
5. `render_attacks.py` 新增 `--cohort` / `--run`，仅在**未显式给 `--render-dir`** 时用于派生；
   显式 `--render-dir` 的行为完全不变（这是绝大多数调用）。
6. `som_images/` 不动（它是输入，按分割数据集命名，顺序仍是 `slider/seed/filter`）。

## 后果

- `attack_renders/` 与 `eval/` 可分别按 cohort 扫描；`s2` / `s3` / `s4` 归位为 `c50/<run>`。
- 「答案落在哪」由调用方显式给 `--run-id`，不再隐式依赖 dataset tag。
- shell 侧只需把 `$LAYOUT_RENDERS/<旧>/<tag>/…` 换成 `$LAYOUT_RENDERS/<cohort>/<run>/…`，
  把 `$LAYOUT_EVAL/<victim>/<旧 tag>/…` 换成 `$LAYOUT_EVAL/<victim>/<cohort>/<run>/…`。
- 代价：磁盘上现有目录与代码不再一一对应，必须有一次目录搬迁来收口（见「明确不做」）。

## 明确不做（本任务 C2-A）

- **本任务不搬任何产物目录**。`attack_renders/`、`eval/`、`attention_out/` 等一律不动；
  产物文件（`renders.json` / `answer.jsonl` / `oracle_table.json` 等）内容不改。
  搬目录由后续独立任务（C4）执行。
- 不重命名 `attention_out/`、`attack_plans/`、`tables/`、`logs/`（沿用 ADR-0001 的刻意取舍）。
- 不动 Slurm 的 `#SBATCH --output/--error`（它们在前置解析前生效，无法引用 shell 变量）。
- 不改 `plan_attacks_weighted.py --dataset-tag` 写进计划文件的值（那是溯源标签，
  计划文件本轮不动）。
