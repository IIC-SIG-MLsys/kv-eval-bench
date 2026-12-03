# KV-Eval-Bench（CapBench + 80K 分层 KV 性能评测）

**能力与无损一致性回归（`capbench/`）+ 80K 长上下文端到端性能与分层 KV 缓存基准（`perf/`）**

本仓库面向推理侧优化（量化、并行、前缀缓存、Host RAM / 3FS 分层 KV、PD 分离与调度），提供两套互补的标准评测基准：

- **① 能力与无损性评测（`capbench/`，下文主体）**：固定划分、固定模板、固定判分，回答 *「这套推理配置在通用能力与无损一致性上是否回归」*。
- **② 80K 长上下文端到端性能与分层 KV 评测（[`perf/`](perf/README.md)）**：基于 LongBench v2 全量 503 篇真实文档 + 真实模型录制多轮历史，提供 `e2e-80k-random`（0% 复用纯随机基线）与 `e2e-80k-reuse`（方案 B：6× 均匀冷热穿插高复用集，精准覆盖 `HBM + 16 GiB Host RAM + 256 GiB 3FS` 三层穿透）、0 等待因果压测与严格 Per-Token TPOT 口径，回答 *「分层 KV 缓存与长文推理的真实端到端吞吐、TTFT 与 TPOT 表现如何」*。

---

## 一、能力与无损性评测（CapBench）

**四任务能力评测集 + 无损性对照，判分对齐各数据集官方实现**

固定划分、固定模板、固定判分。回答的问题是：*这套推理配置在通用能力上处于什么水平，改动前后差在哪一项。*

| 任务 | 维度 | 题数 | 官方指标 | 判分 |
|---|---|---:|---|---|
| `ifeval` | 指令遵循 | 541 | prompt-level / instruction-level strict accuracy | 外部（官方校验器） |
| `mmlu_pro` | 知识 | 500 | accuracy（5-shot CoT） | 本地 |
| `longbench_v2` | 长上下文 | 150 | accuracy（0-shot） | 本地 |
| `ruler` | 长上下文检索 | 24 | accuracy，按长度 × 位置看衰减 | 本地（自建） |
| `multi_turn` | 多轮对话 | 42 段 | 逐轮约束全满足；含 2k/8k/32k 历史 | 本地（自建） |

合计 1,257 题（含 42 段多轮对话）。另有一条**不属于准确率**的检查：

| `consistency` | 无损性 | 自选 40 | **逐 token 100% 相同** | 本地对照 |

**想验证什么改动该跑哪一项、通过线在哪：[`docs/能力与测试集映射.md`](docs/能力与测试集映射.md)。**

---

## 关于「官方标准」

三项的官方支持程度不一样，直接说清楚：

| 任务 | 有官方判分代码吗 | 官方口径 | 本仓库怎么对齐 |
|---|---|---|---|
| IFEval | **有**（Python 校验器，24 类约束） | prompt-level / instruction-level，strict / loose | 不重写，`python -m capbench ifeval` 调 `lm_eval` 的官方实现并自动合并指标 |
| MMLU-Pro | **有**（`evaluate_from_apiX.py`） | 5-shot CoT，抽取 `The answer is (X)` | 逐条复刻：模板、示例、解码参数、抽取正则 |
| LongBench v2 | **有**（`pred.py` + `result.py`） | 0-shot，抽取 `The correct answer is (X)` | 逐条复刻：模板原文、t=0.1、抽取正则 |

**三项都有官方判分实现可对齐。** 这是 v2.3 删掉 GPQA Diamond 的直接原因：
它没有官方判分代码，只有论文口径；数据又是 gated，默认只能拿到无四选项的镜像，
绝对分既不可横比也不稳定。评测集里留一项"只能自己解释口径"的任务，对回归没有帮助。

每项的细节、与官方的逐项偏差见 [`docs/tasks/`](docs/tasks/)。

---

## 快速开始

### 1. 取代码与数据

```bash
export HF_ENDPOINT=https://hf-mirror.com     # 国内网络
pip install datasets

python -m capbench list                      # 看五项题数
python -m capbench build --tasks all         # 下载并抽样（约 180 MB）
```

`build` 会写出 `data/*.jsonl`（题）与 `splits/*.json`（固定划分 + sha256），
后者是「同一批题」的凭据，**进版本库**；`data/` 不进。

### 2. 注册模型

`config/models.json`，字段全部可选，不写就沿用任务官方值：

```json
"my-model": {
  "base_url": "http://127.0.0.1:30000",
  "maxlen": 131072,
  "max_tokens": 16384,
  "extra_body": {"chat_template_kwargs": {"thinking": true}}
}
```

也可以不注册，用 `--base-url` 临时跑。

### 3. 生成预测 → 出分

```bash
python -m capbench check  --model my-model          # 数据/模板/端点自检
python pred.py   --model my-model --tasks all       # → pred/my-model.jsonl
python -m capbench ifeval --model my-model          # IFEval 走官方校验器 → results/ifeval-my-model@default.json
python -m capbench consistency --model my-model --mode cold-warm --n 40 --max-tokens 512
python result.py --model my-model --detail          # → result.txt + results/my-model.json
```

两段式对应 LongBench 的 `pred.py` / `result.py`：换统计口径只重跑 `result.py`，不重跑模型。

`pred.py` 只跑本地判分的四项（`ifeval` 标为 `judge: external` 会跳过）；
IFEval 单列一条命令，因为它要外部校验器（`pip install lm-eval`，会连带 torch）。
`result.py` 会把两边合成同一张表。

完整的端到端流程（每步产物、三档跑法、常见踩点）见
[`docs/使用流程.md`](docs/使用流程.md)。

---

## 结果

```
task              n  scored     acc     se  over  err unparsed  官方%   maxlen  maxtok
---------------------------------------------------------------------------------------
mmlu_pro        500     500   62.40   2.17     0    0        0   97.6   262144   16384
longbench_v2    200     158   64.56   3.81    42    0        1   99.4   262144   16384
```

（示例数值取自 2026-11 的 16 卡 PD 分离实跑；`longbench_v2` 那一行是 v2.1 之前的旧划分，
新划分要重跑。列结构才是这一段要说明的东西。）

`ifeval` 那一行由 `python -m capbench ifeval` 单独补齐：`acc` 取 prompt-level strict，
`over` / `unparsed` 恒为 0，`官方%` 记 `-`（它不走抽取规则，走官方校验器）。

| 列 | 含义 |
|---|---|
| `scored` | **有效评分题数**，也就是准确率的分母。`n − scored = over + err` |
| `over` | 超窗跳过（不进分母）。报分数必须同时给这一列和 `maxlen`，否则分母不可知 |
| `maxlen` | 该次运行使用的上下文上限，超窗判定和它直接绑定 |
| `官方%` | 命中官方抽取规则的比例。低于 95% 说明模型没按格式输出，分数与公开榜单不可比 |
| `unparsed` | 完全抽不出答案的题数（按错计） |
| `maxtok` | 实际使用的输出上限。低于官方值时须在报告里注明 |

超窗比例超过 20% 时 `result.py` 会单独打一行告警，提示该分只代表跑通的那一段。

### 跑基线 vs 改后

```bash
python pred.py   --model glm-flash --revision base --tasks all
python pred.py   --model glm-flash --revision fp8  --tasks all   # 同一文件，多版本并存
python -m capbench compare --model glm-flash --baseline-revision base --revision fp8
```

`compare` 按 `item_id` 逐题配对，输出每任务 Δpp、翻转数（对→错 / 错→对）与 McNemar 精确检验 p。
基线默认从**同一个 pred 文件的另一个 revision** 取；跨模型比较用 `--baseline-model`
或 `--baseline-pred`。`report` 也按 revision 过滤，不会把两次运行混成一个分数。

榜单模板在 [`results/leaderboard.csv`](results/leaderboard.csv)。

---

## 判分稳定性

**先说结论**：五项里四项是纯函数判分，同输入必得同分；IFEval 依赖外部校验器，
其中 21% 的题涉及语言检测，已经把它的随机种子钉住。模型自身的采样温度也会影响结果，
所以协议里统一 `temperature=0`。

| 任务 | 判分实现 | 确定性 | 已知抖动来源 |
|---|---|---|---|
| `mmlu_pro` | 正则抽 `The answer is (X)` | 纯函数 | 无（前提是 5-shot 示例齐全，缺示例会直接报错而不是静默变 0-shot） |
| `longbench_v2` | 正则抽 `The correct answer is (X)` | 纯函数 | 无；但**分母随 `maxlen` 变**（超窗跳过），必须连同 `over` / `maxlen` 一起报 |
| `ruler` | 取正文最后一个数字 | 纯函数 | 无；启发式本身有偏差（见下） |
| `multi_turn` | 规则：数字 / 结尾串 / 无大写 / 包含 | 纯函数 | 无 |
| `ifeval` | lm_eval 官方校验器 | 已固定 `langdetect` 种子 | 校验器版本变了口径就变，版本与 yaml 哈希记在侧车里 |

### 稳定性靠三件事兜住

1. **数据可复现**：`splits/*.json` 存 id + `sha256_16`。换机器重建后逐字节比对，
   不一致就是换了题。三项在新机器上实测重建，sha 完全一致。
2. **配置进结果**：`results/{model}.json` 记录 endpoint、`maxlen`、每任务的 `decode`
   与模板名。半年后能回答"这个分数是什么配置跑出来的"。
3. **`compare` 而不是比分数**：两次独立跑的分辨率只有 6–10pp，
   逐题配对（McNemar）才能看住 2–3pp 的差异。

### 已知的判分偏差（不影响确定性，但影响解读）

- **`ruler` 取最后一个数字**：模型若在结尾附注「（7 位）」这类短数字，会被当成答案。
  题面已要求「只回答数字」，实际发生概率低，但出现时是假阴性。
- **`mmlu_pro` 是 500 题子集**：绝对分不能与官方 12k 榜单比，只能同仓库纵向比。
- **`longbench_v2` 超窗跳过而非官方截断**：分母不同，不可与公开榜单横比。
- **`multi_turn` 的 `no_upper` 会误伤缩写**（TCP、JSON）——指令就是「全部小写」，
  模型应当照做，这是有意的严格。

### 自检两分钟

```bash
python -m capbench check --model X           # 数据/模板/示例/端点
python tests/test_scoring.py                 # 判分规则
python tests/test_ruler.py                   # 题结构 + 针位置
python tests/test_multiturn.py               # 多轮规则 + 历史携带
python tests/test_ifeval.py                  # 命令拼装 + 结果解析
python tests/test_consistency.py             # 逐 token 比对
```

---

## 评测协议（跨实现比对前必须对齐）

1. **few-shot**：MMLU-Pro 默认 5-shot（官方）；其余 0-shot。`--prompt-variant 0shot` 会改变这一项。
2. **max_tokens**：思考模型必须调大。LongBench 官方只给 128 token，思考模型会在推理阶段被切断。
3. **thinking 开关**：同一个权重开/关是两套分数，必须显式声明。
4. **chat template**：是否加 system prompt 会影响 IFEval（它有「全大写」「不许逗号」这类约束）。
5. **超窗策略**：本仓库跳过并统计；官方 LongBench 是头尾截断。两者分母不同。
6. **判分归属**：`ifeval` 用官方校验器（经 `lm-eval` 子进程，版本与 yaml 哈希记在结果里），其余用本仓库实现。
7. **revision**：`--revision base` / `--revision fp8` 写进同一个 `pred/{model}.jsonl`，
   `report` 与 `compare` 都按 revision 取数；不声明 revision 就报「默认」那一份。
8. **划分版本**：`splits/*.json` 里的 `sha256_16` 是「同一批题」的凭据。
   v2.1 重建过 `longbench_v2` 划分（`d6748c42…` → `5d4df6a4…`），
   **跨划分的分数不可放进同一张表**。

`results/{model}.json` 会记录 `endpoint / maxlen / 每任务的 decode / 模板名`。

---

## 目录结构

```
capbench/
├─ pred.py                   生成预测 → pred/{model}.jsonl
├─ result.py                 聚合出分 → result.txt + results/{model}.json
├─ prompts/                  模板（官方原文，换模板不用改代码）
│   ├─ mmlu_pro_{header,example,question}.txt   官方 5-shot 三段式
│   ├─ longctx_{0shot,cot,no_context}.txt       官方 0shot / CoT / 无上下文对照
│   └─ instruct_0shot.txt                       IFEval 原样送入
├─ config/models.json        模型注册表
├─ capbench/
│   ├─ tasks.py              三任务的数据源、抽样、官方解码参数
│   ├─ prompts.py            模板装配（选项排版按各自官方习惯）
│   ├─ scoring.py            官方抽取规则 + 归一比对
│   ├─ runner.py             生成循环与汇总
│   ├─ stats.py              标准误、配对检验
│   ├─ client.py             OpenAI 兼容客户端
│   ├─ ifeval.py             IFEval 封装：调 lm_eval、解析结果、并进报表
│   ├─ ruler.py              RULER 式 NIAH 生成（长度 × 位置可控）
│   ├─ consistency.py        逐 token 对照：冷/热、双端点
│   ├─ multiturn.py          多轮对话生成（记忆保持 / 指令持续 / 信息更新）
│   └─ __main__.py           CLI：list / build / check / eval / ifeval / report / compare
├─ splits/                   固定划分（进版本库）：id 列表 + sha256 + 5-shot 示例
├─ docs/能力与测试集映射.md   能力 → 测试集 → 判据（先看这个）
├─ docs/tasks/               五张数据卡（官方口径、抽样、偏差）
├─ tests/test_scoring.py     判分回归测试
├─ tests/test_sampling.py    抽样回归测试（均匀性 / 确定性）
├─ tests/test_ifeval.py      IFEval 封装测试（命令拼装 / 结果解析）
├─ tests/test_ruler.py       RULER 题结构（针位置 / 覆盖 / 判分）
├─ tests/test_consistency.py 逐 token 比对与汇总
├─ tests/test_multiturn.py   多轮：规则判定 / 历史携带
├─ data/                     （不进版本库）构建产物
├─ results/                  能力评测聚合结果 + leaderboard.csv
└─ perf/                     80K 长上下文端到端性能与分层 KV 缓存基准（详见 perf/README.md）
    ├─ README.md             80K 端到端标准评测手册（跨机型 / 跨引擎通用）
    ├─ configs/              16 GiB RAM + 256 GiB 3FS 分层池模板与方案 B 评测参数清单
    ├─ scripts/              run_e2e_bench.py / rebuild_planb_reuse.py / build_e2e_80k_datasets.py
    ├─ datasets/             冻结测试集：e2e-80k-random（纯随机）与 e2e-80k-reuse（方案 B 6× 均匀复用）
    └─ results/              性能压测结果归档目录（各次运行产物不进版本库）
```

---

## 数据来源与许可

| 任务 | 来源 | 许可 |
|---|---|---|
| IFEval | `google/IFEval` | Apache-2.0 |
| MMLU-Pro | `TIGER-Lab/MMLU-Pro` | MIT |
| LongBench v2 | `zai-org/LongBench-v2` | MIT |

本仓库只做抽样、模板与判分实现，**数据版权归各上游**，使用前请遵守各自许可。
各任务的引用见 `CITATION.cff` 与对应数据卡。

---

## 设计取舍

**为什么抽样而不是全量。** 全量 MMLU-Pro 12,032 题在百 token/s 级服务上要跑数小时，
日常回归跑不动。500 题够看住 2–3pp 的差异，也不至于让人放弃跑。

**为什么不重写 IFEval 判分。** 24 类约束的边界条件（字数怎么数、标题算什么格式）
官方实现里有大量细节，重写只会引入 bug 且不可比。宁可多装一个 `lm_eval`。

**为什么删掉 GPQA Diamond。** 三条原因叠加：没有官方判分器（只能按论文实现，
绝对分不可横比）、数据 gated（默认落到无四选项镜像，难度与官方不一致）、
198 题的 SE 有 3.6pp（三项里最差的分辨率）。它占的时间不多但解释成本最高。
删除后 `answers_equal` 那套自由作答归一化也一并移除了，需要时从 `9134025` 取回。

**为什么不静默截断超窗题。** LongBench 官方是头尾各半截断，保证跑得完；本仓库改为
预检跳过并单独统计 `over_ctx`。截断会让超窗题「看起来答完了」，分数里看不出丢了什么。

**为什么抽样宁可重来一遍。** v2.0 的分层蓄水池把 RNG 建在循环里，每个 item 都用同一
seed 新建，`randrange` 退化成 `floor(u·n)`，只覆盖每格前 `per_cell/u` 道题。按格子量：
旧划分选中的题在格子内的相对位置中位数 23%，53% 落在格子前四分之一；修复后中位数 55%，
四分段 27% / 20% / 24% / 30%。这属于「声称随机、实际取头部」——看分数看不出来，只能翻
代码看出来。v2.1 改为每格一个持久 RNG 并重建划分（换了 88 题），旧分数作废。
抽样逻辑现在有回归测试（`tests/test_sampling.py`）。

**为什么不设通过阈值。** 那是使用方的决策。本仓库只保证「同一批题、同一口径」。

---

## 不支持范围

| 缺口 | 说明 |
|---|---|
| 数学 / 代码 | 未收录。需要时接 AIME、LiveCodeBench（判分需外部执行环境） |
| 多模态 | 纯文本，VLM 只能测文本通路 |
| 结构化输出 / JSON | 无 JSON schema 专项，量化后格式崩塌测不到 |
| Agent 多轮工具调用 | 工具选择、参数正确性、状态维护未覆盖 |
| 中文母语评测 | 无 C-Eval / CMMLU 类专项 |
| 性能（吞吐 / 延迟 / 分层 KV） | 已由 [`perf/`](perf/README.md) 模块独立覆盖（80K 随机 + 方案 B 6× 均匀复用 + HBM/RAM/3FS 三层穿透评测），与 `capbench/` 能力评测解耦 |

---

## 版本

| 版本 | 变更 |
|---|---|
| 2.7.0 | 新增 [`perf/`](perf/README.md) 模块：引入 80K 长上下文端到端性能与分层 KV 缓存标准评测套件（`e2e-80k-random` 纯随机基线 + `e2e-80k-reuse` 方案 B 6× 均匀冷热穿插高复用集、`16 GiB RAM + 256 GiB 3FS` 分层配置模板、0 等待因果调度压测与严格 Per-Token TPOT 统计） |
| 2.6.3 | 修 IFEval 端点：lm_eval 的 `local-completions` 原样 POST base_url，必须给 `/v1/completions`（原来拼 `/v1`，首次请求就 404）；新增跑前预检，把真实 HTTP 错误直接抛出来，不再被 `Session is closed` 掩盖；代理提示只在确有代理痕迹时出现 |
| 2.6.2 | 多轮报表把缓存拆成「请求命中率」与「覆盖前缀」两列：前者多轮天然接近 100%，后者才说明缓存真正覆盖了多少 prefill |
| 2.6.1 | LongBench v2 收到 150 题：改为轮转配额（原来对候选池均匀子采样，17 个格子题量从 13 掉到 1）；`build --limit` 只影响 mmlu，LongBench 用独立的 `--lb-limit` |
| 2.6.0 | 多轮重做：加 2k/8k/32k 长度阶梯（填充轮用户侧给正文、助手只回 OK）；persistence 拆 easy/hard 并分报获取率与保持率；补多轮超窗预检与运行时溢出识别（记 skipped 不记 error）；`cached_tokens` 区分「字段缺失」与「命中 0」；`maxlen` 改为记录生成时的实际值 |
| 2.5.1 | 修判分稳定性三处：5-shot 示例缺失时改为报错（原来静默退化成 0-shot，模板名仍写 5shot）；`check` 显示失败原因；IFEval 用 `python -c` 包装固定 `langdetect` 种子（涉及 21% 的题） |
| 2.5.0 | 新增 `multi_turn`：40 段对话，三族（记忆保持 / 指令持续 / 信息更新），逐轮记录 `cached_tokens`；`report` 打印按族的准确率与逐轮缓存命中 |
| 2.4.0 | 新增 `ruler`（RULER 式 NIAH，长度 × 位置可控）与 `consistency`（逐 token 无损性对照）；新增 `docs/能力与测试集映射.md`；修 Windows GBK 控制台下 `⚠` 导致整批中断、`report` 里变量遮蔽 |
| 2.3.0 | 移除 `gpqa_diamond`：无官方判分器、数据 gated、SE 最大（3.6pp）。题目 1439 → 1241，`splits/`、`data/`、模板与数据卡同步删除；自由作答判分路径一并移除 |
| 2.2.2 | IFEval 输出上限只信本轮记录（`--from-results` 不再拿当前配置的 `max_tokens` 顶替）；四项指标缺一项即拒绝合并 |
| 2.2.1 | 修 IFEval 封装三处隐患：版本改从被调用 CLI 的环境取（取不到记 `unknown`）；每轮独立运行目录、题数与指标同源；侧车文件名加 `@revision`，base/fp8 不再互相覆盖 |
| 2.2.0 | 新增 `ifeval` 子命令：封装 `lm_eval` 调用（含 `tokenizer_backend=none`、输出上限、结果合并），IFEval 指标自动进报表并记录校验器版本与 yaml 哈希 |
| 2.1.0 | 修复 LongBench 分层抽样的 RNG 重用（**划分重建，200 题换 88 题**）；`top_logprobs` 5→20；`report` 增 `maxlen` / `maxtok` 列并按 revision 过滤；新增 `compare`；抽样测试独立成 `tests/test_sampling.py` |
| 2.0.0 | 四项任务定型，判分对齐各数据集官方实现（去掉 AIME / LiveCodeBench） |

---

## 引用

```bibtex
@misc{capbench2026,
  title={CapBench: A Regression Benchmark for Inference-Side Optimizations},
  year={2026},
  note={\url{https://github.com/IIC-SIG-MLsys/kv-eval-bench}}
}
```

各任务的原始论文见对应数据卡。
