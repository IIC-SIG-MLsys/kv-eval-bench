# 80K 长上下文端到端标准评测手册（跨机型 / 跨引擎通用版）

> **定位**：本交付包提供一套**与具体硬件、服务器及推理引擎解耦**的 80K 混合长度端到端推理基准（兼容任意 OpenAI `/v1/chat/completions` 接口），用于公平评估不同机型、推理框架与分层 KV 缓存方案（显存 / Host RAM / 3FS 或共享外部存储）的真实端到端性能。

---

## 一、交付包目录结构

```text
perf/
├── README.md                           # 本评测规范文档
├── datasets/
│   ├── e2e-80k-random/                 # 测试集 1：0% 复用纯随机基线（C8/C16/C32/C64 + manifest.json）
│   └── e2e-80k-reuse/                  # 测试集 2：方案 B 6× 均匀穿插阶梯复用（C8/C16/C32/C64 + manifest.json + recorded_turns.jsonl.gz）
├── configs/
│   ├── pool-spill-16g.template.json    # 16 GiB L2 Host RAM + 3FS 分层池通用配置模板
│   └── benchmark-profile-planb-16g.json # 方案 B + 16 GiB RAM / 256 GiB 3FS 推荐评测与缓存参数清单
├── scripts/
│   ├── run_e2e_bench.py                # 通用端到端评测脚本（0 等待因果调度 + 严格 Per-Token TPOT + 清缓存/3FS 钩子）
│   ├── rebuild_planb_reuse.py          # 方案 B（6× 均匀冷热穿插）复用集构建脚本（基于真实录制历史零编造扩展）
│   ├── build_e2e_80k_datasets.py       # 原始数据集构建与录制脚本（供审计或针对其他模型复录）
│   └── build_steady_dataset.py         # 公共工具依赖
└── results/                            # 评测结果归档目录（各次运行子目录默认不进版本库）
```

---

## 二、两套标准冻结测试集说明

两套测试集均基于 **LongBench v2 全部 503 篇真实自然语言与代码仓库文档**构建，在所有并发档位内部保持一致的 **4 档混合长度分布**（均长约 **80K tokens**），以同时考核长文 Prefill 吞吐、KV 分层回读与真实自然 EOS 下的 Decode 表现：

| 输入长度分桶 | 占比 | 目标输入区间（估算 tokens） | 输出上限 `max_tokens` |
| :--- | :---: | :---: | :---: |
| `lt16k` | 5% | 8K – 15.4K | 2048 |
| `16k_32k` | 10% | 16.4K – 32.8K | 2048 |
| `32k_64k` | 15% | 32.8K – 65.5K | 1024 |
| `64k_128k` | 70% | 73.7K – 127.0K | 512 |

> **核心设计原则**：
> 1. **全程端到端、无 Prewarm、无稳态切片**：从第 1 条请求发起到最后 1 条结束，100% 请求计入总耗时、吞吐与分位延迟。
> 2. **无额外冗余冷请求**：在复用集中，每路会话的 `Turn 0` 本身即作为真实冷到达计入端到端统计，不再额外叠加多余单次冷请求。

### 2.1 Suite 1：`e2e-80k-random`（0% 复用纯随机基线）
每条请求均为独立随机长文前缀，用于评估**无前缀复用条件下的纯计算极限与 KV 写入抗压能力**。

| 并发 | 请求数 | 唯一前缀数 | 估算均长 / P50 / P95 | 累计唯一 KV（按 MLA ~7.9 KiB/tok 估算） | 预期缓存层级压力（参考 16G RAM + 256G 3FS） | SHA256（前 12 位） |
| :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **C8** | 64 | 64 | 79.5K / 84.3K / 122.2K | ~38.4 GiB | 突破显存 + 16G RAM → 写入 3FS | `5f3c65b034ea` |
| **C16** | 160 | 160 | 81.1K / 89.9K / 125.0K | ~97.9 GiB | 穿透显存+RAM → 持续溢流至 3FS | `c4a30b4a5610` |
| **C32** | 224 | 224 | 81.7K / 90.2K / 122.0K | ~138.0 GiB | 重度溢流至 3FS | `9252af91a4ed` |
| **C64** | 256 | 256 | 80.4K / 89.5K / 123.5K | ~155.4 GiB | 重度溢流至 3FS | `af6405be7414` |

### 2.2 Suite 2：`e2e-80k-reuse`（方案 B：6× 均匀冷热穿插高复用集，`plan-b-6x-uniform-v2`）
混合三类真实高复用长文业务：**~59% Coding/Agent 多步轨迹 + ~26% 多轮长文档问答 + ~15% 共享知识库 RAG**。所有会话历史 `assistant` 回复均来自真实离线录制（`recorded_turns.jsonl.gz`，100% 干净正文、零编造），超出原始线性深度的后续复用轮次从最高真实录制前缀干净分叉（保证不同引擎与不同硬件回放逐字节完全一致的上下文序列）。

> **方案 B（6× 均匀穿插）核心设计要点**：
> - **固定 6× 复用深度（16.7% 冷请求 / 83.3% 复用请求）**：避免前半程扎堆冷请求拉低整段吞吐，也确保每个唯一前缀有足够多次复用以充分暴露 HBM / Host RAM / 3FS 三层回读性能差异。
> - **全程均匀冷热穿插 + LRU 跨距回访**：仅首波填满当前并发数 `C` 的冷启动槽位，其余冷请求（`Turn 0`）均匀穿插分布于全流前 90% 的各个十分位中；复用轮次按会话年龄轮转调度，使超出 16 GiB RAM 80% 溢流水位（`12.8 GiB`）的前缀自然溢流至 3FS 并在后续轮次触发真实 3FS 回读。
> - **紧凑前缀阶梯精准匹配 `16 GiB RAM + 256 GiB 3FS`**：按 MLA+SWA 混合架构在分布式外部池实测持久化密度（~4.4–4.5 KiB/tok，约 `0.32–0.35 GiB`/条 80K 前缀）校准，`C8` 完整驻留显存+RAM，`C16 / C32 / C64` 三档均稳定穿透 16 GiB RAM 进入 3FS。

| 并发 | 总请求数 | 唯一前缀数（复用倍率） | 估算均长 / P50 / P95 | 外部池实测 KV / 名义 MLA KV | 全程 / 复用轮理论命中率 | 业务条数（Agent / 多轮 / RAG） | 预期层级穿透行为（16G RAM + 256G 3FS） | SHA256（前 12 位） |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **C8** | 192 | 32 (6×) | 82.2K / 85.3K / 124.7K | **~10.4 GiB** / ~18.4 GiB | 82.4% / **97.7%** | 120 / 48 / 24 | 完整驻留 HBM + 16G RAM（0 3FS 溢流），考核 L1/L2 极速命中 | `2e1cd67c7747` |
| **C16** | 384 | 64 (6×) | 82.7K / 85.3K / 125.3K | **~21.0 GiB** / ~37.3 GiB | 82.6% / **98.0%** | 216 / 114 / 54 | 突破 16G RAM 水位（12.8G）→ 稳定溢流并回读 3FS | `8c5a43764c71` |
| **C32** | 600 | 100 (6×) | 80.9K / 86.4K / 125.5K | **~32.5 GiB** / ~57.7 GiB | 82.7% / **98.4%** | 348 / 156 / 96 | 深度穿透 16G RAM → 中重度 3FS 溢流与并发回读 | `3e533fb515b7` |
| **C64** | 840 | 140 (6×) | 81.5K / 88.0K / 125.5K | **~46.0 GiB** / ~81.7 GiB | 82.8% / **98.6%** | 498 / 216 / 126 | 重度 3FS 溢流 + 高并发 P/D 调度抗压 | `d0931598d1ac` |

> **跨模型/跨硬件说明**：
> - 上表同时给出 **外部池实测持久化 KV 体积**（按 MLA FULL + SWA 尾部实测 ~4.4–4.5 KiB/tok 估算）与 **名义 MLA KV 体积**（~7.9 KiB/tok）；在 GQA 或不同量化精度（FP16 / FP8 / INT8）模型上，实际单 token KV 字节数会等比例变化，可按实测 KV 体积对应调整缓存池档位，但应**保持所有对比方案使用同一份冻结 `.jsonl.gz`**。
> - 约 92.6% 会话真实长度 `≤ 128K` tokens，少量高密度结构化文本略超 `128K`（单条最高 ~317K），建议被测服务上下文窗口配置 `≥ 256K`（或按模型原生支持开启）。
> - 开跑前可核对各文件 SHA256 与对应 `manifest.json` 完全一致，避免数据被意外篡改。

---

## 三、分层缓存池与 3FS 池通用配置规范

为保证不同服务器、不同缓存方案（DistKV / HiCache / Mooncake / LMCache 等）之间的**横向可比性**，推荐按以下三层水位统一配置：

| 缓存层级 | 推荐统一规格 | 配置要点 |
| :--- | :--- | :--- |
| **L1 显存 KV 池（HBM/VRAM）** | **保持硬件满血默认配比**（如 `--mem-fraction-static 0.85`） | 不人为通过 `--max-total-tokens` 阉割显存容量，真实反映硬件显存大小与引擎显存管理优化收益 |
| **L2 主机内存池（Host RAM）** | **统一 `16 GiB`**（`17,179,869,184` 字节） | 引擎客户端的外部池容量声明（如 `DISTKV_POOL_BYTES=17179869184`）必须与内存池服务端 `Capacity / MaxBytes` 完全一致；配合方案 B 前缀阶梯可在 `C8` 完整驻留 RAM、`C16/C32/C64` 三档稳定穿透至 3FS；RAM 共享目录应与 3FS USRBIO 的 `/dev/shm` 隔离 |
| **L3 共享存储池（3FS / 外部存储）** | **统一 `256 GiB`**（`274,877,906,944` 字节） | 容量需大于单档最大工作集以避免容量不足导致非预期淘汰；同一集群建议始终维持单一活跃池文件/目录，避免反复重启堆积多个历史目录占用集群配额 |
| **3FS 客户端读缓冲与溢流并发** | **每 Rank `8 GiB` 按需读缓冲** + **溢流并发 `4`** | 80K 长文高并发 3FS 回读场景必须显式配置 `DISTKV_THREEFS_READ_BUFFER_BYTES=8589934592`（避免默认 `256 MiB` 触发 `3FS read staging refused` 退化为冷算），同时配置 `DISTKV_THREEFS_SPILL_CONCURRENCY=4`、`DISTKV_THREEFS_SYNC_ON_WRITE=1`，Pool 侧配合 `--pending-ttl 10m --copy-hold-budget-bytes 536870912`（参考 `configs/benchmark-profile-planb-16g.json`） |

### DistKV 分层池参考配置示例（`configs/pool-spill-16g.template.json`）
```json
{
  "Pools": [
    {
      "Name": "<POOL_NAME>",
      "Resources": [
        {
          "ID": "ram",
          "Capacity": 17179869184,
          "Memory": { "NUMANode": -1, "Directory": "<LOCAL_RAM_SHM_DIR>" }
        }
      ],
      "Tiers": [
        { "Level": 1, "MaxBytes": 17179869184, "Resources": ["ram"] }
      ]
    }
  ],
  "ThreeFS": {
    "Mountpoint": "<THREEFS_MOUNTPOINT>"
  }
}
```
Controller 启动时通过 `--enable-3fs --3fs-mountpoint <THREEFS_MOUNTPOINT> --3fs-cache-dir <CACHE_SUBDIR> --3fs-capacity 256G` 统一限制 3FS 容量为 `256 GiB`。

---

## 四、档间缓存与 3FS 清理规范

由于 `C8 / C16 / C32 / C64` 复用集的前缀集合呈包含关系（例如 `C8` 的 32 个前缀包含在 `C16` 的 64 个前缀中），**每切换一个并发档位前必须执行清理**，防止上一档残留缓存污染下一档的首轮冷启动与分层穿透结果。

### 4.1 三层清理手段对照

| 层级 | 清理方式 | 说明 |
| :--- | :--- | :--- |
| **L1 显存缓存（原流程）** | 调用推理引擎标准清缓存 HTTP 接口（如 SGLang `POST /flush_cache`、vLLM `POST /reset_prefix_cache`） | 毫秒级清空显存 RadixCache / PrefixCache，无需重启推理进程 |
| **L3 3FS 共享池（在线清池）** | 优先调用缓存控制面在线清 3FS 接口（如 DistKV Controller `POST http://<CTRL_METRICS_ADDR>/admin/threefs/clear`，配合 `GET /admin/threefs/stats` 核验 `used_bytes == 0`） | **不重启任何服务、不更换 epoch、原地复用现有 `pool.bin`**，毫秒级回收全部未 pin 槽位并重置 `HasReadyObjects`；若被测系统无在线清池接口，则需先停控制面并清空对应 3FS 缓存子目录后再拉起 |
| **L2 Host RAM 池** | 视评测严谨度二选一：<br>① **免重启快速连续切档**：只清 L1 显存 + 在线清 L3 3FS，保留推理服务在线，并在结果中记录 RAM 前后水位（`pre / post`）；<br>② **绝对零污染独立档审计**：在换档前重启/重置 RAM 缓存池（并清空本地 shm/state 目录），确保每档启动时 **L1=0、L2=0、L3=0** | 正式对外发布对比报告时，建议确保各对比方采用**完全一致的清理策略**（同为全三层归零，或同为在线清 L1+L3 并记录 L2 水位） |

---

## 五、标准评测执行流程与统一指标口径

### 5.1 通用评测流程
1. **服务就绪检查**：确认推理入口 `<API_BASE_URL>`（如 Router 或单机引擎端口）健康检查通过，且 PD 分离场景下 Prefill 与 Decode 节点均已注册上线。
2. **数据集校验**：核对目标 `c{C}.requests.jsonl.gz` 的 SHA256 与 `manifest.json` 一致。
3. **执行清缓存与压测**：使用交付包内通用脚本 `scripts/run_e2e_bench.py`（仅依赖 Python 3 标准库，零第三方依赖，可直接在任意客户机或压测机运行）：

```bash
# 在仓库根目录执行单档通用运行示例（将尖括号占位符替换为实际服务地址与模型名）
python3 -u perf/scripts/run_e2e_bench.py \
  --url http://<API_HOST>:<API_PORT> \
  --model <SERVED_MODEL_NAME> \
  --dataset perf/datasets/e2e-80k-reuse/c16.requests.jsonl.gz \
  --concurrency 16 \
  --flush-urls http://<PREFILL_HOST>:<PORT> http://<DECODE_HOST>:<PORT> \
  --clear-3fs-url http://<CTRL_HOST>:<METRICS_PORT>/admin/threefs/clear \
  --threefs-stats-url http://<CTRL_HOST>:<METRICS_PORT>/admin/threefs/stats \
  --pool-metrics-url http://<POOL_HOST>:<METRICS_PORT>/metrics \
  --out-json perf/results/<run_name>/c16.json \
  --out-per-req perf/results/<run_name>/c16.per_req.jsonl.gz
```

> **参数说明**：
> - `--model`：覆盖数据集内默认模型名，便于直接对接不同服务器上注册的任意 `served_model_name`。
> - `--flush-urls`、`--clear-3fs-url`、`--threefs-stats-url`、`--pool-metrics-url` 均为可选钩子；若某引擎不支持其中某项（例如非 DistKV 方案），省略对应参数或提前通过外部脚本完成清理即可。
> - 连续跑完 `C8 / C16 / C32 / C64` 仅需循环替换 `c{C}.requests.jsonl.gz` 与 `--concurrency {C}`；跑纯随机基线只需将目录替换为 `datasets/e2e-80k-random/`。

### 5.2 强制调度与统计口径（严禁漂移）
1. **0 等待因果流调度**：脚本按冻结数据集顺序维护 `C` 个并发槽持续满载（0ms 人为休眠），同时严格保证同一会话内 `Turn k+1` 仅在 `Turn k` 完成后才被解锁派发，既不丢失因果顺序，又不因等待单条会话而浪费并发槽位。
2. **严格 Per-Token TPOT（禁用 SSE Chunk 计数）**：
   - 所有流式请求强制注入 `stream_options: {"include_usage": true}`；
   - Decode 单 token 延迟严格依据服务端返回的真实 `usage.completion_tokens` 计算，避免投机解码/批量推送导致每 chunk 含多 token 时算错 TPOT：
     $$\text{TPOT (ms/tok)} = \frac{(t_{\text{end}} - t_{\text{first}}) \times 1000}{\max(1,\; \text{usage.completion\_tokens} - 1)}$$
   - 必须核查结果 JSON 中 `usage_coverage_pct == 100.0` 及 `tpot_basis == "per_token_usage_completion_tokens"`，并同步披露 `avg_tokens_per_sse_chunk`。
3. **统一必报指标清单**（全部自动输出至 `c{C}.json`）：
   - **吞吐**：`output_tok_s`（总输出吞吐）、`input_tok_s`（总输入吞吐）、`wall_s`（全程端到端耗时）、`ok / requests`（成功率，须为 100%）
   - **首字与生成时延**：`ttft_p50_s / ttft_p95_s / ttft_mean_s`、`tpot_p50_ms / tpot_p95_ms`、`per_user_tok_s_p50`、`e2e_p50_s / e2e_p95_s`
   - **分层与业务诊断**：`by_kind`（拆分 `cold_t0` vs `agent_reuse / multiturn_reuse / rag_reuse` 的 TTFT 与 TPOT）、`cache_cleanup`（清库与 3FS 归零审计）、`threefs_stats.pre/post` 与 `distkv_pool_metrics.pre/post`。
4. **测试收尾**：全套压测完成后，归档 `c*.json` 与 `c*.per_req.jsonl.gz` 并按需释放集群算力与清理临时存储目录。
