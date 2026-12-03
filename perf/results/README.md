# 80K 性能评测结果目录说明

每次运行 `perf/scripts/run_e2e_bench.py` 时，建议将输出保存到独立的子目录 `perf/results/<run_name>/`（已加入 `.gitignore`，不直接入库），典型产物包括：

- `c8.json` / `c16.json` / `c32.json` / `c64.json`：各并发档位端到端汇总指标（吞吐、TTFT、严格 Per-Token TPOT、分类明细 `by_kind`、清缓存与 3FS/Pool 水位审计）；
- `c{C}.per_req.jsonl.gz`：逐请求原始时间戳、token 统计与分类记录，用于分位复核与长尾诊断。

对比不同推理引擎或分层缓存配置前，请核对：
1. `usage_coverage_pct == 100.0` 且 `tpot_basis == "per_token_usage_completion_tokens"`；
2. 数据集文件 SHA256 与 `perf/datasets/*/manifest.json` 完全一致；
3. 各档切换清理策略（L1 显存 + L3 3FS 在线清池 / 全三层重置）与缓存池规格（推荐 `HBM + 16 GiB Host RAM + 256 GiB 3FS`）保持一致。
