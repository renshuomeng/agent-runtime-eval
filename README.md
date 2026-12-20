# agent-runtime-eval

做多步 Agent 应用时比较常见的几个工程问题：
- 长任务跑到一半挂了，没有持久化状态只能从头重跑；
- 大模型调工具经常传错字段或乱序操作，容易把状态写脏；
- 改完 Prompt 或检索策略后，单看几个 case 很难判断整体到底是变好还是变差。

这个仓库把这几块拆出来做成了最小可运行实现，方便平时做实验验证和二次复用。

## 模块构成

```text
src/agent_runtime_eval/
├── graph.py          # 轻量 StateGraph + SQLite CheckpointSaver（支持中断恢复和指定步回放）
├── guardrails.py     # Pydantic 参数校验/自动修复 + FSM 资源锁护栏（拦截非法状态转移和死锁顺序）
├── hybrid_rag.py     # BM25 + 向量余弦相似度 + RRF 融合 + 元数据权限过滤 + Hit@K/MRR/NDCG 计算
├── cache_memory.py   # 分域 TTL 查询缓存（精确/近似复用）+ 滑窗 Token 预算裁剪
├── eval_harness.py   # Baseline vs Guarded 配对跑测 + Bootstrap 95% CI 统计报告
├── providers.py      # Mock / OpenAI / Gemini 极简文本接口封装
└── cli.py            # 命令行入口
```

整体数据流：

```mermaid
flowchart LR
    In[任务与工具提案] --> SG[StateGraph]
    SG <--> DB[(SQLite Checkpoint)]
    SG --> Guard[Schema 校验 + FSM 资源锁]
    Guard --> Exec[执行器]
    Exec --> Eval[配对轨迹与 Bootstrap 评测]

    Q[Query + 权限域] --> Cache[分域 TTL 缓存]
    Cache -->|Miss| Filter[元数据过滤]
    Filter --> BM25[BM25]
    Filter --> Dense[向量检索]
    BM25 --> RRF[RRF 融合]
    Dense --> RRF
```

## 快速上手

Python 3.11+ 环境安装后直接跑三个演示命令（默认用本地内置样例数据，不依赖外部 API）：

```bash
pip install -e ".[test]"

# 1. 状态图断点暂停、SQLite 恢复与历史步回放
python -m agent_runtime_eval demo-graph

# 2. 混合检索（含内部文档权限隔离）、Hit@K/MRR/NDCG 计算与缓存命中统计
python -m agent_runtime_eval demo-rag

# 3. 在 examples/tasks.json 上跑 Baseline vs Full-Guarded 对照评测
python -m agent_runtime_eval benchmark --out reports

# 运行全部单测
pytest -v
```

### 对照评测样例输出

在 `examples/tasks.json` 的 16 条任务上（2,000 次配对 Bootstrap 重采样，seed=42），开启 Schema 修复与状态机护栏前后的对比结果（详见运行生成的 `reports/benchmark.md` 和 `reports/benchmark.json`）：

| 指标 | Baseline | Full-Guarded | 变化 | Paired 95% CI |
|---|---:|---:|---:|---:|
| Task completion | 56.25% | 75.00% | +18.75 pp | [0.00, 37.50] pp |
| Tool call accuracy | 25.00% | 75.00% | +50.00 pp | [25.00, 75.00] pp |
| P95 latency | 0.154 ms | 0.191 ms | +0.037 ms | [-0.007, 0.068] ms |

自定义评测参数：

```bash
python -m agent_runtime_eval benchmark --tasks examples/tasks.json --samples 5000 --seed 7 --out reports
```

## 状态恢复用法简例

```python
from agent_runtime_eval.graph import CheckpointSaver

with CheckpointSaver("run.sqlite") as saver:
    app = graph.compile(saver)
    cfg = {"configurable": {"thread_id": "job-1"}}
    app.invoke(initial_state, cfg)   # 首次运行（可在指定节点暂停）
    app.invoke(None, cfg)            # 从断点继续
    app.replay("job-1", step=1)      # 从第 1 步无副作用重放
```

需要接入在线模型时，在环境变量设置 `OPENAI_API_KEY` 或 `GEMINI_API_KEY`，实例化 `providers.py` 里的 `OpenAIProvider` / `GeminiProvider` 即可。

## Docker

```bash
docker build -t agent-runtime-eval .
docker run --rm agent-runtime-eval benchmark
```

License: [MIT](LICENSE)
