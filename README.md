# 智能财报投研助手（FinAgent）

> 面向投研分析师与财务团队的「财务文档 AI 处理 + 智能问答」系统：读取上市公司财报 PDF，自动抽取关键指标、生成带证据引用的中文投研摘要，并对所有数值做规则引擎核验，从机制上降低大模型幻觉。

一句话概括：**表格增强 RAG + LangGraph 证据工作流 + 财务规则确定性计算**，让 AI 回答财务问题"查得准、算得对、可复核"。

---

## 一、核心亮点

| # | 亮点 | 说明 |
|---|------|------|
| 1 | 表格增强 RAG | 财报 PDF 复杂表格经 pdfplumber 转 Markdown 入库；FAISS 语义检索 + BM25 关键词检索混合召回，bge-reranker 二阶段精排（Top-50 → Top-5） |
| 2 | 证据工作流编排 | LangGraph DAG：确定性采集/检索/计算/校验节点 + Agent 分析撰写节点；Judge 失败关闭（fail-closed），不合格最多重写两次后转人工或安全拒答 |
| 3 | 财务规则确定性计算 | 毛利率/净利率/资产负债率/流动比率/ROE 等指标由规则引擎从底稿计算真值，经 Function Calling 注入模型——模型只能采用、不能改写，从机制上防幻觉 |
| 4 | 人机协同 | 报告发布前挂起（interrupt），人工可调整定调方向后恢复（resume），带乐观并发控制（409 冲突） |
| 5 | 敏感数据合规 | 手机号/身份证/银行卡/邮箱等 PII 输出前自动脱敏 + 二次校验；提示注入防护；Prompt 与数据严格隔离（PROMPT_DATA_BOUNDARY） |
| 6 | 可靠性工程 | 统一模型网关（多级故障转移 + 熔断 + 指数退避）、分层 TTL 缓存（防穿透/击穿/雪崩）、幂等、限流、上下文压缩、语义缓存降 TTFT、SSE 流式输出 |
| 7 | 领域微调 | Qwen LoRA（SFT + DPO）、Reranker、Embedding 三项微调，训练脚本与数据在 `training/`，产物在 `models/` |
| 8 | 可观测与部署 | Prometheus + Grafana 指标监控；任务状态机 + 审计事件；Docker Compose 一键部署（API + Celery + Redis + PostgreSQL + Vue3 前端） |

## 二、技术栈

**AI / Agent**：LangGraph、LangChain、Qwen 通义千问（qwen-turbo 路由）、FAISS + BM25、bge-reranker、HuggingFace Transformers、LoRA（PEFT）
**后端**：Python 3.12、FastAPI、SQLAlchemy (async)、Alembic、Celery、Redis、PostgreSQL、PyJWT
**前端**：Vue3 + Vite
**工程**：Docker Compose、Prometheus、Grafana、Ragas（评测）、pytest

## 三、快速开始

### 方式 A：轻量单机（V1 单文件版）

```bash
# 1. 配置环境变量
cp .env.example .env        # 填入 QWEN_API_KEY

# 2. 构建 RAG 知识库（data/ 下财报 PDF → 表格转 Markdown → 向量化）
python build_rag_db.py

# 3. 启动服务（FastAPI，端口 8000，SSE 流式输出）
python main_new.py
```

### 方式 B：完整架构（V2，任务系统 + 多服务）

```bash
docker compose up --build
# 前端 :5173 → API :8000；PostgreSQL / Redis / Celery Worker / 监控一并启动
# 数据库迁移：alembic upgrade head
```

### 评测

```bash
python eval.py                                        # 单公司基础评测（10 条）
python testing/eval_multi_company.py                  # 多公司 × 多指标 × 多口径（18 条规则用例）
```

## 四、目录结构

```
├── app/                    # V2 后端（FastAPI 接入层 + 领域服务）
│   ├── main.py             #   API 入口：REST + SSE、JWT、Prometheus 指标
│   ├── models.py           #   SQLAlchemy 模型（任务/事件/Outbox/证据/记忆）
│   ├── repositories.py     #   仓储层（任务状态机、证据、产物、版本控制）
│   ├── auth.py / security.py  # JWT 认证与安全边界
│   ├── workflow/           #   LangGraph 工作流（graph.py 节点编排、state、runner）
│   ├── services/           #   检索/采集/校验/记忆/任务服务/本地运行时
│   └── workers/            #   Celery 异步任务（四类队列）
├── core/                   # 核心能力层（可复用、可独立测试）
│   ├── model_gateway.py    #   统一模型层：故障转移 + 熔断 + 指数退避
│   ├── cache_layer.py      #   分层 TTL 缓存 + 防穿透/击穿/雪崩
│   ├── advanced_retriever.py / reranker.py   # 混合检索 + 精排
│   ├── financial_rules.py  #   财务规则确定性计算引擎（7 类指标）
│   ├── desensitizer.py     #   PII 脱敏
│   ├── prompt_guard.py     #   提示注入防护
│   ├── rate_limiter.py / idempotency.py / context_compressor.py / user_memory.py
│   └── ...
├── frontend/               # Vue3 工作台（源码在 src/）
├── alembic/                # 数据库迁移脚本
├── data/                   # 演示用财报 PDF（苹果/微软/英伟达，公开数据）
├── evaluation/ + testing/  # 评测集、回归测试、故障注入
├── training/               # Qwen LoRA / Reranker / Embedding 微调
├── models/                 # 微调产物（LoRA 适配器、loss 曲线，权重体积大不随包分发）
├── monitoring/             # Prometheus / Grafana 配置
├── scripts/                # 运维脚本（数据摄入等）
├── docs/                   # 产品说明、架构、评测报告、面试指南
├── main_new.py             # V1 工程优化版入口（混合检索 + 语义缓存 + SSE + 意图路由）
├── build_rag_db.py         # RAG 建库脚本
└── eval.py                 # 评测脚本
```

## 五、关键设计：为什么"算得对"

大模型本质是生成而非计算。本项目对财务指标采用**规则引擎计算真值 + Function Calling 注入**：

1. 从财报底稿中抽取数字（剥离脚注注释等干扰，见评测报告中的真实 bug 修复）；
2. 规则引擎按公式计算真值：`毛利率 = 毛利 / 营收`、`ROE = 净利润 / 权益` 等；
3. 真值以工具调用结果注入模型，Prompt 明确"只能采用、不能改写、证据不足必须拒答"；
4. 输出经 Schema → 规则 → 引用 → Judge 四层校验，任何一层失败即失败关闭。

**评测结果（口径详见 `docs/评测报告.md`）**：给定人工整理底稿时，5 个财报场景 × 7 类指标共 **18 条规则计算回归用例 18/18 通过**；真实 Function Calling 链路 3/3 工具调用触发且数值正确；评测驱动修复 2 个真实缺陷（脚注编号误识别、多公司口径别名不全），准确率从 77.8% 提升至 100%。

## 六、文档索引

| 文档 | 内容 |
|---|---|
| `设计过程与思考.md` | 关键决策记录、演进历程、踩坑与修复、已知边界（面向读者：作品集评审） |
| `架构说明.md` | 系统分层架构、模块职责、核心工作流、可靠性设计（面向读者：技术面试官） |
| `docs/architecture.md` | 架构与可靠性设计（含失败降级矩阵、数据边界） |
| `docs/产品说明.md` | 产品定位、痛点、方案、指标（1 页，面向业务方） |
| `docs/评测报告.md` | 多公司 × 多指标 × 多口径评测报告（含口径更正与简历用法） |
| `docs/implementation_status.md` | 实现状态 |
| `docs/truth_matrix.md` | 事实核验矩阵（哪些结论有证据、哪些是目标） |
| `docs/interview_guide.md` | 面试问答指南 |

## 七、运行环境

- Python 3.10+（建议 3.12），依赖见 `requirements.txt`（torch/transformers 按需安装，Windows 建议 faiss-cpu）
- 需要可用的 Qwen API Key（.env）；离线场景可用 `app/services/local_runtime.py` 本地模型通道
- 完整架构需要 Docker（PostgreSQL + Redis）

---

*本项目为个人学习与求职作品，财报数据来自公开披露文件，仅用于技术演示。*
