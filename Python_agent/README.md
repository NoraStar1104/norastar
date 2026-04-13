📈 金融投研多 Agent 智能助手 (Financial Research Multi-Agent Assistant)
基于 LangGraph 与大模型构建的工业级金融投研自动化编排系统。通过多 Agent 协同工作、混合检索 RAG 以及人机交互（Human-in-the-loop）机制，将原本需要 2 小时的单份投研报告撰写时间压缩至 10 分钟以内，并配合严格的“事中约束-事后兜底”防幻觉机制，确保金融级的数据严谨性。

✨ 核心特性 (Key Features)
🤖 多 Agent 状态机架构 (LangGraph)

弃用脆弱的单体长 Prompt 和黑盒 AutoGen，采用有向无环图 (DAG) 管理全局状态。

拆分 数据采集、财报分析、报告撰写、事实核查 四个专业 Agent，职责解耦。

内置死循环防范机制，工具调用失败最多重试 3 次，超时自动触发降级策略。

📚 高精度表格 RAG 检索 (Table-Enhanced RAG)

弃用基础 PDF 解析，引入 pdfplumber 进行版面分析，将财报复杂表格转化为大模型高度敏感的 Markdown 格式 进行向量化。

采用 FAISS (语义) + BM25 (关键词) 多阶段混合检索，攻克金融领域专有名词与缩写（如 CAPEX、归母净利润）的漏召难题。

🛡️ 全链路防幻觉机制 (Anti-Hallucination)

事中约束： 财报分析节点强制提取 5 大核心财务指标（JSON 格式），缺项立刻打回重跑。

事后兜底： 引入 Evaluator Node (LLM-as-a-Judge)，交叉比对生成报告与 RAG 原始底稿，识别数据捏造并强制重写。

⏸️ 人机协同干预 (Human-in-the-loop)

借助 LangGraph Checkpointer 实现断点拦截。系统生成底稿后自动挂起，等待人类投研分析师复核修改情绪指标后，再继续生成最终合规报告。

🛠️ 技术栈 (Tech Stack)
编排框架: LangGraph, LangChain

LLM / NLP: 通义千问 (Qwen-Plus), HuggingFace (distilbert-sentiment, bge-small-zh-v1.5)

RAG 向量库: FAISS, rank_bm25

文档解析: pdfplumber (支持高级表格提取)

后端服务: FastAPI, Uvicorn, Redis (缓存加速)

🚀 快速开始 (Getting Started)
1. 环境安装
推荐使用 Python 3.9+。

Bash
# 克隆项目 (示例)
git clone https://github.com/yourusername/fin-agent-assistant.git
cd fin-agent-assistant

# 安装核心依赖
pip install -r requirements.txt
# (主要包含: langchain langgraph fastapi uvicorn pdfplumber faiss-cpu rank_bm25 sentence-transformers)
2. 配置环境变量
本项目默认使用阿里云百炼（通义千问）接口，HuggingFace 模型默认走国内镜像加速。
在 main.py 中或环境变量中设置你的 API Key：

Python
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
QWEN_API_KEY = "sk-xxxxxxxxxxxxxxxxxxx" # 替换为你的真实 Key
3. 构建本地 RAG 知识库
在项目根目录新建 data 文件夹，放入真实的 PDF 财报或研报文件。

Bash
# 运行离线建库脚本 (提取表格 -> Markdown 转换 -> 语义分块 -> 构建 FAISS+BM25)
python build_rag_db.py
运行成功后，根目录下会生成 faiss_index 文件夹。

4. 启动后端服务
Bash
python main.py
服务默认运行在 http://127.0.0.1:8000。

📖 API 接口文档 (API Usage)
为了体验完整的“人机交互”工作流，请按顺序调用以下两个接口：

Step 1: 发起任务并获取分析底稿
POST /start_research

JSON
// Request Body
{
    "ticker": "AAPL",
    "thread_id": "task-001"
}
系统会执行数据抓取与 RAG 检索，并在撰写报告前挂起，返回原始数据底稿供人类分析师复核。

Step 2: 人工干预并生成最终研报
POST /resume_research

JSON
// Request Body
{
    "thread_id": "task-001",
    "human_edited_state": {
        "sentiment_score": {"overall": "Negative (人工强烈看空)"}
    }
}
大模型将吸收人类修改后的状态，并经过 Evaluator 节点防幻觉核查后，返回终版投研报告。

🗺️ 后续迭代规划 (Roadmap)
[ ] 数据库持久化: 将内存型 MemorySaver 升级为 PostgresSaver，保障生产环境断电状态恢复。

[ ] 多模态解析: 接入 DocAMur 或 MinerU，解决图片扫描版 PDF 的财报提取难题。

[ ] Ragas 自动化评估: 引入离线 Benchmark，通过精确测算检索召回率 (Context Recall) 持续优化分块与重排策略。

HTTP/1.1 200 OK
date: Mon, 13 Apr 2026 09:38:13 GMT
server: uvicorn
content-length: 2376
content-type: application/json
Connection: close

{
  "thread_id": "task-001",
  "is_factual": true,
  "evaluator_feedback": "无",
  "report": "【✅ 事实校验通过】\n\n根据您提供的信息，存在**严重数据错配与逻辑矛盾**，无法生成有效投资分析报告。具体问题如下：\n\n---\n\n### ❗ 关键问题识别（违反分析铁律）：\n1. **股票代码 `AAPL` 对应公司为 Apple Inc.（苹果公司），总部在美国；而您提供的“上下文”却是《华为投资控股有限公司2025年年度报告》片段**——华为是未上市的中国民营企业，**无股票代码 AAPL，也不在美股上市**。二者完全无关。\n2. **财务数据字段残缺且来源混杂**：\n   - `current_price: '260.4800'` 是 AAPL 截至某时点的股价（合理）；\n   - 但所附“上下文”中出现的现金支付所得税（7,020）、利息（2,590）等数值**单位不明、年份不明、货币不明（疑似亿元人民币？），且明确标注为“华为”，与 AAPL 零关联**；\n   - 数据源标注为“新浪财经”，但华为不上市，新浪财经不发布其“年度报告”（华为官网发布年报，且2025年报告尚未发布——当前为2024年）。\n\n3. **评估反馈为空**：未提供任何校验意见或修正要求，无法判断是否需响应先前交互。\n\n---\n\n### ✅ 严谨结论（严格遵循您的铁律）：\n> **根据现有数据无法得出关于 AAPL（苹果公司）的任何有效财务分析、风险提示或投资建议。**  \n> 所提供“上下文”与标的公司（AAPL）不匹配，属于无效干扰信息；缺失关键财务数据（如营收、净利润、毛利率、PE、资产负债率、现金流等），无法进行基本面评估。\n\n---\n\n### 📌 后续建议：\n如需对 **AAPL（苹果公司）** 进行专业分析，请提供：\n- 来自权威信源（如Apple Investor Relations、SEC EDGAR、Bloomberg、Reuters）的**最新财报数据**（至少含：近3年收入/净利润/每股收益/毛利率/运营现金流/现金及短期投资余额/长期债务）；\n- 明确时间范围（如“截至2024财年Q2”）；\n- 若需技术面或行业比较，也请说明。\n\n我将严格依据您提供的**真实、匹配、完整**的数据，输出符合金融投研规范的报告。\n\n是否需要我协助查找苹果公司（AAPL）最新公开财报摘要？"
}