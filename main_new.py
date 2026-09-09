# -*- coding: utf-8 -*-
"""
金融投研多 Agent 智能助手 —— 工程优化版
=========================================
在原有 LangGraph 编排基础上，落地以下大厂考察点：

【理论深度】
  - Reranker 二阶段精排（cross-encoder，Top-50 -> Top-5）
  - 语义缓存（向量相似度命中，跳过 LLM 链路，降 TTFT）
【工程深度】
  - 统一模型层 + 多级故障转移 + 熔断 + 指数退避（core/model_gateway.py）
  - 分层 TTL 缓存 + 防穿透/击穿/雪崩（core/cache_layer.py）
  - 异步并行数据采集（asyncio.gather + to_thread）
  - SSE 流式输出（降首 token 延迟）
  - 模型路由（简单任务走小模型 qwen-turbo）
  - 意图分类路由（规则版，可替换为训练模型）
  - 长期记忆（用户画像，仅确认后写入）
【原有保留】
  - LangGraph DAG + Human-in-the-loop + Evaluator 打分重写 + 强制溯源

启动：
  1. 复制 .env.example 为 .env，填入 QWEN_API_KEY
  2. python build_rag_db.py        # 先建库（表格转 Markdown）
  3. python main_new.py            # 启动服务 :8000
"""
import os
import sys
import asyncio
import json
import time
import requests

# ========== 先加载 .env（避免硬编码 API Key） ==========
def _load_env(path: str = ".env"):
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())

_load_env()
if not os.environ.get("QWEN_API_KEY"):
    print("⚠️  未检测到 QWEN_API_KEY。请复制 .env.example 为 .env 并填入你的 Key，"
          "或在系统环境变量中设置。", file=sys.stderr)

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

from typing import TypedDict, List, Dict, Any

from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# ========== 核心工程模块 ==========
from core.model_gateway import get_gateway
from core.cache_layer import get_cache
from core.reranker import get_reranker
from core.user_memory import get_memory
from core.advanced_retriever import AdvancedRetriever
from core import prompts as P
from core.financial_rules import rule_check, FINANCIAL_TOOLS, execute_tool, set_context
from core.desensitizer import desensitize
from core.rate_limiter import RateLimiter, rate_limit_middleware
from core.idempotency import IdempotencyManager
from core.context_compressor import compress_context, priority_prune
from core.prompt_guard import PromptGuard, INJECTION_GUARD_TEXT
from core.metrics import get_metrics

gateway = get_gateway()          # 统一模型层（故障转移/熔断/路由）
memory = get_memory()            # 长期记忆（用户画像）
reranker = get_reranker(top_k=5) # Reranker 精排（懒加载）

# ==========================================
# 嵌入模型 + RAG 向量库
# ==========================================
print("⏳ 正在挂载本地 FAISS 向量数据库...")
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-zh-v1.5",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)
cache = get_cache(embeddings=embeddings)  # 语义缓存需要 embeddings

DB_DIR = "./faiss_index"
docs_in_db = []
try:
    faiss_vectorstore = FAISS.load_local(
        DB_DIR, embeddings, allow_dangerous_deserialization=True
    )
    docs_in_db = list(faiss_vectorstore.docstore._dict.values())
    print(f"✅ 成功加载知识库，共 {len(docs_in_db)} 个 Chunk。")
except Exception as e:
    print(f"⚠️ 加载 FAISS 库失败（请先运行 python build_rag_db.py）：{e}")
    faiss_vectorstore = None

# 多阶段混合检索：放大召回（交给 Reranker 精排），而不是直接截断
faiss_retriever = faiss_vectorstore.as_retriever(search_kwargs={"k": 50}) if faiss_vectorstore else None
bm25_retriever = BM25Retriever.from_documents(docs_in_db) if docs_in_db else None
if bm25_retriever:
    bm25_retriever.k = 20


# 查询改写走统一模型层（不另开 LLM 连接，复用故障转移/熔断/路由）
def _rewrite_query(query: str) -> str:
    try:
        content, _ = gateway.chat_prompt(
            P.get_prompt("rewrite"),
            query, "high", 3)
        return (content or "").strip()
    except Exception:
        return query


# 高级检索器：分级链路（L1 语义缓存 / L2 轻量召回 / L3 全链路+动态降级）
# 查询改写复用统一模型层；缓存由 hybrid_retrieve 外层统一管理
adv_retriever = None
if faiss_vectorstore is not None and bm25_retriever is not None:
    adv_retriever = AdvancedRetriever(
        vector_store=faiss_vectorstore,
        bm25_retriever=bm25_retriever,
        reranker=reranker,
        rewrite_fn=_rewrite_query,
        cache=None,
        faiss_k=50, bm25_k=20, rerank_top_k=5,
        relevance_threshold=0.3,
        light_recall_k=10,
        timeout_threshold=30.0,  # CPU 环境 Reranker 推理较慢；生产 GPU 毫秒级，30s 仍防卡死
        sibling_expand=1,
    )
    print("✅ 高级检索器就绪（分级链路：L1缓存/L2轻量/L3全链路+动态降级）")


def hybrid_retrieve(query: str, top_k: int = 5, complexity: str = "auto") -> list:
    """
    两阶段检索：FAISS+BM25 混合召回 -> 合并去重 -> Reranker 精排。
    接入 AdvancedRetriever 分级链路：
      - complexity="auto"  : 按问题复杂度自动选 L2（轻量，快）或 L3（全链路，准）
      - complexity="complex": 强制全链路（查询改写+混合召回+父子拼接+Reranker+阈值过滤）
    精排结果按 query 缓存 1h。
    """
    cached = cache.get(f"retrieve:{query[:20]}")
    if cached is not None:
        return cached

    if adv_retriever is not None:
        docs, meta = adv_retriever.retrieve(query, complexity=complexity)
        if meta.get("tier"):
            print(f"   [检索链路 {meta.get('tier')}] 复杂度={meta.get('complexity')} "
                  f"耗时={meta.get('latency_ms')}ms 降级={meta.get('degraded', False)}")
        ranked = docs[:top_k]
    else:
        # 回退：传统混合检索 + Reranker
        docs_bm25 = bm25_retriever.invoke(query) if bm25_retriever else []
        docs_faiss = faiss_retriever.invoke(query) if faiss_retriever else []
        seen, merged = set(), []
        for doc in docs_bm25 + docs_faiss:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                merged.append(doc)
        if not merged:
            return []
        ranked, _ = reranker.rerank(query, merged, top_k=top_k)

    if ranked:
        cache.set(f"retrieve:{query[:20]}", ranked, ttl=3600)
    return ranked


def format_context(docs: list) -> str:
    """
    把检索结果拼成带来源/页码的上下文（强制溯源基础）。
    带相关性分数时按分数降序排列，把最相关证据放最前。
    """
    parts = []
    ordered = docs
    if docs and getattr(docs[0], "metadata", {}) and "score" in docs[0].metadata:
        ordered = sorted(docs, key=lambda d: d.metadata.get("score", 0), reverse=True)
    for doc in ordered:
        source = doc.metadata.get("source", "未知文件")
        page = doc.metadata.get("page", "未知页码")
        score = doc.metadata.get("score")
        score_tag = f"（相关性 {float(score):.2f}）" if score is not None else ""
        parts.append(f"【来源: 《{source}》 第 {page} 页】{score_tag}\n{doc.page_content}")
    return "\n---\n".join(parts) if parts else "无上下文"


def build_three_layer_context(state: dict, docs: list, max_chars: int = 6000) -> str:
    """
    上下文三层结构（面试点：上下文如何构建 / 来源优先级）：
      全局任务上下文（用户原始需求 + 目标 + 人工定调）
      + 节点专属上下文（检索证据，带来源+相关性）
      + 历史执行结果（已验证指标 / 裁判反馈）
    超窗时按优先级裁剪（用户需求 > 结构化指标 > 溯源片段），长段结构化压缩。
    """
    global_layer = (
        f"用户原始需求: {state.get('query', '') or state.get('ticker', '')}\n"
        f"目标股票: {state.get('ticker', '')}\n"
        f"人工定调: {state.get('sentiment_score', {}).get('overall', 'Neutral')}"
    )
    evidence_layer = format_context(docs)
    history_parts = []
    ind = state.get("financial_indicators")
    if ind:
        history_parts.append("已验证财务指标: " + json.dumps(ind, ensure_ascii=False)[:800])
    if state.get("eval_feedback"):
        history_parts.append("裁判反馈: " + state["eval_feedback"][:300])
    history_layer = "\n".join(history_parts)
    sections = [
        {"kind": "user_requirement", "text": global_layer},
        {"kind": "trace_source", "text": evidence_layer},
        {"kind": "structured_indicators", "text": history_layer or "（暂无历史执行结果）"},
    ]
    return compress_context(sections, max_chars=max_chars)


# ==========================================
# 状态定义
# ==========================================
class ResearchState(TypedDict):
    ticker: str
    user_id: str
    query: str
    intent: str
    market_data: dict
    retrieved_context: str
    financial_indicators: dict
    tool_retry_count: int
    final_report: str
    revision_count: int
    is_factual: bool
    eval_feedback: str
    eval_score: int
    user_instruction: str
    news: list
    sentiment_score: dict


# ==========================================
# 数据采集 Agent（异步并行 + 行情缓存）
# ==========================================
def _fetch_quote_sync(ticker: str) -> dict:
    """新浪行情（同步实现，由 to_thread 包装实现并发）"""
    sina_symbol = f"gb_{ticker.lower()}"
    url = f"http://hq.sinajs.cn/list={sina_symbol}"
    headers = {"Referer": "https://finance.sina.com.cn/"}
    market_data = {"current_price": "N/A", "data_source": "新浪财经", "company_name": ticker}
    try:
        resp = requests.get(url, headers=headers, timeout=5)
        txt = resp.text
        if '="' in txt:
            data = txt.split('="')[1].split('";')[0].split(',')
            if len(data) > 1:
                market_data["company_name"] = data[0]
                market_data["current_price"] = data[1]
    except Exception as e:
        print(f"⚠️ 行情采集失败（走降级）: {e}")
    return market_data


def _fetch_news_sync(ticker: str) -> list:
    """新闻采集（真实源，失败自动降级为空列表）"""
    news = []
    url = f"https://search-api-web.eastmoney.com/search/jsonp?cb=&param=%7B%22uid%22%3A%22%22%2C%22keyword%22%3A%22{ticker}%22%2C%22type%22%3A%5B%22cmsArticleWebOld%22%5D%2C%22client%22%3A%22web%22%2C%22clientType%22%3A%22web%22%2C%22clientVersion%22%3A%22curr%22%2C%22param%22%3A%7B%22cmsArticleWebOld%22%3A%7B%22searchScope%22%3A%22default%22%2C%22sort%22%3A%22default%22%2C%22pageIndex%22%3A1%2C%22pageSize%22%3A3%2C%22preTag%22%3A%22%22%2C%22postTag%22%3A%22%22%7D%7D%7D"
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=5)
        # 东财接口可能返回 jsonp 包装，粗略解析标题
        txt = resp.text
        import re
        titles = re.findall(r'"title":"(.*?)"', txt)
        news = [t.encode('utf-8').decode('unicode_escape', errors='ignore')
                if '\\u' in t else t for t in titles[:3]]
    except Exception:
        news = []
    return news


async def data_collection_node(state: ResearchState) -> ResearchState:
    ticker = state["ticker"]
    # 行情走分层缓存（30s TTL），命中则不请求
    market_data = cache.get_quote(ticker)
    if market_data is None:
        market_data = await asyncio.to_thread(_fetch_quote_sync, ticker)
        cache.set_quote(ticker, market_data)

    # 新闻多源并行采集（asyncio.gather + to_thread）
    tasks = [
        asyncio.to_thread(_fetch_news_sync, ticker),
        asyncio.to_thread(_fetch_news_sync, f"{ticker} 财报"),
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    news = []
    for r in results:
        if isinstance(r, list):
            news.extend(r)
    if not news:
        news = []  # 降级：不伪造新闻，宁缺毋滥（可对外说明新闻源暂不可用）

    return {
        "market_data": market_data,
        "news": news,
        "revision_count": 0,
        "is_factual": False,
        "sentiment_score": {"overall": "Neutral"},
        "tool_retry_count": 0,
    }


# ==========================================
# 财报分析 Agent（两阶段检索 + Reranker 精排 + 强制溯源）
# ==========================================
async def analysis_node(state: ResearchState) -> ResearchState:
    ticker = state["ticker"]
    retry_count = state.get("tool_retry_count", 0)

    # 公司实体由请求提供；禁止把 Apple 固定拼进其他公司的检索查询。
    enhanced_query = f"{ticker} 营业收入 revenue net sales 净利润 net income 毛利 gross margin 资产负债 assets liabilities 现金流 cash flows"
    # 研报场景保精度：强制 L3 全链路（查询改写+并行混合召回+父子拼接+Reranker+阈值过滤）
    docs = hybrid_retrieve(enhanced_query, top_k=5, complexity="complex")
    context = build_three_layer_context(state, docs)

    # 【财务规则确定性校验】命中可计算指标时，把"强制事实"注入上下文，
    # LLM 只能采用规则引擎从底稿算出的真值，从机制上防幻觉（岗位JD第4条）
    rule_result = rule_check(state.get("query", "") or ticker, context)
    context = rule_result["enhanced_context"]
    if rule_result["matched"]:
        print(f"📐 财务规则引擎命中指标: {rule_result['matched']}")

    prompt = ChatPromptTemplate.from_messages([
        ("system", P.get_prompt("analysis")),
        ("user", "上下文: {context}")
    ])

    # 精确任务走 prefer="high"（模型路由：精确任务强制大模型）
    try:
        messages = prompt.format_messages(context=context)
        content, model = await asyncio.to_thread(
            gateway.chat, messages, "high", 3, {"type": "json_object"}
        )
        indicators = json.loads(content)
        print(f"✅ 指标提取成功（模型: {model}）")
        return {
            "financial_indicators": indicators,
            "retrieved_context": context,
            "tool_retry_count": 0,
        }
    except Exception as e:
        print(f"❌ 指标提取失败: {e}")
        next_retry = retry_count + 1
        if next_retry >= 3:
            print("🚨 达到最大重试上限，触发降级策略！")
            return {
                "financial_indicators": {"error": "提取失败，达到重试上限"},
                "retrieved_context": context,
                "tool_retry_count": next_retry,
            }
        return {
            "tool_retry_count": next_retry,
            "retrieved_context": context,
        }


# ==========================================
# 报告撰写 Agent（注入长期记忆 + 人工定调 + 强制溯源）
# ==========================================
async def report_generation_node(state: ResearchState) -> ResearchState:
    # L4 记忆检索：带出该用户的长期偏好（如报告风格），注入 system
    user_memo = memory.retrieve(state.get("user_id", "default")) if state.get("user_id") else ""

    prompt = ChatPromptTemplate.from_messages([
        ("system", P.get_prompt("report")),
        ("user", """
股票: {ticker}
人工定调: {sentiment}
财务指标: {indicators}
人类精修指令: {user_instruction}
评估反馈: {feedback}
上下文: {context}
""")
    ])

    messages = prompt.format_messages(
        user_memo=user_memo or "（无）",
        ticker=state["ticker"],
        sentiment=state.get("sentiment_score", {}).get("overall", "Neutral"),
        indicators=json.dumps(state.get("financial_indicators", {}), ensure_ascii=False),
        user_instruction=state.get("user_instruction", "无"),
        feedback=state.get("eval_feedback", "无"),
        context=state["retrieved_context"],
    )
    print("✍️ 正在撰写/重写报告...")
    content, model = await asyncio.to_thread(gateway.chat, messages, "auto", 3)

    # 【敏感数据脱敏】输出前二次防护（岗位JD第4条：财务敏感数据隐私保护与脱敏）
    safe_content, ds_report = desensitize(content)
    if ds_report["remaining"]:
        print(f"⚠️ 脱敏后仍有 {len(ds_report['remaining'])} 处敏感残留，已保留原文供人工复核")
    elif ds_report["replaced"]:
        print(f"🔒 敏感数据脱敏完成：共替换 {ds_report['replaced']} 处 {ds_report['detail']}")

    # 生成后清空指令，防止死循环
    return {"final_report": safe_content, "user_instruction": ""}


# ==========================================
# 事实核查 Agent（LLM-as-a-Judge，打分重写循环）
# ==========================================
async def evaluation_node(state: ResearchState) -> ResearchState:
    print("🔍 正在进行事实一致性深度校验 (评分制)...")
    eval_prompt = ChatPromptTemplate.from_messages([
        ("system", P.get_prompt("evaluator")),
        ("user", "原始事实数据:\n行情:{market_data}\n上下文:{context}\n\n生成的报告:\n{report}")
    ])

    messages = eval_prompt.format_messages(
        market_data=state["market_data"],
        context=state["retrieved_context"],
        report=state["final_report"],
    )
    try:
        content, _ = await asyncio.to_thread(gateway.chat, messages, "high", 3, {"type": "json_object"})
        result_text = content.strip().replace("```json", "").replace("```", "")
        eval_result = json.loads(result_text)
    except Exception as e:
        # 失败关闭：Judge 异常不得等价于“事实校验通过”。
        eval_result = {"score": 0, "feedback": f"校验器异常，禁止自动发布并转人工复核: {e}"}

    score = eval_result.get("score", 0)
    feedback = eval_result.get("feedback", "无")
    is_factual = score >= 80
    print(f"{'✅ 校验通过' if is_factual else '❌ 质量不达标，打回'}：得分 {score}/100。{feedback}")

    return {
        "is_factual": is_factual,
        "eval_score": score,
        "eval_feedback": feedback,
        "revision_count": state.get("revision_count", 0) + 1,
    }


def route_evaluation(state: ResearchState) -> str:
    if state.get("eval_score", 0) >= 80:
        return "end"
    elif state["revision_count"] >= 2:
        print("⚠️ 已达最大重试次数：仅保留未验证草稿，禁止作为终稿发布。")
        return "end"
    else:
        print("🔄 分数低于 80，触发报告重写循环！")
        return "rewrite"


# ==========================================
# 编排 LangGraph 工作流
# ==========================================
workflow = StateGraph(ResearchState)
workflow.add_node("data_collector", data_collection_node)
workflow.add_node("analyzer", analysis_node)
workflow.add_node("report_generator", report_generation_node)
workflow.add_node("evaluator", evaluation_node)
workflow.set_entry_point("data_collector")
workflow.add_edge("data_collector", "analyzer")
workflow.add_edge("analyzer", "report_generator")
workflow.add_edge("report_generator", "evaluator")
workflow.add_conditional_edges(
    "evaluator", route_evaluation, {"end": END, "rewrite": "report_generator"}
)

app_graph = workflow.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["report_generator"]  # Human-in-the-loop：生成报告前挂起
)


# ==========================================
# 意图分类路由（规则版，可替换为训练模型）
# ==========================================
INTENT_RULES: List[tuple] = [
    (["股价", "行情", "多少钱", "price", "盘前", "今日涨"], "quick_quote"),
    (["财报", "指标", "营收", "净利润", "毛利率", "研报", "报告", "分析", "review"], "research"),
]
UNKNOWN_INTENT = "research"


def route_intent(query: str) -> str:
    q = query.lower()
    for keywords, intent in INTENT_RULES:
        if any(k.lower() in q for k in keywords):
            return intent
    return UNKNOWN_INTENT


# ==========================================
# FastAPI 服务
# ==========================================
app = FastAPI(title="投研多 Agent 助手 (工程优化版：Reranker+缓存+故障转移+SSE+限流+幂等+上下文治理)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# 令牌桶限流：按 IP 分桶，容量 60（突发）、每秒补充 10（稳定 10 QPS），超限 429
_rate_limiter = RateLimiter(capacity=60, refill_rate=10)
app.middleware("http")(rate_limit_middleware(_rate_limiter, header="X-Real-IP", default_key="anonymous"))
# 幂等层：同一请求指纹重复调用不重复执行副作用（写操作防重）
_idem_mgr = IdempotencyManager(ttl=3600)
# Prompt 注入防护 + 全链路监控埋点
_guard = PromptGuard()
_metrics = get_metrics()


class StartRequest(BaseModel):
    ticker: str
    thread_id: str
    user_id: str = "default"
    query: str = ""


class ResumeRequest(BaseModel):
    thread_id: str
    human_edited_state: Dict[str, Any]


class RefineRequest(BaseModel):
    thread_id: str
    instruction: str


class QuickQueryRequest(BaseModel):
    query: str


# ---- 完整研报工作流（Human-in-the-loop） ----
@app.post("/start_research")
async def start_research(req: StartRequest):
    config = {"configurable": {"thread_id": req.thread_id}}
    initial_state = {
        "ticker": req.ticker,
        "user_id": req.user_id,
        "query": req.query,
        "intent": route_intent(req.query or req.ticker),
        "market_data": {},
        "news": [],
        "sentiment_score": {},
        "retrieved_context": "",
        "final_report": "",
        "financial_indicators": {},
        "tool_retry_count": 0,
        "revision_count": 0,
        "is_factual": False,
        "eval_feedback": "",
        "user_instruction": "",
    }
    await app_graph.ainvoke(initial_state, config)
    current = (await app_graph.aget_state(config)).values
    return {
        "message": "数据采集与 RAG 检索已完成，等待人工复核。",
        "thread_id": req.thread_id,
        "intent": current.get("intent"),
        "current_data": {
            "market_data": current.get("market_data"),
            "sentiment_score": current.get("sentiment_score"),
            "financial_indicators": current.get("financial_indicators"),
            "retrieved_context": current.get("retrieved_context"),
        },
    }


@app.post("/resume_research")
async def resume_research(req: ResumeRequest):
    config = {"configurable": {"thread_id": req.thread_id}}
    await app_graph.aupdate_state(config, req.human_edited_state, as_node="analyzer")
    print("✅ 已接收人工定调数据，准备生成报告...")
    final_state = await app_graph.ainvoke(None, config)
    return format_report_response(req.thread_id, final_state)


@app.post("/refine_report")
async def refine_report(req: RefineRequest):
    config = {"configurable": {"thread_id": req.thread_id}}
    await app_graph.aupdate_state(
        config,
        {"user_instruction": req.instruction, "is_factual": False, "revision_count": 0},
        as_node="evaluator",
    )
    print(f"💬 接收到精修指令: {req.instruction}，正在重写...")
    final_state = await app_graph.ainvoke(None, config)
    return format_report_response(req.thread_id, final_state)


# ---- SSE 流式输出（降 TTFT） ----
@app.post("/stream_research")
async def stream_research(req: StartRequest):
    """流式生成报告：首 token 秒级到达，逐块推送。"""
    async def event_gen():
        yield "【DRAFT / 未验证】旧版兼容接口仅输出草稿；请使用 /v1/research-tasks 获取经验证终稿。\n\n"
        # 先并行完成采集+分析（复用图，但报告阶段改为流式）
        config = {"configurable": {"thread_id": req.thread_id + "_s"}}
        initial_state = {
            "ticker": req.ticker, "user_id": req.user_id, "query": req.query,
            "intent": route_intent(req.query or req.ticker),
            "market_data": {}, "news": [], "sentiment_score": {},
            "retrieved_context": "", "final_report": "",
            "financial_indicators": {}, "tool_retry_count": 0,
            "revision_count": 0, "is_factual": False, "eval_feedback": "",
            "user_instruction": "",
        }
        # 采集 + 分析（到 report 前挂起）
        await app_graph.ainvoke(initial_state, config)
        st = (await app_graph.aget_state(config)).values

        # 报告阶段：手工流式（复用系统提示词，逐块 yield）
        sys_msg = P.get_prompt("report_stream")
        user_msg = (f"股票: {req.ticker}\n人工定调: {st.get('sentiment_score', {}).get('overall','Neutral')}\n"
                    f"财务指标: {json.dumps(st.get('financial_indicators', {}), ensure_ascii=False)}\n"
                    f"上下文: {st.get('retrieved_context')}")
        messages = [{"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg}]
        for chunk in gateway.chat_stream(messages, prefer="auto"):
            yield chunk
        yield "\n\n【草稿生成完成；尚未通过发布门】"

    return StreamingResponse(event_gen(), media_type="text/plain; charset=utf-8")


# ---- 快速问答（意图路由 + 语义缓存 + 小模型，降 TTFT 演示） ----
@app.post("/quick_query")
async def quick_query(req: QuickQueryRequest):
    q = req.query
    _t0 = time.time()
    # Prompt 注入防护：输入检测，命中特征直接拦截
    _g = _guard.scan(q)
    if _g["flagged"]:
        _metrics.record_failure("prompt_injection",
                                {"endpoint": "quick_query", "reason": _g["reason"]})
        return {"intent": "blocked", "answer": "检测到疑似注入内容，已拦截。",
                "from_cache": False, "flagged": True}

    intent = route_intent(q)

    # 语义缓存：相似问题直接命中，跳过 LLM
    cached = cache.semantic_lookup(q)
    if cached is not None:
        _metrics.record(endpoint="/quick_query", tier="L1_cache",
                        latency_ms=int((time.time() - _t0) * 1000),
                        cache_hit=True, status="ok")
        return {"intent": intent, "answer": cached, "from_cache": True}

    # 意图路由：简单行情问题走小模型快速链路
    prefer = "fast" if intent == "quick_quote" else "high"
    system = INJECTION_GUARD_TEXT + "\n" + P.get_prompt("quick_qa")
    content, model = await asyncio.to_thread(gateway.chat_prompt, system, q, prefer, 3)

    # 写回语义缓存（供下次秒回）
    cache.semantic_store(q, content)
    _metrics.record(endpoint="/quick_query", tier="L2_light",
                    latency_ms=int((time.time() - _t0) * 1000),
                    cache_hit=False, model=model, status="ok")
    return {"intent": intent, "answer": content, "from_cache": False, "model": model}


# ---- 财务规则问答（Function Calling 演示端点） ----
class RuleQueryRequest(BaseModel):
    query: str
    top_k: int = 5


@app.post("/rule_query")
async def rule_query(req: RuleQueryRequest):
    """
    财务规则问答：RAG 检索底稿 -> Function Calling 让 LLM 主动调用
    compute_financial_metric 确定性计算指标 -> 输出前脱敏。
    对应岗位JD第4条：复杂财务规则与大模型推理的融合 + 敏感数据脱敏。
    """
    q = req.query
    _t0 = time.time()
    # Prompt 注入防护：输入检测
    _g = _guard.scan(q)
    if _g["flagged"]:
        _metrics.record_failure("prompt_injection",
                                {"endpoint": "rule_query", "reason": _g["reason"]})
        return {"query": q, "answer": "检测到疑似注入内容，已拦截。", "flagged": True}
    docs = hybrid_retrieve(q, top_k=req.top_k, complexity="complex")
    context = format_context(docs)
    set_context(context)

    # 预检兜底：命中可计算指标则准备好"强制事实"（即便模型不调用工具也能保证正确）
    pre = rule_check(q, context)

    # 走 Function Calling：user 消息只给原始底稿，让模型主动申请计算
    messages = [
        {"role": "system", "content": (
            INJECTION_GUARD_TEXT + "\n你是财务指标计算助手。当用户询问财务指标（毛利率/净利率/资产负债率/流动比率/"
            "ROE/营业收入/净利润）时，必须调用 compute_financial_metric 工具获取精确数值，"
            "不得自行心算。给出答案时附带数值与来源。")},
        {"role": "user", "content": f"问题：{q}\n\n底稿：\n{context[:6000]}"},
    ]
    answer, model = await asyncio.to_thread(
        gateway.chat_with_tools, messages, FINANCIAL_TOOLS,
        "high", 2, 4, execute_tool
    )
    if answer is None:
        # 模型不支持工具调用 -> 降级：注入确定性校验事实后普通问答
        fallback_msg = f"请基于以下底稿回答：{q}\n\n{pre['enhanced_context'][:6000]}"
        answer, model = await asyncio.to_thread(
            gateway.chat_prompt, P.get_prompt("quick_qa"), fallback_msg, "high", 3
        )

    safe, rpt = desensitize(answer)
    _metrics.record(endpoint="/rule_query", tier="L3_full",
                    latency_ms=int((time.time() - _t0) * 1000),
                    model=model, status="ok", rule_matched=len(pre["matched"]),
                    desensitized=rpt["replaced"])
    return {
        "query": q,
        "answer": safe,
        "model": model,
        "rule_matched": pre["matched"],
        "rule_results": pre["results"],
        "desensitized_count": rpt["replaced"],
    }


# ---- 记忆写入（Human 确认后写入长期画像） ----
class MemoryRequest(BaseModel):
    user_id: str
    preference: str
    confirmed: bool = True


@app.post("/memory_add")
async def memory_add(req: MemoryRequest):
    # 幂等：同一 (user_id, preference) 请求指纹重复提交，直接返回首次结果，不重复写入
    idem_key = _idem_mgr.make_key("memory_add", req.dict())

    def do_add():
        memory.add_preference(req.user_id, req.preference, confirmed=req.confirmed)
        return {"status": "ok", "retrieved": memory.retrieve(req.user_id)}

    result, first_time = _idem_mgr.execute_once(idem_key, do_add)
    return {**result, "idempotent_replay": not first_time}


def format_report_response(thread_id, final_state):
    if not final_state["is_factual"]:
        prefix = (f"【⚠️ 风险提示：经 {final_state['revision_count']} 次重写，仍发现疑似幻觉】\n"
                  f"> **🚨 裁判诊断意见：** {final_state['eval_feedback']}\n\n---\n\n")
    else:
        prefix = "【✅ 事实校验通过】\n\n"
    return {
        "thread_id": thread_id,
        "is_factual": final_state["is_factual"],
        "evaluator_feedback": final_state["eval_feedback"],
        "report": prefix + final_state["final_report"],
    }


if __name__ == "__main__":
    # 兼容启动命令；新版任务、持久化、人审和发布门统一由 app.main 提供。
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, log_level="info")
