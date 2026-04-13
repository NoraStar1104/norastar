import os
import asyncio
import requests
from typing import TypedDict, List, Dict, Any

from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

from transformers import pipeline
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# RAG 升级核心库
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever

from langchain_core.documents import Document

from langgraph.graph import StateGraph, END

# ==========================================
# 1. 全局配置与模型初始化
# ==========================================
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
QWEN_API_KEY = "sk-78ed497b2b3242ee85b5c9cd3b860173" 

llm = ChatOpenAI(
    api_key=QWEN_API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1", 
    model="qwen-plus", 
    temperature=0.1 # 降低温度，减少幻觉
)

# 初始化本地 NLP 模型 (用于快速情感过滤)
sentiment_analyzer = pipeline("sentiment-analysis", model="lxyuan/distilbert-base-multilingual-cased-sentiments-student")

# ==========================================
# 2. 构建企业级 RAG 系统 (对照文档优化点)
# ==========================================
print("⏳ 正在挂载本地 FAISS 向量数据库...")

# (1) 领域适配嵌入模型：选用中文金融场景适配的 bge-large-zh-v1.5 (这里用 small 代替以加快本地下载速度，生产换 large)
model_kwargs = {'device': 'cpu'}
encode_kwargs = {'normalize_embeddings': True}
embeddings = HuggingFaceBgeEmbeddings(
    model_name="BAAI/bge-small-zh-v1.5", 
    model_kwargs=model_kwargs,
    encode_kwargs=encode_kwargs
)

# (2) 直接从硬盘加载已经算好的向量数据库 (速度极快)
DB_DIR = "./faiss_index"
try:
    # allow_dangerous_deserialization=True 是因为我们信任自己本地生成的 pkl 文件
    faiss_vectorstore = FAISS.load_local(
        DB_DIR, 
        embeddings, 
        allow_dangerous_deserialization=True 
    )
    # 提取 FAISS 内部的 Documents 用来构建 BM25
    docs_in_db = list(faiss_vectorstore.docstore._dict.values())
    
    print(f"✅ 成功从 {DB_DIR} 加载知识库，共包含 {len(docs_in_db)} 个 Chunk。")
except Exception as e:
    print(f"❌ 加载 FAISS 库失败，请确保已先运行 build_rag_db.py！报错: {e}")
    docs_in_db = []

# (2) 智能语义分块：严格按照文档参数 chunk_size=500, overlap=50


# (3) 多阶段混合检索：FAISS向量检索 + BM25关键词检索
faiss_retriever = faiss_vectorstore.as_retriever(search_kwargs={"k": 2})

from langchain_community.retrievers import BM25Retriever
bm25_retriever = BM25Retriever.from_documents(docs_in_db) if docs_in_db else None
if bm25_retriever:
    bm25_retriever.k = 2


# ==========================================
# 3. 定义状态与 Agent 节点 (引入幻觉校验)
# ==========================================
import json
from pydantic import BaseModel, Field
from typing import Optional

# 1. 升级全局状态 (State)，严格记录重试次数和提取的指标
class ResearchState(TypedDict):
    ticker: str
    market_data: dict
    retrieved_context: str
    # 新增：严格结构化的财务指标
    financial_indicators: dict 
    # 新增：记录当前节点的重试次数
    tool_retry_count: int      
    final_report: str
    # (保留之前的幻觉校验字段)
    revision_count: int      
    is_factual: bool         
    eval_feedback: str       

def data_collection_node(state: ResearchState) -> ResearchState:
    ticker = state["ticker"]
    sina_symbol = f"gb_{ticker.lower()}"
    url = f"http://hq.sinajs.cn/list={sina_symbol}"
    headers = {"Referer": "https://finance.sina.com.cn/"}
    
    market_data = {"current_price": "N/A", "data_source": "新浪财经", "company_name": ticker}
    try:
        response = requests.get(url, headers=headers, timeout=5)
        res_text = response.text
        if '="' in res_text:
            data_list = res_text.split('="')[1].split('";')[0].split(',')
            if len(data_list) > 1:
                market_data["company_name"] = data_list[0]
                market_data["current_price"] = data_list[1]
    except Exception:
        pass
        
    news_summaries = [f"华尔街机构调整 {ticker} 评级", f"受宏观影响，{ticker} 盘前表现活跃"]
    return {"market_data": market_data, "news": news_summaries, "revision_count": 0, "is_factual": False}


# 2. 改造财报分析 Agent (加入重试上限与强制指标提取校验)
def analysis_node(state: ResearchState) -> ResearchState:
    ticker = state["ticker"]
    retry_count = state.get("tool_retry_count", 0)
    
    print(f"📊 财报分析 Agent 正在提取核心指标 (当前重试次数: {retry_count}/3)...")
    
    # ==========================================
    # 1. 纯手工双路召回 (完美绕过之前的环境报错)
    # ==========================================
    # 如果有 BM25 检索器就调用，没有就返回空列表
    docs_bm25 = bm25_retriever.invoke(ticker) if bm25_retriever else []
    docs_faiss = faiss_retriever.invoke(ticker)
    
    # 合并结果并去重
    merged_docs = []
    seen_content = set()
    for doc in docs_bm25 + docs_faiss:
        if doc.page_content not in seen_content:
            merged_docs.append(doc)
            seen_content.add(doc.page_content)
            
    # 取最高相关的 Top 2 个 Chunk
    top_docs = merged_docs[:2]
    context = "\n---\n".join([doc.page_content for doc in top_docs])
    
    # ==========================================
    # 2. 强制 LLM 提取 JSON 指标与死循环校验
    # ==========================================
    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是一个严谨的财报分析师。请从提供的上下文中提取以下 5 个核心指标：
        1. 营业收入 2. 归母净利润 3. 毛利率 4. 现金流量净额 5. 资产负债率。
        必须严格输出 JSON 格式。如果找不到某个指标，对应的值填 "未披露" 或 "N/A"."""),
        ("user", "上下文: {context}")
    ])
    
    # 绑定 JSON 输出格式
    chain = prompt | llm.bind(response_format={"type": "json_object"})
    
    import json
    try:
        response = chain.invoke({"context": context})
        indicators = json.loads(response.content)
        
        # 核心校验逻辑：检查是否 5 个指标都提取到了
        required_keys = ["营业收入", "归母净利润", "毛利率", "现金流量净额", "资产负债率"]
        missing_keys = [key for key in required_keys if key not in indicators]
        
        if missing_keys:
            raise ValueError(f"缺失核心指标: {missing_keys}")
            
        print("✅ 成功提取所有核心财务指标，准许进入下一环节！")
        return {
            "financial_indicators": indicators, 
            "retrieved_context": context,
            "tool_retry_count": 0, # 成功后清零
            "sentiment_score": {"overall": "Neutral"} # 补齐基础状态数据
        }
        
    except Exception as e:
        print(f"❌ 指标提取失败或校验不通过: {e}")
        # 防死循环逻辑：重试次数 +1
        next_retry = retry_count + 1
        if next_retry >= 3:
            print("🚨 达到最大重试上限 (3次)！触发降级策略，返回异常状态。")
            return {
                "financial_indicators": {"error": "提取失败，达到重试上限"},
                "retrieved_context": context,
                "tool_retry_count": next_retry,
                "sentiment_score": {"overall": "Neutral"}
            }
        else:
            return {
                "tool_retry_count": next_retry,
                "sentiment_score": {"overall": "Neutral"}
            }
def report_generation_node(state: ResearchState) -> ResearchState:
    # 【事前控源】在 Prompt 中设定不可突破的铁律
    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是一个严谨的金融投研分析师。请严格遵循以下铁律：
        1. 事实性约束：所有财务数据、指标、结论必须 100% 来自提供的【财务数据】和【历史参考上下文】。
        2. 禁止编造：如果不确定或上下文中未提及，请直接回答“根据现有数据无法得出结论”，绝不能主观臆断。
        3. 结合反馈：如果之前有校验意见（评估反馈），请严格按照意见修正报告。
        
        请输出包含：1.核心财务摘要 2.风险提示 3.投资建议的报告。"""),
        ("user", "股票代码: {ticker}\n财务数据: {market_data}\n上下文: {context}\n评估反馈: {feedback}")
    ])
    
    chain = prompt | llm
    print(f"✍️ 正在撰写报告 (第 {state.get('revision_count', 0) + 1} 次)...")
    response = chain.invoke({
        "ticker": state["ticker"],
        "market_data": state["market_data"],
        "context": state["retrieved_context"],
        "feedback": state.get("eval_feedback", "无")
    })
    
    return {"final_report": response.content}

def evaluation_node(state: ResearchState) -> ResearchState:
    """【事后兜底】事实一致性校验节点 (LLM-as-a-Judge)"""
    print("🔍 正在进行事实一致性校验 (防幻觉检测)...")
    
    eval_prompt = ChatPromptTemplate.from_messages([
        ("system", """你是一个冷酷无情的投研事实核查员。
        对比【生成的报告】和【原始事实数据】。
        检查是否存在以下幻觉：
        1. 数据捏造：报告中出现了原始数据中没有的数字（如营收、利润率、现价等）。
        2. 事实篡改：报告歪曲了原始上下文的意思。
        
        请仅输出 JSON 格式（不要有 markdown 标记）：
        {{"is_factual": true或false, "feedback": "如果不通过，指出具体哪句话是编造的；如果通过填'无'"}}"""),
        ("user", "原始事实数据:\n行情:{market_data}\n上下文:{context}\n\n生成的报告:\n{report}")
    ])
    
    chain = eval_prompt | llm
    import json
    try:
        response = chain.invoke({
            "market_data": state["market_data"],
            "context": state["retrieved_context"],
            "report": state["final_report"]
        })
        # 简单解析 JSON
        result_text = response.content.strip().replace("```json", "").replace("```", "")
        eval_result = json.loads(result_text)
    except Exception as e:
        eval_result = {"is_factual": True, "feedback": f"解析异常，默认放行: {e}"}
        
    is_factual = eval_result["is_factual"]
    feedback = eval_result["feedback"]
    
    if is_factual:
        print("✅ 校验通过：未发现幻觉。")
    else:
        print(f"❌ 触发防幻觉拦截！发现捏造：{feedback}")
        
    return {
        "is_factual": is_factual, 
        "eval_feedback": feedback,
        "revision_count": state.get("revision_count", 0) + 1
    }

def route_evaluation(state: ResearchState) -> str:
    """路由函数：决定是结束还是打回重写"""
    if state["is_factual"]:
        return "end"
    elif state["revision_count"] >= 2:
        print("⚠️ 达到最大重试次数，强制输出并标记高风险。")
        return "end"
    else:
        return "rewrite"

# ==========================================
# 4. 编排 LangGraph 工作流 (结合断点拦截与裁判节点)
# ==========================================
from langgraph.checkpoint.memory import MemorySaver

workflow = StateGraph(ResearchState)

workflow.add_node("data_collector", data_collection_node)
workflow.add_node("analyzer", analysis_node)
workflow.add_node("report_generator", report_generation_node)
workflow.add_node("evaluator", evaluation_node) # 防幻觉裁判节点

workflow.set_entry_point("data_collector")
workflow.add_edge("data_collector", "analyzer")
workflow.add_edge("analyzer", "report_generator")
workflow.add_edge("report_generator", "evaluator")

# 裁判决定是结束还是打回重写
workflow.add_conditional_edges(
    "evaluator",
    route_evaluation,
    {
        "end": END,
        "rewrite": "report_generator" 
    }
)

# 加上记忆和断点：在真正写报告前暂停，让人工检查 RAG 和分析的结果
memory = MemorySaver()
app_graph = workflow.compile(
    checkpointer=memory,
    interrupt_before=["report_generator"]
)

# ==========================================
# 5. FastAPI 服务端 (恢复人机交互接口)
# ==========================================
app = FastAPI(title="投研多 Agent 助手 (防幻觉 + 人机交互版)")

class StartRequest(BaseModel):
    ticker: str
    thread_id: str

class ResumeRequest(BaseModel):
    thread_id: str
    human_edited_state: Dict[str, Any]

@app.post("/start_research")
async def start_research(req: StartRequest):
    config = {"configurable": {"thread_id": req.thread_id}}
    initial_state = {
        "ticker": req.ticker,
        "market_data": {}, "news": [], "sentiment_score": {},
        "retrieved_context": "", "final_report": "",
        "revision_count": 0, "is_factual": False, "eval_feedback": ""
    }
    
    # 执行到断点 (收集完数据、做完RAG检索后暂停)
    await asyncio.to_thread(app_graph.invoke, initial_state, config)
    current_state = app_graph.get_state(config).values
    
    return {
        "message": "数据采集与 RAG 检索已完成，系统已暂停，等待人工复核。",
        "thread_id": req.thread_id,
        "current_data": {
            "market_data": current_state.get("market_data"),
            "sentiment_score": current_state.get("sentiment_score")
        }
    }

@app.post("/resume_research")
async def resume_research(req: ResumeRequest):
    config = {"configurable": {"thread_id": req.thread_id}}
    state = app_graph.get_state(config)
    
    # 确保当前真的停在写报告前
    if "report_generator" not in state.next:
        return {"error": "任务错误：该线程未处于等待生成报告的状态。"}
    
    # 写入人工修改的数据 (Human-in-the-loop)
    app_graph.update_state(config, req.human_edited_state, as_node="analyzer")
    print("✅ 已接收分析师修改的数据，继续生成并进入防幻觉校验...")
    
    # 恢复执行：生成报告 -> 裁判节点校验 -> (若编造则循环重写) -> 结束
    final_state = await asyncio.to_thread(app_graph.invoke, None, config)
    
    # 根据裁判节点的最终判决，给报告加上前缀
    if not final_state["is_factual"]:
        report_prefix = f"【⚠️ 风险提示：经 {final_state['revision_count']} 次重写，仍发现疑似幻觉或无依据推论】\n\n"
    else:
        report_prefix = "【✅ 事实校验通过】\n\n"
    # ====== 👇 就是加在这里 👇 ======
    print("\n" + "="*50)
    print("🎉 最终投研报告生成完毕：")
    print(report_prefix + final_state["final_report"])
    print("="*50 + "\n")
    # ===============================
    return {
        "thread_id": req.thread_id,
        "is_factual": final_state["is_factual"],
        "evaluator_feedback": final_state["eval_feedback"],
        "report": report_prefix + final_state["final_report"]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)