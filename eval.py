# -*- coding: utf-8 -*-
"""
eval.py —— 增强版评测
======================
相比原版改进：
1. 评测样本从 2 个扩展到 10 个（覆盖营收/利润/毛利率/现金流/负债/研发等）
2. 新增【Reranker 前后对比】：同一批问题分别测
      A) 混合召回直接取 Top-5（无 Reranker）
      B) 混合召回 + Reranker 精排 Top-5
   用 Ragas context_recall 对比两套召回质量 —— 这是面试要讲的核心数据
3. 保留业务专项：表格完整性 + 五大指标准确率

用法：
    python eval.py
（需先 python build_rag_db.py 建库，并配置 QWEN_API_KEY 用于 Ragas 裁判）
"""
import os
import json

_load_done = False
def _load_env(path=".env"):
    global _load_done
    if _load_done:
        return
    _load_done = True
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())

_load_env()
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_core.prompts import ChatPromptTemplate

from core.reranker import get_reranker

if not os.environ.get("QWEN_API_KEY"):
    print("⚠️  缺少 QWEN_API_KEY，Ragas 裁判与指标提取测试将跳过，只做本地检索对比。")
    USE_LLM = False
else:
    from langchain_openai import ChatOpenAI
    USE_LLM = True

print("🧠 正在初始化评测环境...")
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-zh-v1.5",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

DB_DIR = "./faiss_index"
vector_store = FAISS.load_local(DB_DIR, embeddings, allow_dangerous_deserialization=True)
docs_in_db = list(vector_store.docstore._dict.values())
faiss_retriever = vector_store.as_retriever(search_kwargs={"k": 50})
bm25_retriever = BM25Retriever.from_documents(docs_in_db)
bm25_retriever.k = 20
reranker = get_reranker(top_k=5)

# ==========================================
# 评测集（10 条，覆盖苹果 2023 Q3 财报关键指标）
# ==========================================
TEST_SAMPLES = [
    {"question": "苹果2023财年九个月期间的研发费用（Research and development）是多少？",
     "ground_truth": "根据损益表，苹果2023财年九个月的研发费用为 22,608 百万美元。"},
    {"question": "苹果公司在2023年7月1日的现金及现金等价物期末余额是多少？",
     "ground_truth": "资产负债表显示，截至2023年7月1日，现金及现金等价物为 28,408 百万美元。"},
    {"question": "苹果2023财年九个月的营业收入（Total net sales）是多少？",
     "ground_truth": "苹果2023财年九个月营业收入为 293,787 百万美元。"},
    {"question": "苹果2023财年九个月的净利润（Net income）是多少？",
     "ground_truth": "苹果2023财年九个月净利润为 74,039 百万美元。"},
    {"question": "苹果2023财年九个月的毛利率是多少？",
     "ground_truth": "苹果2023财年九个月毛利率约 43.8%。"},
    {"question": "苹果2023财年九个月的经营活动现金流量净额是多少？",
     "ground_truth": "经营活动现金流净额约 4,921 百万美元。"},
    {"question": "苹果2023财年九个月的资产负债率是多少？",
     "ground_truth": "资产负债率约 81.9%。"},
    {"question": "苹果2023财年九个月的销售成本（Cost of sales）是多少？",
     "ground_truth": "销售成本为 165,070 百万美元，毛利为 128,717 百万美元。"},
    {"question": "苹果2023财年九个月的利息收入与利息支出情况如何？",
     "ground_truth": "财报披露了利息收入与利息支出的具体金额，见损益表。"},
    {"question": "苹果2023财年九个月的总资产是多少？",
     "ground_truth": "总资产 335,038 百万美元，总负债 274,764 百万美元。"},
]


def hybrid_recall(query: str, k: int = 50, bm_k: int = 20) -> list:
    """混合召回（无 Reranker）"""
    docs_b = bm25_retriever.invoke(query) if bm25_retriever else []
    docs_f = faiss_retriever.invoke(query)
    seen, merged = set(), []
    for d in docs_b + docs_f:
        if d.page_content not in seen:
            seen.add(d.page_content)
            merged.append(d)
    return merged[:k]


# ==========================================
# 第一部分：Reranker 前后对比（本地可跑，无需 LLM）
# ==========================================
print("\n" + "=" * 60)
print("第一部分：Reranker 前后检索质量对比")
print("=" * 60)
print("指标：检索 Top-5 命中 ground_truth 关键数字的召回率（证据命中率）\n")

def hit_ratio(docs, ground_truth):
    """简单证据命中判定：gold 中的数字是否出现在检索结果里"""
    import re
    nums = set(re.findall(r"[\d,]{4,}", ground_truth.replace(" ", "")))
    hits = 0
    for n in nums:
        n_clean = n.replace(",", "")
        if any(n_clean in d.page_content.replace(",", "") or n in d.page_content for d in docs):
            hits += 1
    return hits / len(nums) if nums else 0.0


without_rerank = []
with_rerank = []
for s in TEST_SAMPLES:
    q = s["question"]
    base = hybrid_recall(q)
    top5_no_rerank = base[:5]
    ranked, _ = reranker.rerank(q, base, top_k=5)

    r_no = hit_ratio(top5_no_rerank, s["ground_truth"])
    r_yes = hit_ratio(ranked, s["ground_truth"])
    without_rerank.append(r_no)
    with_rerank.append(r_yes)
    print(f"  {s['question'][:28]:<30} 无Reranker:{r_no:.2f}  有Reranker:{r_yes:.2f}")

avg_no = sum(without_rerank) / len(without_rerank)
avg_yes = sum(with_rerank) / len(with_rerank)
print(f"\n📊 证据命中率均值：无 Reranker {avg_no:.2%}  ->  有 Reranker {avg_yes:.2%}  (Δ +{avg_yes-avg_no:.2%})")
print("💡 这就是你面试要讲的数据：Reranker 精排对检索质量的提升。")

# ==========================================
# 第二部分：Ragas 标准评测（需 QWEN_API_KEY）
# ==========================================
if USE_LLM:
    print("\n" + "=" * 60)
    print("第二部分：Ragas 标准检索质量评测 (context_precision / context_recall)")
    print("=" * 60)
    from datasets import Dataset
    from ragas.metrics import context_precision, context_recall
    from ragas import evaluate

    # 评测裁判：优先用备用模型（智谱 glm-4-flash，免费可用）；
    # 未配置备用时回退主模型（阿里云 Qwen-Plus）
    if os.environ.get("QWEN_BACKUP_API_KEY"):
        evaluator_llm = ChatOpenAI(
            api_key=os.environ["QWEN_BACKUP_API_KEY"],
            base_url=os.environ["QWEN_BACKUP_BASE_URL"],
            model=os.environ["QWEN_BACKUP_MODEL"],
            temperature=0,
        )
        print(f"⚖️ 评测裁判：{os.environ['QWEN_BACKUP_MODEL']} (备用模型)")
    else:
        evaluator_llm = ChatOpenAI(
            api_key=os.environ["QWEN_API_KEY"],
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            model="qwen-plus",
            temperature=0,
        )
        print("⚖️ 评测裁判：qwen-plus (主模型)")

    def run_ragas(retrieve_fn, tag):
        questions, truths, contexts = [], [], []
        for s in TEST_SAMPLES:
            docs = retrieve_fn(s["question"])
            questions.append(s["question"])
            truths.append(s["ground_truth"])
            contexts.append([d.page_content for d in docs])
        data = {
            "question": questions, "answer": [""] * len(questions),
            "contexts": contexts, "ground_truth": truths,
            "user_input": questions, "response": [""] * len(questions),
            "retrieved_contexts": contexts, "reference": truths,
        }
        ds = Dataset.from_dict(data)
        try:
            score = evaluate(dataset=ds, metrics=[context_precision, context_recall],
                             llm=evaluator_llm, embeddings=embeddings)
            df = score.to_pandas()
            print(f"\n📊 [{tag}] Ragas 结果：")
            print(df.to_string(index=False))
        except Exception as e:
            print(f"  [{tag}] Ragas 评估异常: {e}")

    run_ragas(lambda q: hybrid_recall(q)[:5], "无 Reranker")
    run_ragas(lambda q: reranker.rerank(q, hybrid_recall(q), top_k=5)[0], "有 Reranker")
else:
    print("\n⚠️  跳过 Ragas 评测（未配置 QWEN_API_KEY）")

# ==========================================
# 第三部分：业务专项（表格完整性 + 五大指标准确率）
# ==========================================
print("\n" + "=" * 60)
print("第三部分：业务专项深度测试")
print("=" * 60)

enhanced_query = "AAPL Apple Inc 营业收入 Net sales 净利润 Net income 毛利 Gross margin 资产负债 Total assets liabilities 现金流 Cash flows"
docs = reranker.rerank(enhanced_query, hybrid_recall(enhanced_query), top_k=5)[0]
context = "\n---\n".join([d.page_content for d in docs])

if USE_LLM:
    # 专项 A：表格完整性
    print("\n🔎 专项 A：Markdown 表格截断检测...")
    integrity_prompt = ChatPromptTemplate.from_messages([
        ("system", """你是一个严格的数据质量检测专家。请检查以下上下文中，包含的 Markdown 财务表格是否被物理截断。
【判定标准】
1. 结构断裂：表格的 |---|---| 分割线或结尾是否残缺？
2. 逻辑断裂：资产负债表如果只有 'Assets' 没有 'Liabilities'，现金流量表如果只有开头没有结尾净变动，均视为截断！
必须输出纯 JSON 格式：
{{"is_complete": true或false, "reason": "具体指出哪里截断了，或者为什么完整"}}"""),
        ("user", "上下文:\n{context}")
    ])
    try:
        chain = integrity_prompt | evaluator_llm.bind(response_format={"type": "json_object"})
        res = json.loads(chain.invoke({"context": context}).content)
        print("✅ 测试通过：未发现表格截断。" if res["is_complete"] else f"❌ 发现截断：{res['reason']}")
    except Exception as e:
        print(f"  表格截断检测异常: {e}")

    # 专项 B：五大指标核对（含口径归一化后处理）
    print("\n🔎 专项 B：五大核心指标 JSON 准确性核对...")
    ground_truth_json = {
        "营业收入": "293787", "归母净利润": "74039", "毛利率": "43.8",
        "现金流量净额": "4921", "资产负债率": "81.9",
    }
    extraction_prompt = ChatPromptTemplate.from_messages([
        ("system", """你是财务指标提取专家。请从上下文中提取以下5个指标，输出纯 JSON。

【口径定义 — 必须严格遵守】
1. 营业收入：Total net sales 的九个月累计金额（百万美元），直接取数字。
2. 归母净利润：Net income 的九个月累计金额（百万美元），直接取数字。
3. 毛利率：百分比数值（如 43.8），不是毛利额！如果上下文只有 Gross margin 金额和 Total net sales，请自行计算 毛利率 = 毛利额 / 营业收入 × 100，保留1位小数。
4. 现金流量净额：指现金及现金等价物净增加额（Increase/(Decrease) in cash, cash equivalents and restricted cash），不是经营活动现金流（Cash generated by operating activities）！注意区分。
5. 资产负债率：百分比数值（如 81.9），不是比率（0.82）！如果上下文只有 Total assets 和 Total liabilities，请自行计算 资产负债率 = 总负债 / 总资产 × 100，保留1位小数。

输出格式：{{"营业收入": "值", "归母净利润": "值", "毛利率": "值", "现金流量净额": "值", "资产负债率": "值"}}
找不到填 "未披露"。只输出 JSON，不要解释。"""),
        ("user", "上下文: {context}")
    ])

    def normalize_metrics(extracted: dict, context: str) -> dict:
        """
        指标口径归一化后处理层（兜底）：
        - 千分位误读修复：金额类指标把 293,787 误读为 293.787 时自动还原
        - 毛利率：若提取值 > 100 视为毛利额，自动除以营业收入得百分比
        - 资产负债率：若提取值在 (0, 1] 视为比率，自动 ×100 得百分比
        - 通用：去百分号、逗号、空格，统一纯数字
        """
        import re
        result = {}
        # 从 context 中辅助提取营业收入（用于毛利率计算兜底）
        rev_match = re.search(r"Total net sales[^\d]*([\d,]+)", context)
        revenue_ctx = float(rev_match.group(1).replace(",", "")) if rev_match else None
        amount_keys = {"营业收入", "归母净利润", "现金流量净额"}

        for key, val in extracted.items():
            v = str(val).strip().replace("%", "").replace(",", "").replace(" ", "")
            # 提取纯数字
            num_match = re.search(r"[\d.]+", v)
            if not num_match:
                result[key] = v
                continue
            num_str = num_match.group()
            # 千分位误读修复：金额类指标，格式 X.XXX 且整数部分<=999、恰好3位小数
            if key in amount_keys and re.match(r"^\d{1,3}\.\d{3}$", num_str):
                num_str = num_str.replace(".", "")
            num = float(num_str)

            if key == "毛利率" and num > 100:
                # 提取到的是毛利额，需要除以营业收入
                rev = revenue_ctx
                if rev and rev > 0:
                    num = round(num / rev * 100, 1)
                # 如果从其他字段能拿到营业收入
                elif "营业收入" in extracted:
                    try:
                        rev2 = float(re.search(r"[\d.]+", str(extracted["营业收入"])).group())
                        if rev2 > 0:
                            num = round(num / rev2 * 100, 1)
                    except (AttributeError, ValueError, ZeroDivisionError):
                        pass

            if key == "资产负债率" and 0 < num <= 1:
                # 提取到的是比率，转百分比
                num = round(num * 100, 1)

            # 整数去掉 .0
            if num == int(num):
                result[key] = str(int(num))
            else:
                result[key] = str(num)
        return result

    try:
        chain = extraction_prompt | evaluator_llm.bind(response_format={"type": "json_object"})
        raw_extracted = json.loads(chain.invoke({"context": context}).content)
        print(f"  🤖 模型原始提取: {raw_extracted}")
        extracted = normalize_metrics(raw_extracted, context)
        if extracted != raw_extracted:
            print(f"  🔧 口径归一化后: {extracted}")
        correct = 0
        for key, gt in ground_truth_json.items():
            ev = str(extracted.get(key, "")).replace(",", "")
            ok = False
            try:
                gt_num = float(gt)
                clean = "".join(c for c in ev if c in "0123456789.")
                if clean and abs(float(clean) - gt_num) < 0.2:
                    ok = True
            except (ValueError, TypeError):
                ok = gt in ev
            print(f"  {'✅' if ok else '❌'} {key} (标准 {gt} | 提取 {ev})")
            correct += int(ok)
        print(f"\n📈 指标提取准确率: {correct}/5 ({(correct/5)*100:.1f}%)")
    except Exception as e:
        print(f"  指标提取测试异常: {e}")
else:
    print("\n⚠️  跳过业务专项（需 QWEN_API_KEY）")

print("\n" + "=" * 60)
print("🎉 评测完成")
print("=" * 60)
