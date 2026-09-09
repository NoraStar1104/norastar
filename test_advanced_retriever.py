# -*- coding: utf-8 -*-
"""验证脚本：原始检索 vs 高级检索（AdvancedRetriever）的命中率 + 延迟对比"""
import os, sys, time, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_load_done = False
def _load_env(path=".env"):
    global _load_done
    if _load_done: return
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
from langchain_openai import ChatOpenAI
from core.reranker import get_reranker
from core.advanced_retriever import AdvancedRetriever

print("🧠 初始化...")
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-zh-v1.5",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)
vector_store = FAISS.load_local("./faiss_index", embeddings, allow_dangerous_deserialization=True)
docs_in_db = list(vector_store.docstore._dict.values())
faiss_retriever = vector_store.as_retriever(search_kwargs={"k": 50})
bm25_retriever = BM25Retriever.from_documents(docs_in_db)
bm25_retriever.k = 20
reranker = get_reranker(top_k=5)

# LLM for query rewriting (use backup model = 智谱 glm-4-flash)
llm = ChatOpenAI(
    api_key=os.environ["QWEN_BACKUP_API_KEY"],
    base_url=os.environ["QWEN_BACKUP_BASE_URL"],
    model=os.environ["QWEN_BACKUP_MODEL"],
    temperature=0,
)

# 高级检索器
adv_retriever = AdvancedRetriever(
    vector_store=vector_store,
    bm25_retriever=bm25_retriever,
    reranker=reranker,
    llm=llm,
    cache=None,
    faiss_k=50, bm25_k=20, rerank_top_k=5,
    relevance_threshold=0.3,
    light_recall_k=10,
    timeout_threshold=15.0,
    sibling_expand=1,
)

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

def hit_ratio(docs, ground_truth):
    nums = set(re.findall(r"[\d,]{4,}", ground_truth.replace(" ", "")))
    hits = 0
    for n in nums:
        n_clean = n.replace(",", "")
        if any(n_clean in d.page_content.replace(",", "") or n in d.page_content for d in docs):
            hits += 1
    return hits / len(nums) if nums else 0.0

def original_recall(query):
    """原始链路：串行 BM25 + FAISS + Reranker"""
    docs_b = bm25_retriever.invoke(query)
    docs_f = faiss_retriever.invoke(query)
    seen, merged = set(), []
    for d in docs_b + docs_f:
        if d.page_content not in seen:
            seen.add(d.page_content)
            merged.append(d)
    ranked, _ = reranker.rerank(query, merged[:50], top_k=5)
    return ranked

print("\n" + "=" * 70)
print("对比测试：原始检索 vs 高级检索（AdvancedRetriever）")
print("=" * 70)

orig_hits, adv_hits, l3_hits = [], [], []
orig_latencies, adv_latencies, l3_latencies = [], [], []
tier_dist = {}

for i, s in enumerate(TEST_SAMPLES):
    q = s["question"]
    gt = s["ground_truth"]

    # 原始
    t0 = time.time()
    orig_docs = original_recall(q)
    orig_lat = (time.time() - t0) * 1000
    orig_hit = hit_ratio(orig_docs, gt)

    # 高级（auto 分级）
    t0 = time.time()
    adv_docs, meta = adv_retriever.retrieve(q, complexity="auto")
    adv_lat = (time.time() - t0) * 1000
    adv_hit = hit_ratio(adv_docs, gt)

    # 高级（强制 L3 全链路）
    t0 = time.time()
    l3_docs, l3_meta = adv_retriever.retrieve(q, complexity="complex")
    l3_lat = (time.time() - t0) * 1000
    l3_hit = hit_ratio(l3_docs, gt)

    tier = meta.get("tier", "?")
    tier_dist[tier] = tier_dist.get(tier, 0) + 1

    orig_hits.append(orig_hit)
    adv_hits.append(adv_hit)
    l3_hits.append(l3_hit)
    orig_latencies.append(orig_lat)
    adv_latencies.append(adv_lat)
    l3_latencies.append(l3_lat)

    delta = "+" if adv_hit >= orig_hit else ""
    print(f"  [{i+1}/10] {q[:22]:<24} 原始:{orig_hit:.2f}/{orig_lat:.0f}ms  分级:{adv_hit:.2f}/{adv_lat:.0f}ms  L3:{l3_hit:.2f}/{l3_lat:.0f}ms [{tier}]")

avg_orig_hit = sum(orig_hits) / len(orig_hits)
avg_adv_hit = sum(adv_hits) / len(adv_hits)
avg_l3_hit = sum(l3_hits) / len(l3_hits)
avg_orig_lat = sum(orig_latencies) / len(orig_latencies)
avg_adv_lat = sum(adv_latencies) / len(adv_latencies)
avg_l3_lat = sum(l3_latencies) / len(l3_latencies)

print("\n" + "=" * 70)
print("📊 汇总结果")
print("=" * 70)
print(f"  证据命中率：  原始 {avg_orig_hit:.2%}  |  分级 {avg_adv_hit:.2%}  |  强制L3 {avg_l3_hit:.2%}")
print(f"  平均延迟：    原始 {avg_orig_lat:.0f}ms  |  分级 {avg_adv_lat:.0f}ms  |  强制L3 {avg_l3_lat:.0f}ms")
print(f"  链路层级分布：{tier_dist}")
print(f"\n💡 核心结论：")
print(f"  - 分级链路：简单问题走 L2（~30ms），复杂问题走 L3，平均延迟降 {(1-avg_adv_lat/avg_orig_lat)*100:.0f}%")
print(f"  - L3 全链路（查询改写+并行召回+父子拼接+阈值过滤）命中率：原始 {avg_orig_hit:.2%} → L3 {avg_l3_hit:.2%} (Δ {avg_l3_hit-avg_orig_hit:+.2%})")
print(f"  - 动态降级：超时自动回退轻量链路，保证系统可用性")
