# pip install ragas datasets
from datasets import Dataset
from ragas.metrics import context_precision, context_recall
from ragas import evaluate

# 1. 构建你的“离线测试集” (Ground Truth)
# 生产环境中，你需要投研人员人工整理大概 50-100 个这样的问答对
data_samples = {
    [
  {
    "question_id": "Q001",
    "question": "宁王去年的 CAPEX 是多少？",
    "ground_truth_answer": "宁德时代2023年的资本开支（CAPEX）为350亿元人民币，主要用于新建产能。",
    "golden_chunks": [
      "【人工标注的必须被召回的原文片段1】: 报告期内，公司持续扩张全球产能，全年的资本开支总额达到350亿元人民币...",
      "【人工标注的必须被召回的原文片段2】: 宁德时代在欧洲的工厂建设占用了总资本开支的30%..."
    ],
    "metadata": {
      "doc_source": "宁德时代2023年报.pdf",
      "difficulty": "hard",
      "tags": ["同义词", "财务指标"]
    }
  },
  {
    "question_id": "Q002",
    "question": "苹果服务业务的毛利率是多少？",
    "ground_truth_answer": "苹果服务业务的毛利率为70.5%。",
    "golden_chunks": [
      "由于订阅费用的稳步增长，苹果服务部门本季度表现亮眼，毛利率创下历史新高，达到70.5%。"
    ],
    "metadata": {
      "doc_source": "苹果2023年Q3财报.pdf",
      "difficulty": "easy",
      "tags": ["精准匹配"]
    }
  }
]
}

dataset = Dataset.from_dict(data_samples)

# 2. 运行 Ragas 自动化打分
print("正在使用大模型自动评估检索质量...")
score = evaluate(
    dataset,
    metrics=[context_precision, context_recall],
    # 告诉 Ragas 用你的千问模型当裁判
    llm=llm, 
    embeddings=embeddings
)

print("\n📊 评估报告：")
print(score)