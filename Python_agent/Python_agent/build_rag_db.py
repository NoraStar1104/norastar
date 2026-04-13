import os

# 【新增】强制使用 Hugging Face 国内镜像源下载模型
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# 禁用 Windows 下 Hugging Face 的符号链接警告
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# 下面的导入和其他代码保持不变...
import asyncio
import requests
from typing import TypedDict, List, Dict, Any
# ...
import os
import glob
import pdfplumber
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS

# 1. 配置路径
DATA_DIR = "E:\\Python_agent\\Python_agent\\data"
DB_DIR = "E:\\Python_agent\\Python_agent\\faiss_index"

def extract_tables_to_markdown(pdf_path):
    """
    核心升级：使用 pdfplumber 解析 PDF，并将表格转化为标准的 Markdown 格式
    """
    documents = []
    
    # 打开 PDF 文件
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            # 1. 提取当前页的基础纯文本
            page_text = page.extract_text() or ""
            
            # 2. 提取当前页的表格数据
            tables = page.extract_tables()
            md_tables_str = ""
            
            if tables:
                for table in tables:
                    if not table: continue
                    
                    # 清洗表格数据：把 None 变成空字符串，并去掉单元格内的换行符
                    cleaned_table = []
                    for row in table:
                        cleaned_row = [str(cell).replace('\n', ' ') if cell else "" for cell in row]
                        cleaned_table.append(cleaned_row)
                        
                    # 转化为 Markdown 格式
                    if len(cleaned_table) > 1:
                        headers = cleaned_table[0]
                        # 拼表头
                        md_table = "| " + " | ".join(headers) + " |\n"
                        # 拼分割线
                        md_table += "|" + "|".join(["---" for _ in headers]) + "|\n"
                        # 拼数据行
                        for row in cleaned_table[1:]:
                            md_table += "| " + " | ".join(row) + " |\n"
                            
                        md_tables_str += f"\n\n### 本页提取的财务表格：\n{md_table}\n\n"
            
            # 3. 将文本和高质量的 Markdown 表格拼接作为这页的完整内容
            full_content = page_text + md_tables_str
            
            # 4. 封装成 LangChain 标准的 Document 对象
            if full_content.strip():
                doc = Document(
                    page_content=full_content,
                    metadata={"source": os.path.basename(pdf_path), "page": i + 1}
                )
                documents.append(doc)
                
    return documents

def build_vector_store():
    print("🚀 开始构建本地 RAG 向量知识库 (增强表格解析版)...")
    
    pdf_files = glob.glob(os.path.join(DATA_DIR, "*.pdf"))
    if not pdf_files:
        print(f"❌ 在 {DATA_DIR} 目录下没有找到 PDF 文件。")
        return

    documents = []
    for file_path in pdf_files:
        print(f"📄 正在精细化解析文档 (带表格 Markdown 转换): {os.path.basename(file_path)}")
        docs = extract_tables_to_markdown(file_path)
        documents.extend(docs)
        
    print(f"✅ 成功加载并转化 {len(documents)} 页文档数据。")

    # 智能分块策略调整：加入 markdown 的换行符作为优先切分点，尽量不切碎表格
    print("✂️ 正在进行文本语义分块...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,  # 表格转化后字符较多，可稍微放大 chunk_size
        chunk_overlap=100,
        separators=["\n\n###", "\n\n", "\n", "。", "！", "？"] 
    )
    split_docs = text_splitter.split_documents(documents)
    print(f"✅ 原始文档被切分为 {len(split_docs)} 个 Chunk。")

    print("🧠 正在加载 BGE 向量模型...")
    model_kwargs = {'device': 'cpu'}
    encode_kwargs = {'normalize_embeddings': True}
    embeddings = HuggingFaceBgeEmbeddings(
        model_name="BAAI/bge-small-zh-v1.5", 
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )

    print("💾 正在计算向量并写入 FAISS 数据库...")
    vector_store = FAISS.from_documents(split_docs, embeddings)
    vector_store.save_local(DB_DIR)
    print(f"🎉 构建完成！高质量向量库已永久保存在: {DB_DIR} 目录下。")

if __name__ == "__main__":
    build_vector_store()


    