# -*- coding: utf-8 -*-
"""
build_rag_db.py —— 升级版：表格转 Markdown 解析
=================================================
相比原版（只 extract_text）的改进：
1. pdfplumber 版面分析：文本 + 表格分别提取
2. 复杂表格转 Markdown（大模型对 Markdown 表格理解最准，指标行列关系不丢）
3. 表格永不截断：小表格独立成块；大表格按行拆分且**每块都带表头**
   （解决原 README 提到的"表格被 chunk 截断 -> 指标错位"问题）
4. 分块策略：正文按章节切分，表格独立块（type=table）

用法：
    python build_rag_db.py
    生成 faiss_index 向量库（FAISS + metadata）

依赖：pip install pdfplumber langchain langchain-community langchain-huggingface
       faiss-cpu sentence-transformers
"""
import os
import sys
import glob
import time

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pdfplumber

from core.ocr_service import get_ocr

DATA_DIR = "./data"
DB_DIR = "./faiss_index"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(DB_DIR, exist_ok=True)


# ==========================================
# 表格 -> Markdown
# ==========================================
def table_to_markdown(table) -> str:
    """
    pdfplumber page.extract_tables() 返回 List[List[str|None]]
    转成标准 Markdown 表格。空/异常行跳过。
    """
    if not table or len(table) < 2:
        return ""
    # 清洗每行：去换行、去空
    cleaned = []
    for row in table:
        cells = []
        for c in row:
            c = (c or "").replace("\n", " ").strip()
            cells.append(c)
        if any(cells):
            cleaned.append(cells)

    if len(cleaned) < 2:
        return ""

    ncols = max(len(r) for r in cleaned)
    lines = []
    # 表头
    header = cleaned[0]
    header = header + [""] * (ncols - len(header))
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * ncols)
    # 数据行
    for row in cleaned[1:]:
        row = row + [""] * (ncols - len(row))
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def split_large_table(md_table: str, max_chars: int = 1800) -> list:
    """
    超大表格按行拆分，**每块都保留表头+分隔线**。
    这样即使某块被截断，模型也能根据表头理解列含义，指标不会错位。
    """
    lines = md_table.split("\n")
    if len(lines) <= 3:
        return [md_table]
    header, sep = lines[0], lines[1]
    data_rows = lines[2:]
    blocks = []
    current = [header, sep]
    current_len = len(header) + len(sep)
    for row in data_rows:
        if current_len + len(row) > max_chars and len(current) > 3:
            blocks.append("\n".join(current))
            current = [header, sep, row]
            current_len = len(header) + len(sep) + len(row)
        else:
            current.append(row)
            current_len += len(row)
    if len(current) > 2:
        blocks.append("\n".join(current))
    return blocks


# ==========================================
# 单页解析：文本 + 表格
# ==========================================
def extract_page(page, source_name: str, page_no: int) -> list:
    """返回该页的 Document 列表（正文块 + 表格块）"""
    docs = []
    text = page.extract_text() or ""
    tables = page.extract_tables() or []

    # ---- 扫描版兜底：文本为空时走 OCR（多模态闭环，可选启用） ----
    # 启用方式：pip install paddleocr 并设置 OCR_BACKEND=paddleocr
    if not text.strip():
        ocr = get_ocr()
        if ocr.is_available():
            try:
                img = page.to_image(resolution=150).original
                lines = ocr.recognize(img) or []
                text = "\n".join(lines)
                if text.strip():
                    print(f"  🔍 [OCR] {source_name} 第 {page_no} 页：识别 {len(lines)} 行", flush=True)
            except Exception as e:
                print(f"  ⚠️ [OCR] 第 {page_no} 页识别失败（降级为无文本）: {e}", flush=True)

    # ---- 1) 正文文本：按页切分，不混表格 ----
    if text.strip():
        # 正文块大一点，保留语义完整
        body_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1800, chunk_overlap=200,
            separators=["\n## ", "\n\n", "\n", "。", "；", " ", ""]
        )
        for chunk in body_splitter.split_text(text):
            chunk = chunk.strip()
            if chunk:
                docs.append(Document(
                    page_content=chunk,
                    metadata={"source": source_name, "page": page_no, "type": "text"}
                ))

    # ---- 2) 表格：转 Markdown，独立成块，永不截断 ----
    for table in tables:
        md = table_to_markdown(table)
        if not md:
            continue
        # 估算长度，小表格直接成块；大表格带表头拆分
        if len(md) <= 1800:
            docs.append(Document(
                page_content=f"【财务表格】\n{md}",
                metadata={"source": source_name, "page": page_no, "type": "table"}
            ))
        else:
            for sub in split_large_table(md):
                if sub.strip():
                    docs.append(Document(
                        page_content=f"【财务表格】\n{sub}",
                        metadata={"source": source_name, "page": page_no, "type": "table"}
                    ))
    return docs


def build_vector_store():
    print(">>> 【1/4】扫描 PDF 文件...", flush=True)
    pdf_files = glob.glob(os.path.join(DATA_DIR, "*.pdf"))
    print(f"🔍 找到 {len(pdf_files)} 个 PDF 文件", flush=True)
    if not pdf_files:
        print("❌ 请先把 PDF 财报放入 data 目录！", flush=True)
        return

    print(">>> 【2/4】解析 PDF（文本 + 表格转 Markdown）...", flush=True)
    all_docs = []
    for pdf_path in pdf_files:
        source = os.path.basename(pdf_path)
        print(f"  处理：{source}", flush=True)
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                try:
                    page_docs = extract_page(page, source, i + 1)
                    all_docs.extend(page_docs)
                except Exception as e:
                    print(f"  ⚠️ 第 {i+1} 页解析失败: {e}", flush=True)
        time.sleep(0.2)

    n_text = sum(1 for d in all_docs if d.metadata.get("type") == "text")
    n_table = sum(1 for d in all_docs if d.metadata.get("type") == "table")
    print(f"✅ 共切分 {len(all_docs)} 个 Chunk（正文 {n_text} + 表格 {n_table}）", flush=True)
    if not all_docs:
        print("❌ 未解析到任何内容，请检查 PDF 是否为扫描版", flush=True)
        return

    print(">>> 【3/4】加载 BGE 嵌入模型（首次需下载 5-10 分钟）...", flush=True)
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-zh-v1.5",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    print("✅ 模型加载完成", flush=True)

    print(">>> 【4/4】构建 FAISS 向量库并保存...", flush=True)
    vector_store = FAISS.from_documents(all_docs, embeddings)
    vector_store.save_local(DB_DIR)
    print(f"🎉 完成！向量库已保存：{os.path.abspath(DB_DIR)}", flush=True)
    print(f"   共 {len(all_docs)} 个 Chunk（正文 {n_text} / 表格 {n_table}）", flush=True)


if __name__ == "__main__":
    try:
        build_vector_store()
    except BaseException as e:
        print(f"❌ 全局异常：{e}", flush=True)
        import traceback
        traceback.print_exc()
