"""
财报 PDF 解析、结构化拆分与 ChromaDB 本地持久化向量检索模块。

核心特性：
1. 自动修复老旧中文 PDF（如 2000 年财报）中 GBK 被误解码为 Latin-1 的乱码问题。
2. 自动清洗重复页眉页脚，识别报告年份、会计口径（境内法定 / 境外国际准则）、章节路径与货币单位。
3. 采用「结构化章节边界 + 表格整块保留（超长补表头）+ 文本递归切分 + 上下文前缀注入」策略。
4. 使用 ChromaDB PersistentClient 持久化向量存储 + 本地开源中英文 Embedding 模型
   （默认 BAAI/bge-small-zh-v1.5，可通过环境变量 EMBEDDING_MODEL 切换为 BAAI/bge-m3 等）。
5. 结合 Chroma 原生 Metadata 过滤（如年份），避免跨年份误召回。
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

_CUR_DIR = Path(__file__).resolve().parent
load_dotenv(_CUR_DIR / ".env")
load_dotenv(_CUR_DIR.parent / ".env")

# 国内网络环境下默认走 hf-mirror 镜像，并将模型缓存在项目 models/hf_cache 目录下
_PROJECT_HF_CACHE = Path(__file__).resolve().parent.parent / "models" / "hf_cache"
_PROJECT_HF_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(_PROJECT_HF_CACHE))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import chromadb
import pymupdf
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")


# ================= 数据结构 =================
@dataclass
class Chunk:
    chunk_id: str
    doc_name: str
    year: str
    standard: str          # "通用正文" | "境内法定报表及附注" | "境外国际准则补充报告"
    section: str           # 当前章节路径
    unit: str              # 当前货币单位，如 "人民币千元" / "人民币元" / "人民币百万元"
    page_start: int
    page_end: int
    chunk_type: str        # "text" | "table"
    raw_text: str          # 原始正文或 Markdown 表格
    content: str           # 注入上下文前缀后的完整文本（用于检索与喂给 LLM）


# ================= 1. PDF 提取与编码修复 =================
def _fix_mojibake_if_needed(text: str) -> str:
    """
    检测并修复老旧中文 PDF 中常见的 Latin-1 误解码 GBK 问题（如 2000 财报）。
    """
    if not text:
        return text
    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", text))
    latin_ext_count = len(re.findall(r"[\u0080-\u00ff]", text))
    if cjk_count < 10 and latin_ext_count > 20:
        # 还原字节流：部分软件把 0xAD（软连字符）提取成了 ASCII '-'，导致极少数 GBK 字受损
        raw_bytes = text.encode("latin-1", errors="ignore")
        return raw_bytes.decode("gb18030", errors="replace")
    return text


def _clean_page_text(text: str) -> str:
    """清洗财报每页重复的页眉、页码与多余空行。"""
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            lines.append("")
            continue
        # 跳过纯页码（如 "19", "[3]"）
        if re.fullmatch(r"\[?\d{1,3}\]?", s):
            continue
        # 跳过重复页眉
        if re.match(r"^SHANGHAI PUDONG DEVELOPMENT BANK CO\.,\s*LTD\.?$", s, re.I):
            continue
        if re.match(r"^上海浦东发展银行股份有限公司\s+\d{4}\s*年半年度报", s):
            continue
        if re.fullmatch(r"上海浦东发展银行股份有限公司", s):
            continue
        if re.fullmatch(r"会计报表附注（续）|会计报表附注", s):
            continue
        lines.append(line.rstrip())
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _detect_year(filename: str, first_page_text: str) -> str:
    m = re.search(r"(19\d{2}|20\d{2})", filename)
    if m:
        return m.group(1)
    m = re.search(r"(19\d{2}|20\d{2})\s*年", first_page_text)
    return m.group(1) if m else "未知年份"


def _detect_unit(text: str, current_unit: str) -> str:
    m = re.search(r"(?:货币)?单位[：:]\s*(人民币(?:百万|千|万)?元|千股|万股)", text)
    if m:
        return m.group(1)
    if re.search(r"人民币千元", text):
        return "人民币千元"
    if re.search(r"人民币百万元", text):
        return "人民币百万元"
    return current_unit


def _detect_standard(text: str, current_standard: str) -> str:
    """识别境内法定报表 vs 境外国际会计准则补充报表，避免双重口径混淆。"""
    if re.search(r"按照《?国际审计准则》?实施|按国际会计准则的规定编制|香港注册会计师", text):
        return "境外国际准则补充报告"
    if re.search(r"安永大华业字|《金融企业会计制度》|法定会计报表", text) and current_standard == "通用正文":
        return "境内法定报表及附注"
    return current_standard


# 章节标题匹配规则
SECTION_PATTERNS = [
    re.compile(r"^(第[一二三四五六七八九十]+节\s+.+)$"),
    re.compile(r"^([一二三四五六七八九十]+、\s*.+)$"),
    re.compile(r"^(\d{1,2}\.\s*[\u4e00-\u9fff].{1,30})$"),
    re.compile(r"^(（[一二三四五六七八九十]+）\s*.{2,35})$"),
]


def _is_section_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 45:
        return False
    # 排除以句号/分号结尾的正文句子
    if s.endswith(("。", "；", "，")):
        return False
    return any(p.match(s) for p in SECTION_PATTERNS)


def _format_table_markdown(table_data: list[list[Any]]) -> str:
    """将 PyMuPDF 提取的二维表格转为规范 Markdown 表格。"""
    rows = []
    for row in table_data:
        cleaned_row = [re.sub(r"\s+", " ", str(cell or "")).strip() for cell in row]
        if any(cleaned_row):
            rows.append(cleaned_row)
    if len(rows) < 2:
        return ""
    col_count = max(len(r) for r in rows)
    norm_rows = [r + [""] * (col_count - len(r)) for r in rows]
    header = "| " + " | ".join(norm_rows[0]) + " |"
    sep = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(r) + " |" for r in norm_rows[1:]]
    return "\n".join([header, sep] + body)


# ================= 2. 结构化拆分 =================
def _split_long_text(text: str, max_chars: int = 550, overlap: int = 80) -> list[str]:
    """对纯文本按段落/句子递归切分，控制单块长度并保留重叠窗口。"""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    # 先按自然段切
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
    chunks: list[str] = []
    buf = ""

    for para in paragraphs:
        if len(para) > max_chars:
            if buf:
                chunks.append(buf.strip())
                buf = ""
            # 超长段落按中文句号/分号切
            sentences = re.split(r"(?<=[。！？；])", para)
            s_buf = ""
            for sent in sentences:
                if len(s_buf) + len(sent) <= max_chars:
                    s_buf += sent
                else:
                    if s_buf:
                        chunks.append(s_buf.strip())
                    s_buf = s_buf[-overlap:] + sent if overlap and s_buf else sent
            if s_buf.strip():
                chunks.append(s_buf.strip())
        elif len(buf) + len(para) + 1 <= max_chars:
            buf = f"{buf}\n{para}" if buf else para
        else:
            if buf:
                chunks.append(buf.strip())
            tail = buf[-overlap:] if overlap and buf else ""
            buf = f"{tail}\n{para}".strip() if tail else para

    if buf.strip():
        chunks.append(buf.strip())
    return chunks


def _split_long_table(md_table: str, max_chars: int = 1200) -> list[str]:
    """表格尽量整块保留；超过阈值时按行切分，并为每个子块重复表头。"""
    if len(md_table) <= max_chars:
        return [md_table]
    lines = md_table.splitlines()
    if len(lines) <= 3:
        return [md_table]

    header = lines[:2]  # 表头行 + 分隔行
    chunks: list[str] = []
    buf = list(header)
    cur_len = sum(len(x) + 1 for x in header)

    for row in lines[2:]:
        if cur_len + len(row) + 1 > max_chars and len(buf) > 2:
            chunks.append("\n".join(buf))
            buf = list(header) + [row]
            cur_len = sum(len(x) + 1 for x in buf)
        else:
            buf.append(row)
            cur_len += len(row) + 1
    if len(buf) > 2:
        chunks.append("\n".join(buf))
    return chunks


def _build_prefixed_content(
    doc_name: str,
    year: str,
    standard: str,
    section: str,
    unit: str,
    page_start: int,
    page_end: int,
    chunk_type: str,
    body: str,
) -> str:
    page_str = f"P{page_start}" if page_start == page_end else f"P{page_start}-P{page_end}"
    prefix = (
        f"[文档：{doc_name} | 年份：{year} | 口径：{standard} | "
        f"章节：{section} | 单位：{unit} | 页码：{page_str} | 类型：{chunk_type}]"
    )
    return f"{prefix}\n{body}"


def parse_and_chunk_pdf(pdf_path: str | Path) -> list[Chunk]:
    """解析单个财报 PDF 并生成带上下文前缀的结构化 Chunk 列表。"""
    pdf_path = Path(pdf_path)
    doc_name = pdf_path.stem
    doc = pymupdf.open(str(pdf_path))

    first_raw = _fix_mojibake_if_needed(doc[0].get_text("text")) if len(doc) > 0 else ""
    year = _detect_year(pdf_path.name, first_raw)

    current_standard = "通用正文"
    current_section = "首页与目录"
    current_unit = "未注明"

    chunks: list[Chunk] = []
    chunk_idx = 0

    for page_no in range(len(doc)):
        page = doc[page_no]
        human_page = page_no + 1

        raw_text = _fix_mojibake_if_needed(page.get_text("text"))
        cleaned_text = _clean_page_text(raw_text)
        if not cleaned_text:
            continue

        # 更新口径与单位上下文
        current_standard = _detect_standard(cleaned_text, current_standard)
        current_unit = _detect_unit(cleaned_text, current_unit)

        # 尝试用 PyMuPDF 提取结构化表格（仅对非 Mojibake 页面启用，避免坐标表格乱码）
        is_mojibake_page = len(re.findall(r"[\u4e00-\u9fff]", page.get_text("text"))) < 10
        extracted_tables: list[str] = []
        if not is_mojibake_page:
            try:
                tables = page.find_tables()
                for t in tables.tables:
                    md = _format_table_markdown(t.extract())
                    if md and len(md) > 40:
                        extracted_tables.append(md)
            except Exception:
                pass

        # 按行扫描章节边界，聚合段落
        section_blocks: list[tuple[str, str]] = []
        buf_lines: list[str] = []
        block_section = current_section

        for line in cleaned_text.splitlines():
            if _is_section_heading(line):
                if buf_lines:
                    section_blocks.append((block_section, "\n".join(buf_lines).strip()))
                    buf_lines = []
                current_section = re.sub(r"\s+", " ", line.strip())
                block_section = current_section
                buf_lines.append(line.strip())
            else:
                buf_lines.append(line)
        if buf_lines:
            section_blocks.append((block_section, "\n".join(buf_lines).strip()))

        # 切分正文块
        for sec_title, sec_text in section_blocks:
            block_unit = _detect_unit(sec_text, current_unit)
            for sub_text in _split_long_text(sec_text, max_chars=550, overlap=80):
                chunk_idx += 1
                content = _build_prefixed_content(
                    doc_name=doc_name,
                    year=year,
                    standard=current_standard,
                    section=sec_title,
                    unit=block_unit,
                    page_start=human_page,
                    page_end=human_page,
                    chunk_type="text",
                    body=sub_text,
                )
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_name}_c{chunk_idx:04d}",
                        doc_name=doc_name,
                        year=year,
                        standard=current_standard,
                        section=sec_title,
                        unit=block_unit,
                        page_start=human_page,
                        page_end=human_page,
                        chunk_type="text",
                        raw_text=sub_text,
                        content=content,
                    )
                )

        # 独立追加 Markdown 表格块（若本页检测到清晰网格表）
        for md_table in extracted_tables:
            for sub_table in _split_long_table(md_table, max_chars=1200):
                chunk_idx += 1
                content = _build_prefixed_content(
                    doc_name=doc_name,
                    year=year,
                    standard=current_standard,
                    section=current_section,
                    unit=current_unit,
                    page_start=human_page,
                    page_end=human_page,
                    chunk_type="table",
                    body=sub_table,
                )
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_name}_c{chunk_idx:04d}",
                        doc_name=doc_name,
                        year=year,
                        standard=current_standard,
                        section=current_section,
                        unit=current_unit,
                        page_start=human_page,
                        page_end=human_page,
                        chunk_type="table",
                        raw_text=sub_table,
                        content=content,
                    )
                )

    doc.close()
    return chunks


# ================= 3. 本地 Embedding + ChromaDB 持久化存储 =================
class LocalBGEEmbeddingFunction(EmbeddingFunction[Documents]):
    """基于 sentence-transformers 的本地中英文 Embedding 函数（开启 L2 归一化）。"""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        self.model_name = model_name
        print(f"[RAG] 正在加载本地 Embedding 模型: {model_name} ...")
        self._model = SentenceTransformer(model_name)

    def __call__(self, input: Documents) -> Embeddings:
        vectors = self._model.encode(
            list(input),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()


class LocalRAGStore:
    """
    基于 ChromaDB PersistentClient 的本地向量知识库：
    - 向量与元数据持久化在 chroma_dir（默认 test10/chroma_db）。
    - 同时保存一份可读的 rag_index.json 方便检查切片内容。
    - 查询时支持按年份自动做 Metadata 过滤，防止跨年份张冠李戴。
    """

    def __init__(
        self,
        chroma_dir: str | Path,
        collection_name: str = "spdb_reports",
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        json_backup_path: str | Path | None = None,
    ):
        self.chroma_dir = Path(chroma_dir)
        self.collection_name = collection_name
        self.model_name = model_name
        self.json_backup_path = Path(json_backup_path) if json_backup_path else self.chroma_dir.parent / "rag_index.json"

        self._ef = LocalBGEEmbeddingFunction(model_name=model_name)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        # 避免部分 Windows 受限环境下 SQLite WAL/compaction 无法写系统 TEMP 导致报错
        tmp_dir = self.chroma_dir / "_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        os.environ["SQLITE_TMPDIR"] = str(tmp_dir)
        os.environ["TEMP"] = str(tmp_dir)
        os.environ["TMP"] = str(tmp_dir)
        self._client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )
        self._available_years: set[str] = self._load_available_years()

    def _load_available_years(self) -> set[str]:
        if self._collection.count() == 0:
            return set()
        meta_list = self._collection.get(include=["metadatas"]).get("metadatas") or []
        return {str(m.get("year")) for m in meta_list if m and m.get("year")}

    def count(self) -> int:
        return self._collection.count()

    def _upsert_chunks(self, chunks: list[Chunk], batch_size: int = 64) -> None:
        if not chunks:
            return
        # 先清空旧集合，保证幂等重建
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )

        total = len(chunks)
        for start in range(0, total, batch_size):
            batch = chunks[start : start + batch_size]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch],
                documents=[c.content for c in batch],
                metadatas=[
                    {
                        "doc_name": c.doc_name,
                        "year": c.year,
                        "standard": c.standard,
                        "section": c.section,
                        "unit": c.unit,
                        "page_start": c.page_start,
                        "page_end": c.page_end,
                        "chunk_type": c.chunk_type,
                    }
                    for c in batch
                ],
            )
            print(f"[RAG] 已写入 Chroma: {min(start + batch_size, total)}/{total}")

        self._available_years = {c.year for c in chunks}
        print(f"[RAG] ChromaDB 建库完成 | 路径: {self.chroma_dir} | 总条数: {self.count()} | 收录年份: {sorted(self._available_years)}")

    def build_from_dir(self, pdf_dir: str | Path, reuse_json_if_exists: bool = False) -> int:
        pdf_dir = Path(pdf_dir)
        if reuse_json_if_exists and self.json_backup_path.exists():
            print(f"[RAG] 复用已有切片文件 {self.json_backup_path.name} 写入 ChromaDB ...")
            raw = json.loads(self.json_backup_path.read_text(encoding="utf-8"))
            all_chunks = [Chunk(**item) for item in raw]
        else:
            all_chunks = []
            for pdf_file in sorted(pdf_dir.glob("*.pdf")):
                print(f"[RAG] 正在解析并拆分: {pdf_file.name} ...")
                file_chunks = parse_and_chunk_pdf(pdf_file)
                print(f"      -> 生成 {len(file_chunks)} 个 Chunk")
                all_chunks.extend(file_chunks)
            self.json_backup_path.write_text(
                json.dumps([asdict(c) for c in all_chunks], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        self._upsert_chunks(all_chunks)
        return len(all_chunks)

    def search(self, query: str, top_k: int = 4, min_score: float = 0.45) -> list[dict[str, Any]]:
        """
        基于 Chroma 向量余弦相似度 + 年份 Metadata 过滤检索。
        说明：hnsw:space='cosine' 时，Chroma 返回的 distance = 1 - cosine_similarity，
             因此 similarity = 1 - distance（范围约 0~1，越高越相关）。
        """
        if self.count() == 0:
            return []

        query_years = sorted(set(re.findall(r"(19\d{2}|20\d{2})", query)))

        # 如果用户问了明确年份，而本地库完全没有该年份的财报，直接返回空以触发联网兜底
        if query_years and not (set(query_years) & self._available_years):
            return []

        where_filter: dict[str, Any] | None = None
        if len(query_years) == 1:
            where_filter = {"year": query_years[0]}
        elif len(query_years) > 1:
            matched_years = [y for y in query_years if y in self._available_years]
            if matched_years:
                where_filter = {"year": {"$in": matched_years}}

        res = self._collection.query(
            query_texts=[query],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        results: list[dict[str, Any]] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            sim = round(1.0 - float(dist), 4)
            if sim < min_score:
                continue
            results.append({
                "chunk_id": cid,
                "score": sim,
                "doc_name": meta.get("doc_name", ""),
                "year": meta.get("year", ""),
                "standard": meta.get("standard", ""),
                "section": meta.get("section", ""),
                "unit": meta.get("unit", ""),
                "page": f"P{meta.get('page_start', '?')}",
                "content": doc,
            })
        return results


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    store = LocalRAGStore(chroma_dir=base_dir / "chroma_db")
    # 复用刚才刚解析好的 rag_index.json 直接向量化入库（若需重新解析 PDF，改为 reuse_json_if_exists=False）
    total = store.build_from_dir(base_dir, reuse_json_if_exists=True)
    print(f"\nChroma 建库完成，共 {total} 个 Chunk。下面做两次语义检索冒烟测试：")

    for q in ["浦发银行 2002年 净利润 境内审计数", "浦发银行 2000年 董事会秘书是谁"]:
        print(f"\n>>> Query: {q}")
        hits = store.search(q, top_k=2)
        for h in hits:
            print(f"  [sim={h['score']}] {h['content'][:220].replace(chr(10), ' ')}...")
