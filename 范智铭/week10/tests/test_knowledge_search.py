import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from harness.knowledge_search import (
    KnowledgeIndex,
    KnowledgeSearchTool,
    load_knowledge_chunks,
)


class FakeBiEncoder:
    config = SimpleNamespace(model_name="fake-bi-encoder")

    def encode(self, texts, *, is_query=False):
        terms = ["lora", "qlora", "rag", "dpo", "sft", "eval", "deploy", "agent"]
        matrix = np.zeros((len(texts), len(terms)), dtype=np.float32)
        for row, text in enumerate(texts):
            lowered = text.lower()
            for column, term in enumerate(terms):
                matrix[row, column] = lowered.count(term)
            matrix[row, -1] += 0.01
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.maximum(norms, 1e-12)


class FakeReranker:
    config = SimpleNamespace(model_name="fake-reranker")

    def score_pairs(self, query, documents):
        return [1.0 - index * 0.1 for index, _ in enumerate(documents)]


class KnowledgeChunkTests(unittest.TestCase):
    def test_loads_markdown_sections_and_skips_readme(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text("# 目录说明\n不应进入检索\n", encoding="utf-8")
            (root / "a.md").write_text(
                "# 大模型训练\n## LoRA\nLoRA 使用低秩矩阵。\n\n## RAG\nRAG 先召回再精排。\n",
                encoding="utf-8",
            )
            chunks = load_knowledge_chunks(root)
            self.assertEqual(len(chunks), 2)
            self.assertEqual(chunks[0].title, "大模型训练")
            self.assertEqual(chunks[0].heading, "LoRA")
            self.assertIn("LoRA 使用低秩矩阵", chunks[0].text)
            self.assertNotIn("目录说明", "".join(chunk.text for chunk in chunks))

    def test_long_section_is_split_with_bounded_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            body = "\n\n".join("这是一个用于测试切块的长段落。" * 12 for _ in range(6))
            (root / "long.md").write_text(f"# 长文\n## 正文\n{body}\n", encoding="utf-8")
            chunks = load_knowledge_chunks(root, max_chars=300)
            self.assertGreater(len(chunks), 1)
            self.assertTrue(all(len(chunk.text) <= 360 for chunk in chunks))


class KnowledgeIndexTests(unittest.TestCase):
    def _make_index(self, top_k=5, retrieve_k=20):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for index in range(7):
            (root / f"{index}.md").write_text(
                f"# 文档{index}\n## 主题{index}\nLoRA 使用低秩分解。第 {index} 条。\n",
                encoding="utf-8",
            )
        index = KnowledgeIndex(
            root,
            bi_encoder=FakeBiEncoder(),
            reranker=FakeReranker(),
            top_k=top_k,
            retrieve_k=retrieve_k,
        )
        return root, index

    def test_returns_top_five_after_rerank(self):
        root, index = self._make_index(top_k=10)
        hits = index.search("LoRA 是什么", top_k=10)
        self.assertEqual(len(hits), 5)
        self.assertEqual([hit.rank for hit in hits], [1, 2, 3, 4, 5])
        self.assertTrue(all(hit.chunk.source.endswith(".md") for hit in hits))
        self.assertTrue(all(hit.retrieval_score >= 0 for hit in hits))

    def test_tool_output_has_top_five_and_sources_metadata(self):
        root, index = self._make_index()
        tool = KnowledgeSearchTool(index, top_k=5)
        result = tool.run("LoRA")
        self.assertEqual(result.data["returned"], 5)
        self.assertEqual(len(result.data["sources"]), 5)
        self.assertEqual(result.data["sources"][0]["kind"], "knowledge")
        self.assertIn("双塔分数", result.content)
        self.assertIn("精排分数", result.content)

    def test_empty_query_is_rejected(self):
        root, index = self._make_index()
        with self.assertRaises(ValueError):
            index.search("   ")


if __name__ == "__main__":
    unittest.main()
