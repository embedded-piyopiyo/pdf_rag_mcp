import pickle
from pathlib import Path
from janome.tokenizer import Tokenizer


class BM25Engine:
    def __init__(self, cfg: dict):
        self.tokenizer = Tokenizer()
        cache = Path(cfg["bm25_cache_path"]) / "index.pkl"

        if not cache.exists():
            raise FileNotFoundError(
                "BM25インデックスが見つかりません。先に pipeline.py を実行してください。"
            )

        with open(cache, "rb") as f:
            data = pickle.load(f)
            self.bm25 = data["bm25"]
            self.chunks = data["chunks"]  # {id, text, pdf_name, page, offset}

    def _tokenize(self, text: str) -> list[str]:
        ja = [t.surface for t in self.tokenizer.tokenize(text) if len(t.surface) > 1]
        en = [w.lower() for w in text.split() if w.isascii() and len(w) > 2]
        return ja + en

    def search(self, query: str, top_k: int = 5) -> str:
        tokens = self._tokenize(query)
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)

        hits = [(self.chunks[i], s) for i, s in ranked[:top_k] if s > 0]
        if not hits:
            return (
                f"BM25検索: 「{query}」に一致する文書が見つかりませんでした。"
                f"vector_searchを試してください。"
            )

        lines = [f"## BM25検索結果: 「{query}」({len(hits)}件)\n"]
        for rank, (chunk, score) in enumerate(hits, 1):
            lines.append(
                f"### [{rank}] {chunk['pdf_name']} — p.{chunk['page']} "
                f"(BM25スコア: {score:.2f})\n"
                f"{chunk['text']}\n"
            )
        return "\n".join(lines)
