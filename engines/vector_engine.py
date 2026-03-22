import chromadb
from sentence_transformers import SentenceTransformer


class VectorEngine:
    def __init__(self, cfg: dict):
        self.embed = SentenceTransformer(cfg["embed_model"])
        self.threshold = cfg.get("similarity_threshold", 0.40)
        chroma = chromadb.PersistentClient(path=cfg["vector_db_path"])
        self.coll = chroma.get_collection("pdf_chunks")

    def search(self, query: str, top_k: int = 5) -> str:
        q_vec = self.embed.encode([f"query: {query}"])
        res = self.coll.query(
            query_embeddings=q_vec.tolist(),
            n_results=min(top_k, self.coll.count()),
            include=["documents", "metadatas", "distances"],
        )
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]

        hits = [
            (d, m, 1 - dist)
            for d, m, dist in zip(docs, metas, dists)
            if (1 - dist) >= self.threshold
        ]

        if not hits:
            return (
                f"ベクター検索: 「{query}」に類似した文書が見つかりませんでした"
                f" (threshold={self.threshold})。read_pdf_pageで直接確認してください。"
            )

        lines = [f"## ベクター検索結果: 「{query}」({len(hits)}件)\n"]
        for rank, (doc, meta, score) in enumerate(hits, 1):
            lines.append(
                f"### [{rank}] {meta['pdf_name']} — p.{meta['page']} "
                f"(類似度: {score:.3f})\n"
                f"{doc}\n"
            )
        return "\n".join(lines)
