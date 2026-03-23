"""
チャンク内容をテキストファイルに出力するスクリプト
実行: uv run python inspect_chunks.py

出力先:
  data/inspect/bm25_chunks.txt   - BM25インデックスのチャンク一覧
  data/inspect/vector_chunks.txt - ChromaDBのチャンク一覧（Embeddingなし）
"""
import pickle
import json
from pathlib import Path

import chromadb

OUT_DIR = Path("data/inspect")
OUT_DIR.mkdir(parents=True, exist_ok=True)

cfg = json.loads(Path("config.json").read_text(encoding="utf-8"))

# ── BM25 ──────────────────────────────────────────
bm25_path = Path(cfg["bm25_cache_path"]) / "index.pkl"
if not bm25_path.exists():
    print(f"BM25インデックスが見つかりません: {bm25_path}")
else:
    data = pickle.load(open(bm25_path, "rb"))
    chunks = data["chunks"]

    out = OUT_DIR / "bm25_chunks.txt"
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"BM25 チャンク数: {len(chunks)}\n")
        f.write("=" * 80 + "\n\n")
        for i, c in enumerate(chunks):
            f.write(f"[{i:05d}] {c['pdf_name']}  p.{c['page']}  offset={c['offset']}\n")
            f.write("-" * 40 + "\n")
            f.write(c["text"])
            f.write("\n\n")

    print(f"BM25 → {out}  ({len(chunks)}件)")

# ── ChromaDB ──────────────────────────────────────
vector_path = cfg["vector_db_path"]
try:
    chroma = chromadb.PersistentClient(path=vector_path)
    coll = chroma.get_collection("pdf_chunks")
    total = coll.count()

    # ChromaDB は全件を一度に取得できないため100件ずつ分割
    BATCH = 100
    out = OUT_DIR / "vector_chunks.txt"
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"ChromaDB チャンク数: {total}\n")
        f.write("=" * 80 + "\n\n")
        offset = 0
        idx = 0
        while offset < total:
            result = coll.get(
                limit=BATCH,
                offset=offset,
                include=["documents", "metadatas"],
            )
            for doc, meta in zip(result["documents"], result["metadatas"]):
                f.write(f"[{idx:05d}] {meta['pdf_name']}  p.{meta['page']}\n")
                f.write("-" * 40 + "\n")
                f.write(doc)
                f.write("\n\n")
                idx += 1
            offset += BATCH

    print(f"ChromaDB → {out}  ({total}件)")

except Exception as e:
    print(f"ChromaDB 読み込みエラー: {e}")
