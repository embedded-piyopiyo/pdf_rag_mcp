"""
前処理パイプライン
実行: python -m preprocess.pipeline
PDFをテキスト・表・ベクターの3種に変換してインデックス化
"""
import fitz  # pymupdf
import json
import pickle
import hashlib
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from janome.tokenizer import Tokenizer

try:
    import tabula
    HAS_TABULA = True
except ImportError:
    try:
        import pdfplumber  # Javaなし代替
        HAS_TABULA = False
    except ImportError:
        HAS_TABULA = False
        pdfplumber = None

cfg = json.loads(Path("config.json").read_text(encoding="utf-8"))
tokenizer = Tokenizer()


def tokenize(text: str) -> list[str]:
    ja = [t.surface for t in tokenizer.tokenize(text) if len(t.surface) > 1]
    en = [w.lower() for w in text.split() if w.isascii() and len(w) > 2]
    return ja + en


def extract_text_chunks(pdf_path: Path) -> list[dict]:
    """pymupdfでテキスト抽出 → チャンク分割"""
    doc = fitz.open(str(pdf_path))
    chunks = []
    cs, ol = cfg["chunk_size"], cfg["chunk_overlap"]

    for page_num, page in enumerate(doc, 1):
        text = page.get_text("text").strip()
        if not text:
            continue

        for i in range(0, len(text), cs - ol):
            chunk = text[i : i + cs]
            if len(chunk) < 40:
                continue
            chunks.append(
                {
                    "id": hashlib.md5(
                        f"{pdf_path.name}:{page_num}:{i}".encode()
                    ).hexdigest(),
                    "text": chunk,
                    "pdf_name": pdf_path.name,
                    "page": page_num,
                    "offset": i,
                }
            )
    doc.close()
    return chunks


def extract_tables(pdf_path: Path) -> list[dict]:
    """tabula または pdfplumber で表を抽出"""
    tables_out = []

    if HAS_TABULA:
        try:
            dfs = tabula.read_pdf(
                str(pdf_path), pages="all", multiple_tables=True, silent=True
            )
            for i, df in enumerate(dfs):
                if df.empty:
                    continue
                tables_out.append(
                    {
                        "pdf_name": pdf_path.name,
                        "table_idx": i,
                        "columns": df.columns.tolist(),
                        "data": df.fillna("").to_dict(orient="records"),
                        "markdown": df.to_markdown(index=False),
                    }
                )
        except Exception as e:
            print(f"  tabula エラー ({pdf_path.name}): {e}")
    elif pdfplumber is not None:
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for pn, page in enumerate(pdf.pages, 1):
                    for i, tbl in enumerate(page.extract_tables()):
                        if not tbl or len(tbl) < 2:
                            continue
                        headers = [str(h) if h else f"col{j}" for j, h in enumerate(tbl[0])]
                        rows = [
                            {headers[j]: str(v) if v else "" for j, v in enumerate(row)}
                            for row in tbl[1:]
                        ]
                        tables_out.append(
                            {
                                "pdf_name": pdf_path.name,
                                "page": pn,
                                "table_idx": i,
                                "columns": headers,
                                "data": rows,
                            }
                        )
        except Exception as e:
            print(f"  pdfplumber エラー ({pdf_path.name}): {e}")

    return tables_out


def run_pipeline():
    pdf_dir = Path(cfg["pdf_dir"])
    pdfs = list(pdf_dir.glob("*.pdf"))
    print(f"対象PDF: {len(pdfs)}件")

    if not pdfs:
        print(f"PDFが見つかりません: {pdf_dir.resolve()}")
        print("data/pdfs/ にPDFファイルを配置してから再実行してください。")
        return

    # ── ベクターDB 初期化 ──
    embed = SentenceTransformer(cfg["embed_model"])
    chroma = chromadb.PersistentClient(path=cfg["vector_db_path"])
    # 既存コレクションを削除して再作成（再実行対応）
    try:
        chroma.delete_collection("pdf_chunks")
    except Exception:
        pass
    coll = chroma.create_collection(
        "pdf_chunks", metadata={"hnsw:space": "cosine"}
    )

    all_chunks, all_tables = [], []

    for pdf in pdfs:
        print(f"  処理中: {pdf.name}")
        chunks = extract_text_chunks(pdf)
        tables = extract_tables(pdf)
        all_chunks.extend(chunks)
        all_tables.extend(tables)
        print(f"    → チャンク: {len(chunks)}件 / 表: {len(tables)}件")

        # ベクターDB に追加（ChromaDB上限5461件/回のためバッチ分割）
        if chunks:
            passages = [f"passage: {c['text']}" for c in chunks]
            embeddings = embed.encode(
                passages, batch_size=32, show_progress_bar=True
            )
            CHROMA_BATCH = 5000
            for i in range(0, len(chunks), CHROMA_BATCH):
                batch_chunks = chunks[i : i + CHROMA_BATCH]
                batch_embeddings = embeddings[i : i + CHROMA_BATCH]
                coll.add(
                    ids=[c["id"] for c in batch_chunks],
                    documents=[c["text"] for c in batch_chunks],
                    embeddings=batch_embeddings.tolist(),
                    metadatas=[
                        {"pdf_name": c["pdf_name"], "page": c["page"]}
                        for c in batch_chunks
                    ],
                )

    # ── BM25 インデックス 保存 ──
    print("\nBM25インデックス作成中...")
    tokenized = [tokenize(c["text"]) for c in all_chunks]
    bm25 = BM25Okapi(tokenized)
    cache_dir = Path(cfg["bm25_cache_path"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    with open(cache_dir / "index.pkl", "wb") as f:
        pickle.dump({"bm25": bm25, "chunks": all_chunks}, f)

    # ── 表データ 保存 ──
    tbl_dir = Path(cfg["tables_path"])
    tbl_dir.mkdir(parents=True, exist_ok=True)
    (tbl_dir / "all_tables.json").write_text(
        json.dumps(all_tables, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\n完了: チャンク{len(all_chunks)}件 / 表{len(all_tables)}件")


if __name__ == "__main__":
    run_pipeline()
