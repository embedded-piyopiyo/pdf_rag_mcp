#!/usr/bin/env python3
"""
技術文書PDF RAG — FastMCP サーバー
4ツール: bm25_search / vector_search / read_pdf_page / search_tables
"""
import json
import sys
from pathlib import Path

# カレントディレクトリをserver.pyの場所に固定（Claude Code から起動時対応）
BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))

from mcp.server.fastmcp import FastMCP
from engines.bm25_engine import BM25Engine
from engines.vector_engine import VectorEngine
from engines.table_engine import TableEngine
from engines.pdf_reader import PDFReader

# ── 設定読み込み ──
cfg_path = BASE_DIR / "config.json"
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

# パスをserver.pyからの相対パスに解決
for key in ("pdf_dir", "vector_db_path", "bm25_cache_path", "tables_path"):
    p = Path(cfg[key])
    if not p.is_absolute():
        cfg[key] = str(BASE_DIR / p)

# ── FastMCP 初期化 ──
mcp = FastMCP("pdf-rag-server")

# ── エンジン初期化（遅延: 最初のツール呼び出し時） ──
_engines: dict = {}


def _get(name: str):
    if name not in _engines:
        if name == "bm25":
            _engines["bm25"] = BM25Engine(cfg)
        elif name == "vec":
            _engines["vec"] = VectorEngine(cfg)
        elif name == "tbl":
            _engines["tbl"] = TableEngine(cfg)
        elif name == "reader":
            _engines["reader"] = PDFReader(cfg)
    return _engines[name]


# ════════════════════════════════════════════════
# Tool 1: BM25 キーワード検索
# ════════════════════════════════════════════════
@mcp.tool()
async def bm25_search(query: str, top_k: int = 5) -> str:
    """型番・部品名・数値の完全一致キーワード検索。
    例: 'R9A07G084', 'OSTM0CNT', '0x81030000', 'GPIO初期化'
    技術用語・識別子・レジスタ名など正確な語句を検索するときに使用。
    BM25アルゴリズムで希少語を優先スコアリングする。"""
    try:
        return _get("bm25").search(query, top_k)
    except FileNotFoundError as e:
        return f"エラー: {e}\n先に `python -m preprocess.pipeline` を実行してください。"


# ════════════════════════════════════════════════
# Tool 2: ベクター意味検索
# ════════════════════════════════════════════════
@mcp.tool()
async def vector_search(query: str, top_k: int = 5) -> str:
    """自然言語・概念での意味的検索。
    例: 'タイマーを初期化する方法', 'クロック設定の手順', 'GPIO出力の切り替え方'
    BM25でヒットしないとき、または概念的な質問に使用。
    多言語対応で日本語・英語どちらも検索できる。"""
    try:
        return _get("vec").search(query, top_k)
    except Exception as e:
        return f"ベクター検索エラー: {e}\n先に `python -m preprocess.pipeline` を実行してください。"


# ════════════════════════════════════════════════
# Tool 3: PDF直接読み取り（最終手段）
# ════════════════════════════════════════════════
@mcp.tool()
async def read_pdf_page(pdf_name: str, page_number: int) -> str:
    """特定PDFの特定ページを直接読み取る（最終手段）。
    bm25_search/vector_searchで情報が見つかった後、
    より詳細を確認したいときや前後の文脈が必要なときに使用。
    page_numberは1始まり。pdf_nameはdata/pdfs/内のファイル名。"""
    return _get("reader").read_page(pdf_name, page_number)


# ════════════════════════════════════════════════
# Tool 4: 表データ検索
# ════════════════════════════════════════════════
@mcp.tool()
async def search_tables(
    query: str,
    pdf_filter: str = "",
    value_filter: str = "",
) -> str:
    """抽出済みの仕様表・スペック表を検索。
    電圧・電流・タイミング・レジスタ値など数値スペックを探すときに使用。
    query: 列名または検索語（例: 'VCC', '動作電圧', 'タイムアウト'）
    pdf_filter: 特定PDFに絞る場合のファイル名（省略可）
    value_filter: 値のフィルタ（例: '3.3', '>100'）（省略可）"""
    return _get("tbl").search(query, pdf_filter, value_filter)


# ── エントリポイント ──
if __name__ == "__main__":
    mcp.run(transport="stdio")
