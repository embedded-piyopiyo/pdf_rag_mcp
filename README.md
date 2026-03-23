# PDF RAG MCP サーバー

技術文書PDF（数百〜数千ファイル）を高速に検索するための **FastMCP サーバー**。
BM25キーワード検索・ベクター意味検索・表データ検索・PDFページ直接読み取りの4ツールを提供します。

---

## 動作要件

- Python 3.11 以上
- [uv](https://docs.astral.sh/uv/) （パッケージ管理）
- Java（表抽出に tabula-py を使う場合のみ。不要なら pdfplumber で代替可）

---

## セットアップ

```bash
# 1. リポジトリをクローン
git clone https://github.com/<YOUR_NAME>/pdf_rag_mcp.git
cd pdf_rag_mcp

# 2. 仮想環境を作成して依存ライブラリをインストール
uv sync
```

> `data/pdfs/`, `data/vector_db/`, `data/bm25_cache/`, `data/tables/` フォルダはクローン時に自動で作成されます（`.gitkeep` により管理）。手動での作成は不要です。

### tabula-py を使う場合（PDF表抽出の精度向上）

```bash
uv sync --extra tabula
```

> Java が不要な場合は `pdfplumber` が自動で使われます（`uv sync` のみで動作します）。

---

## 使い方

### Step 1 — PDF を配置する

```
data/pdfs/ にPDFファイルをコピーする
```

```bash
cp /path/to/your_docs/*.pdf data/pdfs/
```

### Step 2 — 前処理を実行する（初回のみ）

PDFをテキスト・表・ベクターの3種に変換してインデックスを作成します。
ファイル数・ページ数によっては時間がかかります（目安: 100ページ/分）。

```bash
uv run python -m preprocess.pipeline
```

#### pipeline.py が行うこと

##### 1. テキスト抽出・チャンク分割（`extract_text_chunks`）

`pymupdf`（`fitz`）で各ページのテキストを取得し、`config.json` の `chunk_size` / `chunk_overlap` に従ってスライディングウィンドウで分割します。

```python
for i in range(0, len(text), chunk_size - chunk_overlap):
    chunk = text[i : i + chunk_size]
```

40文字未満のチャンクは除外されます。各チャンクには以下のメタデータが付きます。

| フィールド | 内容 |
|-----------|------|
| `id` | `md5("{pdf_name}:{page}:{offset}")` — 重複登録防止用 |
| `pdf_name` | ファイル名（例: `manual.pdf`） |
| `page` | ページ番号（1始まり） |
| `offset` | ページ内の文字オフセット |

##### 2. ベクターDB構築（`SentenceTransformer` + `ChromaDB`）

`config.json` の `embed_model`（デフォルト: `intfloat/multilingual-e5-large`）でEmbeddingし、ChromaDBのコレクション `pdf_chunks` に登録します。

```python
passages = [f"passage: {chunk['text']}" for chunk in chunks]  # multilingual-e5の入力形式
embeddings = embed.encode(passages, batch_size=32, show_progress_bar=True)
coll.add(ids=..., documents=..., embeddings=..., metadatas=...)
```

- コレクションは実行のたびに**全件削除・再作成**されます（差分更新なし）
- 類似度計算は **cosine** を使用（`hnsw:space: cosine`）
- 初回はHugging Faceからモデルをダウンロード（約560MB、`~/.cache/huggingface/` に保存）

##### 3. BM25インデックス作成（`janome` + `rank-bm25`）

日本語・英語を混在トークナイズして `BM25Okapi` を構築し、`pickle` で保存します。

```python
def tokenize(text):
    ja = [t.surface for t in tokenizer.tokenize(text) if len(t.surface) > 1]  # 形態素解析（2文字以上）
    en = [w.lower() for w in text.split() if w.isascii() and len(w) > 2]      # ASCII単語（3文字以上）
    return ja + en
```

保存先: `data/bm25_cache/index.pkl`（`{"bm25": BM25Okapi, "chunks": [...]}` の形式）

##### 4. 表データ抽出（`tabula-py` or `pdfplumber`）

`tabula-py` のインポートが成功した場合はJava経由で高精度抽出、失敗した場合は `pdfplumber` にフォールバックします。

```python
try:
    import tabula        # Java必須・高精度
except ImportError:
    import pdfplumber    # Javaなし・代替
```

抽出した各表は以下の形式で `data/tables/all_tables.json` に保存されます。

```json
{
  "pdf_name": "manual.pdf",
  "page": 5,
  "table_idx": 0,
  "columns": ["Pin", "Signal", "Direction"],
  "data": [{"Pin": "1", "Signal": "VCC", "Direction": "-"}, ...]
}
```

#### 実行ログの見方

```
対象PDF: 3件
  処理中: document.pdf
    → チャンク: 120件 / 表: 5件   ← 1ファイルごとの集計
Batches: 100%|████| 4/4 ...       ← Embeddingの進捗（batch_size=32単位）
BM25インデックス作成中...
完了: チャンク350件 / 表12件       ← この行が出れば成功
```

> 初回実行時はEmbeddingモデルのダウンロードが入るため数分かかります。2回目以降はオフラインで動作します。

実行後、以下が自動生成されます。

```
data/
├── vector_db/      ← ChromaDB（ベクター検索用）
├── bm25_cache/     ← BM25インデックス（index.pkl）
└── tables/         ← 抽出済み表データ（all_tables.json）
```

### Step 3 — MCPサーバーを起動する（動作確認）

```bash
uv run python server.py
```

---

## Claude Code への登録

`~/.claude/settings.json` に以下を追記します。

```json
{
  "mcpServers": {
    "pdf-rag": {
      "command": "C:/Users/<YOUR_NAME>/path/to/pdf_rag_mcp/.venv/Scripts/python",
      "args": ["C:/Users/<YOUR_NAME>/path/to/pdf_rag_mcp/server.py"]
    }
  }
}
```

> `.venv/Scripts/python` のパスは `uv run python -c "import sys; print(sys.executable)"` で確認できます。

登録後は Claude Code を再起動すると4つのツールが使えるようになります。

---

## 提供ツール

| ツール名 | 用途 | 使いどころ |
|---------|------|-----------|
| `bm25_search` | 型番・識別子・数値の完全一致検索 | `R9A07G084`、`0x81030000` など技術用語 |
| `vector_search` | 自然言語での意味検索 | 「タイマーの初期化方法」など概念的な質問 |
| `read_pdf_page` | PDFの特定ページを直接読む | 検索で見つかった箇所の前後を確認したいとき |
| `search_tables` | 仕様表・スペック表を検索 | 電圧・電流・タイミングなど数値スペック |

### ツール使用例（Claude への質問）

```
「R9A07G084のGPIO初期化手順を教えて」
  → bm25_search("R9A07G084 GPIO") で型番検索
  → vector_search("GPIO初期化手順") で概念検索
  → 見つかったページを read_pdf_page で詳細確認

「動作電圧の仕様を確認したい」
  → search_tables("動作電圧") で仕様表を検索
  → value_filter=">3.0" で絞り込み
```

---

## 設定ファイル

`config.json` で動作をカスタマイズできます。

```json
{
  "pdf_dir":              "./data/pdfs",
  "vector_db_path":       "./data/vector_db",
  "bm25_cache_path":      "./data/bm25_cache",
  "tables_path":          "./data/tables",
  "embed_model":          "intfloat/multilingual-e5-large",
  "chunk_size":           500,
  "chunk_overlap":        80,
  "top_k":                5,
  "similarity_threshold": 0.40
}
```

| 設定項目 | 説明 | 目安 |
|---------|------|------|
| `embed_model` | Embeddingモデル名 | 日英混在なら `multilingual-e5-large` |
| `chunk_size` | 1チャンクの文字数 | 300〜800 |
| `chunk_overlap` | チャンク間の重複文字数 | chunk_size の 10〜20% |
| `similarity_threshold` | ベクター検索の最低類似度 | 0.35〜0.50 |

### Embeddingモデルの選択肢

| モデル名 | サイズ | 日英混在 | 備考 |
|---------|--------|---------|------|
| `intfloat/multilingual-e5-large` | 560MB | ◎ | デフォルト・推奨 |
| `intfloat/multilingual-e5-base`  | 280MB | ○ | 軽量版 |
| `BAAI/bge-m3`                    | 1.2GB | ◎◎ | 最高精度・重い |
| `BAAI/bge-large-en-v1.5`         | 560MB | △ | 英語専用 |

> モデルは初回実行時に自動ダウンロード（~/.cache/huggingface/）。
> 2回目以降はオフラインで動作します。

---

## ディレクトリ構成

```
pdf_rag_mcp/
├── server.py               ← FastMCPサーバー本体（エントリポイント）
├── engines/
│   ├── bm25_engine.py      ← BM25キーワード検索
│   ├── vector_engine.py    ← ChromaDB ベクター検索
│   ├── table_engine.py     ← 抽出済み表データ検索
│   └── pdf_reader.py       ← PDF直接読み取り（pymupdf）
├── preprocess/
│   └── pipeline.py         ← 前処理パイプライン（初回のみ実行）
├── config.json             ← 設定
├── pyproject.toml          ← uv依存関係定義
├── uv.lock                 ← ロックファイル（自動生成）
└── data/
    ├── pdfs/               ← PDFをここに置く
    ├── vector_db/          ← ChromaDB（自動生成）
    ├── bm25_cache/         ← BM25インデックス（自動生成）
    └── tables/             ← 抽出済み表データ（自動生成）
```

---

## PDFを追加・更新したとき

新しいPDFを追加した場合は前処理を再実行します（インデックスは全件再作成されます）。

```bash
cp new_document.pdf data/pdfs/
uv run python -m preprocess.pipeline
```

---

## トラブルシューティング

**`BM25インデックスが見つかりません` と表示される**
→ `uv run python -m preprocess.pipeline` を先に実行してください。

**`PDFが見つかりません` と表示される**
→ `data/pdfs/` にPDFが存在するか確認してください。ファイル名の大文字小文字も一致が必要です。

**ベクター検索の精度が低い**
→ `config.json` の `similarity_threshold` を下げる（例: `0.40` → `0.30`）か、`bge-m3` モデルへ変更してください。

**前処理が遅い**
→ `chunk_size` を大きく（例: `800`）するとチャンク数が減り処理が速くなります。ただし検索精度はやや低下します。

**日本語テキストが文字化けする**
→ PDFがスキャン画像の場合、OCRが必要です。テキストが埋め込まれたPDFのみ対応しています。

---

## ライセンス

各依存ライブラリのライセンスに従います。

| ライブラリ | ライセンス | 注意 |
|-----------|-----------|------|
| mcp | MIT | — |
| pymupdf | AGPL-3.0 | 社内利用は問題なし。外部製品への組み込みは要確認 |
| rank-bm25 | Apache-2.0 | — |
| janome | MIT | — |
| chromadb | Apache-2.0 | — |
| sentence-transformers | Apache-2.0 | — |
| pdfplumber | MIT | — |
