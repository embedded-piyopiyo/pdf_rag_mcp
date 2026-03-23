"""
multilingual-e5-large の動作確認スクリプト
実行: uv run python test_embed.py

確認内容:
  1. モデルのロード
  2. 日本語・英語テキストのEmbedding
  3. コサイン類似度の計算
"""
import time
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL = "intfloat/multilingual-e5-large"

print(f"モデルロード中: {MODEL}")
t0 = time.time()
model = SentenceTransformer(MODEL)
print(f"ロード完了: {time.time() - t0:.1f}秒\n")

texts = [
    "passage: GPIOの初期化手順について説明する。",
    "passage: タイマーのカウンタをリセットする方法。",
    "passage: How to initialize the GPIO peripheral.",
    "query: GPIOを初期化するには？",
]

print("Embedding中...")
t1 = time.time()
embeddings = model.encode(texts, normalize_embeddings=True)
print(f"完了: {time.time() - t1:.2f}秒  (次元数: {embeddings.shape[1]})\n")

# コサイン類似度（正規化済みなので内積=コサイン類似度）
query_vec = embeddings[3]  # "GPIOを初期化するには？"
print("クエリ: 「GPIOを初期化するには？」との類似度")
print("-" * 50)
for text, vec in zip(texts[:3], embeddings[:3]):
    score = float(np.dot(query_vec, vec))
    print(f"{score:.4f}  {text[9:30]}...")  # "passage: " を除いて表示

print("\n✓ 正常に動作しています")
