# JMTEB v1 全 28 タスク ベンチマーク再現コード

本ディレクトリには、`Miidu-Embedding-v0.1`（Kaname / Saguru / Tabanu）の JMTEB v1 全 28 タスク評価を再現するためのスクリプトとノートブックを収録しています。

## 収録ファイル

- `jmteb_adapter.py`: `MiiduUnifiedEmbedder` を JMTEB の `TextEmbedder` インターフェースへ接続するアダプタ（`sib200_japanese_clustering` のラベル変換および Retrieval/Reranking の `idx_to_docid` 対応済み）
- `run_jmteb_standard.py`: 標準 26 タスクの一括評価ランナー
- `run_jmteb_large_scale.py`: 大規模検索 2 タスク（`mrtydi`, `miracl_retrieval`、各約 700 万文書）向けの 10 万件シャード保存・ブロック逐次検索ランナー
- `miidu_jmteb_colab.ipynb`: Google Colab（NVIDIA L4 等）で標準 26 タスクを実行するためのノートブック
- `requirements-benchmark.txt`: ベンチマーク実行用の依存パッケージ

## セットアップ

```bash
pip install -r ../requirements.txt
pip install -r requirements-benchmark.txt
# JMTEB 本体を評価時と同一 commit で導入
pip install "git+https://github.com/sb-intuitions/JMTEB.git@2ff5affa1c88dd4e29537802b4d74b0910f76261"
```

## 実行手順

### 1. 標準 26 タスク

```bash
python -X utf8 benchmarks/run_jmteb_standard.py \
  --bundle-dir huggingface \
  --output-dir runs/jmteb_standard \
  --profile unbounded \
  --dtype bf16
```

### 2. 大規模検索 2 タスク（`mrtydi` / `miracl_retrieval`）

巨大コーパス（約 700 万文書）を 10 万件ごとのシャードに書き出しながらブロック逐次検索を行います。1 タスクずつ分離実行することを推奨します。

```bash
python -X utf8 benchmarks/run_jmteb_large_scale.py \
  --bundle-dir huggingface \
  --output-dir runs/jmteb_large_scale \
  --task mrtydi \
  --profile unbounded \
  --dtype bf16
```

評価実行時は NVIDIA L4 (24 GB VRAM) 上で標準 26 タスクに約 2.4 時間、大規模検索 2 タスク合計に約 4.3 時間（総計約 6.7 時間）を要しました。
