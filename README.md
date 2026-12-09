# Miidu-Embedding-v0.1

Miidu-Embedding-v0.1 は、固定語彙トークナイザーや埋め込みテーブルを一切用いず、任意の UTF-8 バイト列から直接 768 次元の埋め込みベクトルを生成する日本語テキスト埋め込みモデルです。1,024 バイト以下の短文から任意長の長文までを、単一の埋め込み空間で統一的に扱います。

- モデルウェイト（Hugging Face Hub）: `https://huggingface.co/natutubaki/Miidu-Embedding-v0.1/`

## JMTEB v1 全 28 タスク評価結果と参考比較

評価環境は NVIDIA L4、`bf16`、`profile="unbounded"`、`sbintuitions/JMTEB`（`6064d6d00e3eccca0f9673621022b409f79d1a18`）です。軽量な日本語埋め込みモデルの `cl-nagoya/ruri-v3-30m`（公式公表値）および蒸留元の `google/embeddinggemma-2`（標準 26 タスク計測値）と並べています。評価タスク集合や入力長上限が異なるため、同一条件対照ではなく参考比較として区別してください（0–100 スケール換算）。

| モデル | パラメータ数 | 語彙テーブル | 次元 | 総合平均 | STS | Clustering | Classification | Retrieval | Reranking |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Miidu-Embedding-v0.1`（全 28 タスク） | 26.4M | なし (0) | 768 | 64.45 *(5cat: 65.97)* | 80.70 | 46.68 | 67.54 | 59.28 | 75.65 |
| `Miidu-Embedding-v0.1`（標準 26 タスク） | 26.4M | なし (0) | 768 | 67.52 *(5cat: 67.52)* | 80.70 | 46.68 | 67.54 | 67.01 | 75.65 |
| `cl-nagoya/ruri-v3-30m`（公式公表値） | ~37M | あり (100K) | 256 | 74.51 | 82.48 | 52.12 | 74.80 | 78.08 | 93.00 |
| `google/embeddinggemma-2`（蒸留元・26 タスク） | 271.0M | あり (262K / 134.2M) | 768 | 71.73 *(5cat: 71.20)* | — | — | — | — | — |

非 Wiki 主体 17 タスク（`non_wiki_17`）の平均は 74.53 です。全 28 タスクの個別スコアは [`evaluation/README.md`](evaluation/README.md) および [`evaluation/jmteb_v1_28_results.csv`](evaluation/jmteb_v1_28_results.csv) を参照してください。

## 構成コンポーネント

本モデルは 3 つのコンポーネントで構成されます。

- Kaname（基盤エンコーダ, 15.3M params）: トークナイザーレス・テーブルフリーの階層型バイトエンコーダ
- Saguru（短文検索 LoRA, 1.4M params）: `query` / `doc` 役割別 LoRA アダプタ（ロード時に Kaname へ静的マージ）
- Tabanu（長文ラッパー, 9.6M params）: 固定 1,024 B チャンク分割と 3 層 Transformer 残差集約器

## 主な特徴

`nn.Embedding` の層数は 0 で、バイト埋め込みルックアップテーブル（`use_byte_table`）も無効です。未知語や新語、記号、コード断片でも語彙分割による劣化が起きません。総保存パラメータ数は 26,385,921（Kaname + Saguru + Tabanu）です。

1,024 B を超える入力は UTF-8 文字境界を保ちながら固定 1,024 B チャンクに分割し、Tabanu で単一ベクトルへ集約します。推論は `torch` と `numpy` のみで動作し、ロード時に `manifest.json` で全重みの SHA-256 整合性を自動検証します。

最終モデルの総学習時間は NVIDIA RTX 5070 1 枚で約 4.0 時間（14,363 秒。Kaname 約 3 時間 48 分、Saguru 約 3 分 22 秒、Tabanu 約 7 分 44 秒。凍結チャンク特徴キャッシュ生成を含めると約 4.1 時間、教師埋め込みキャッシュ生成および初期事前学習は別）です。

## リポジトリ構成

| ディレクトリ / ファイル | 内容 |
| --- | --- |
| [`miidu_embedding/`](miidu_embedding/) | 自己完結型の Python 推論パッケージ（`kaname/`, `saguru/`, `tabanu/`） |
| [`encode.py`](encode.py) | CLI 推論スクリプト |
| [`evaluation/`](evaluation/) | JMTEB v1 全 28 タスク評価結果（JSON / CSV / タスク別詳細） |
| [`benchmarks/`](benchmarks/) | JMTEB v1 全 28 タスクのベンチマーク再現コードおよび Colab ノートブック |
| [`docs/architecture.md`](docs/architecture.md) | アーキテクチャ解説・Mermaid 構造図・パラメータ内訳・速度/VRAM 実測 |
| [`training/`](training/) | 学習条件仕様（`training_config.yaml`）および学習スクリプト群 |

モデルウェイト（`Miidu-Kaname-v0.1.safetensors`, `Miidu-Saguru-v0.1.safetensors`, `Miidu-Tabanu-v0.1.safetensors`、`manifest.json`、`config.json`）は Hugging Face Hub からダウンロードして `--weights-dir` に指定してください。

## クイックスタート

### インストール

```bash
pip install -r requirements.txt
# パッケージとしてインストールする場合
pip install -e .
```

### CLI で推論

```bash
python -X utf8 encode.py --weights-dir path/to/weights --text "日本語の埋め込みを試す"
python -X utf8 encode.py --weights-dir path/to/weights --file document.txt --mode doc --profile unbounded > embedding.json
```

主なオプションは次のとおりです。

- `--weights-dir`: `manifest.json` と重みファイルを置いたディレクトリ
- `--mode`: `sym`（意味比較・既定）、`query`（検索クエリ）、`doc`（検索文書）
- `--profile`: `unbounded`（切り捨てなし・既定）、`deploy_8k`、`extrap_16k`、`stress_32k`
- `--device` / `--dtype`: `cpu` / `fp32`（既定）、または `cuda` / `bf16`

### Python から利用

```python
import torch
from miidu_embedding import load_model

model = load_model("path/to/weights", device="cpu")
with torch.inference_mode():
    embeddings = model.forward_texts(
        ["検索クエリ", "検索対象の文書"],
        mode=["query", "doc"],
        profile="unbounded",
    )
print(embeddings.shape)  # torch.Size([2, 768])
```

## 注意事項

本モデルはトークナイザーレス埋め込みアーキテクチャの初期公開版（研究プレビュー `v0.1`）です。非 Wiki 系 17 タスクは重複監査済みですが、Wikipedia 関連タスクについては継承 Wikipedia 学習資産との完全な非重複が未検証です。

## ライセンス

Copyright 2026 Natutubaki  
本リポジトリのコードおよびドキュメントは [Apache License 2.0](LICENSE) の下で公開されています。

- 蒸留元教師モデル: 公開モデルの重みは `google/embeddinggemma-2` からの知識蒸留により学習されています。利用にあたっては、蒸留元モデルの利用規約（Gemma Terms of Use および Gemma Prohibited Use Policy）にもご留意ください。
- 学習データ: 主に日本語 Wikipedia（CC BY-SA 4.0）、FineWeb2（ODC-By 1.0）、青空文庫（パブリックドメイン）などの公開コーパスを用いて学習しています。モデルウェイト自体には元テキストを収録していませんが、各データセットのライセンスに基づき学習に使用しています。

## 謝辞・開発について

本プロジェクトの設計・実装・実験およびドキュメント作成には AI 支援を利用しています。
