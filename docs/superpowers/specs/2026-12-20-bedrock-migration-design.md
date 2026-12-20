# demo-api を Amazon Bedrock（東京）で動かす 設計

対象は、LLM と埋め込みの差し替え、教材索引の作り直しまで。検索の改善、キャッシュ、AWS への配置は別の設計で扱う。

## 目的

- 発注書 PJT01「開発の進め方」の 3 作業（回答モデル、埋め込み、索引）を満たす
- 以後の改善を測るための「Bedrock での改善前の値」を取れる状態にする

## 満たすこと

- `LLM_PROVIDER=bedrock` で、教材検索つきのチャットが出典つきで動く
- `openai` と `gemini` の動作は変えない。設定を戻せば元どおり動く
- AWS の鍵をコード、`.env`、リポジトリに置かない
- 配布された索引を上書きしない。索引はコミットしない
- テストは AWS に接続せずに通る

## やらないこと

- Nova 向けのプロンプト調整、モデルの使い分け、プロンプトキャッシュ（改善前の値を測った後に行う）
- PDF の読み取り（配布索引に入っている本文を使う）
- 教材の検索方法の変更

## 確認済みの事実（2026-12-20、ap-northeast-1）

| 対象 | 結果 |
|---|---|
| `amazon.nova-lite-v1:0` | 応答あり。東京リージョン内で動く |
| `apac.amazon.nova-micro-v1:0` | 応答あり。アジア太平洋の他リージョンで処理されることがある |
| `amazon.titan-embed-text-v2:0` | 応答あり。1024 次元 |
| 利用枠（クォータ） | 権限がなく読めない |
| 配布索引 | チャンク 9,307 件、最長 867 文字、空のチャンクなし |

ツール呼び出しは、本番と同じシステムプロンプトと仮の検索結果で、各モデル 4 問ずつ試した（回数が少ないので目安）。

| 見たこと | Nova Lite | Nova Micro |
|---|---|---|
| 検索ツールを呼ぶ | 4/4 | 4/4 |
| 根拠の申告（`record_answer_basis`）をツールとして呼ぶ | 4/4 | 3/4 |
| 本文に `<thinking>…</thinking>` が混ざる | 4/4 | 4/4 |
| 申告を本文に文字で書く | 1/4 | 1/4 |

プロンプトで `<thinking>` と文字での申告を禁じる 1 文を足しても、混入は 8/8 のままで、申告をツールとして呼ぶ回数はむしろ減った（Lite 1/4、Micro 2/4）。

## 方法の比較

| 方法 | 利点 | 欠点 |
|---|---|---|
| **A. 既存の `LlmProvider` に Bedrock を足す（採用）** | OpenAI と Gemini をそのまま残せ、同じ条件で比べられる | 設定が増える |
| B. OpenAI の実装を Bedrock に置き換える | コードが少ない | 改善前後を比べられず、戻すのも難しい |
| C. LiteLLM などの中継を挟む | 提供元を増やしやすい | 動かすものが増える。今は 1 つ足せれば足りる |

## 設計

### 設定（`src/config.py`）

| 環境変数 | 既定値 | 内容 |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `bedrock` を選べるようにする |
| `AWS_REGION` | `ap-northeast-1` | Bedrock を呼ぶリージョン |
| `AWS_PROFILE` | なし | 使う AWS プロファイル。なければ AWS の標準の順序で認証情報を探す（Lambda などでは実行ロールが使われる） |
| `ANSWER_AGENT_MODEL_NAME` | なし（必須） | 例: `amazon.nova-lite-v1:0` |

- `.env` の値は boto3 に自動では渡らないため、設定から読んで明示的に渡す
- Bedrock には API キーがないので、起動時の検証を提供元ごとに分ける。Bedrock では認証情報が見つかるかを確かめ、なければ `aws sso login` を案内して止める
- ログインの期限切れは通信しないと分からないため、起動時には調べない。質問時に、既存の「予期しないエラー」として画面に出る。理由はサーバのログで分かる（README に対処を書く）

### 回答モデルと埋め込み

- `src/infrastructure/llm_provider.py` に `BedrockLlmProvider` を足す。回答モデルは Pydantic AI の `BedrockConverseModel` を使う
- `src/infrastructure/embeddings.py` に `BedrockEmbedder` を足す。モデルは Titan Text Embeddings V2（1024 次元）。Pydantic AI の Bedrock 埋め込みを使い、同時実行数の制御も任せる
- 依存は `pydantic-ai-slim[bedrock]`（boto3 を含む）を demo-api に足す

### 思考の文章の除去

- Nova は回答の前に `<thinking>…</thinking>` を本文として返す。Pydantic AI の Bedrock 対応はこれを取り除かないので、そのままでは受講者に見える
- `src/infrastructure/leading_thinking_filter.py` で boto3 のクライアントを包み、`converse_stream` の応答から取り除く。`chat-core` は変えない
- 取り除くのは、本文のまとまり（content block）の先頭にあるものだけ。回答の途中で `<thinking>` というタグを説明する文は消さない

### 索引の作り直し（`scripts/reembed_index.py`）

```bash
uv run python scripts/reembed_index.py --source data/index.sqlite --output data/index.bedrock.sqlite
```

- 元の索引の教材、本文、チャンクを、ID も含めてそのまま写し、埋め込みとモデルの記録だけを `LLM_PROVIDER` のものに替える。ID が同じなので、検索結果を OpenAI 版と直接比べられる
- 元と出力が同じパスなら止める
- `pnpm dev` は今、`.env` の `INDEX_DB_PATH` を読まずに既定の索引を使う。`.env` だけで Bedrock 用の索引に切り替えられるよう直す
- 途中で失敗しても不完全な索引を残さないよう、一時ファイルに書き、全件終わってから改名する
- サーバは `INDEX_DB_PATH=data/index.bedrock.sqlite` で使う。取り違えは、既存の埋め込みモデルの照合が起動時に止める

### 文書

`apps/demo-api/README.md`、`.env.example`、ルートの `README.md` に Bedrock の手順を足す。追加した依存とライセンスも書く。

## 確かめ方

1. 自動テスト（失敗するテストを先に書く）: 設定の検証、提供元の選択、埋め込みの次元と順序、索引の写し（件数、ID、モデルの記録、途中失敗時に出力が残らないこと）
2. 既存の `pytest`、`ruff`、`pnpm test`、`pnpm lint` が通る
3. 実機: 元と新しい索引のチャンク件数が 9,307 で一致し、質問 3 問に出典つきの回答が返る

## 心配な点

| 点 | 対応 |
|---|---|
| Nova が根拠の申告を文字で書き、出典が出ないことがある | この設計では直さない。改善前の値として頻度を測り、次の設計で扱う |
| 索引作成中に利用枠に達する | 同時実行数を抑え、失敗したら時間をおいてやり直す |
| 本家の PR #16 が同じエンジンを変更中 | この設計では `chat-core` を変えない |
