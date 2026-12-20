# demo-api の Bedrock 対応 実装計画

> 実装後の変更: 実機で思考の文章が回答の後にも現れたため、Task 3 の除去を「先頭だけ」から「行の先頭から始まるものすべて」に変え、`leading_thinking_filter.py` を `thinking_filter.py` に改めた。今の仕様は設計書を参照。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `LLM_PROVIDER=bedrock` で、教材検索つきのチャットを東京リージョンの Nova と Titan で動かす。

**Architecture:** 既存の `LlmProvider` に Bedrock の実装を足す。回答と埋め込みは、1 つの boto3 クライアントを Pydantic AI に渡して呼ぶ。索引は配布版を写し、埋め込みだけを差し替えた別ファイルを作る。

**Tech Stack:** Python 3.13、Pydantic AI 2.63（`bedrock` extra）、boto3、sqlite3、pytest、ruff、bash

**Spec:** `docs/superpowers/specs/2026-12-20-bedrock-migration-design.md`

## Global Constraints

- リージョンの既定は `ap-northeast-1`。回答モデルの例は `amazon.nova-lite-v1:0`、埋め込みは `amazon.titan-embed-text-v2:0`（1024 次元）
- `openai` と `gemini` の動作は変えない。`packages/chat-core` は変更しない
- AWS の鍵、アカウント ID、メールアドレスを、コード・文書・コミットに書かない
- `data/` の中身（索引、トレース、教材の引用）はコミットしない。配布索引 `data/index.sqlite` は書き換えない
- 自動テストは AWS に接続しない
- コメント、docstring、テスト名、コミットメッセージは日本語。コミットは Conventional Commits 形式で、末尾に `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` を付ける
- 作業ブランチは `feat/bedrock-provider`
- 下の `uv run` は、断りがなければ `apps/demo-api` で実行する

## Review Focus

1. 回答の途中で `<thinking>` タグを説明する文がある → 消さずに表示する（Task 3）
2. タグが細切れに届く（`<thin` と `king>`） → 断片も画面に漏らさない（Task 3）
3. `.env` の `AWS_PROFILE` に存在しない名前を書いた → Python の例外ではなく、直し方を示して止まる（Task 1）
4. 索引の作成が途中で失敗した → 前に作った出力を壊さず、作りかけも残さない（Task 4）
5. `.env` に `INDEX_DB_PATH=data/index.bedrock.sqlite` と書いて `pnpm dev` した → その索引が使われる（Task 5）

## ファイル構成

| ファイル（`apps/demo-api/` から） | 役割 |
|---|---|
| `src/config.py`（変更） | AWS の設定項目、提供元ごとのキーの検証 |
| `src/infrastructure/bedrock_client.py`（新規） | 設定から boto3 クライアントを作り、認証情報の有無を確かめる |
| `src/infrastructure/leading_thinking_filter.py`（新規） | 応答の先頭の思考の文章を取り除く |
| `src/infrastructure/embeddings.py`（変更） | `BedrockEmbedder` |
| `src/infrastructure/llm_provider.py`（変更） | `BedrockLlmProvider` |
| `src/infrastructure/index_reembedder.py`（新規） | 索引を写して埋め込みを替える |
| `scripts/reembed_index.py`（新規） | 上の CLI |
| `scripts/check_settings.py`、`/scripts/dev.sh`（変更） | `.env` の `INDEX_DB_PATH` を `pnpm dev` に反映 |

---

### Task 1: AWS の設定とクライアント

**Files:**
- Modify: `pyproject.toml`、`/uv.lock`、`src/config.py`、`src/main.py`、`src/infrastructure/llm_provider.py`
- Create: `src/infrastructure/bedrock_client.py`
- Test: `tests/test_bedrock_client.py`（既存の `tests/test_startup.py` は変更なしで通ること）

**Interfaces:**
- Produces:
  - `LlmProviderName = Literal["openai", "gemini"]` は、このタスクでは変えない（`bedrock` は動くようになる Task 3 で足す）
  - `AgentSettings.aws_region: str = "ap-northeast-1"`、`AgentSettings.aws_profile: str = ""`
  - `AgentSettings.require_openai_api_key() -> str`、`require_gemini_api_key() -> str`（`require_api_key` は削除。Bedrock にキーを求める呼び方をできなくする）
  - `create_bedrock_client(*, region: str, profile: str) -> BedrockRuntimeClient`。認証情報がなければ `RuntimeError`

- [ ] **Step 1: ブランチを作り、今のテストが通ることを確かめる**

```bash
git switch -c feat/bedrock-provider
cd apps/demo-api && uv sync --all-extras && uv run pytest -q && uv run ruff check .
```

Expected: すべて PASS。失敗があれば、先に原因を報告する

- [ ] **Step 2: 設計書と計画をコミットする**（`docs/superpowers/` の 2 ファイル。`docs: Bedrock 対応の設計と実装計画を追加する`）

- [ ] **Step 3: 依存を足す**

`pyproject.toml` の `dependencies` に `"pydantic-ai-slim[bedrock]>=2.63.0,<3.0.0"` を足し、`uv lock` と `uv sync --all-extras` を実行する。`git diff uv.lock` で、増えるのが boto3 とその依存だけで、既存の版が変わっていないことを確かめる。

- [ ] **Step 4: 失敗するテストを書く**

`tests/test_bedrock_client.py`。autouse の fixture で開発者の環境を切り離す: `AWS_PROFILE`、`AWS_ACCESS_KEY_ID`、`AWS_SECRET_ACCESS_KEY`、`AWS_SESSION_TOKEN`、`AWS_BEARER_TOKEN_BEDROCK` を消し、`AWS_CONFIG_FILE` と `AWS_SHARED_CREDENTIALS_FILE` を `tmp_path` の存在しないファイルに、`AWS_EC2_METADATA_DISABLED` を `true` にする。

```python
def test_認証情報があれば指定したリージョンのクライアントを作る(self, monkeypatch) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fake-id")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake-secret")
    client = create_bedrock_client(region="ap-northeast-1", profile="")
    assert client.meta.region_name == "ap-northeast-1"
    assert client.meta.service_model.service_name == "bedrock-runtime"

def test_認証情報がなければログイン方法を示して失敗する(self) -> None:
    with pytest.raises(RuntimeError, match="aws sso login"):
        create_bedrock_client(region="ap-northeast-1", profile="")

def test_存在しないプロファイルなら名前を示して失敗する(self) -> None:
    with pytest.raises(RuntimeError, match="no-such-profile"):
        create_bedrock_client(region="ap-northeast-1", profile="no-such-profile")
```

- [ ] **Step 5: 失敗を確かめる** — `uv run pytest tests/test_bedrock_client.py -q`。Expected: `ModuleNotFoundError: src.infrastructure.bedrock_client`

- [ ] **Step 6: `create_bedrock_client` を実装する**

`boto3.Session(region_name=region, profile_name=profile or None)` を作り、`get_credentials()` が `None` なら `RuntimeError`。`botocore.exceptions.ProfileNotFound` も `RuntimeError` に替える。クライアントは `Config(retries={"mode": "standard", "total_max_attempts": 5})` で作る。案内文には `LLM_PROVIDER=bedrock`、`AWS_PROFILE`、`aws sso login --profile <プロファイル名>` を含める。

- [ ] **Step 7: 設定項目を足し、`require_api_key` を 2 つに分ける**

既存のエラー文（`LLM_PROVIDER=gemini` などを含む）は変えない。`create_llm_provider` は分岐の中で対応するメソッドを呼ぶ。`main.validate_settings` は `settings.require_api_key()` の代わりに `create_llm_provider(settings)` を呼び、検証を 1 か所にまとめる。

- [ ] **Step 8: 全体を確かめてコミットする**

Run: `uv run pytest -q && uv run ruff check . && uv run ruff format --check .`
Expected: PASS
Commit: `feat(demo-api): Bedrock を呼ぶ AWS の設定とクライアントを追加する`

---

### Task 2: Titan の埋め込み

**Files:**
- Modify: `src/infrastructure/embeddings.py`
- Test: `tests/test_bedrock_embeddings.py`

**Interfaces:**
- Consumes: Task 1 の `BedrockRuntimeClient`
- Produces: `BEDROCK_EMBEDDING_MODEL = EmbeddingModel(name="amazon.titan-embed-text-v2:0", dimensions=1024)`、`BedrockEmbedder(client)`（`Embedder` Protocol を満たす）

- [ ] **Step 1: 失敗するテストを書く**

`invoke_model(**kwargs)` を記録する偽クライアントを使う。応答は `{"body": io.BytesIO(json), "ResponseMetadata": {"HTTPHeaders": {"x-amzn-bedrock-input-token-count": "1"}}}`、JSON は `{"embedding": [float(len(inputText)), 0.5], "inputTextTokenCount": 1}`。

```python
async def test_質問をTitanで1024次元を指定して埋め込む(self) -> None:
    vector = await BedrockEmbedder(client).embed("質問です")
    assert vector == [4.0, 0.5]
    (call,) = client.calls
    assert call["modelId"] == "amazon.titan-embed-text-v2:0"
    assert json.loads(call["body"])["dimensions"] == 1024

async def test_先の応答が遅れても入力の順に埋め込みを返す(self) -> None:
    # 偽クライアントは、1 件目だけ 0.05 秒待ってから返す
    vectors = await BedrockEmbedder(client).embed_batch(["あ", "いい", "ううう"])
    assert vectors == [[1.0, 0.5], [2.0, 0.5], [3.0, 0.5]]

def test_埋め込みの種類はTitanの埋め込みモデルである(self) -> None:
    assert BedrockEmbedder(client).model == BEDROCK_EMBEDDING_MODEL
```

- [ ] **Step 2: 失敗を確かめる** — `uv run pytest tests/test_bedrock_embeddings.py -q`。Expected: `ImportError`

- [ ] **Step 3: `BedrockEmbedder` を実装する**

Pydantic AI の `BedrockEmbeddingModel` に `BedrockProvider(bedrock_client=client)` と `BedrockEmbeddingSettings(dimensions=1024, bedrock_max_concurrency=5)` を渡す。`embed` は `input_type="query"`、`embed_batch` は `"document"`。モジュールの docstring も 3 つの提供元に合わせて直す。

- [ ] **Step 4: 全体を確かめてコミットする**（Task 1 Step 8 と同じコマンド）

Commit: `feat(demo-api): Titan による埋め込みを追加する`

---

### Task 3: Nova の回答モデルと思考の文章の除去

**Files:**
- Create: `src/infrastructure/leading_thinking_filter.py`
- Modify: `src/config.py`、`src/infrastructure/llm_provider.py`、`src/main.py`
- Test: `tests/test_leading_thinking_filter.py`、`tests/test_llm_provider.py`、`tests/test_startup.py`、`tests/test_check_settings_script.py`

**Interfaces:**
- Consumes: `create_bedrock_client`、`BedrockEmbedder`
- Produces:
  - `strip_leading_thinking(events: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]`
  - `LeadingThinkingStrippedClient(client)`: `converse_stream` の戻り値の `stream` だけを差し替え、ほかの属性は元のクライアントに任せる
  - `BedrockLlmProvider(client: BedrockRuntimeClient)`
  - `LlmProviderName = Literal["openai", "gemini", "bedrock"]`

- [ ] **Step 1: 除去のテストを書く**

`text_events(*deltas)` は、`contentBlockDelta`（`contentBlockIndex` は 0）を並べ、最後に `contentBlockStop` を付ける補助関数。`joined(events)` は `delta.text` をつなげる。

```python
@pytest.mark.parametrize(
    ("deltas", "expected"),
    [
        (["<thinking>考え</thinking>\n", "答え"], "答え"),
        (["<thin", "king>考", "え</thin", "king>\n\n答", "え"], "答え"),
        (["\n<thinking>一</thinking>\n<thinking>二</thinking>答え"], "答え"),
        (["<thinking>閉じないまま終わる"], ""),
        (["<thin"], "<thin"),
        (["タグの例は `<thinking>x</thinking>` です"], "タグの例は `<thinking>x</thinking>` です"),
        (["<b>太字</b>"], "<b>太字</b>"),
    ],
)
def test_先頭の思考の文章だけを取り除く(self, deltas, expected) -> None:
    assert joined(strip_leading_thinking(text_events(*deltas))) == expected

def test_思考が終わった後の本文は待たずに流す(self) -> None:
    # 入力を 1 件ずつ消費し、「答」が届いた時点で「答」が出力されていることを確かめる

def test_ブロックが変わると先頭の判定をやり直す(self) -> None:
    # index 0 と 1 の両方が <thinking>…</thinking> で始まる → どちらからも消える

def test_ツール呼び出しなど本文以外のイベントは変えずに通す(self) -> None:
    # contentBlockStart(toolUse)、toolUse の delta、messageStop、metadata が同じ順序と内容で出る
```

- [ ] **Step 2: 失敗を確かめる** — `uv run pytest tests/test_leading_thinking_filter.py -q`。Expected: `ModuleNotFoundError`

- [ ] **Step 3: 除去を実装する**

ブロックごとに「先頭を判定中・思考の中・通過」の 3 状態を持つ。判定中は、空白を除いた文字列が `<thinking>` の途中までと一致する間だけ保留する。思考が閉じたら続く空白を捨てて判定中に戻す。ブロックの終わりに判定中の保留が残っていれば、`contentBlockStop` の前に本文として出す。空の本文になったイベントは出さない。

- [ ] **Step 4: 提供元のテストを書く**

```python
# tests/test_llm_provider.py。クライアントは偽物を渡す
def test_BedrockではNovaとTitanを使う(self) -> None:
    provider = BedrockLlmProvider(client)
    model = provider.create_chat_model("amazon.nova-lite-v1:0")
    assert isinstance(model, BedrockConverseModel)
    assert model.model_name == "amazon.nova-lite-v1:0"
    assert isinstance(provider.create_embedder(), BedrockEmbedder)

async def test_Bedrockの回答に思考の文章が混ざらない(self) -> None:
    # 偽の converse_stream が messageStart、<thinking>考え</thinking>\n、答え、messageStop(end_turn)、metadata を返す
    # Agent(model).run_stream("質問") で得た全文が "答え" になる
```

- `tests/test_startup.py`: Bedrock で認証情報があれば `validate_settings` が通る。なければ `aws sso login` を含む `RuntimeError`。`ANSWER_AGENT_MODEL_NAME` が空なら `例: amazon.nova-lite-v1:0` を示す。`tests/test_bedrock_client.py` の環境の切り離しを `conftest.py` の fixture `isolated_aws_env` に移し、両方で使う
- `tests/test_check_settings_script.py`: 期待する選択肢の表示を `'openai', 'gemini' or 'bedrock'` に変える

- [ ] **Step 5: 失敗を確かめる** — 上の 3 ファイルを実行する。Expected: `BedrockLlmProvider` の `ImportError` と、選択肢の不一致

- [ ] **Step 6: `BedrockLlmProvider` を実装する**

回答モデルには `BedrockProvider(bedrock_client=LeadingThinkingStrippedClient(client))` を、埋め込みには元のクライアントを渡す。`create_llm_provider` に `bedrock` の分岐、`_EXAMPLE_MODEL_NAMES` に `"bedrock": "amazon.nova-lite-v1:0"` を足す。

- [ ] **Step 7: 全体を確かめてコミットする**

Commit: `feat(demo-api): Bedrock の Nova で回答できるようにする`

---

### Task 4: 索引の埋め込みの差し替え

**Files:**
- Create: `src/infrastructure/index_reembedder.py`、`scripts/reembed_index.py`
- Modify: `scripts/build_index.py`（「API キーが必要です」を、AWS の認証も含む文に直す）
- Test: `tests/test_index_reembedder.py`、`tests/test_reembed_index_script.py`

**Interfaces:**
- Consumes: `Embedder`、`connect_index`、`create_llm_provider`
- Produces: `async def reembed_index(source: Path, output: Path, embedder: Embedder) -> int`（差し替えたチャンク数を返す）、`class SameIndexPathError(Exception)`、`main(argv: list[str] | None = None) -> int`

- [ ] **Step 1: 失敗するテストを書く**

既存の fixture `index_path` と、`FakeEmbedder(EmbeddingModel(name="other", dimensions=16))` を使う。

| テスト名 | 確かめること |
|---|---|
| `test_教材と本文とチャンクをIDも含めてそのまま写す` | `courses`、`lectures`、`materials`、`blocks` の全行と、`chunks` の `id, block_id, chunk_idx, chunk_text` が元と一致 |
| `test_埋め込みとモデルの記録を差し替える` | 全チャンクの BLOB が `16 * 4` バイトで、`ensure_index_embedding_model(conn, other)` が通る。戻り値がチャンク数と一致 |
| `test_元の索引は変わらない` | 元ファイルのバイト列が実行前後で同じ |
| `test_元と出力が同じファイルなら止める` | 同じパスと、元を指すシンボリックリンクの両方で `SameIndexPathError`。元は変わらない |
| `test_途中で失敗しても前の出力を残し作りかけを消す` | 2 回目の `embed_batch` で例外を出す埋め込みを使う（1 回の件数はモジュールの定数を `monkeypatch` で 1 にする）。既存の出力の中身が変わらず、ディレクトリに余分なファイルがない |
| `test_認証情報がなければ設定方法を示して失敗する`（CLI） | `LLM_PROVIDER=gemini` でキーなし → 終了コード 1、標準エラーに `GEMINI_API_KEY`、出力なし |
| `test_元の索引がなければ理由を示して失敗する`（CLI） | 終了コード 1、標準エラーに `教材索引が見つかりません` |

- [ ] **Step 2: 失敗を確かめる** — `uv run pytest tests/test_index_reembedder.py tests/test_reembed_index_script.py -q`。Expected: `ModuleNotFoundError`

- [ ] **Step 3: `reembed_index` を実装する**

`connect_index(source)` で開き（版の照合を兼ねる）、`Connection.backup` で `<output 名>.partial` に写す。100 件ずつ `embed_batch` して `chunks.embedding` を更新し、`index_meta` の `embedding_model` と `embedding_dimensions` を書き換える。`VACUUM` の後に閉じ、`Path.replace` で出力に改名する。失敗時は `.partial` を消して例外を伝える。

- [ ] **Step 4: CLI を実装する**

引数は `--source` と `--output`（どちらも必須）。`build_index.py` の形にそろえ、終わったら出力先、埋め込みのモデルと次元、チャンク数を表示する。想定したエラー（`RuntimeError`、`SameIndexPathError`、`IndexNotFoundError`、`IndexSchemaMismatchError`）は標準エラーに出して 1 を返す。

- [ ] **Step 5: 全体を確かめてコミットする**

Commit: `feat(demo-api): 配布された索引の埋め込みを作り直せるようにする`

---

### Task 5: `pnpm dev` で `.env` の索引を使う

**Files:**
- Modify: `scripts/check_settings.py`、`/scripts/dev.sh`
- Test: `tests/test_check_settings_script.py`、`tests/test_dev_script.py`

**Interfaces:**
- Produces: `python scripts/check_settings.py --index-db-path` が、`AgentSettings().index_db_path` を 1 行で出力し 0 を返す。引数なしの動作は変えない

- [ ] **Step 1: 失敗するテストを書く**

`_run_dev` に、シェルの環境変数を足す引数 `extra_env: dict[str, str] | None = None` を加える。偽の `uv` は、`uvicorn` の起動時に `INDEX_DB_PATH` を `$INDEX_LOG` のファイルへ書くように変える。

- `.env` が `INDEX_DB_PATH=data/index.bedrock.sqlite` で、そのファイルがある → demo-api が起動し、渡る値が `<demo-api>/data/index.bedrock.sqlite`
- `.env` がそのファイルを指すが、ファイルがない → モックモードになり、案内にそのパスが出る
- シェルの `INDEX_DB_PATH` と `.env` の両方がある → シェルの値を使う
- どちらもない → 今までどおり `<demo-api>/data/index.sqlite`

- [ ] **Step 2: 失敗を確かめる** — `uv run pytest tests/test_dev_script.py tests/test_check_settings_script.py -q`。Expected: `.env` の値を使う 2 件が FAIL

- [ ] **Step 3: 実装する**

`dev.sh` は、`uv` があり `INDEX_DB_PATH` が未設定のときだけ `--index-db-path` で値を読む。相対パスは `$DEMO_API_DIR` からとみなす。読めなければ今の既定値を使う（設定の誤りは、既存の確認が案内する）。変数の直後に全角文字が続く箇所は `${INDEX_DB_PATH}` と書く（本家の Issue #3 と同じ、bash 3.2 での失敗を避ける）。

- [ ] **Step 4: 全体を確かめてコミットする**

Commit: `fix(dev): pnpm dev が .env の INDEX_DB_PATH を使うようにする`

---

### Task 6: 手順の文書

**Files:**
- Modify: `README.md`、`.env.example`、`/README.md`

- [ ] **Step 1: `apps/demo-api/README.md` に「Amazon Bedrock で動かす」を足す**

内容: `aws sso login`、`.env` の例（下）、`reembed_index.py` の実行、`pnpm dev`。Nova Micro は `apac.amazon.nova-micro-v1:0` で呼び、アジア太平洋の他リージョンで処理されることがある。OpenAI に戻す方法。困ったときの表に、ログイン切れ（画面は「予期しないエラー」、ログに `Token has expired`）と利用枠の上限（`ThrottlingException`）を書く。設定の一覧、埋め込みモデルの照合の表、構成の一覧にも Bedrock を足す。

```bash
LLM_PROVIDER=bedrock
AWS_PROFILE=<プロファイル名>
AWS_REGION=ap-northeast-1
ANSWER_AGENT_MODEL_NAME=amazon.nova-lite-v1:0
INDEX_DB_PATH=data/index.bedrock.sqlite
```

- [ ] **Step 2: `.env.example` にコメントの例を、`/README.md` の「いま動かせるもの」と「必要なもの」に Bedrock を足す**。追加した依存として `pydantic-ai-slim[bedrock]`（MIT）と `boto3`（Apache-2.0）、使う理由を demo-api の README に書く。ライセンスは、入れたパッケージのメタデータで確かめてから書く

- [ ] **Step 3: コミットする** — `docs(demo-api): Bedrock で動かす手順を追加する`

---

### Task 7: 実機での確認

コミットするのは設計書への追記だけ。ほかの結果は `data/`（Git の対象外）に置く。

- [ ] **Step 1: 100 件で時間を見積もる** — 配布索引のチャンク 100 件を Titan で埋め込み、所要時間と失敗の有無を見る。全 9,307 件の見込み時間を出してから進む

- [ ] **Step 2: 索引を作る**

```bash
LLM_PROVIDER=bedrock AWS_PROFILE=<プロファイル名> \
  uv run python scripts/reembed_index.py --source data/index.sqlite --output data/index.bedrock.sqlite
```

Expected: チャンク 9,307 件。`data/index.sqlite` の SHA-256 が実行前後で同じ。`ThrottlingException` が出たら、時間をおいてやり直す

- [ ] **Step 3: 別のポートとデータベースで起動する**

`LLM_PROVIDER=bedrock`、`AWS_PROFILE`、`ANSWER_AGENT_MODEL_NAME=amazon.nova-lite-v1:0`、`INDEX_DB_PATH=data/index.bedrock.sqlite`、`CHAT_DB_PATH=data/chat_bedrock.sqlite`、`QURI_TRACE=1`、`QURI_TRACE_FILE=data/traces_bedrock.jsonl` を渡し、`uvicorn` を 8002 で起動する。

- [ ] **Step 4: 第9回の宿題で ○ だった 3 問（#1、#6、#20）を `/v1/chat` に送る**

確かめること: 3 問ともエラーなく終わる。本文に `<thinking>` がない。検索結果が 1 件以上ある。少なくとも 1 問で出典が出る。出典が出ない回答があれば、根拠の申告を文字で書いていないかをトレースで見て記録する。

- [ ] **Step 5: OpenAI の設定に戻して 1 問送り、これまでどおり出典つきで返ることを確かめる**（OpenAI の API 料金がかかる）

- [ ] **Step 6: 全体のテストを流す**（互いに依存しないので並列でよい）

`apps/demo-api`、`packages/chat-core`、`packages/chat-presentation-adapters` の `pytest` と `ruff`、ルートの `pnpm test` と `pnpm lint`。`uv run` は `.venv` を共有するので、先にルートで `uv sync --all-packages --all-extras` を 1 回実行し、以後は `uv run --no-sync` を使う。

- [ ] **Step 7: 件数、所要時間、3 問の結果を設計書の「確認済みの事実」に足してコミットする**

教材の本文と回答の全文は書かない。
Commit: `docs: Bedrock での動作確認の結果を記録する`
