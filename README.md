# open-quri

## 最終課題での取り組み

東京大学松尾・岩澤研究室「AIエンジニアリング実践講座 2026」最終課題 PJT01 の成果物です。元の open-quri の説明は、この節の後の「[いま動かせるもの](#いま動かせるもの)」から始まります。

**教材チャットの回答の手順を変え、安価なモデル（Amazon Nova Lite）でも、教材にもとづく回答を出典つきで速く返せるようにしました。**

| 同じ 22 問を 3 回ずつ（Nova Lite、東京リージョン） | 元の方式 | 追加した方式 |
|---|---|---|
| 正しい回答（平均） | 3.3 問 | **16.0 問** |
| 誤った回答（平均） | 12.0 問 | **1.0 問** |
| 受講者に見える出典が出た（教材に答えがない 1 問を除く） | 34/63 | **58/63** |
| 最初の文字が出るまで（中央値） | 1.16 秒 | **0.43 秒** |
| 1 問あたりの費用（回答のモデルの分） | 約 0.00074 ドル | **約 0.00030 ドル** |

採点は、基準を先に決め、方式名を隠して AI が行いました。人による採点との一致はまだ確かめていません。残りの「一部正しい」回答や 95 パーセンタイルの値は、[設計書](docs/superpowers/specs/2026-12-20-retrieval-first-answer-design.md)にあります。

年間 20 万人の半数が 60 問ずつ使うと仮定した場合、回答のモデルの費用は、本番と同じモデル（GPT-5.6 Luna）と元の方式の月 約 1,860 ドルから、**約 150 ドル**に下がる見込みです。ログインや配信などを含めた全体でも月 約 500 ドルです（[費用試算](docs/cost-estimate.md)）。

### ① 取り組んだテーマと内容

**テーマ 2「RAG の応答品質・速度・コストの最適化」**を選びました。年間 20 万人規模で使うには安価なモデルが必要ですが、モデルを替えるだけでは使いものにならなかったためです。

- **本番と同じモデル（GPT-5.6 Luna）は、遅く、エラーも出た。** 手元の環境で、元の方式に 22 問を送ると、最初の文字まで中央値で 8.17 秒かかり、3 問は回答エラーになりました
- **Nova Lite に替えると速く安くなるが、正しい回答は 22 問中 3.3 問に減った。** 出典が出ない、検索せずに作り話をする、内部の記号が本文に出る、という失敗が目立ちました

元の方式は、検索するかどうか、何を根拠にしたかの申告まで、モデルに任せています。小さなモデルはこの手順を守りきれません。そこで、手順はアプリが決め、モデルには「渡された資料で答えること」だけを任せる方式にしました。

### ② 追加・改善した機能

**先に検索してから 1 回で答える方式（`ANSWER_FLOW=retrieval_first`）**

```mermaid
flowchart LR
    Q[質問] --> K[キーワード検索]
    Q --> V[ベクトル検索]
    K --> M[上位 8 件を選び<br/>番号を付ける]
    V --> M
    M --> L[モデルを 1 回だけ呼ぶ]
    L --> C[本文の番号を読み取り<br/>出典に変える]
    C --> A[回答と出典]
```

- 質問に「第3回」などとあれば、その回の教材を優先します。その回の教材がなければ、ほかの回の内容で答えず「ない」と伝え、関係のない出典も出しません
- 根拠が講義の文字起こしだけのときは、配布資料では確かめられないという断りを回答の末尾に付けます
- 検索に失敗したときは、一般知識で補わず、教材を参照できなかったと伝えます

**Amazon Bedrock への対応（`LLM_PROVIDER=bedrock`）**

- 回答は Amazon Nova、質問と教材の埋め込みは Amazon Titan で動きます。AWS のログインを使うので、API キーは要りません
- 配布された教材索引を残したまま、Titan 用の索引を別のファイルに作るコマンドを追加しました
- Nova が本文に書く思考の文章（`<thinking>`）を、受講者に見せないように取り除きます

**方式を比べる測定の道具（`evaluate_answers.py`）**

- 同じ質問を繰り返し送り、方式名を隠した採点用の文書を作り、結果を集計します。プロンプトやモデルを変えたときの比較にも使えます

### ③ 起動手順

画面だけを見る場合は、元と同じく `pnpm install` と `pnpm dev:mock` で起動します。API キーも教材も要りません。

教材チャットを Bedrock で動かす手順は次のとおりです。必要なツールは「[必要なもの](#必要なもの)」を参照してください。**元の手順に 3 と 4 が加わり、5 の設定が変わります。**

1. 依存を入れる

   ```bash
   git clone https://github.com/lightuse/open-quri.git
   cd open-quri
   pnpm install
   ```

2. 講座で配布された `data/` を `apps/demo-api/` に置く（教材と索引は、このリポジトリに含めていません）

3. AWS にログインする

   ```bash
   aws sso login --profile <プロファイル名>
   ```

4. Titan 用の索引を作る（9,307 件で約 15 分。最初の 1 回だけ）

   ```bash
   cd apps/demo-api
   LLM_PROVIDER=bedrock AWS_PROFILE=<プロファイル名> uv run python scripts/reembed_index.py \
     --source data/index.sqlite --output data/index.bedrock.sqlite
   cd ../..
   ```

5. `apps/demo-api/.env` を作り、次を書く

   ```bash
   LLM_PROVIDER=bedrock
   AWS_PROFILE=<プロファイル名>
   AWS_REGION=ap-northeast-1
   ANSWER_AGENT_MODEL_NAME=amazon.nova-lite-v1:0
   ANSWER_FLOW=retrieval_first
   INDEX_DB_PATH=data/index.bedrock.sqlite
   ```

6. `pnpm dev` を実行し、http://localhost:5173 を開く

元の方式と比べるときは `ANSWER_FLOW=agent` にします。OpenAI でも、元の設定に `ANSWER_FLOW=retrieval_first` を足せば新しい方式で動きます。うまく動かないときは、[demo-api の README](apps/demo-api/README.md#amazon-bedrock-で動かす)に症状ごとの対処があります。

### ④ 元の open-quri からの主な変更点

| 変更 | 場所 |
|---|---|
| 先に検索してから答える手順、出典の番号の読み取り | [`packages/chat-core`](packages/chat-core/src/quri_chat_core/infrastructure/retrieval_first_engine.py) |
| キーワードと意味の近さを合わせた検索 | [`hybrid_material_search.py`](apps/demo-api/src/infrastructure/retrieval/hybrid_material_search.py) |
| Bedrock の回答モデルと埋め込み、思考の文章の除去 | [`apps/demo-api/src/infrastructure`](apps/demo-api/src/infrastructure) |
| 索引の作り直し | [`reembed_index.py`](apps/demo-api/scripts/reembed_index.py) |
| 測定の道具と質問 37 問 | [`evaluate_answers.py`](apps/demo-api/scripts/evaluate_answers.py)、[`questions.json`](apps/demo-api/eval/questions.json) |
| `pnpm dev` が `.env` の `INDEX_DB_PATH` を使う | [`scripts/dev.sh`](scripts/dev.sh) |

**変えていないもの**: 画面（learning-app）、API の形、元の回答エンジン、既定の設定（OpenAI と元の方式）。新しい機能は、設定で選んだときだけ動きます。

追加したライブラリ:

| ライブラリ | ライセンス | 理由 |
|---|---|---|
| `pydantic-ai-slim[bedrock]` | MIT | 使用中の Pydantic AI の Bedrock 対応をそのまま使い、呼び出しを自作しないため |
| `boto3`（上の依存） | Apache-2.0 | AWS の呼び出しに必要なため |
| `numpy` | BSD-3-Clause ほか | 質問と全教材の比較を Python のループで行うと、1 回に 1 秒以上かかるため |

### ⑤ 特に評価してほしいポイント

1. **改善の効果を、モデルの差と分けて確かめたこと。** 同じ 22 問を、Nova Lite と GPT-5.6 Luna の両方で、元の方式と追加した方式に送りました。Luna でも、最初の文字までが 8.17 秒から 1.35 秒に、費用が約 4 分の 1 に、回答エラーが 3 件から 0 件になりました（Luna は各 1 回の測定）
2. **調整に使わない質問でも確かめたこと。** 別に用意した 10 問では、正しい回答が 5 問から 10 問に増えました（Nova Lite、各 1 回）
3. **受講者が教材で確かめられる回答にしたこと。** 22 問の測定では、教材を使った回答のすべてに、出典か「配布資料では確かめられない」という断りが付きました
4. **本体に取り込みやすいこと。** 元の方式を残して設定で切り替えられるようにし、ベクトル DB も増やしていません。選ばなかった方法とその理由も設計書に残しました

**残っている課題**: 複数のルールを挙げる質問で、一部を誤ることがあります。続けての質問では、直前の話題と別の内容を答えることがあります（5 問を 3 回ずつ送り、正しい回答は平均 3.3 問）。年間 20 万人の規模で使うには、Bedrock と Lambda の利用枠の引き上げと負荷の確認が必要です。

設計と測定の詳細:

- [年間 20 万人規模の費用試算](docs/cost-estimate.md)
- [先に検索してから答える方式の設計と測定結果](docs/superpowers/specs/2026-12-20-retrieval-first-answer-design.md)
- [Bedrock 対応の設計と、AWS（API Gateway と Lambda）で逐次表示できるかの試作](docs/superpowers/specs/2026-12-20-bedrock-migration-design.md)

---

学習支援サービス Quri の一部を、オープンソースとして公開するリポジトリです。AI × 教育の実験的なアイディアを、誰でも手元で試せる状態にすることを目指します。

ライセンスは [Apache License 2.0](LICENSE) です。

## いま動かせるもの

1. **モックモード**: 受講者向け SPA **learning-app** を MSW のモックだけで単体起動。バックエンド・LLM の API キー・認証（Auth0）はいずれも不要
2. **RAG agent モード**: 単体で動く RAG agent（`apps/demo-api`）に learning-app を接続し、教材のローカル検索つきチャットを体験。必要なのは各自の OpenAI API キー、Gemini API キー（Google AI Studio の無料枠でよい）、AWS のログイン（Amazon Bedrock）のどれか 1 つのみ

```
apps/
  learning-app/     # 受講者向け React SPA
  demo-api/         # 単体で動く RAG agent（FastAPI + sqlite ローカル検索）
  desktop/          # デスクトップアプリの試作（検証用。製品のコードではない）
packages/
  ui/                          # @quri/ui            共有 UI コンポーネント
  material-viewer/             # @quri/material-viewer 教材ビューア（PDF / ipynb）
  auth-react/                  # @quri/auth-react    ログイン（useAuth()。Auth0 / 汎用 OIDC）
  contracts/                   # @quri/contracts     受講者向け API 契約
  eslint-config/               # @quri/eslint-config ESLint の共通設定
  chat-core/                   # quri-chat-core      chat ドメイン + RAG チャットエンジン（Python）
  chat-presentation-adapters/  # quri-chat-presentation-adapters chat のイベントを SSE の形式に変換する（Python）
  primitives/                  # quri-primitives     ドメインの基本型（Python）
  ruff-config/                 # quri-ruff-config    ruff の共通設定（Python）
  ast-grep-rules/              # quri-ast-grep-rules ESLint と ruff にない自作の lint ルール（ast-grep・Python）
```

## 必要なもの

- Node.js 24（`.nvmrc` 参照）
- pnpm 10（`packageManager` でピン留め済み）
- （demo-api モードのみ）[uv](https://docs.astral.sh/uv/) 0.12.10 以降と、OpenAI API キー・Gemini API キー・AWS のログインのどれか

## 起動

```bash
pnpm install
pnpm dev            # http://localhost:5173
```

`pnpm dev` は demo-api の前提（uv / `LLM_PROVIDER` に対応する認証情報 / ANSWER_AGENT_MODEL_NAME / 教材索引）が揃っていれば **demo-api + learning-app を同時起動**し、揃っていなければ案内を表示して **MSW モックモード**で起動します。設定は demo-api 自身の設定の読み込みで確かめるので、`apps/demo-api/.env` はサーバと同じ書き方（行末コメントなど）で読まれます。モックモードを明示するには `pnpm dev:mock` を使います。

demo-api モードのセットアップ（環境変数・教材索引の作り方・教材の差し替え）は [`apps/demo-api/README.md`](apps/demo-api/README.md) を参照してください。

### Gemini（無料枠）で動かす

OpenAI のキーがなくても、Google AI Studio の無料枠の Gemini API キーだけで demo-api モードを動かせます。
`apps/demo-api/.env` に次を書き、Gemini の埋め込みで作った教材索引を `apps/demo-api/data/index.sqlite` に置いてから
`pnpm dev` を実行します。

```bash
# apps/demo-api/.env
LLM_PROVIDER=gemini
GEMINI_API_KEY=...                            # 環境変数で渡しているなら書かなくてよい
ANSWER_AGENT_MODEL_NAME=gemini-3.5-flash-lite
```

1 つの質問で Gemini を複数回呼ぶため、無料枠の 1 分あたりの上限にすぐ達します。チャットに
「AIの応答を生成できませんでした。しばらくしてからもう一度お試しください。」と出たら、1 分ほど待ってから送り直してください。
索引の作り方と、上限に達したときの詳しい対処は [`apps/demo-api/README.md` の「Gemini（無料枠）で動かす」](apps/demo-api/README.md#gemini無料枠で動かす)を参照してください。

### Amazon Bedrock で動かす

AWS にログインしていれば、API キーを置かずに Amazon Nova で動かせます。手順は
[`apps/demo-api/README.md` の「Amazon Bedrock で動かす」](apps/demo-api/README.md#amazon-bedrock-で動かす)を参照してください。

> [!NOTE]
> 教材は同梱していません。`apps/demo-api/README.md` の手順で索引（`index.sqlite`）を生成するか、
> 配布された `index.sqlite` と教材ファイルを受け取った場合は `apps/demo-api/README.md` の
> 「配布された教材索引（index.sqlite）を使う」に従って配置してください。

`pnpm dev` で起動した demo-api は、`apps/demo-api/src` と `packages/chat-core/src` のファイルを保存すると自動で再起動します（数秒）。

## GitHub Codespaces で動かす

手元に Node.js・pnpm・uv を入れずに、ブラウザだけで demo-api と learning-app を動かせます。Codespace を作ると、`.devcontainer/` の設定で Node.js 24・pnpm 10・uv と依存が入ります。

Codespace を作ってから最初の質問を送るまで、**約 5 分** かかります（2-core のマシン、プリビルドなしで実測）。

| 区間 | 時間 |
|------|------|
| 作成から、ブラウザで VS Code が開くまで | 約 2 分 |
| 教材索引を置いて展開するまで | 約 1 分 |
| `pnpm dev` を実行してから、ブラウザで learning-app が開けるまで | 約 2 分 |

実測には `.md` 1 件の小さな教材索引を使いました。配布される索引や教材ファイルが大きいときは、アップロードの分だけ長くなります。

### 1. API キーを Codespaces のシークレットに登録する

API キーはコードやファイルに書かず、Codespaces のシークレットとして渡します。Codespace を作る **前に** 登録してください（作った後に登録したときは、Codespace の停止と再開が要ります）。

1. GitHub の [Settings → Codespaces](https://github.com/settings/codespaces) の「Secrets」で「New secret」を押す
2. 次の 2 つを登録し、それぞれ「Repository access」でこのリポジトリを選ぶ

| 名前 | 値 |
|------|-----|
| `OPENAI_API_KEY` | OpenAI API キー |
| `ANSWER_AGENT_MODEL_NAME` | 応答に使うモデル名（例: `gpt-5.6-luna`） |

リポジトリの「Code → Codespaces → … → New with options」から作る場合は、作成画面の「Recommended secrets」でも入力できます。

### 2. Codespace を作る

リポジトリの「Code → Codespaces → Create codespace on main」を押します。ブラウザに VS Code が開き、続けて依存のインストールが走ります。ターミナルにプロンプトが戻るまで待ってください。

### 3. 教材索引と教材ファイルを置く

配布された `data/` ディレクトリを、左のエクスプローラーの `apps/demo-api/` にドラッグ＆ドロップします。置き終えると次の形になります（`apps/demo-api/data/` は `.gitignore` 済みで、コミットされません）。

```
apps/demo-api/data/
├── index.sqlite
└── materials/
```

zip で配られた場合は、zip を `apps/demo-api/` にドロップしてから、ターミナルで展開します。

```bash
cd apps/demo-api && python -m zipfile -e data.zip . && cd -
```

### 4. 起動する

```bash
pnpm dev
```

`learning-app は https://<codespace 名>-5173.app.github.dev で開きます` と表示され、ブラウザの新しいタブで learning-app が開きます。開かないときは、下のパネルの「ポート」タブで 5173 の地球儀のアイコンを押します。

- ブラウザが開くのは learning-app（5173）だけです。API と教材ファイルは learning-app の dev サーバーが demo-api（8001）へ中継するので、どちらのポートも「プライベート」のままで動きます。公開に変える必要はありません
- この中継は、ブラウザで開いた Codespace で使う前提です。VS Code のデスクトップ版から Codespace につないだ場合は動きません

### 5. システムプロンプトを書き換える

システムプロンプトは `pydantic_ai_engine.py` の `_ANSWER_RULES` です。`pnpm dev` を動かしているのとは別のターミナルで、次のコマンドを実行するとエディターで開きます（ターミナルは、パネルの「＋」で増やせます）。

```bash
code packages/chat-core/src/quri_chat_core/infrastructure/pydantic_ai_engine.py
```

`_ANSWER_RULES = (` の下に、1 行ずつ `"...\n"` の形で指示が並んでいます。たとえば 1 行目の下に次の 1 行を足すと、回答の最後に確認の問題がつくようになります。

```python
_ANSWER_RULES = (
    "You are an educational assistant. Answer students' questions carefully.\n"
    "Always end your answer with one short quiz question to check the student's understanding.\n"
    ...
```

保存すると demo-api が自動で再起動し（ターミナルに `Reloading...` と出ます）、次の質問から新しいプロンプトで答えます。learning-app の再読み込みや `pnpm dev` のやり直しは要りません。

### 6. 回答までの流れ（トレース）を読む

Codespaces では `QURI_TRACE=1` にしてあり、質問を送るたびに、`pnpm dev` のターミナルに `--- trace ---` から `--- end trace ---` までのまとまりが出ます。AI が呼んだ検索のツールと返ったチャンク、AI が根拠として申告したチャンクと、アプリが引用から外したチャンクとその理由が読めます。

同じ中身は `apps/demo-api/data/traces.jsonl` に 1 回の質問につき 1 行で残ります。システムプロンプトを書き換えると `[versions]` の `prompt=` の値が変わるので、書き換えの前後の回答を見比べられます。読み方と `jq` での集計の例は [`apps/demo-api/README.md`](apps/demo-api/README.md) の「トレースを読む」を参照してください。

### うまくいかないとき

| 症状 | 対処 |
|------|------|
| `pnpm dev` が「MSW モックモードで起動します」と表示する | 表示された不足を解消して `pnpm dev` をやり直す。シークレットを Codespace を作った後に登録したときは、Codespace を停止して再開する。急ぐときは `apps/demo-api/.env` に `OPENAI_API_KEY=...` と `ANSWER_AGENT_MODEL_NAME=...` を書いてもよい（`.gitignore` 済み） |
| `Port 5173 is already in use` で止まる | 前の `pnpm dev` が残っている。そのターミナルが残っていれば Ctrl+C で止める。見つからなければ、下の「残った `pnpm dev` を止める」の手順で止めてからやり直す |
| 質問を送るとエラーになる | ターミナルの demo-api のログを見る。API キーの誤りやモデル名の誤りが多い。モデルによっては動かないことがあるので、まず `ANSWER_AGENT_MODEL_NAME` を既定の `gpt-5.6-luna` にして試す |
| 教材を開くと 404 になる | `apps/demo-api/data/materials/` のファイル名が索引と一致しているか確かめる（[`apps/demo-api/README.md`](apps/demo-api/README.md) を参照） |
| 「教材索引のスキーマバージョンが一致しません」で起動しない | このリポジトリの版に合う `index.sqlite` を配布元から取り直す |

#### 残った `pnpm dev` を止める

learning-app（5173）と demo-api（8001）で待っているプロセスを探し、その pid を止めます（`pkill -f "vite --port 5173"` では、プロセスのコマンド名が一致せず止まりません）。

```bash
ss -ltnp | grep -E ':(5173|8001) '
# LISTEN ... 127.0.0.1:5173 ... users:(("node",pid=1234,fd=23))
kill 1234   # 表示された pid に置き換える
```

## 動作確認用のサンプル教材（モックモード）

MSW モックモードで教材ビューア（PDF / Jupyter Notebook）を手元で確認するには、**任意の** PDF / ipynb を以下の名前で配置してください。モックハンドラがこれらを教材の中身として参照します。

| 配置先 | 用途 |
|--------|------|
| `apps/learning-app/public/sample_portrait.pdf` | 縦向きの PDF 教材 |
| `apps/learning-app/public/sample_landscape.pdf` | 横向きの PDF 教材（講義スライド等） |
| `apps/learning-app/public/sample_notebook.ipynb` | 演習ノートブック |

権利保護のためサンプル教材はリポジトリに同梱していません。これらのパスは `.gitignore` で除外済みなので、配置したファイルがコミットされることはありません。未配置の場合は教材ビューアがファイルを読み込めず 404 になりますが、それ以外の機能は問題なく動作します。

## テスト / Lint

```bash
pnpm test           # 各ワークスペースの単体テスト
pnpm lint           # TypeScript の各パッケージの ESLint
pnpm format         # Prettier
```

Python のパッケージ（`packages/` と `apps/` の下で `pyproject.toml` を持つもの）は、ルートの `pyproject.toml` で 1 つの [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/) にまとめ、外部の依存の版を ルートの `uv.lock` 1 つで固定しています。テストと lint は、パッケージのディレクトリで流します。

```bash
cd packages/chat-core
uv sync --all-extras   # このパッケージとそれが使う依存だけを、ルートの .venv に入れる
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

- `.venv` はルートの 1 つを共有します。別のパッケージのディレクトリで `uv sync` すると、そのパッケージの依存に入れ替わります。すべてのパッケージの依存を入れるには、ルートで `uv sync --all-packages --all-extras` を流します
- 依存を足したり上げたりしたら、`uv lock` でルートの `uv.lock` を更新します。パッケージ間の依存は `tool.uv.sources` の `workspace = true` で指します

ESLint と ruff にない自作のルール（Python の複数行コメントの禁止など）は、PR で追加した行だけを検査します。使い方は [`packages/ast-grep-rules/README.md`](packages/ast-grep-rules/README.md) を参照してください。

## 貢献・脆弱性の報告

- 現在、メンテナー以外からの Pull Request は受け付けていません。提案やバグ報告は Issue で受け付けています。詳しくは [CONTRIBUTING.md](CONTRIBUTING.md) を参照してください。
- 脆弱性は公開の Issue には書かず、[SECURITY.md](SECURITY.md) の手順で非公開で報告してください。

## 開発上の注意

- このリポジトリは一般公開されています。**秘密情報（API キー・トークン・本番のホスト名やバケット名など）は一切コミットしないでください。**
- API 契約は受講者向けの必要最小限のみを公開します。非公開エンドポイントの形状を持ち込まないでください。
- 教材のドキュメント（多言語教材）の契約の意味は [多言語教材の公開契約](docs/multilingual-materials-contract.md) を参照してください。
- Claude Code / Codex の共通設定を変更する場合は、[AI agent 設定の SSOT](docs/agent-configuration.md)を参照してください。

## ライセンス

[Apache License 2.0](LICENSE) で公開しています。著作権表示は [NOTICE](NOTICE) を参照してください。
