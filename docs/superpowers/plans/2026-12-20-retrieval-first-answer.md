# 先に検索してから答える回答の手順 実装計画

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** アプリが先に教材を検索し、モデルを 1 回だけ呼んで、出典つきで答える方式を、設定で選べるようにする。

**Architecture:** 既存の `ChatEngine` の窓口に、新しい `RetrievalFirstChatEngine` を足す。検索は `MaterialSearch` という窓口の後ろに置き、demo-api が索引をメモリに読み込む実装を渡す。今の `PydanticAIChatEngine` は変えず、`ANSWER_FLOW` で切り替える。

**Tech Stack:** Python 3.13、Pydantic AI 2.63、numpy、FastAPI、pytest、ruff

**Spec:** `docs/superpowers/specs/2026-12-20-retrieval-first-answer-design.md`

## Global Constraints

- `packages/chat-core/src/quri_chat_core/infrastructure/pydantic_ai_engine.py` は変更しない（本家の PR #16 が変更中。中の部品を import するのはよい）
- `ANSWER_FLOW` の既定は `agent`。既定のときの動作は変えない。デスクトップ版も変えない
- モデルの呼び出しは 1 問 1 回。ツールは渡さない
- 渡す資料は上位 8 件、番号は `S1`〜`S8`
- 検索の値は測定に使った試作と同じにする: 各検索の上位 8 件、順位の点は `重み / (10 + 順位)`（順位は 0 から）、質問にある回だけの検索は重み 1.5、ほかは 1.0
- 根拠が文字起こしだけの回答の末尾に付ける文: `この回答は講義での説明にもとづいています。配布資料では確かめられません。`
- 教材の引用を含むもの（回答、採点の基準）は `apps/demo-api/data/` に置き、コミットしない
- 自動テストは外部に接続しない。コメント、docstring、テスト名、コミットは日本語で、コメントは 1 塊 1 行
- 作業ブランチは `feat/retrieval-first-answer`（`feat/bedrock-provider` から作る）
- コミットは Conventional Commits。末尾に `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`

## Review Focus

1. 回答に `arr[0]` や `[資料](https://…)` がある → 出典の印と間違えて消さない（Task 1）
2. 質問に「第３回」（全角）や「第10回」がある → 第3回、第10回として扱い、第1回と混同しない（Task 3）
3. 第3回の画面で「第5回との違いは？」と聞いた → 範囲外は検索しない。ただし「第5回の資料はない」という誤った案内もしない（Task 3）
4. 受講者が回答を途中で止めた → モデルの生成も止まる（Task 2）
5. 記号だけの質問や、当たる教材がない質問 → エラーにせず、見つからなかったと答える（Task 2、3）

## ファイル構成

| ファイル | 役割 |
|---|---|
| `packages/chat-core/src/quri_chat_core/infrastructure/citation_mark_reader.py`（新規） | 細切れの本文から `[S1]` を読み取り、取り除く |
| `packages/chat-core/src/quri_chat_core/application/material_search.py`（新規） | 検索の窓口と結果の型 |
| `packages/chat-core/src/quri_chat_core/infrastructure/retrieval_first_prompt.py`（新規） | 指示と、資料を渡す文の組み立て |
| `packages/chat-core/src/quri_chat_core/infrastructure/retrieval_first_engine.py`（新規） | 新しい回答の手順 |
| `apps/demo-api/src/infrastructure/retrieval/hybrid_material_search.py`（新規） | 検索の実装 |
| `apps/demo-api/src/config.py`、`src/main.py`（変更） | `ANSWER_FLOW` の切り替え |
| `apps/demo-api/scripts/evaluate_answers.py`、`apps/demo-api/eval/questions.json`（新規） | 測定の道具と質問 |

---

### Task 1: 出典の印の読み取り

**Files:**
- Create: `packages/chat-core/src/quri_chat_core/infrastructure/citation_mark_reader.py`
- Test: `packages/chat-core/tests/test_citation_mark_reader.py`

**Interfaces:**
- Produces: `class CitationMarkReader`。`feed(text: str) -> str`（今表示してよい本文）、`finish() -> str`（保留の残り）、`numbers -> tuple[int, ...]`（読み取った番号。現れた順、重複なし）

- [ ] **Step 1: ブランチを作る**（`git switch -c feat/retrieval-first-answer`）。設計書とこの計画をコミットする（`docs: 先に検索してから答える方式の設計と実装計画を追加する`）

- [ ] **Step 2: 失敗するテストを書く**

どの例も、1 回で渡す場合と 1 文字ずつ渡す場合の両方で確かめる。

```python
@pytest.mark.parametrize("split_by_char", [False, True])
@pytest.mark.parametrize(
    ("text", "visible", "numbers"),
    [
        ("答えです [S1]。", "答えです。", (1,)),
        ("答え[S2][S1]。次[S2]", "答え。次", (2, 1)),
        ("答え[S1, S3]。", "答え。", (1, 3)),
        ("答え[S1、S3]。", "答え。", (1, 3)),
        ("答え[S2-S4]。", "答え。", (2, 3, 4)),
        ("答え【S1】。", "答え。", (1,)),
        ("一行目。[S1]\n\n- 二行目", "一行目。\n\n- 二行目", (1,)),
        ("arr[0] と [資料](https://example.com) と [S]", "arr[0] と [資料](https://example.com) と [S]", ()),
        ("途中で終わる [S1", "途中で終わる [S1", ()),
        ("字下げ\n    code  \n", "字下げ\n    code  \n", ()),
    ],
)
def test_出典の印を読み取って本文から取り除く(text, visible, numbers, split_by_char): ...

def test_印になり得ない文字は待たずに流す(): 
    reader = CitationMarkReader()
    assert reader.feed("答え") == "答え"
    assert reader.feed("[0]") == "[0]"
```

- [ ] **Step 3: 失敗を確かめる** — `packages/chat-core` で `uv run pytest tests/test_citation_mark_reader.py -q`。Expected: `ModuleNotFoundError`

- [ ] **Step 4: 実装する**

印は、開き括弧 `[` か `【`、`S` と数字、区切り `,` `、` `-` `~` `〜` と空白、対応する閉じ括弧だけでできた並び。範囲（`S2-S4`）は間の番号も数える。保留するのは「直前の空白（改行を除く）」と「印の途中まで一致する並び」だけ。印だったら、直前の空白ごと捨てる。

- [ ] **Step 5: 全体を確かめてコミットする**

Run: `uv run pytest -q && uv run ruff check . && uv run ruff format --check .`
Commit: `feat(chat-core): 本文の出典の印を読み取る部品を追加する`

---

### Task 2: 先に検索する回答の手順

**Files:**
- Create: `application/material_search.py`、`infrastructure/retrieval_first_prompt.py`、`infrastructure/retrieval_first_engine.py`（いずれも `packages/chat-core/src/quri_chat_core/` の下）
- Test: `packages/chat-core/tests/test_retrieval_first_engine.py`

**Interfaces:**
- Consumes: `CitationMarkReader`。`pydantic_ai_engine` から `_build_source_documents`、`_CitationMarkerFilter`。`trace_record` の型
- Produces:

```python
class MaterialSearchError(Exception):
    """どの検索も失敗し、教材を参照できなかった"""

@dataclass(frozen=True)
class MaterialSearchResult:
    blocks: tuple[RetrievedBlock, ...]      # 渡す順。最大 8 件
    missing_lectures: tuple[str, ...]       # 質問にあるが教材が 1 件もない回（例: "第9回"）

class MaterialSearch(Protocol):
    async def search(self, query: str, scope: ResolvedScope | None) -> MaterialSearchResult: ...

class RetrievalFirstChatEngine:  # ChatEngine を満たす
    def __init__(self, *, model: Model, search: MaterialSearch, trace_sink: TraceSink | None = None): ...
```

- [ ] **Step 1: 失敗するテストを書く**

モデルは `FunctionModel`（`stream_function`）で、受け取ったメッセージを記録し、決めた文字列を細切れに返す。検索は、決めた結果か例外を返す偽物。

| テスト名 | 確かめること |
|---|---|
| `test_検索の様子と本文と出典と使用量を順に流す` | 型の並びが `ToolCallStarted, ToolInputAvailable, ToolOutputAvailable, TextDelta…, SourceDocument…, TokenUsage`。ツール名は `search_materials` |
| `test_引用した資料だけを書かれた順に出典にする` | 本文 `あ[S2]。い[S1]。` → 本文は `あ。い。`、出典は 2 番目、1 番目の順。3 番目は出ない |
| `test_渡していない番号は出典にせずトレースに残す` | `[S9]` → 本文から消え、トレースの `rejected` に `S9`、理由 `not_returned` |
| `test_同じ資料の同じページは1回だけ出す` | 別のブロックでも `material_id` と `page_number` が同じなら 1 件 |
| `test_モデルを1回だけ呼びツールを渡さない` | 呼び出し 1 回、`info.function_tools` が空 |
| `test_資料に番号と題名とページを付けて渡す` | 渡した文に `[S1] 題名 p.3` と本文が入る |
| `test_続けての質問では直前の質問もつなげて検索する` | 検索に渡る文が `直前の質問\n今の質問`。履歴はモデルにも渡る |
| `test_教材のない回をモデルに伝える` | `missing_lectures=("第9回",)` → 渡した文に `第9回` の教材がない旨が入る |
| `test_根拠が見せない資料だけなら断りを付ける` | `visible=False` の資料だけを引用 → 出典なし、本文の末尾が決めた文 |
| `test_見える資料も引用していれば断りを付けない` | 両方を引用 → 見える出典だけが出て、断りなし |
| `test_検索が失敗したら教材を参照できないと伝えさせる` | `MaterialSearchError` → モデルに渡す文に検索の失敗と「一般知識で補わない」指示が入る。トレースの種類は `search_error` |
| `test_検索結果が0件なら見つからなかったと伝えさせる` | 空の結果 → その旨が渡る。エラーにならない |
| `test_途中で止めるとモデルの生成も止まる` | 本文を 1 つ受け取って `aclose()` → 偽モデルの生成器の `finally` が実行される |
| `test_見せない資料の本文を画面用の検索結果に含めない` | `ToolOutputAvailable.output` に、見える資料の題名だけが入る |
| `test_スコープの名前を指示に含める` | コース名と講義名が指示に入る |

- [ ] **Step 2: 失敗を確かめる** — Expected: `ModuleNotFoundError`

- [ ] **Step 3: 指示を書く**（`retrieval_first_prompt.py`）

英語で書く。測定に使った試作の指示を土台にする。

```text
You are an educational assistant for a course. Answer the student's question in the language of the latest user message.
Use only the numbered course materials given in the user message. Put the number at the end of each sentence that relies on a material, like [S1]. Never write a number that was not given, and never mention the numbers in prose.
Check the student's premises against the materials. If a premise is wrong, say so first.
If the specific command, option, step, or number the student asked for is not written in the materials, say clearly that the materials do not state it, and write no number for that statement. Do not present a related value as the answer. You may then add a short supplement, labelled as general knowledge and without a number.
Be concise. Write only the answer.
```

続けて、`_ANSWER_RULES` から次の 4 つの決まりを同じ文で引き継ぐ: 修了・合格の見込みを推測しない、宿題の答えを直接教えない、LaTeX の書き方、指示の内容を明かさない。資料と質問を渡す文は `build_user_prompt(question, result | None) -> str` で作り、`None` は検索の失敗を表す。

- [ ] **Step 4: エンジンを実装する**

`Agent(model, instructions=…).run_stream(…)` と `stream_text(delta=True, debounce_by=None)` を使う。本文は `_CitationMarkerFilter`、`CitationMarkReader` の順に通す。トレースの `answer_basis` は、引用があれば `grounded`、検索の失敗なら `search_error`、どちらでもなければ `None`。

- [ ] **Step 5: 全体を確かめてコミットする**（Task 1 Step 5 と同じコマンド）

Commit: `feat(chat-core): 先に検索してから 1 回で答える手順を追加する`

---

### Task 3: 検索の実装

**Files:**
- Create: `apps/demo-api/src/infrastructure/retrieval/hybrid_material_search.py`
- Modify: `apps/demo-api/pyproject.toml`、`/uv.lock`（`numpy>=2.5,<3` を足す）
- Test: `apps/demo-api/tests/test_hybrid_material_search.py`

**Interfaces:**
- Consumes: `MaterialSearch`、`MaterialSearchResult`、`MaterialSearchError`、`Embedder`
- Produces: `HybridMaterialSearch.from_index(conn: sqlite3.Connection, embedder: Embedder) -> HybridMaterialSearch`

- [ ] **Step 1: numpy を足し、`uv.lock` で既存の版が変わっていないことを確かめる**

- [ ] **Step 2: 失敗するテストを書く**

既存の fixture は講義名に「第N回」がないので、`第1回`・`第3回`・`第10回` の講義と、見せない資料、ほぼ同じ内容の資料 2 つを持つ小さな索引を、このテスト用に `build_index` で作る。

| テスト名 | 確かめること |
|---|---|
| `test_意味が近い教材と語が一致する教材の両方を返す` | 片方の検索でしか当たらない教材が、どちらも結果に入る |
| `test_質問にある回の教材を優先する` | 「第3回の…」→ 先頭が第3回の教材 |
| `test_複数の回を比べる質問では両方の回の教材を返す` | 「第1回と第3回の違い」→ 両方が入る |
| `test_全角の回の数字も読み取る` | 「第３回」→ 第3回の教材が先頭 |
| `test_第10回を第1回と混同しない` | 「第10回」→ 先頭が第10回の教材 |
| `test_教材のない回を伝える` | 「第9回の宿題」→ `missing_lectures == ("第9回",)` |
| `test_スコープの外は検索しない` | 第3回のスコープで第1回について聞く → 第1回の教材は入らず、`missing_lectures` は空 |
| `test_ほぼ同じ内容の教材は1つにまとめる` | 同じ内容の 2 つのうち 1 つだけ。見せる資料と見せない資料が同じ内容なら、見せるほうを残す |
| `test_見せない資料も結果に含める` | `visible=False` のブロックが返る |
| `test_最大8件を返す` | 9 件以上当たる質問で 8 件 |
| `test_埋め込みが失敗しても語の一致で返す` | 例外を出す埋め込み → 語が一致する教材が返る |
| `test_両方の検索が失敗したら例外を出す` | 埋め込みが失敗し、語の検索も例外 → `MaterialSearchError` |
| `test_記号だけの質問でも失敗しない` | 「？？？」→ 例外なし |
| `test_同時に検索しても結果が混ざらない` | 2 種類の質問を 50 回ずつ同時に送り、1 つずつ送った結果と一致 |

- [ ] **Step 3: 失敗を確かめる** — Expected: `ModuleNotFoundError`

- [ ] **Step 4: 実装する**

- 起動時に、ブロックと、正規化した埋め込みの行列（`float32`）を読み込む。以後は接続を使わない
- 語の取り出しは試作と同じ: 正規表現 `[A-Za-z][A-Za-z0-9_\-\.]+|[ァ-ヴー]{3,}|[一-龥]{2,}` で取り、`教えてください`・`何ですか`・`どの`・`場合`・`演習`・`宿題` を除く。含む語の種類が多い順（大文字と小文字は区別しない）
- 回の数字は、質問と講義名を NFKC で正規化し、`第\s*(\d+)\s*回` で照合する
- 同じ内容の判定は、空白を除いた先頭 80 文字
- `missing_lectures` は、スコープではなく索引全体にその回の教材があるかで決める
- 計算は `asyncio.to_thread` で行う。`score` は順位を合わせた点、`retrieval_source` は意味の検索で当たっていれば `vector`、そうでなければ `keyword`

- [ ] **Step 5: 試作と同じ結果になることを確かめる**（手元だけ。コミットしない）

`data/index.bedrock.sqlite` で宿題の 22 問を検索し、使い捨ての試作（文字起こしあり）が選んだ資料名の並びと比べる。Expected: 22 問とも一致。違えば、原因を説明できるまで直す（見せる資料を優先してまとめたことによる違いは認める）

- [ ] **Step 6: 全体を確かめてコミットする**

Commit: `feat(demo-api): 教材をメモリに読み込んで検索する実装を追加する`

---

### Task 4: 設定での切り替え

**Files:**
- Modify: `apps/demo-api/src/config.py`、`src/main.py`、`src/infrastructure/trace_log.py`、`README.md`、`.env.example`
- Test: `apps/demo-api/tests/test_startup.py`、`tests/test_retrieval_first_chat.py`、`tests/test_trace_log.py`

**Interfaces:**
- Produces: `AgentSettings.answer_flow: Literal["agent", "retrieval_first"] = "agent"`

- [ ] **Step 1: 失敗するテストを書く**

- 設定なしなら `agent`。知らない値は `ValidationError`
- `create_app` が、`agent` なら `PydanticAIChatEngine`、`retrieval_first` なら `RetrievalFirstChatEngine` を `ChatUseCase` に渡す
- 通しテスト: `retrieval_first` で、偽の提供元（`FunctionModel` と `FakeEmbedder`）を使って `/v1/chat` に送る → SSE に検索の表示、印のない本文、出典が出て、`error` がない。保存した会話を読み直しても本文に印がない
- トレースの表示: 根拠の申告がない回答の文を `申告なし（根拠にした教材の申告がない）` に変える（新しい方式には `record_answer_basis` がないため）

- [ ] **Step 2: 失敗を確かめる** — Expected: `answer_flow` がない、という失敗

- [ ] **Step 3: 実装する**

`main.py` のエンジンの組み立てを `build_chat_engine(settings, index_conn, llm_provider, trace_log) -> ChatEngine` に分け、方式ごとの分岐をその中だけに置く。

- [ ] **Step 4: README と `.env.example` を直す**

2 つの方式の違い、切り替え方、Bedrock では `retrieval_first` を勧めること、numpy を足した理由とライセンス（入れたパッケージのメタデータで確かめる）。Bedrock の節の「まだ直していません」を、`agent` のときの説明に直す。

- [ ] **Step 5: 全体を確かめてコミットする**（`demo-api`、`chat-core`、`apps/desktop/backend` の pytest と ruff、`packages/ast-grep-rules` で `uv run check-ast-grep-rules main`）

Commit: `feat(demo-api): ANSWER_FLOW で回答の手順を選べるようにする`

---

### Task 5: 測定の道具

**Files:**
- Create: `apps/demo-api/scripts/evaluate_answers.py`、`apps/demo-api/eval/questions.json`
- Test: `apps/demo-api/tests/test_evaluate_answers.py`

**Interfaces:**
- Produces: 3 つのサブコマンド
  - `collect --base-url URL --label 名前 --runs 3 --interval 秒 --output data/eval/…jsonl`: 質問を 1 つずつ送り、本文、最初の文字までの時間、完了までの時間、出典の数、エラーを記録する。続けての質問は同じスレッドで送る
  - `sheet --input … --rubric data/eval/rubric.json --output data/eval/sheet.md --key data/eval/key.json`: 方式名と、方式が分かる印を消し、順番を混ぜた採点用の文書を作る
  - `summary --key … --grades …`: 方式ごとに、○△×の平均と各回の数、出典の割合、エラー、時間の中央値と 95 パーセンタイルを表にする

- [ ] **Step 1: 質問を用意する**

`questions.json` は `{"id", "text", "follows": id | null, "held_out": bool}` の配列。宿題の 22 問と、試作で使った続けての質問 5 問を入れる。加えて、調整に使わない質問 10 問（`held_out: true`）を、教材索引を読んで作る。採点の基準は、回答を見る前に `data/eval/rubric.json` に書く。

- [ ] **Step 2: 失敗するテストを書く**

- `sheet` の出力に、方式の名前と `record_answer_basis` が出ない。同じ乱数の種なら同じ並びになる
- `summary` が、○△×の平均、出典の割合、95 パーセンタイルを正しく計算する（手で計算した小さな例）
- 採点が足りない回答があれば、足りない ID を示して終了コード 1
- `collect` が、SSE の本文、出典の数、エラーを読み取る（手元の偽サーバー）
- `error` が出た回答は、採点用の文書に入れず × と数える

- [ ] **Step 3: 実装し、全体を確かめてコミットする**

Commit: `feat(demo-api): 回答の方式を比べる測定の道具を追加する`

---

### Task 6: 実機での測定

- [ ] **Step 1: 両方の方式を起動する** — Bedrock（Nova Lite、`data/index.bedrock.sqlite`）で、`agent` を 8101、`retrieval_first` を 8102 で起動する

- [ ] **Step 2: 22 問と続けての 5 問を 3 回ずつ送る** — 利用枠に当たらない間隔にする。429 が出た回は捨ててやり直し、その数を記録する

- [ ] **Step 3: 方式名を隠して採点する** — 方式を知らないエージェントに採点させる。無作為に選んだ 20 件を、人が採点するための表として `data/eval/human_check.md` に残す

- [ ] **Step 4: 目標と比べる**

| 観点 | 目標 |
|---|---|
| 正答 | ○ が 22 問中 14 問以上、× が 3 問以下（3 回の平均） |
| 出典 | 教材を使った回答のすべてに出典か断り。見える出典は 90% 以上 |
| 回答エラー | 0 件 |
| 最初の文字まで | 中央値 1 秒以内 |
| 入力トークン | `agent` の 6 割以下 |

届かなければ、必要な資料が 8 件に入っていたか（検索の失敗）、入っていたのに誤ったか（回答の失敗）を分けて記録する。指示や検索を直すときは、1 回に 1 か所だけ変えて測り直す。

- [ ] **Step 5: 調整に使わない 10 問を、最後に 1 回だけ送って採点する**

- [ ] **Step 6: GPT-5.6 Luna で両方の方式を 1 回ずつ測る** — OpenAI の料金がかかるので、費用の見積もりを示して、依頼者の了解を得てから行う

- [ ] **Step 7: 結果を設計書に追記してコミットする** — 教材の引用と回答の全文は書かない。Commit: `docs: 先に検索する方式の測定結果を記録する`
