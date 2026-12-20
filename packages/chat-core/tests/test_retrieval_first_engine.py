"""先に検索してから 1 回で答える手順（RetrievalFirstChatEngine）のテスト"""

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from pydantic_ai.messages import ModelMessage, ModelRequest, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from quri_chat_core.application.chat_engine_event import (
    ChatEngineEvent,
    TextDelta,
    TokenUsage,
    ToolCallStarted,
    ToolInputAvailable,
    ToolOutputAvailable,
)
from quri_chat_core.application.material_search import MaterialSearchError, MaterialSearchResult
from quri_chat_core.domain.entities.message import Message
from quri_chat_core.domain.retrieval import RetrievedBlock
from quri_chat_core.domain.value_objects.message_id import MessageId
from quri_chat_core.domain.value_objects.message_role import MessageRole
from quri_chat_core.domain.value_objects.resolved_scope import ResolvedScope
from quri_chat_core.domain.value_objects.source_document import SourceDocument
from quri_chat_core.infrastructure.retrieval_first_engine import RetrievalFirstChatEngine
from quri_chat_core.infrastructure.trace_record import TraceRecord

NOTICE = "この回答は講義での説明にもとづいています。配布資料では確かめられません。"


def _block(
    title: str, *, visible: bool = True, page: int | None = 1, material_id: UUID | None = None
) -> RetrievedBlock:
    return RetrievedBlock(
        block_id=uuid4(),
        content=f"{title}の本文",
        retrieval_source="vector",
        title=title,
        material_id=material_id or uuid4(),
        visible=visible,
        source_uri=f"{title}.pdf",
        score=1.0,
        page_number=page,
    )


@dataclass
class FakeSearch:
    """決めた結果か例外を返し、検索に渡された文を記録する"""

    outcome: MaterialSearchResult | MaterialSearchError
    questions: list[tuple[str, str | None]] = field(default_factory=list)

    async def search(
        self,
        question: str,
        *,
        previous_question: str | None,
        scope: ResolvedScope | None,  # noqa: ARG002
    ) -> MaterialSearchResult:
        self.questions.append((question, previous_question))
        if isinstance(self.outcome, MaterialSearchError):
            raise self.outcome
        return self.outcome


@dataclass
class FakeModel:
    """決めた文字列を細切れに返し、受け取った内容を記録する"""

    answer: str
    calls: list[tuple[list[ModelMessage], AgentInfo]] = field(default_factory=list)
    closed: bool = False

    async def _stream(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        self.calls.append((messages, info))
        try:
            for char in self.answer:
                yield char
        finally:
            self.closed = True

    def model(self) -> FunctionModel:
        return FunctionModel(stream_function=self._stream)

    @property
    def prompt(self) -> str:
        """最後に渡された、資料と質問の文"""
        (messages, _) = self.calls[-1]
        request = messages[-1]
        assert isinstance(request, ModelRequest)
        return "".join(str(p.content) for p in request.parts if isinstance(p, UserPromptPart))


def _found(
    *blocks: RetrievedBlock, missing: Sequence[str] = (), out_of_scope: Sequence[str] = ()
) -> MaterialSearchResult:
    return MaterialSearchResult(
        blocks=blocks,
        missing_lectures=tuple(missing),
        out_of_scope_lectures=tuple(out_of_scope),
    )


async def _run(
    model: FakeModel,
    search: FakeSearch,
    *,
    message: str = "質問",
    history: tuple[Message, ...] = (),
    scope: ResolvedScope | None = None,
    traces: list[TraceRecord] | None = None,
) -> list[ChatEngineEvent]:
    engine = RetrievalFirstChatEngine(
        model=model.model(), search=search, trace_sink=traces.append if traces is not None else None
    )
    return [e async for e in engine.stream_response(message, history, resolved_scope=scope)]


def _text(events: list[ChatEngineEvent]) -> str:
    return "".join(e.content for e in events if isinstance(e, TextDelta))


def _sources(events: list[ChatEngineEvent]) -> list[str]:
    return [e.title for e in events if isinstance(e, SourceDocument)]


def _message(role: MessageRole, content: str) -> Message:
    return Message(
        id=MessageId(value=uuid4()),
        role=role,
        content=content,
        sent_at=datetime(2026, 12, 20, tzinfo=UTC),
    )


class TestRetrievalFirstChatEngine:
    async def test_検索の様子と本文と出典と使用量を順に流す(self) -> None:
        events = await _run(FakeModel("答え[S1]。"), FakeSearch(_found(_block("資料A"))))

        kinds = [type(e) for e in events]
        assert kinds[:3] == [ToolCallStarted, ToolInputAvailable, ToolOutputAvailable]
        assert set(kinds[3:-2]) == {TextDelta}
        assert kinds[-2:] == [SourceDocument, TokenUsage]
        started = events[0]
        assert isinstance(started, ToolCallStarted)
        assert started.tool_name == "search_materials"

    async def test_引用した資料だけを書かれた順に出典にする(self) -> None:
        search = FakeSearch(_found(_block("資料A"), _block("資料B"), _block("資料C")))

        events = await _run(FakeModel("あ[S2]。い[S1]。"), search)

        assert _text(events) == "あ。い。"
        assert _sources(events) == ["資料B", "資料A"]

    async def test_渡していない番号は出典にせずトレースに残す(self) -> None:
        traces: list[TraceRecord] = []

        events = await _run(
            FakeModel("あ[S1][S9]。"), FakeSearch(_found(_block("資料A"))), traces=traces
        )

        assert _text(events) == "あ。"
        assert _sources(events) == ["資料A"]
        basis = traces[0].answer_basis
        assert basis is not None
        assert basis.answer_type == "grounded"
        assert [(r.block_id, r.reason) for r in basis.rejected] == [("S9", "not_returned")]

    async def test_資料にないという印は出典にも拒否した番号にもしない(self) -> None:
        traces: list[TraceRecord] = []

        events = await _run(
            FakeModel("資料に記載がありません [S0]。"),
            FakeSearch(_found(_block("資料A"))),
            traces=traces,
        )

        assert _text(events) == "資料に記載がありません。"
        assert _sources(events) == []
        basis = traces[0].answer_basis
        assert basis is not None
        assert basis.answer_type == "not_in_materials"
        assert basis.rejected == ()

    async def test_一部だけが資料にない回答では残りの出典を出す(self) -> None:
        traces: list[TraceRecord] = []

        events = await _run(
            FakeModel("36 個です[S1]。時間は記載がありません[S0]。"),
            FakeSearch(_found(_block("資料A"))),
            traces=traces,
        )

        assert _sources(events) == ["資料A"]
        basis = traces[0].answer_basis
        assert basis is not None
        assert basis.answer_type == "grounded"
        assert basis.rejected == ()

    async def test_資料がある質問では資料にないという印を教えない(self) -> None:
        model = FakeModel("答え")

        await _run(model, FakeSearch(_found(_block("資料A"))))

        instructions = model.calls[0][1].instructions
        assert instructions is not None
        assert "[S0]" not in instructions + model.prompt

    async def test_同じ資料の同じページは1回だけ出す(self) -> None:
        material_id = uuid4()
        search = FakeSearch(
            _found(
                _block("資料A", material_id=material_id), _block("資料A", material_id=material_id)
            )
        )

        events = await _run(FakeModel("あ[S1][S2]。"), search)

        assert _sources(events) == ["資料A"]

    async def test_モデルを1回だけ呼びツールを渡さない(self) -> None:
        model = FakeModel("答え")

        await _run(model, FakeSearch(_found(_block("資料A"))))

        ((_, info),) = model.calls
        assert info.function_tools == []

    async def test_資料に番号と題名とページを付けて渡す(self) -> None:
        model = FakeModel("答え")

        await _run(model, FakeSearch(_found(_block("資料A", page=3), _block("資料B", page=None))))

        assert "[S1] 資料A p.3\n資料Aの本文" in model.prompt
        assert "[S2] 資料B\n資料Bの本文" in model.prompt
        assert "質問" in model.prompt

    async def test_続けての質問では直前の質問も検索に渡す(self) -> None:
        model, search = FakeModel("答え"), FakeSearch(_found(_block("資料A")))
        history = (
            _message(MessageRole.USER, "最初の質問"),
            _message(MessageRole.ASSISTANT, "最初の答え"),
            _message(MessageRole.USER, "直前の質問"),
            _message(MessageRole.ASSISTANT, "直前の答え"),
        )

        await _run(model, search, message="それを詳しく", history=history)

        assert search.questions == [("それを詳しく", "直前の質問")]
        assert "直前の答え" in str(model.calls[0][0])

    async def test_教材のない回をモデルに伝える(self) -> None:
        model = FakeModel("答え")

        await _run(model, FakeSearch(_found(_block("資料A"), missing=["第9回"])))

        assert "第9回" in model.prompt
        assert "[S0]" in model.prompt

    async def test_範囲の外の回は教材がないのではなく範囲の外だと伝える(self) -> None:
        model = FakeModel("答え")

        await _run(model, FakeSearch(_found(_block("資料A"), out_of_scope=["第5回"])))

        assert "第5回 is outside the scope" in model.prompt
        assert "There is no course material for 第5回" not in model.prompt

    async def test_根拠が見せない資料だけなら断りを付ける(self) -> None:
        search = FakeSearch(_found(_block("文字起こし", visible=False)))

        events = await _run(FakeModel("答え[S1]。"), search)

        assert _text(events) == f"答え。\n\n{NOTICE}"
        assert _sources(events) == []

    async def test_見える資料も引用していれば断りを付けない(self) -> None:
        search = FakeSearch(_found(_block("文字起こし", visible=False), _block("資料A")))

        events = await _run(FakeModel("答え[S1][S2]。"), search)

        assert _text(events) == "答え。"
        assert _sources(events) == ["資料A"]

    async def test_検索が失敗したら教材を参照できないと伝えさせる(self) -> None:
        model, traces = FakeModel("答え"), []

        await _run(model, FakeSearch(MaterialSearchError()), traces=traces)

        assert "search failed" in model.prompt
        assert "general knowledge" in model.prompt
        assert traces[0].answer_basis.answer_type == "search_error"

    async def test_検索結果が0件なら見つからなかったと伝えさせる(self) -> None:
        model, traces = FakeModel("答え"), []

        events = await _run(model, FakeSearch(_found()), traces=traces)

        assert "No course material was found" in model.prompt
        assert "[S0]" in model.prompt
        assert _text(events) == "答え"
        assert traces[0].answer_basis is None

    async def test_途中で止めるとモデルの生成も止まる(self) -> None:
        model = FakeModel("長い答え" * 100)
        engine = RetrievalFirstChatEngine(
            model=model.model(), search=FakeSearch(_found(_block("資料A")))
        )
        stream = engine.stream_response("質問", ())
        async for event in stream:
            if isinstance(event, TextDelta):
                break

        await stream.aclose()

        assert model.closed

    async def test_見せない資料を画面用の検索結果に含めない(self) -> None:
        search = FakeSearch(_found(_block("文字起こし", visible=False), _block("資料A", page=3)))

        events = await _run(FakeModel("答え"), search)

        (output,) = [e.output for e in events if isinstance(e, ToolOutputAvailable)]
        assert output == {"result": "資料A p.3"}

    async def test_スコープの名前を指示に含める(self) -> None:
        model = FakeModel("答え")
        scope = ResolvedScope(
            course_slug="c", course_name="実践講座", lecture_slug="l", lecture_name="第3回"
        )

        await _run(model, FakeSearch(_found(_block("資料A"))), scope=scope)

        instructions = model.calls[0][1].instructions
        assert instructions is not None
        assert "実践講座" in instructions
        assert "第3回" in instructions

    async def test_トレースに検索結果と回答と版を残す(self) -> None:
        traces: list[TraceRecord] = []
        block = _block("資料A")

        await _run(FakeModel("答え[S1]。"), FakeSearch(_found(block)), traces=traces)

        (trace,) = traces
        assert trace.question == "質問"
        assert trace.answer == "答え。"
        assert [r.block_id for r in trace.tool_calls[0].results] == [block.block_id]
        assert [c.block_id for c in trace.citations] == [block.block_id]


@pytest.mark.parametrize("marker", ["\ue200cite123\ue201"])
async def test_モデルが混ぜる内部の引用記号も取り除く(marker: str) -> None:
    events = await _run(FakeModel(f"答え{marker}[S1]。"), FakeSearch(_found(_block("資料A"))))

    assert _text(events) == "答え。"
