"""先に教材を検索し、モデルを 1 回だけ呼んで答える ChatEngine 実装

検索と根拠の申告をモデルに任せると、小さなモデルでは出典の欠落や作り話が多い。手順は
アプリが決め、モデルには渡した資料で答えることだけを任せる。
"""

import logging
import time
from collections.abc import AsyncIterator, Iterable, Sequence
from datetime import UTC, datetime
from uuid import uuid4

from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models import Model

from quri_chat_core.application.chat_engine_event import (
    ChatEngineEvent,
    TextDelta,
    TokenUsage,
    ToolCallStarted,
    ToolInputAvailable,
    ToolOutputAvailable,
)
from quri_chat_core.application.material_search import (
    MaterialSearch,
    MaterialSearchError,
    MaterialSearchResult,
)
from quri_chat_core.domain.entities.message import Message
from quri_chat_core.domain.retrieval import RetrievedBlock
from quri_chat_core.domain.value_objects.message_role import MessageRole
from quri_chat_core.domain.value_objects.resolved_scope import ResolvedScope
from quri_chat_core.infrastructure.agent_run_state import RejectedBlockId
from quri_chat_core.infrastructure.citation_mark_reader import CitationMarkReader
from quri_chat_core.infrastructure.pydantic_ai_engine import (
    _build_source_documents,
    _CitationMarkerFilter,
)
from quri_chat_core.infrastructure.retrieval_first_prompt import (
    NOT_STATED_NUMBER,
    build_instructions,
    build_user_prompt,
    material_label,
)
from quri_chat_core.infrastructure.trace_record import (
    DeclaredAnswerBasis,
    TraceCitation,
    TraceRecord,
    TraceSink,
    TraceToolCall,
    _tool_result,
)

logger = logging.getLogger(__name__)

_SEARCH_TOOL_NAME = "search_materials"
_UNVERIFIABLE_NOTICE = "この回答は講義での説明にもとづいています。配布資料では確かめられません。"


class RetrievalFirstChatEngine:
    """検索してから 1 回で答える ChatEngine 実装"""

    def __init__(
        self, *, model: Model, search: MaterialSearch, trace_sink: TraceSink | None = None
    ):
        """
        Args:
            trace_sink: 1 回の質問を答え終えるたびに、回答までの流れの記録を受け取る関数
        """
        self._model = model
        self._search = search
        self._trace_sink = trace_sink

    async def stream_response(
        self,
        message: str,
        history: tuple[Message, ...],
        resolved_scope: ResolvedScope | None = None,
    ) -> AsyncIterator[ChatEngineEvent]:
        """検索の様子、本文、出典、使用量の順に yield する"""
        started_at = datetime.now(UTC)
        started = time.monotonic()
        previous = next((m.content for m in reversed(history) if m.role == MessageRole.USER), None)
        call_id = f"search_{uuid4()}"

        yield ToolCallStarted(tool_call_id=call_id, tool_name=_SEARCH_TOOL_NAME)
        yield ToolInputAvailable(
            tool_call_id=call_id, tool_name=_SEARCH_TOOL_NAME, input={"query": message}
        )
        result = await self._find_materials(message, previous, resolved_scope)
        blocks = result.blocks if result is not None else ()
        yield ToolOutputAvailable(
            tool_call_id=call_id,
            # 受講者に見せない資料の存在と中身を、検索の表示から漏らさない
            output={"result": "\n".join(material_label(b) for b in blocks if b.visible)},
        )

        instructions = build_instructions(resolved_scope)
        agent = Agent(self._model, instructions=instructions)
        marker_filter = _CitationMarkerFilter()
        marks = CitationMarkReader()
        answer: list[str] = []
        async with agent.run_stream(
            build_user_prompt(message, result), message_history=_to_model_messages(history)
        ) as run:
            async for delta in run.stream_text(delta=True, debounce_by=None):
                if visible := marks.feed(marker_filter.feed(delta)):
                    answer.append(visible)
                    yield TextDelta(content=visible)
            usage = run.usage
        if rest := marks.finish():
            answer.append(rest)
            yield TextDelta(content=rest)

        used = _unique_pages(blocks[n - 1] for n in marks.numbers if 1 <= n <= len(blocks))
        cited = [block for block in used if block.visible]
        if used and not cited:
            notice = f"\n\n{_UNVERIFIABLE_NOTICE}"
            answer.append(notice)
            yield TextDelta(content=notice)
        for source in _build_source_documents(cited):
            yield source

        if self._trace_sink is not None:
            self._trace_sink(
                TraceRecord(
                    question=message,
                    model=self._model.model_name,
                    system_prompt=instructions,
                    started_at=started_at,
                    elapsed_s=time.monotonic() - started,
                    tool_calls=(
                        TraceToolCall(
                            name=_SEARCH_TOOL_NAME,
                            args={"query": message, "previous_question": previous},
                            results=tuple(_tool_result(block) for block in blocks),
                        ),
                    ),
                    answer_basis=_answer_basis(result, marks.numbers, cited),
                    citations=tuple(
                        TraceCitation(block_id=block.block_id, title=block.title) for block in cited
                    ),
                    answer="".join(answer),
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                )
            )
        yield TokenUsage(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens)

    async def _find_materials(
        self, question: str, previous_question: str | None, scope: ResolvedScope | None
    ) -> MaterialSearchResult | None:
        try:
            return await self._search.search(
                question, previous_question=previous_question, scope=scope
            )
        except MaterialSearchError:
            logger.exception("教材の検索に失敗しました")
            return None


def _to_model_messages(history: tuple[Message, ...]) -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(content=m.content)])
        if m.role == MessageRole.USER
        else ModelResponse(parts=[TextPart(content=m.content)])
        for m in history
    ]


def _unique_pages(blocks: Iterable[RetrievedBlock]) -> list[RetrievedBlock]:
    """同じ資料の同じページを 1 つにまとめる。順番は変えない"""
    pages: dict[tuple, RetrievedBlock] = {}
    for block in blocks:
        pages.setdefault((block.material_id, block.page_number), block)
    return list(pages.values())


def _answer_basis(
    result: MaterialSearchResult | None,
    numbers: Sequence[int],
    cited: Sequence[RetrievedBlock],
) -> DeclaredAnswerBasis | None:
    """本文の番号を、根拠の申告として記録する。番号がなければ None"""
    if result is None:
        return DeclaredAnswerBasis(
            answer_type="search_error", declared_ids=(), accepted_ids=(), rejected=()
        )
    if not numbers:
        return None
    return DeclaredAnswerBasis(
        answer_type="not_in_materials" if set(numbers) == {NOT_STATED_NUMBER} else "grounded",
        declared_ids=tuple(f"S{n}" for n in numbers),
        accepted_ids=tuple(block.block_id for block in cited),
        rejected=tuple(
            rejected for n in numbers if (rejected := _rejection(n, result.blocks)) is not None
        ),
    )


def _rejection(number: int, blocks: Sequence[RetrievedBlock]) -> RejectedBlockId | None:
    """出典に出せなかった番号と、その理由。出すか、資料の番号でなければ None"""
    if number == NOT_STATED_NUMBER:
        return None
    if not 1 <= number <= len(blocks):
        return RejectedBlockId(block_id=f"S{number}", reason="not_returned")
    if not blocks[number - 1].visible:
        return RejectedBlockId(block_id=f"S{number}", reason="not_visible")
    return None
