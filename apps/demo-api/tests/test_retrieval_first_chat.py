"""ANSWER_FLOW=retrieval_first でのチャットの通しテスト

create_app が組み立てる本物のエンジンと検索を使い、モデルと埋め込みだけを差し替える。
"""

import sqlite3
from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel
from quri_chat_core.infrastructure.pydantic_ai_engine import PydanticAIChatEngine
from quri_chat_core.infrastructure.retrieval_first_engine import RetrievalFirstChatEngine

from src.config import AgentSettings
from src.infrastructure.embeddings import Embedder
from src.main import build_chat_engine, create_app
from tests.conftest import FakeEmbedder, parse_sse_events

_REQUEST_TOKEN = "550e8400-e29b-41d4-a716-446655440000"


class FakeLlmProvider:
    """1 つ目の資料を引用して答えるモデルと、フェイク埋め込みを作る"""

    def create_chat_model(self, model_name: str) -> Model:  # noqa: ARG002
        async def answer(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
            for text in ("最も単純な", "ニューラルネットワークです [S", "1]。"):
                yield text

        return FunctionModel(stream_function=answer)

    def create_embedder(self) -> Embedder:
        return FakeEmbedder()


@pytest.fixture
def retrieval_first_settings(agent_settings: AgentSettings) -> AgentSettings:
    return agent_settings.model_copy(update={"answer_flow": "retrieval_first"})


@pytest.fixture
async def retrieval_first_client(
    retrieval_first_settings: AgentSettings, index_conn: sqlite3.Connection
) -> AsyncIterator[AsyncClient]:
    app = create_app(
        retrieval_first_settings, index_conn=index_conn, llm_provider=FakeLlmProvider()
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as c:
        yield c


class TestRetrievalFirstChat:
    async def test_検索の表示と印のない本文と出典が届く(
        self, retrieval_first_client: AsyncClient
    ) -> None:
        response = await retrieval_first_client.post(
            "/v1/chat",
            json={"message": "パーセプトロンとは？", "request_token": _REQUEST_TOKEN},
        )

        events = parse_sse_events(response.text)
        types = [e["type"] for e in events]
        assert "error" not in types
        assert any(e.get("toolName") == "search_materials" for e in events)
        text = "".join(e["delta"] for e in events if e["type"] == "text-delta")
        assert text == "最も単純なニューラルネットワークです。"
        assert len([t for t in types if t.startswith("source")]) == 1

    async def test_保存した会話にも印が残らず出典が付く(
        self, retrieval_first_client: AsyncClient
    ) -> None:
        response = await retrieval_first_client.post(
            "/v1/chat",
            json={"message": "パーセプトロンとは？", "request_token": _REQUEST_TOKEN},
        )
        (thread_id,) = {
            e["data"]["threadId"]
            for e in parse_sse_events(response.text)
            if e["type"] == "data-thread"
        }

        thread = (await retrieval_first_client.get(f"/v1/threads/{thread_id}")).text

        assert "最も単純なニューラルネットワークです。" in thread
        assert "[S1]" not in thread
        assert "NN 講義ノート" in thread


class TestBuildChatEngine:
    def test_設定しなければ今の方式を使う(
        self, agent_settings: AgentSettings, index_conn: sqlite3.Connection
    ) -> None:
        engine = build_chat_engine(
            agent_settings, index_conn=index_conn, llm_provider=FakeLlmProvider(), trace_log=None
        )

        assert isinstance(engine, PydanticAIChatEngine)

    def test_retrieval_firstなら先に検索する方式を使う(
        self, retrieval_first_settings: AgentSettings, index_conn: sqlite3.Connection
    ) -> None:
        engine = build_chat_engine(
            retrieval_first_settings,
            index_conn=index_conn,
            llm_provider=FakeLlmProvider(),
            trace_log=None,
        )

        assert isinstance(engine, RetrievalFirstChatEngine)
