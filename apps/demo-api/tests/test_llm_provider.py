"""LLM_PROVIDER ごとのチャットモデルと埋め込みの組み立てのテスト"""

from typing import Any

import pytest
from botocore.client import BaseClient
from pydantic_ai import Agent
from pydantic_ai.models.bedrock import BedrockConverseModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIResponsesModel

from src.config import AgentSettings
from src.infrastructure.bedrock_client import create_bedrock_client
from src.infrastructure.embeddings import BedrockEmbedder, GeminiEmbedder, OpenAIEmbedder
from src.infrastructure.llm_provider import BedrockLlmProvider, create_llm_provider


@pytest.fixture
def bedrock_client(fake_aws_credentials: None) -> BaseClient:  # noqa: ARG001
    """偽の認証情報で作った本物のクライアント（通信する操作はテストごとに差し替える）"""
    return create_bedrock_client(region="ap-northeast-1", profile="")


class TestCreateLlmProvider:
    def test_OpenAIではOpenAIのチャットモデルと埋め込みを使う(self) -> None:
        provider = create_llm_provider(
            AgentSettings(llm_provider="openai", openai_api_key="sk-fake")
        )

        model = provider.create_chat_model("gpt-5.4")

        assert isinstance(model, OpenAIResponsesModel)
        assert model.model_name == "gpt-5.4"
        assert isinstance(provider.create_embedder(), OpenAIEmbedder)

    def test_GeminiではGeminiのチャットモデルと埋め込みを使う(self) -> None:
        provider = create_llm_provider(
            AgentSettings(llm_provider="gemini", gemini_api_key="gemini-fake")
        )

        model = provider.create_chat_model("gemini-3.5-flash-lite")

        assert isinstance(model, GoogleModel)
        assert model.model_name == "gemini-3.5-flash-lite"
        assert isinstance(provider.create_embedder(), GeminiEmbedder)

    @pytest.mark.usefixtures("fake_aws_credentials")
    def test_BedrockではBedrockのチャットモデルと埋め込みを使う(self) -> None:
        provider = create_llm_provider(AgentSettings(llm_provider="bedrock", aws_profile=""))

        model = provider.create_chat_model("amazon.nova-lite-v1:0")

        assert isinstance(model, BedrockConverseModel)
        assert model.model_name == "amazon.nova-lite-v1:0"
        assert isinstance(provider.create_embedder(), BedrockEmbedder)


class TestBedrockLlmProvider:
    async def test_回答に思考の文章が混ざらない(
        self, bedrock_client: BaseClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def converse_stream(**_: Any) -> dict[str, Any]:
            texts = ("<thinking>考え</thinking>\n", "答", "え")
            events: list[dict[str, Any]] = [
                {"messageStart": {"role": "assistant"}},
                *(
                    {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": t}}}
                    for t in texts
                ),
                {"contentBlockStop": {"contentBlockIndex": 0}},
                {"messageStop": {"stopReason": "end_turn"}},
                {"metadata": {"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}}},
            ]
            return {"stream": (e for e in events), "ResponseMetadata": {"RequestId": "r1"}}

        monkeypatch.setattr(bedrock_client, "converse_stream", converse_stream)
        model = BedrockLlmProvider(bedrock_client).create_chat_model("amazon.nova-lite-v1:0")

        async with Agent(model).run_stream("質問") as result:
            answer = await result.get_output()

        assert answer == "答え"
