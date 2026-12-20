"""LLM_PROVIDER ごとの、チャット応答のモデルと質問の埋め込みの組み立て

チャット応答と埋め込みは同じ提供元の認証情報 1 つで動かす。Gemini は、講座の演習で
受講生が Google AI Studio の無料枠のキーだけで demo-api を動かせるようにするためのもの。
Bedrock は、講座の AWS 環境で API キーを置かずに動かすためのもの。
"""

from typing import Protocol, cast

from botocore.client import BaseClient
from google import genai
from pydantic_ai.models import Model
from pydantic_ai.models.bedrock import BedrockConverseModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.bedrock import BedrockProvider
from pydantic_ai.providers.google import GoogleProvider
from quri_chat_core.domain.model_policy import ModelPolicy
from quri_chat_core.infrastructure.agent_factory import create_openai_model
from quri_chat_core.infrastructure.config import OpenAICredentials, build_async_openai_client

from src.config import AgentSettings
from src.infrastructure.bedrock_client import create_bedrock_client
from src.infrastructure.embeddings import (
    BedrockEmbedder,
    Embedder,
    GeminiEmbedder,
    OpenAIEmbedder,
)
from src.infrastructure.leading_thinking_filter import LeadingThinkingStrippedClient


class LlmProvider(Protocol):
    """チャット応答のモデルと質問の埋め込みを、同じ提供元から作る"""

    def create_chat_model(self, model_name: str) -> Model:
        """ANSWER_AGENT_MODEL_NAME のモデルを作る"""
        ...

    def create_embedder(self) -> Embedder:
        """検索と索引づくりに使う埋め込みを作る"""
        ...


class OpenAILlmProvider:
    """OpenAI API で応答と埋め込みを作る"""

    def __init__(self, api_key: str):
        self._creds = OpenAICredentials(api_key=api_key)

    def create_chat_model(self, model_name: str) -> Model:
        return create_openai_model(ModelPolicy(answer_agent_model_name=model_name), self._creds)

    def create_embedder(self) -> Embedder:
        return OpenAIEmbedder(client=build_async_openai_client(self._creds))


class GeminiLlmProvider:
    """Gemini API（Google AI Studio のキー）で応答と埋め込みを作る"""

    def __init__(self, client: genai.Client):
        self._client = client

    def create_chat_model(self, model_name: str) -> Model:
        return GoogleModel(model_name, provider=GoogleProvider(client=self._client))

    def create_embedder(self) -> Embedder:
        return GeminiEmbedder(self._client)


class BedrockLlmProvider:
    """Amazon Bedrock で応答と埋め込みを作る"""

    def __init__(self, client: BaseClient):
        self._client = client

    def create_chat_model(self, model_name: str) -> Model:
        # 包みは BaseClient を継承しないが、使われる操作と属性は元のクライアントに任せている
        client = cast(BaseClient, LeadingThinkingStrippedClient(self._client))
        return BedrockConverseModel(model_name, provider=BedrockProvider(bedrock_client=client))

    def create_embedder(self) -> Embedder:
        return BedrockEmbedder(self._client)


def create_llm_provider(settings: AgentSettings) -> LlmProvider:
    """LLM_PROVIDER に応じた LlmProvider を作る。

    Raises:
        RuntimeError: LLM_PROVIDER に対応する API キーか AWS の認証情報がない場合
    """
    match settings.llm_provider:
        case "openai":
            return OpenAILlmProvider(settings.require_openai_api_key())
        case "gemini":
            return GeminiLlmProvider(genai.Client(api_key=settings.require_gemini_api_key()))
        case "bedrock":
            return BedrockLlmProvider(
                create_bedrock_client(region=settings.aws_region, profile=settings.aws_profile)
            )
