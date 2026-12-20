"""Titan の埋め込み（BedrockEmbedder）のテスト

Pydantic AI の Bedrock 対応はそのまま使い、boto3 のクライアントだけを差し替えて、
Bedrock に送る内容と返ってきた埋め込みの扱いを確かめる。
"""

import io
import json
import time
from typing import Any

import pytest
from botocore.exceptions import TokenRetrievalError

from src.infrastructure.embeddings import BEDROCK_EMBEDDING_MODEL, BedrockEmbedder


class RecordingBedrockClient:
    """invoke_model を記録し、入力の文字数を 1 つ目の値にした埋め込みを返す"""

    def __init__(self, *, slow_text: str | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._slow_text = slow_text

    def invoke_model(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        text = json.loads(kwargs["body"])["inputText"]
        if text == self._slow_text:
            time.sleep(0.05)
        body = {"embedding": [float(len(text)), 0.5], "inputTextTokenCount": 1}
        return {
            "body": io.BytesIO(json.dumps(body).encode()),
            "ResponseMetadata": {"HTTPHeaders": {"x-amzn-bedrock-input-token-count": "1"}},
        }


class TestBedrockEmbedder:
    async def test_質問をTitanで1024次元を指定して埋め込む(self) -> None:
        client = RecordingBedrockClient()

        vector = await BedrockEmbedder(client).embed("質問です")

        assert vector == [4.0, 0.5]
        (call,) = client.calls
        assert call["modelId"] == "amazon.titan-embed-text-v2:0"
        assert json.loads(call["body"])["dimensions"] == 1024

    async def test_先の応答が遅れても入力の順に埋め込みを返す(self) -> None:
        client = RecordingBedrockClient(slow_text="あ")

        vectors = await BedrockEmbedder(client).embed_batch(["あ", "いい", "ううう"])

        assert vectors == [[1.0, 0.5], [2.0, 0.5], [3.0, 0.5]]

    def test_埋め込みの種類はTitanの埋め込みモデルである(self) -> None:
        assert BedrockEmbedder(RecordingBedrockClient()).model == BEDROCK_EMBEDDING_MODEL

    async def test_AWSのログインが切れていればログイン方法を示して失敗する(self) -> None:
        class ExpiredLoginClient:
            def invoke_model(self, **_: Any) -> dict[str, Any]:
                raise TokenRetrievalError(provider="sso", error_msg="Token has expired")

        with pytest.raises(RuntimeError, match="(?s)Token has expired.*aws sso login"):
            await BedrockEmbedder(ExpiredLoginClient()).embed_batch(["あ", "い"])
