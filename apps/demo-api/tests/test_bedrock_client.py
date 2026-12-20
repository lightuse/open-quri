"""Bedrock を呼ぶクライアントの組み立て（create_bedrock_client）のテスト"""

import pytest

from src.infrastructure.bedrock_client import create_bedrock_client


@pytest.mark.usefixtures("isolated_aws_env")
class TestCreateBedrockClient:
    def test_認証情報があれば指定したリージョンのクライアントを作る(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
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
