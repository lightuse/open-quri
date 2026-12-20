"""設定から Amazon Bedrock のクライアントを作る"""

import boto3
from botocore.client import BaseClient
from botocore.config import Config
from botocore.exceptions import ProfileNotFound

_LOGIN_GUIDE = (
    "LLM_PROVIDER=bedrock では、AWS の認証情報が必要です。\n"
    "AWS にログインし、使うプロファイル名を .env の AWS_PROFILE に設定してください:\n"
    "  aws sso login --profile <プロファイル名>"
)


def create_bedrock_client(*, region: str, profile: str) -> BaseClient:
    """Bedrock Runtime のクライアントを作る。

    ログインの期限切れは通信しないと分からないため、ここでは確かめない。

    Args:
        region: Bedrock を呼ぶリージョン
        profile: AWS プロファイル名。空なら AWS の標準の順序で認証情報を探す

    Raises:
        RuntimeError: プロファイルか認証情報が見つからない場合（設定方法を案内する）
    """
    try:
        session = boto3.Session(region_name=region, profile_name=profile or None)
    except ProfileNotFound as e:
        raise RuntimeError(f"AWS のプロファイルが見つかりません: {profile}\n{_LOGIN_GUIDE}") from e
    if session.get_credentials() is None:
        raise RuntimeError(f"AWS の認証情報が見つかりません。\n{_LOGIN_GUIDE}")
    return session.client(
        "bedrock-runtime",
        config=Config(retries={"mode": "standard", "total_max_attempts": 5}),
    )
