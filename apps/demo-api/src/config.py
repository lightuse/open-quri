"""AgentSettings - アプリケーション設定"""

from typing import Literal

from pydantic_settings import BaseSettings

# チャット応答と質問の埋め込みに使う API の提供元。索引を作るときにも同じ値を使う
LlmProviderName = Literal["openai", "gemini", "bedrock"]

# 回答の手順。agent は検索をモデルに任せ、retrieval_first は先に検索してからモデルを 1 回だけ呼ぶ
AnswerFlow = Literal["agent", "retrieval_first"]


class AgentSettings(BaseSettings):
    """アプリケーション設定"""

    llm_provider: LlmProviderName = "openai"
    openai_api_key: str = ""
    gemini_api_key: str = ""
    # Bedrock を呼ぶリージョンと、AWS プロファイル（空なら AWS の標準の順序で認証情報を探す）
    aws_region: str = "ap-northeast-1"
    aws_profile: str = ""
    answer_agent_model_name: str = ""
    answer_flow: AnswerFlow = "agent"
    index_db_path: str = "data/index.sqlite"
    chat_db_path: str = "data/chat.sqlite"
    materials_dir: str = "data/materials"
    public_base_url: str = "http://localhost:8001"
    cors_origins: str = "http://localhost:5173"
    # 1 にすると、質問ごとに回答までの流れをターミナルと quri_trace_file（JSONL）に書き出す
    quri_trace: bool = False
    quri_trace_file: str = "data/traces.jsonl"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    def require_openai_api_key(self) -> str:
        """OpenAI API キーを返す。

        Raises:
            RuntimeError: 未設定の場合（設定方法を案内する）
        """
        return self._require_api_key(self.openai_api_key, "OPENAI_API_KEY", "openai")

    def require_gemini_api_key(self) -> str:
        """Gemini API キーを返す。

        Raises:
            RuntimeError: 未設定の場合（設定方法を案内する）
        """
        return self._require_api_key(self.gemini_api_key, "GEMINI_API_KEY", "gemini")

    def _require_api_key(self, api_key: str, env_name: str, placeholder: str) -> str:
        if not api_key:
            raise RuntimeError(
                f"{env_name} が設定されていません（LLM_PROVIDER={self.llm_provider}）。\n"
                ".env ファイルに以下を設定してください:\n"
                f"  {env_name}=<your-{placeholder}-api-key>"
            )
        return api_key
