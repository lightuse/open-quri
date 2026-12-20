"""pnpm dev の事前チェック: demo-api を起動できる設定がそろっているかを確かめる

scripts/dev.sh が apps/demo-api で実行する。サーバと同じ AgentSettings と validate_settings で
環境変数と .env を読むので、.env の解釈（行末コメント・引用符など）がサーバと食い違わない。

そろっていれば LLM_PROVIDER の値を標準出力に出して 0 を返す。足りなければ、設定方法の
案内を標準出力に出して 1 を返す。

--index-db-path を付けると、設定の INDEX_DB_PATH だけを標準出力に出す（dev.sh が .env の値を使うため）。
"""

import argparse
import sys
from pathlib import Path

# scripts/ から直接実行できるよう、apps/demo-api をパスに追加する
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import ValidationError  # noqa: E402

from src.config import AgentSettings  # noqa: E402
from src.main import validate_settings  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="demo-api を起動できる設定がそろっているかを確かめる"
    )
    parser.add_argument("--index-db-path", action="store_true", help="教材索引のパスだけを出力する")
    args = parser.parse_args(argv)

    try:
        settings = AgentSettings()
        if args.index_db_path:
            print(settings.index_db_path)
            return 0
        validate_settings(settings)
    except ValidationError as e:
        for error in e.errors():
            field = ".".join(str(part) for part in error["loc"]).upper()
            print(f"{field}: {error['msg']}")
        return 1
    except RuntimeError as e:
        print(e)
        return 1
    print(settings.llm_provider)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
