"""教材索引（index.sqlite）の埋め込みを作り直す CLI

使い方（apps/demo-api から）:

    LLM_PROVIDER=bedrock AWS_PROFILE=<プロファイル名> uv run python scripts/reembed_index.py \\
        --source data/index.sqlite --output data/index.bedrock.sqlite

元の索引は変えない。LLM_PROVIDER と認証情報は、サーバと同じく環境変数か .env から読む。
"""

import argparse
import asyncio
import sys
from pathlib import Path

# scripts/ から直接実行できるよう、apps/demo-api をパスに追加する
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import AgentSettings  # noqa: E402
from src.infrastructure.index_db import (  # noqa: E402
    IndexNotFoundError,
    IndexSchemaMismatchError,
)
from src.infrastructure.index_reembedder import SameIndexPathError, reembed_index  # noqa: E402
from src.infrastructure.llm_provider import create_llm_provider  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="教材索引の埋め込みを別のモデルで作り直す")
    parser.add_argument("--source", type=Path, required=True, help="元の index.sqlite のパス")
    parser.add_argument("--output", type=Path, required=True, help="作り直した索引のパス")
    args = parser.parse_args(argv)

    try:
        embedder = create_llm_provider(AgentSettings()).create_embedder()
        count = asyncio.run(reembed_index(args.source, args.output, embedder))
    except (
        RuntimeError,
        SameIndexPathError,
        IndexNotFoundError,
        IndexSchemaMismatchError,
    ) as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1

    print(
        f"索引の埋め込みを作り直しました: {args.output}\n"
        f"  埋め込み:  {embedder.model.name}（{embedder.model.dimensions} 次元）\n"
        f"  chunks:    {count}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
