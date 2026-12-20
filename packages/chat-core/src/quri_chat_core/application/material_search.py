"""教材の検索の窓口。回答の手順（ChatEngine の実装）が、検索の実装を知らずに使う"""

from dataclasses import dataclass
from typing import Protocol

from quri_chat_core.domain.retrieval import RetrievedBlock
from quri_chat_core.domain.value_objects.resolved_scope import ResolvedScope


class MaterialSearchError(Exception):
    """どの検索も失敗し、教材を参照できなかった"""


@dataclass(frozen=True)
class MaterialSearchResult:
    """1 回の質問で見つかった教材

    blocks:
        モデルに渡す順に並んだ教材
    missing_lectures:
        質問にあるが、教材が 1 件もない回（例: "第9回"）
    """

    blocks: tuple[RetrievedBlock, ...]
    missing_lectures: tuple[str, ...]


class MaterialSearch(Protocol):
    """質問に関係する教材を選ぶコンポーネントの Protocol"""

    async def search(self, query: str, scope: ResolvedScope | None) -> MaterialSearchResult:
        """教材を選ぶ。見つからなければ空の結果を返す。

        Raises:
            MaterialSearchError: 検索が失敗し、教材があるかどうかも分からない場合
        """
        ...
