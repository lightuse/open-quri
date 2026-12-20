"""先に検索する回答の手順（retrieval_first）のための教材検索

意味の近さと語の一致で探した順位を合わせて、モデルに渡す教材を選ぶ。起動時に索引をメモリに
読み込むので、同時に検索しても DB の接続を取り合わない。
"""

import asyncio
import logging
import re
import sqlite3
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from uuid import UUID

import numpy as np
from numpy.typing import NDArray
from quri_chat_core.application.material_search import MaterialSearchError, MaterialSearchResult
from quri_chat_core.domain.retrieval import RetrievedBlock
from quri_chat_core.domain.value_objects.resolved_scope import ResolvedScope

from src.infrastructure.embeddings import Embedder

logger = logging.getLogger(__name__)

_MAX_BLOCKS = 8
_TOP_PER_SEARCH = 8
_RANK_OFFSET = 10
_LECTURE_WEIGHT = 1.5
_SAME_CONTENT_CHARS = 80

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_\-\.]+|[ァ-ヴー]{3,}|[一-龥]{2,}")
# どの質問にも出やすく、教材を絞り込めない語
_COMMON_WORDS = frozenset({"教えてください", "何ですか", "どの", "場合", "演習", "宿題"})
_LECTURE_NUMBER = re.compile(r"第\s*(\d+|[一二三四五六七八九十]+)\s*回")
_KANJI_DIGITS = {c: n for n, c in enumerate("一二三四五六七八九", start=1)}

_Mask = NDArray[np.bool_]


@dataclass(frozen=True)
class _LoadedBlock:
    block: RetrievedBlock
    lowered: str
    content_key: str
    lecture_number: int | None


def _to_int(number: str) -> int:
    """算用数字か、99 までの漢数字を数にする"""
    if number.isdecimal():
        return int(number)
    tens, ten, ones = number.rpartition("十")
    return (_KANJI_DIGITS.get(tens, 1) * 10 if ten else 0) + _KANJI_DIGITS.get(ones, 0)


def _lecture_numbers(text: str) -> list[int]:
    """「第N回」の N を、現れた順に重複なく取り出す。全角の数字と漢数字も読む"""
    normalized = unicodedata.normalize("NFKC", text)
    return list(dict.fromkeys(_to_int(n) for n in _LECTURE_NUMBER.findall(normalized)))


def _normalize_rows(matrix: NDArray[np.float32]) -> NDArray[np.float32]:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


class HybridMaterialSearch:
    """MaterialSearch の実装"""

    def __init__(
        self,
        blocks: Sequence[_LoadedBlock],
        chunk_vectors: NDArray[np.float32],
        chunk_blocks: NDArray[np.intp],
        embedder: Embedder,
    ):
        """
        Args:
            chunk_vectors: 長さを 1 にそろえたチャンクの埋め込み（1 行に 1 チャンク）
            chunk_blocks: チャンクごとの、blocks の中の位置
        """
        self._blocks = blocks
        self._chunk_vectors = chunk_vectors
        self._chunk_blocks = chunk_blocks
        self._embedder = embedder

    @classmethod
    def from_index(cls, conn: sqlite3.Connection, embedder: Embedder) -> "HybridMaterialSearch":
        """索引を読み込む。読み込んだ後は conn を使わない"""
        rows = conn.execute(
            """
            SELECT b.id, b.content, b.page_number, m.id AS material_id, m.title, m.visible,
                   m.file_name, m.course_slug, m.lecture_slug, l.title AS lecture_title
            FROM blocks b
            INNER JOIN materials m ON m.id = b.material_id
            INNER JOIN lectures l ON l.course_slug = m.course_slug AND l.slug = m.lecture_slug
            ORDER BY b.rowid
            """
        ).fetchall()
        blocks = [_load_block(row) for row in rows]
        position = {row["id"]: i for i, row in enumerate(rows)}
        chunks = conn.execute("SELECT block_id, embedding FROM chunks ORDER BY id").fetchall()
        vectors = np.array(
            [np.frombuffer(chunk["embedding"], dtype="<f4") for chunk in chunks], dtype=np.float32
        ).reshape(len(chunks), embedder.model.dimensions)
        chunk_blocks = np.array([position[chunk["block_id"]] for chunk in chunks], dtype=np.intp)
        return cls(blocks, _normalize_rows(vectors), chunk_blocks, embedder)

    async def search(
        self, question: str, *, previous_question: str | None, scope: ResolvedScope | None
    ) -> MaterialSearchResult:
        query = question if previous_question is None else f"{previous_question}\n{question}"
        # 「では第8回では？」に前の質問の回を引きずらないよう、今の質問の回を先にみる
        numbers = _lecture_numbers(question) or _lecture_numbers(query)
        try:
            embedding = np.array(await self._embedder.embed(query), dtype=np.float32)
        except Exception:
            logger.exception("質問の埋め込みに失敗したため、語の一致だけで検索します")
            embedding = None
        try:
            result = await asyncio.to_thread(self._select, query, numbers, embedding, scope)
        except Exception as e:
            raise MaterialSearchError from e
        if embedding is None and not result.blocks:
            # 意味の検索ができていないので、教材がないとは言い切れない
            raise MaterialSearchError
        return result

    def _select(
        self,
        query: str,
        numbers: Sequence[int],
        embedding: NDArray[np.float32] | None,
        scope: ResolvedScope | None,
    ) -> MaterialSearchResult:
        in_scope = self._mask(
            b.block.course_slug == scope.course_slug
            and scope.lecture_slug in (None, b.block.lecture_slug)
            if scope is not None
            else True
            for b in self._blocks
        )
        areas = [(in_scope, 1.0)]
        areas += [
            (in_scope & self._mask(b.lecture_number == n for b in self._blocks), _LECTURE_WEIGHT)
            for n in numbers
        ]

        scores: dict[int, float] = {}
        by_meaning: set[int] = set()
        for allowed, weight in areas:
            if not allowed.any():
                continue
            rankings = [self._rank_by_words(query, allowed)]
            if embedding is not None:
                rankings.insert(0, self._rank_by_meaning(embedding, allowed))
                by_meaning.update(rankings[0])
            for ranking in rankings:
                for rank, i in enumerate(ranking):
                    scores[i] = scores.get(i, 0.0) + weight / (_RANK_OFFSET + rank)

        return MaterialSearchResult(
            blocks=tuple(
                replace(
                    self._blocks[i].block,
                    score=scores[i],
                    retrieval_source="vector" if i in by_meaning else "keyword",
                )
                for i in self._unique_contents(sorted(scores, key=lambda i: -scores[i]))
            ),
            **self._unavailable_lectures(numbers, scope),
        )

    def _mask(self, values: Iterable[bool]) -> _Mask:
        return np.fromiter(values, dtype=np.bool_, count=len(self._blocks))

    def _rank_by_meaning(self, embedding: NDArray[np.float32], allowed: _Mask) -> list[int]:
        """意味が近い順の、ブロックの位置。ブロックの近さは、最も近いチャンクで決める"""
        chunks = np.flatnonzero(allowed[self._chunk_blocks])
        similarities = self._chunk_vectors[chunks] @ _normalize_rows(embedding)
        ranked: dict[int, None] = {}
        for i in np.argsort(-similarities, kind="stable"):
            ranked.setdefault(int(self._chunk_blocks[chunks[i]]))
            if len(ranked) == _TOP_PER_SEARCH:
                break
        return list(ranked)

    def _rank_by_words(self, query: str, allowed: _Mask) -> list[int]:
        """質問の語を多く含む順の、ブロックの位置。1 つも含まなければ入れない"""
        words = [w.lower() for w in _WORD.findall(query) if w not in _COMMON_WORDS]
        hits = {
            int(i): sum(word in self._blocks[i].lowered for word in words)
            for i in np.flatnonzero(allowed)
        }
        ranked = sorted((i for i, count in hits.items() if count), key=lambda i: -hits[i])
        return ranked[:_TOP_PER_SEARCH]

    def _unique_contents(self, ranked: Sequence[int]) -> list[int]:
        """ほぼ同じ内容を 1 つにまとめる。受講者に見せる教材があれば、そちらを残す"""
        chosen: dict[str, int] = {}
        for i in ranked:
            key = self._blocks[i].content_key
            if key not in chosen:
                if len(chosen) < _MAX_BLOCKS:
                    chosen[key] = i
            elif self._blocks[i].block.visible and not self._blocks[chosen[key]].block.visible:
                chosen[key] = i
        return list(chosen.values())

    def _unavailable_lectures(
        self, numbers: Sequence[int], scope: ResolvedScope | None
    ) -> dict[str, tuple[str, ...]]:
        """質問にある回のうち、教材がないものと、スコープの外のもの。

        講義名に回の番号を使わない教材では、どちらとも判断しない。
        """
        numbered = [
            b
            for b in self._blocks
            if b.lecture_number is not None
            and (scope is None or b.block.course_slug == scope.course_slug)
        ]
        known = {b.lecture_number for b in numbered}
        searched = {
            b.lecture_number
            for b in numbered
            if scope is None or scope.lecture_slug in (None, b.block.lecture_slug)
        }
        return {
            "missing_lectures": tuple(f"第{n}回" for n in numbers if known and n not in known),
            "out_of_scope_lectures": tuple(f"第{n}回" for n in numbers if n in known - searched),
        }


def _load_block(row: sqlite3.Row) -> _LoadedBlock:
    content = row["content"]
    return _LoadedBlock(
        block=RetrievedBlock(
            block_id=UUID(row["id"]),
            content=content,
            retrieval_source="vector",
            title=row["title"],
            material_id=UUID(row["material_id"]),
            visible=bool(row["visible"]),
            source_uri=row["file_name"],
            score=0.0,
            page_number=row["page_number"],
            course_slug=row["course_slug"],
            lecture_slug=row["lecture_slug"],
        ),
        lowered=content.lower(),
        content_key=re.sub(r"\s", "", content)[:_SAME_CONTENT_CHARS],
        lecture_number=next(iter(_lecture_numbers(row["lecture_title"])), None),
    )
