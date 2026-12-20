"""教材をメモリに読み込む検索（HybridMaterialSearch）のテスト"""

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path
from typing import override

import pytest
from quri_chat_core.application.material_search import MaterialSearchError, MaterialSearchResult
from quri_chat_core.domain.value_objects.resolved_scope import ResolvedScope

from src.infrastructure.index_builder import build_index
from src.infrastructure.index_db import connect_index
from src.infrastructure.retrieval.hybrid_material_search import HybridMaterialSearch
from tests.conftest import FakeEmbedder

_SAME_TEXT = "勾配降下法は損失を小さくする向きに重みを少しずつ動かす方法である。" * 3
# 講義の番号 → (題名, 見せるか, 本文)
_LECTURES: dict[int, list[tuple[str, bool, str]]] = {
    1: [
        ("第1回 講義資料", True, "環境構築では uv を使って依存をそろえる。"),
        ("第1回 文字起こし", False, "口頭で、締切は夕方五時ですと説明した。"),
    ],
    3: [
        ("第3回 文字起こし", False, _SAME_TEXT),
        ("第3回 講義資料", True, _SAME_TEXT),
        ("第3回 演習資料", True, "エージェントはツールを呼び出して環境の情報を集める。"),
    ],
    10: [("第10回 講義資料", True, "監視では環境の応答時間とエラー率を記録する。")],
}


async def _index(tmp_path: Path, lectures: dict[int, list[tuple[str, bool, str]]]) -> Path:
    materials_dir = tmp_path / "numbered"
    materials_dir.mkdir()
    manifest_lectures = []
    for number, materials in lectures.items():
        entries = []
        for i, (title, visible, text) in enumerate(materials):
            name = f"{number}-{i}.txt"
            (materials_dir / name).write_text(text, encoding="utf-8")
            entries.append({"title": title, "file": name, "visible": visible})
        manifest_lectures.append(
            {"slug": f"lecture-{number:02d}", "title": f"第{number}回", "materials": entries}
        )
    (materials_dir / "manifest.json").write_text(
        json.dumps(
            {"courses": [{"slug": "c", "title": "実践講座", "lectures": manifest_lectures}]}
        ),
        encoding="utf-8",
    )
    path = tmp_path / "numbered.sqlite"
    await build_index(materials_dir, path, FakeEmbedder())
    return path


@pytest.fixture
async def conn(tmp_path: Path) -> AsyncIterator[sqlite3.Connection]:
    connection = connect_index(await _index(tmp_path, _LECTURES))
    yield connection
    connection.close()


@pytest.fixture
def search(conn: sqlite3.Connection) -> HybridMaterialSearch:
    return HybridMaterialSearch.from_index(conn, FakeEmbedder())


def _titles(result: MaterialSearchResult) -> list[str]:
    return [block.title for block in result.blocks]


class FailingEmbedder(FakeEmbedder):
    @override
    async def embed(self, text: str) -> list[float]:
        raise ConnectionError("利用枠の上限")


class TestHybridMaterialSearch:
    async def test_意味が近い教材と語が一致する教材の両方を返す(
        self, conn: sqlite3.Connection
    ) -> None:
        class FirstLectureEmbedder(FakeEmbedder):
            """どの質問も、第10回の本文と同じ意味だとみなす"""

            @override
            async def embed(self, text: str) -> list[float]:
                return await super().embed(_LECTURES[10][0][2])

        search = HybridMaterialSearch.from_index(conn, FirstLectureEmbedder())

        result = await search.search("uv", previous_question=None, scope=None)

        sources = {block.title: block.retrieval_source for block in result.blocks}
        assert sources["第10回 講義資料"] == "vector"
        assert "第1回 講義資料" in sources

    @pytest.mark.parametrize(
        ("question", "lecture"),
        [
            ("第1回の環境について", "lecture-01"),
            ("第3回の環境について", "lecture-03"),
            ("第３回の環境について", "lecture-03"),
            ("第 10 回の環境について", "lecture-10"),
            ("第一回の環境について", "lecture-01"),
            ("第十回の環境について", "lecture-10"),
        ],
    )
    async def test_質問にある回の教材を優先する(
        self, search: HybridMaterialSearch, question: str, lecture: str
    ) -> None:
        result = await search.search(question, previous_question=None, scope=None)

        assert result.blocks[0].lecture_slug == lecture
        assert result.missing_lectures == ()

    async def test_複数の回を比べる質問では両方の回の教材を先に返す(
        self, search: HybridMaterialSearch
    ) -> None:
        result = await search.search(
            "第1回と第10回の環境の違いは？", previous_question=None, scope=None
        )

        assert {b.lecture_slug for b in result.blocks[:2]} == {"lecture-01", "lecture-10"}

    async def test_教材のない回を伝える(self, search: HybridMaterialSearch) -> None:
        result = await search.search(
            "第9回の宿題では何をしますか？", previous_question=None, scope=None
        )

        assert result.missing_lectures == ("第9回",)

    async def test_スコープの外は検索せず教材のない回とも言わない(
        self, search: HybridMaterialSearch
    ) -> None:
        scope = ResolvedScope(
            course_slug="c",
            course_name="実践講座",
            lecture_slug="lecture-03",
            lecture_name="第3回",
        )

        result = await search.search("第1回の環境との違いは？", previous_question=None, scope=scope)

        assert {b.lecture_slug for b in result.blocks} == {"lecture-03"}
        assert result.missing_lectures == ()
        assert result.out_of_scope_lectures == ("第1回",)

    async def test_範囲の中の回は範囲の外とは言わない(self, search: HybridMaterialSearch) -> None:
        scope = ResolvedScope(course_slug="c", course_name="実践講座")

        result = await search.search("第1回の環境は？", previous_question=None, scope=scope)

        assert result.out_of_scope_lectures == ()

    async def test_続けての質問に回があれば直前の質問の回は引きずらない(
        self, search: HybridMaterialSearch
    ) -> None:
        result = await search.search(
            "では第3回では？", previous_question="第9回の宿題は？", scope=None
        )

        assert result.missing_lectures == ()
        assert result.blocks[0].lecture_slug == "lecture-03"

    async def test_続けての質問に回がなければ直前の質問の回を使う(
        self, search: HybridMaterialSearch
    ) -> None:
        result = await search.search(
            "それを詳しく", previous_question="第10回の監視とは？", scope=None
        )

        assert result.blocks[0].lecture_slug == "lecture-10"

    async def test_別のコースのスコープでは何も返さない(self, search: HybridMaterialSearch) -> None:
        scope = ResolvedScope(course_slug="other", course_name="別の講座")

        result = await search.search("環境", previous_question=None, scope=scope)

        assert result.blocks == ()

    async def test_ほぼ同じ内容の教材は見せるほうを1つだけ残す(
        self, search: HybridMaterialSearch
    ) -> None:
        result = await search.search("勾配降下法", previous_question=None, scope=None)

        same = [t for t in _titles(result) if t in ("第3回 講義資料", "第3回 文字起こし")]
        assert same == ["第3回 講義資料"]

    async def test_見せない資料も結果に含める(self, search: HybridMaterialSearch) -> None:
        result = await search.search("締切は夕方五時", previous_question=None, scope=None)

        assert "第1回 文字起こし" in _titles(result)

    async def test_最大8件を返す(self, tmp_path: Path) -> None:
        lectures = {
            n: [(f"資料{n}", True, f"{n}番目の環境の説明である。" * 4)] for n in range(1, 13)
        }
        connection = connect_index(await _index(tmp_path, lectures))

        result = await HybridMaterialSearch.from_index(connection, FakeEmbedder()).search(
            "環境の説明", previous_question=None, scope=None
        )

        connection.close()
        assert len(result.blocks) == 8

    async def test_埋め込みが失敗しても語の一致で返す(self, conn: sqlite3.Connection) -> None:
        search = HybridMaterialSearch.from_index(conn, FailingEmbedder())

        result = await search.search("エージェント", previous_question=None, scope=None)

        assert _titles(result) == ["第3回 演習資料"]
        assert result.blocks[0].retrieval_source == "keyword"

    async def test_埋め込みが失敗し語も一致しなければ教材がないとは言わず例外を出す(
        self, conn: sqlite3.Connection
    ) -> None:
        search = HybridMaterialSearch.from_index(conn, FailingEmbedder())

        with pytest.raises(MaterialSearchError):
            await search.search("それはなぜですか？", previous_question=None, scope=None)

    async def test_両方の検索が失敗したら例外を出す(
        self, conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        search = HybridMaterialSearch.from_index(conn, FailingEmbedder())

        def fail(*_: object) -> list[int]:
            raise MemoryError

        monkeypatch.setattr(search, "_rank_by_words", fail)

        with pytest.raises(MaterialSearchError):
            await search.search("エージェント", previous_question=None, scope=None)

    @pytest.mark.parametrize("question", ["？？？", "🙂", " "])
    async def test_記号だけの質問でも失敗しない(
        self, search: HybridMaterialSearch, question: str
    ) -> None:
        await search.search(question, previous_question=None, scope=None)  # 例外なし

    async def test_読み込んだ後は接続を使わない(self, conn: sqlite3.Connection) -> None:
        search = HybridMaterialSearch.from_index(conn, FakeEmbedder())
        conn.close()

        assert (await search.search("エージェント", previous_question=None, scope=None)).blocks

    async def test_同時に検索しても結果が混ざらない(self, search: HybridMaterialSearch) -> None:
        questions = ["第1回の環境", "第3回のエージェント"]
        expected = [
            _titles(await search.search(q, previous_question=None, scope=None)) for q in questions
        ]

        results = await asyncio.gather(
            *(search.search(q, previous_question=None, scope=None) for q in questions * 50)
        )

        assert [_titles(r) for r in results] == expected * 50


async def test_講義名に回の番号がない教材では教材のない回と言わない(
    index_conn: sqlite3.Connection,
) -> None:
    search = HybridMaterialSearch.from_index(index_conn, FakeEmbedder())

    result = await search.search(
        "第3回のパーセプトロンについて", previous_question=None, scope=None
    )

    assert result.blocks
    assert result.missing_lectures == ()
