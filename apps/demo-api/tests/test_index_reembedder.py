"""索引の埋め込みの差し替え（reembed_index）のテスト"""

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import override

import pytest

from src.infrastructure import index_reembedder
from src.infrastructure.index_db import (
    EmbeddingModel,
    connect_index,
    ensure_index_embedding_model,
)
from src.infrastructure.index_reembedder import SameIndexPathError, reembed_index
from tests.conftest import FakeEmbedder

OTHER_MODEL = EmbeddingModel(name="other", dimensions=16)
_COPIED_COLUMNS = {
    "courses": "*",
    "lectures": "*",
    "materials": "*",
    "blocks": "*",
    "chunks": "id, block_id, chunk_idx, chunk_text",
}


def _copied_rows(path: Path) -> dict[str, list[tuple]]:
    with closing(sqlite3.connect(path)) as conn:
        return {
            table: conn.execute(f"SELECT {columns} FROM {table} ORDER BY rowid").fetchall()
            for table, columns in _COPIED_COLUMNS.items()
        }


class FailingOnSecondBatchEmbedder(FakeEmbedder):
    """2 回目の埋め込みで失敗する"""

    def __init__(self) -> None:
        super().__init__(OTHER_MODEL)
        self._calls = 0

    @override
    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self._calls += 1
        if self._calls == 2:
            raise ConnectionError("利用枠の上限")
        return await super().embed_batch(texts)


class TestReembedIndex:
    async def test_教材と本文とチャンクをIDも含めてそのまま写す(
        self, index_path: Path, tmp_path: Path
    ) -> None:
        output = tmp_path / "other.sqlite"

        await reembed_index(index_path, output, FakeEmbedder(OTHER_MODEL))

        assert _copied_rows(output) == _copied_rows(index_path)

    async def test_埋め込みとモデルの記録を差し替える(
        self, index_path: Path, tmp_path: Path
    ) -> None:
        output = tmp_path / "other.sqlite"

        count = await reembed_index(index_path, output, FakeEmbedder(OTHER_MODEL))

        with closing(connect_index(output)) as conn:
            ensure_index_embedding_model(conn, OTHER_MODEL)  # 例外なし
            sizes = [row[0] for row in conn.execute("SELECT length(embedding) FROM chunks")]
        assert sizes == [16 * 4] * count
        assert count > 1

    async def test_元の索引は変わらない(self, index_path: Path, tmp_path: Path) -> None:
        before = index_path.read_bytes()

        await reembed_index(index_path, tmp_path / "other.sqlite", FakeEmbedder(OTHER_MODEL))

        assert index_path.read_bytes() == before

    @pytest.mark.parametrize("via_symlink", [False, True])
    async def test_元と出力が同じファイルなら止める(
        self, index_path: Path, tmp_path: Path, via_symlink: bool
    ) -> None:
        output = index_path
        if via_symlink:
            output = tmp_path / "link.sqlite"
            output.symlink_to(index_path)
        before = index_path.read_bytes()

        with pytest.raises(SameIndexPathError):
            await reembed_index(index_path, output, FakeEmbedder(OTHER_MODEL))

        assert index_path.read_bytes() == before

    async def test_元の名前が出力名に_partial_を付けたものでも元を消さない(
        self, index_path: Path, tmp_path: Path
    ) -> None:
        source = index_path.rename(tmp_path / "other.sqlite.partial")
        before = source.read_bytes()

        await reembed_index(source, tmp_path / "other.sqlite", FakeEmbedder(OTHER_MODEL))

        assert source.read_bytes() == before

    async def test_途中で失敗しても前の出力を残し作りかけを消す(
        self, index_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(index_reembedder, "_EMBED_BATCH_SIZE", 1)
        output_dir = tmp_path / "out"
        output_dir.mkdir()
        output = output_dir / "other.sqlite"
        output.write_bytes(b"previous")

        with pytest.raises(ConnectionError):
            await reembed_index(index_path, output, FailingOnSecondBatchEmbedder())

        assert output.read_bytes() == b"previous"
        assert list(output_dir.iterdir()) == [output]
