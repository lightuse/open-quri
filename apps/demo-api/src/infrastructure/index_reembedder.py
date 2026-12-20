"""教材索引の埋め込みの差し替え

配布された索引は PDF から作られていて、手元では作り直せない。索引に入っている本文を使い、
埋め込みだけを別のモデルで作り直した索引を別のファイルに作る。ID は変えないので、
埋め込みモデルが違う索引同士で検索結果を直接比べられる。
"""

import sqlite3
from contextlib import closing
from pathlib import Path

from src.infrastructure.embeddings import Embedder
from src.infrastructure.index_db import connect_index
from src.infrastructure.retrieval.sqlite_retriever import _embedding_to_blob

_EMBED_BATCH_SIZE = 100


class SameIndexPathError(Exception):
    """元の索引と出力先が同じファイルを指している"""

    def __init__(self, path: Path):
        super().__init__(
            f"元の索引と出力先が同じファイルです: {path}\n"
            "元の索引を残すため、--output には別のパスを指定してください。"
        )


async def reembed_index(source: Path, output: Path, embedder: Embedder) -> int:
    """source を写し、全チャンクの埋め込みを embedder で作り直して output に書く。

    途中で失敗しても、前からある output は変えず、作りかけも残さない。

    Returns:
        埋め込みを作り直したチャンクの数

    Raises:
        SameIndexPathError: source と output が同じファイルを指す
        IndexNotFoundError: source がない
        IndexSchemaMismatchError: source のスキーマバージョンが一致しない
    """
    if source.resolve() == output.resolve():
        raise SameIndexPathError(source)
    partial = output.with_name(f"{output.name}.partial")
    with closing(connect_index(source)) as source_conn:
        try:
            partial.unlink(missing_ok=True)
            with closing(sqlite3.connect(partial)) as conn:
                source_conn.backup(conn)
                count = await _replace_embeddings(conn, embedder)
            partial.replace(output)
        finally:
            partial.unlink(missing_ok=True)
    return count


async def _replace_embeddings(conn: sqlite3.Connection, embedder: Embedder) -> int:
    chunks = conn.execute("SELECT id, chunk_text FROM chunks ORDER BY id").fetchall()
    for start in range(0, len(chunks), _EMBED_BATCH_SIZE):
        batch = chunks[start : start + _EMBED_BATCH_SIZE]
        embeddings = await embedder.embed_batch([text for _, text in batch])
        conn.executemany(
            "UPDATE chunks SET embedding = ? WHERE id = ?",
            [
                (_embedding_to_blob(embedding), chunk_id)
                for (chunk_id, _), embedding in zip(batch, embeddings, strict=True)
            ],
        )
    conn.executemany(
        "UPDATE index_meta SET value = ? WHERE key = ?",
        [
            (embedder.model.name, "embedding_model"),
            (str(embedder.model.dimensions), "embedding_dimensions"),
        ],
    )
    conn.commit()
    # 元より次元数が小さいと空きが残るので詰める
    conn.execute("VACUUM")
    return len(chunks)
