"""索引の埋め込みを差し替える CLI（scripts/reembed_index.py）のテスト"""

from pathlib import Path

import pytest

from scripts.reembed_index import main


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """開発者の .env や環境変数のキーを読まないようにする"""
    monkeypatch.chdir(tmp_path)
    for name in ("LLM_PROVIDER", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


class TestReembedIndexScript:
    def test_認証情報がなければ設定方法を示して失敗する(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        output = tmp_path / "out.sqlite"

        exit_code = main(["--source", str(tmp_path / "index.sqlite"), "--output", str(output)])

        assert exit_code == 1
        assert "GEMINI_API_KEY" in capsys.readouterr().err
        assert not output.exists()

    def test_元の索引がなければ理由を示して失敗する(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
        output = tmp_path / "out.sqlite"

        exit_code = main(["--source", str(tmp_path / "none.sqlite"), "--output", str(output)])

        assert exit_code == 1
        assert "教材索引が見つかりません" in capsys.readouterr().err
        assert not output.exists()
