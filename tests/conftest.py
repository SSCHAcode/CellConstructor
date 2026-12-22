import pytest


@pytest.fixture
def tmp_workdir(tmp_path, monkeypatch):
    """Run tests that write relative filenames in an isolated directory."""
    monkeypatch.chdir(tmp_path)
