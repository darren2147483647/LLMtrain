import pytest


@pytest.fixture(autouse=True)
def offline_jieba(monkeypatch):
    """ROUGE segments with jieba's Traditional-Chinese dictionary, which scoring downloads on first
    use. Tests use jieba's bundled default dictionary instead, so they run offline; the download
    itself is tested on its own in test_scoring.py."""
    import jieba

    import llmtrain.scoring as scoring

    tokenizer = jieba.Tokenizer()
    monkeypatch.setattr(scoring, "_segmenter", lambda: tokenizer)
