"""分词与字符 n-gram 测试。"""

from mini_rag.tokenizer import char_ngrams, tokenize


def test_tokenize_english_words():
    assert tokenize("Hello World 2026") == ["hello", "world", "2026"]


def test_tokenize_chinese_unigram_bigram():
    toks = tokenize("差旅")
    # 单字 + 二元组
    assert "差" in toks and "旅" in toks and "差旅" in toks


def test_tokenize_mixed():
    toks = tokenize("报销ABC")
    assert "abc" in toks
    assert "报" in toks and "销" in toks


def test_tokenize_empty():
    assert tokenize("") == []
    assert tokenize("   ") == []


def test_char_ngrams():
    assert char_ngrams("abcd", 3) == ["abc", "bcd"]
    assert char_ngrams("ab", 3) == ["ab"]
    assert char_ngrams("", 3) == []
