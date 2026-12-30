from minigpt.techniques_report import token_kind


def test_token_kinds():
    assert token_kind(" the") == "word"
    assert token_kind(" Google") == "Capitalised word"
    assert token_kind("ers") == "word piece"
    assert token_kind(" 2013") == "number"
    assert token_kind(",") == "punctuation"
    assert token_kind(' "') == "punctuation"
    assert token_kind("\n") == "whitespace"
    assert token_kind("<|endoftext|>") == "end of text"
