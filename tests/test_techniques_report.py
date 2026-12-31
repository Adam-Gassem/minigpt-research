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


def test_answer_kind():
    from minigpt import posttrain as pt
    from minigpt.fineweb import EOT
    from minigpt.techniques_report import answer_kind

    codec = pt.Codec()
    ans = codec.answer(726)
    assert answer_kind(codec, ans, 726) == "correct"
    assert answer_kind(codec, ans, 727) == "wrong"
    assert answer_kind(codec, ans[:-1] + codec.enc.encode(" action"), 726) == "endless"
    assert answer_kind(codec, codec.enc.encode(" 7 x") + [EOT], 726) == "junk"
