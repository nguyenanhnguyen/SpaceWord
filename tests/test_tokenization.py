import pytest

from spaceword.datasets.items import Item
from spaceword.patchscopes import contains_target, placeholder_positions, score_generation
from spaceword.tokenization import align, encode_item, piece_strings, syllable_token_report


def make_item(target="học sinh", context="Thanh bắt chuyện với", condition="word"):
    return Item("w|t:s1|4", condition, target, tuple(target.split()), context, "t:s1", "NOUN", 4)


def test_align_ignores_space_only_overlap():
    text = "ab cd"
    offsets = [(0, 2), (2, 5)]  # second token " cd" carries the space
    assert align(offsets, [(0, 2), (3, 5)], text) == [[0], [1]]


def test_encode_item_context(fake_tok):
    enc = encode_item(fake_tok, make_item(), "context")
    toks = [fake_tok.decode([i]) for i in enc.input_ids]
    # chunks of 2 chars: " học" -> " họ" + "c"; " sinh" -> " si" + "nh"
    assert [toks[i] for i in enc.unit_tokens[0]] == [" họ", "c"]
    assert [toks[i] for i in enc.unit_tokens[1]] == [" si", "nh"]
    assert enc.last_index == len(enc.input_ids) - 1
    assert enc.tokens_per_unit == [2, 2]
    assert not enc.crosses_unit_boundary and not enc.single_token_target
    assert piece_strings(fake_tok, enc) == [" họ", "c", " si", "nh"]


def test_encode_item_isolated_last_matches_context_tokens(fake_tok):
    it = make_item()
    ctx = encode_item(fake_tok, it, "context")
    last = encode_item(fake_tok, it, "isolated_last")
    assert ctx.input_ids[ctx.unit_tokens[-1][0] :] == last.input_ids[last.unit_tokens[-1][0] :]


def test_encode_item_detects_shared_token():
    from conftest import FakeTokenizer

    class Merging(FakeTokenizer):
        """Treats 'học sinh' as one token, like a tokenizer with multi-syllable merges."""

        def __call__(self, text, return_offsets_mapping=False, add_special_tokens=True):
            i = text.index("học sinh")
            ids, offs = [self._id(text[:i])], [(0, i)]
            ids.append(self._id("học sinh"))
            offs.append((i, i + len("học sinh")))
            out = {"input_ids": ids}
            if return_offsets_mapping:
                out["offset_mapping"] = offs
            return out

    enc = encode_item(Merging(), make_item(), "context")
    assert enc.crosses_unit_boundary and enc.single_token_target


def test_syllable_token_report(fake_tok):
    rep = syllable_token_report(fake_tok, [make_item(), make_item("giỏi ở", condition="cross_boundary")])
    assert rep["overall"]["n"] == 4
    assert rep["by_condition"]["word"]["mean_tokens"] == 2.0
    assert set(rep["by_tone"]) == {"nang", "ngang", "hoi"}  # học, sinh, giỏi + ở (both hỏi)


def test_placeholder_positions(fake_tok):
    ids, pos = placeholder_positions(fake_tok, "Repeat the following word: X, X, X,")
    assert len(pos) == 3
    assert all(fake_tok.decode([ids[p]]).strip() == "X" for p in pos)


def test_placeholder_must_be_its_own_token(fake_tok):
    with pytest.raises(ValueError):
        placeholder_positions(fake_tok, "Repeat: XX, XX", "X")


@pytest.mark.parametrize(
    "gen, target, ok",
    [
        (" học sinh, học sinh,", "học sinh", True),
        (" Học  Sinh", "học sinh", True),
        (" họcsinh", "học sinh", False),
        (" học sinhviên", "học sinh", False),
        (" sinh, sinh", "học sinh", False),
        (" walking, walking", "walking", True),
    ],
)
def test_contains_target(gen, target, ok):
    assert contains_target(gen, target) is ok


def test_score_generation_units():
    sc = score_generation(" sinh viên, sinh", ("học", "sinh"), "học sinh")
    assert sc == {"full": False, "units": [False, True]}
