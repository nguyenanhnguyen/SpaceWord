from spaceword.datasets.conllu import read_conllu
from spaceword.datasets.items import (
    build_lexicon,
    build_view,
    cross_boundary_items,
    load_items,
    save_items,
    vietnamese_word_items,
)
from spaceword.datasets.nonwords import positional_shuffle


def test_read_conllu_keeps_spaces_and_skips_empty_nodes(sample_conllu):
    sents = list(read_conllu(sample_conllu))
    assert [s.sent_id for s in sents] == ["s1", "s2"]
    assert sents[0].tokens[1].form == "bắt chuyện"
    assert sents[0].text.startswith("Thanh bắt chuyện")  # "# text =Thanh" without space
    assert [t.id for t in sents[1].tokens] == [1, 2, 3, 4, 5, 6, 7]  # 1.1 skipped


def test_word_items_filter_position_upos_and_foreign(sample_conllu):
    sents = list(read_conllu(sample_conllu))
    items = vietnamese_word_items(sents, min_position=3, unique=True, max_per_sentence=None)
    targets = {it.target for it in items}
    # "bắt chuyện" is at position 1 (< 3); "Internet café" is not native; "hôm nay" and "học sinh" pass.
    assert targets == {"học sinh", "hôm nay"}
    hs = next(it for it in items if it.target == "học sinh")
    assert hs.left_context == "Thanh bắt chuyện với"
    assert hs.units == ("học", "sinh")
    assert hs.cluster == "sample.conllu:s1"


def test_cross_boundary_controls_exclude_lexicon_words(sample_conllu):
    sents = list(read_conllu(sample_conllu))
    lex = build_lexicon(sents, extra=["ở trường"])
    items = cross_boundary_items(sents, lex, min_position=2, max_per_sentence=None)
    targets = {it.target for it in items}
    # s1: "giỏi ở" (pos 4); "ở trường" is excluded by the extra lexicon; "học sinh" is one token, not a pair.
    # s2: "học ở" (pos 2) passes; "ở Internet café" is not two syllables.
    assert targets == {"giỏi ở", "học ở"}
    assert all(" ".join(it.units) == it.target for it in items)
    gi = next(it for it in items if it.target == "giỏi ở")
    assert gi.meta["syntactically_linked"] is False


def test_build_view_spans(sample_conllu):
    sents = list(read_conllu(sample_conllu))
    it = next(i for i in vietnamese_word_items(sents, max_per_sentence=None) if i.target == "học sinh")
    for view, expected in [("context", "Thanh bắt chuyện với học sinh"), ("isolated", " học sinh"), ("isolated_last", " sinh")]:
        text, spans = build_view(it, view)
        assert text == expected
        assert [text[a:b] for a, b in spans] == (["sinh"] if view == "isolated_last" else ["học", "sinh"])


def test_items_roundtrip(tmp_path, sample_conllu):
    items = vietnamese_word_items(list(read_conllu(sample_conllu)), max_per_sentence=None)
    save_items(items, tmp_path / "items.jsonl")
    assert load_items(tmp_path / "items.jsonl") == items


def test_positional_shuffle_respects_positions_and_rejects_words():
    seqs = [["walk", "ing"], ["talk", "ed"], ["jump", "ing"], ["play", "ed"]]
    real = {"walking", "talked", "jumping", "played", "walked", "talking", "jumped", "playing"}
    out = positional_shuffle(seqs, real, seed=1)
    firsts, lasts = {s[0] for s in seqs}, {s[-1] for s in seqs}
    for nw in out:
        assert nw is None  # every positional recombination here is a real word
    out = positional_shuffle(seqs + [["xyl", "ophone"]], real, seed=1)
    produced = [nw for nw in out if nw is not None]
    assert produced
    for nw in produced:
        assert nw[0] in firsts | {"xyl"} and nw[-1] in lasts | {"ophone"}
        assert "".join(nw) not in real
