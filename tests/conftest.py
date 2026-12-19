import re
from pathlib import Path

import pytest


class FakeTokenizer:
    """Byte-level-BPE-like toy: pieces are ' ?word' split into chunks of `chunk` chars (default 2).

    The leading space stays on the first chunk (like Qwen's " học"), and offsets
    include it, which is exactly the case `align` has to handle.
    """

    def __init__(self, chunk: int = 2, bos: bool = False):
        self.chunk, self.bos = chunk, bos
        self.vocab: dict[str, int] = {"<bos>": 0}
        self.inv: dict[int, str] = {0: "<bos>"}
        self.eos_token_id = None

    def _id(self, piece: str) -> int:
        if piece not in self.vocab:
            self.vocab[piece] = len(self.vocab)
            self.inv[self.vocab[piece]] = piece
        return self.vocab[piece]

    def __call__(self, text, return_offsets_mapping=False, add_special_tokens=True):
        ids, offs = ([0], [(0, 0)]) if (self.bos and add_special_tokens) else ([], [])
        for m in re.finditer(r" ?\w+| ?[^\w\s]", text):
            s, e = m.span()
            core = s + (text[s] == " ")
            cuts = list(range(core, e, self.chunk))
            for k, a in enumerate(cuts):
                b = cuts[k + 1] if k + 1 < len(cuts) else e
                a0 = s if k == 0 else a  # first chunk carries the space
                ids.append(self._id(text[a0:b]))
                offs.append((a0, b))
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offs
        return out

    def decode(self, ids):
        return "".join(self.inv[i] for i in ids)


@pytest.fixture
def fake_tok():
    return FakeTokenizer()


SAMPLE_CONLLU = """# sent_id = s1
# text =Thanh bắt chuyện với học sinh giỏi ở trường .
1	Thanh	Thanh	PROPN	Np	_	2	nsubj	_	_
2	bắt chuyện	bắt chuyện	VERB	V	_	0	root	_	_
3	với	với	ADP	E	_	4	case	_	_
4	học sinh	học sinh	NOUN	N	_	2	obl	_	_
5	giỏi	giỏi	ADJ	A	_	4	amod	_	_
6	ở	ở	ADP	E	_	7	case	_	_
7	trường	trường	NOUN	N	_	4	nmod	_	_
8	.	.	PUNCT	CH	_	2	punct	_	_

# sent_id = s2
# text = Tôi đi học ở Internet café hôm nay .
1	Tôi	tôi	PRON	P	_	2	nsubj	_	_
1.1	_	_	_	_	_	_	_	_	_
2	đi	đi	VERB	V	_	0	root	_	_
3	học	học	VERB	V	_	2	xcomp	_	_
4	ở	ở	ADP	E	_	5	case	_	_
5	Internet café	Internet café	NOUN	N	_	3	obl	_	_
6	hôm nay	hôm nay	NOUN	N	_	2	obl:tmod	_	_
7	.	.	PUNCT	CH	_	2	punct	_	_
"""


@pytest.fixture
def sample_conllu(tmp_path: Path) -> Path:
    p = tmp_path / "sample.conllu"
    p.write_text(SAMPLE_CONLLU, encoding="utf-8")
    return p
