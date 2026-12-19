"""Patchscopes word-retrieval readout (Ghandeharioun et al. 2024; as used by Kaplan et al.
2025 and Gren et al. 2026).

A hidden state h (from layer l of a *source* run, at the target's last token) is
written into every placeholder position of a *target* prompt such as
"Repeat the following word: X, X, X,"; the model then decodes greedily. The readout
"retrieves" the item if the generated text contains the full target string.

Where h is written in the target run is a free choice that the papers settle
differently, so it is a parameter (`target_layer`):

* ``0``      overwrite the input embeddings of the placeholders -- what Kaplan et
             al.'s released code does (``inputs_embeds`` injection);
* ``"same"`` overwrite the residual stream at the output of the source layer;
* ``k``      a fixed layer index k (layer convention of `modeling`).

Decoding is done by re-running the full prompt at each step (no KV cache). With a
causal model this is exactly equivalent to cached generation from a patched first
pass, needs nothing but ``model.trace``, and is cheap for prompts of ~20 tokens.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .text_norm import normalize

if TYPE_CHECKING:
    import torch

PROMPTS = {
    # Gren et al. (2026), Sec. 4 -- the protocol with published Qwen2.5 numbers.
    "en_repeat_following": "Repeat the following word: X, X, X,",
    # Kaplan et al. (2025), paper Sec. 4.2.
    "en_repeat_twice": "Repeat this word twice: 1) X 2)",
    # Kaplan et al. (2025), released code default.
    "en_xxxx": "X, X, X, X,",
    # Vietnamese versions: DRAFT translations, to be approved by the user (native speaker).
    "vi_lap_lai": "Lặp lại từ sau: X, X, X,",
    "vi_lap_lai_hai_lan": "Lặp lại từ này hai lần: 1) X 2)",
}


@dataclass(frozen=True)
class PatchscopeConfig:
    prompt: str = PROMPTS["en_repeat_following"]
    placeholder: str = "X"
    target_layer: int | str = 0  # 0 | "same" | k
    max_new_tokens: int = 10  # Gren et al.: 10, greedy
    batch_size: int = 64


def placeholder_positions(tokenizer, prompt: str, placeholder: str = "X") -> tuple[list[int], list[int]]:
    """Token ids of `prompt` and the indices of the tokens that hold a placeholder.

    Each placeholder must be exactly one token of its own; otherwise patching it
    would also overwrite neighbouring characters, so we refuse.
    """
    enc = tokenizer(prompt, return_offsets_mapping=True)
    ids, offsets = list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]
    spans = [(m.start(), m.end()) for m in re.finditer(re.escape(placeholder), prompt)]
    if not spans:
        raise ValueError(f"placeholder {placeholder!r} not in prompt {prompt!r}")
    positions = []
    for a, b in spans:
        hits = [i for i, (s, e) in enumerate(offsets) if e > s and max(a, s) < min(b, e)]
        if len(hits) != 1 or prompt[offsets[hits[0]][0] : offsets[hits[0]][1]].strip() != placeholder:
            raise ValueError(f"placeholder at {(a, b)} is not one token of its own: tokens {hits}")
        positions.append(hits[0])
    return ids, positions


def patch_and_generate(
    model,
    vectors: "torch.Tensor",  # [n, hidden]
    source_layers: list[int],  # layer each vector came from (needed for target_layer="same")
    cfg: PatchscopeConfig,
) -> list[list[int]]:
    """Greedy continuation of the target prompt with each vector patched in; returns new token ids."""
    import torch

    if len(vectors) != len(source_layers):
        raise ValueError("vectors and source_layers differ in length")
    prompt_ids, positions = placeholder_positions(model.tokenizer, cfg.prompt, cfg.placeholder)
    pos = torch.tensor(positions)
    eos = model.tokenizer.eos_token_id
    results: list[list[int] | None] = [None] * len(vectors)

    # Group by the target layer so a batch patches a single site.
    def site(src: int) -> int:
        if cfg.target_layer == "same":
            return src
        return int(cfg.target_layer)

    groups: dict[int, list[int]] = {}
    for i, src in enumerate(source_layers):
        groups.setdefault(site(src), []).append(i)

    for layer, members in groups.items():
        if not 0 <= layer <= model.num_layers:
            raise ValueError(f"target layer {layer} out of range 0..{model.num_layers}")
        for start in range(0, len(members), cfg.batch_size):
            chunk = members[start : start + cfg.batch_size]
            vec = vectors[chunk]  # [b, hidden]
            seqs = [list(prompt_ids) for _ in chunk]  # same length: no padding
            for _ in range(cfg.max_new_tokens):
                with torch.no_grad(), model.trace(seqs):
                    site_out = model.embed_tokens.output if layer == 0 else model.layers[layer - 1].layer_output
                    site_out[:, pos] = vec.to(site_out.device, site_out.dtype)[:, None, :]
                    nxt = model.logits[:, -1].argmax(-1).cpu().save()
                for s, t in zip(seqs, nxt.tolist()):
                    s.append(t)
            for i, s in zip(chunk, seqs):
                gen = s[len(prompt_ids) :]
                if eos is not None and eos in gen:
                    gen = gen[: gen.index(eos)]
                results[i] = gen
    return results  # type: ignore[return-value]


def contains_target(generated: str, target: str) -> bool:
    """Whole-word, case-insensitive containment after NFC/whitespace normalization.

    "học sinh" is found in "học sinh, học sinh" but not in "họcsinh" or in
    "học sinhviên"; letters with diacritics count as word characters.
    """
    g, t = normalize(generated).lower(), normalize(target).lower()
    return re.search(rf"(?<!\w){re.escape(t)}(?!\w)", g) is not None


def score_generation(generated: str, units: tuple[str, ...], target: str) -> dict:
    """Retrieval outcome of one readout: full target, and each unit on its own."""
    return {
        "full": contains_target(generated, target),
        "units": [contains_target(generated, u) for u in units],
    }
