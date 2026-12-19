"""Model loading, sanity checks and hidden-state extraction (nnterp 2.x / nnsight 0.8).

API facts this module relies on, checked against the nnterp 2.0.0 and nnsight 0.8.4
source (not only their docs):

* ``StandardizedTransformer(repo_id, **kwargs)``; kwargs go to nnsight's
  ``TransformersModel`` (``revision``, ``dtype``, ``device_map``, ``dispatch``,
  ``attn_implementation``). nnterp 2.x removed ``patchscope_lens``/``logit_lens``.
* ``model.layers[i].layer_output`` is the residual stream after block i, always a
  tensor ``[batch, seq, hidden]``, even when the HF block returns a tuple
  (the transformers >= 4.54 tensor-vs-tuple change). Read with ``.save()``,
  write by item assignment inside a trace.
* A trace accepts ragged lists of token ids; causal models are LEFT-padded with an
  attention mask and mask-derived position ids. Saved values are plain tensors
  after the ``with`` block.

Layer convention used everywhere in this repo: index ``0`` is the embedding
output, index ``l >= 1`` is the output of decoder block ``l - 1``; so a model with
L blocks has L + 1 "layers", like HF's ``output_hidden_states`` -- except that
our last entry is the raw residual stream, while HF's last entry is after the
final norm.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ModelSpec:
    name: str  # HF repo id, e.g. "Qwen/Qwen2.5-0.5B"
    revision: str = "main"  # pin to a commit sha once chosen
    dtype: str = "float32"  # float32 for exact numbers; bfloat16 to save memory
    device_map: str = "auto"
    attn_implementation: str | None = None  # "eager" is needed later for attention patterns


def load_model(spec: ModelSpec):
    """Load a `StandardizedTransformer` with weights dispatched."""
    from nnterp import StandardizedTransformer

    kwargs = dict(revision=spec.revision, dtype=getattr(torch, spec.dtype), device_map=spec.device_map, dispatch=True)
    if spec.attn_implementation:
        kwargs["attn_implementation"] = spec.attn_implementation
    return StandardizedTransformer(spec.name, **kwargs)


def model_commit(model) -> str | None:
    """The resolved commit sha of the loaded checkpoint, if transformers recorded it."""
    return getattr(model.config, "_commit_hash", None)


def _padded_positions(batch: list[list[int]], index: list[int]) -> tuple[int, torch.Tensor]:
    """Absolute positions of per-row token indices after nnsight's left padding."""
    width = max(len(ids) for ids in batch)
    return width, torch.tensor([i + width - len(ids) for ids, i in zip(batch, index)])


@torch.no_grad()
def extract_states(model, input_ids: list[list[int]], index: list[int], *, batch_size: int = 16) -> torch.Tensor:
    """Hidden states at one token per sequence, at every layer.

    Returns float32 ``[n_sequences, num_layers + 1, hidden]`` on the CPU, using the
    layer convention of this module (0 = embeddings).
    """
    if len(input_ids) != len(index):
        raise ValueError("input_ids and index differ in length")
    # _padded_positions assumes nnsight's left padding of causal models.
    assert model.tokenizer.padding_side == "left", f"padding side is {model.tokenizer.padding_side!r}"
    n_layers = model.num_layers
    out = []
    for start in range(0, len(input_ids), batch_size):
        batch, idx = input_ids[start : start + batch_size], index[start : start + batch_size]
        _, pos = _padded_positions(batch, idx)
        rows = torch.arange(len(batch))
        with model.trace(batch) as tracer:
            acts = [model.embed_tokens.output[rows, pos].float().cpu().save()]
            for layer in range(n_layers):
                acts.append(model.layers[layer].layer_output[rows, pos].float().cpu().save())
            tracer.stop()
        out.append(torch.stack(acts, dim=1))
    return torch.cat(out)


@torch.no_grad()
def sanity_check(model, text: str = "Học sinh đi học. The cat sat on the mat.", rtol: float = 1e-4, atol: float = 1e-4) -> dict:
    """Assert that nnterp's residual stream is the one plain HF computes.

    Guards against silent errors from library changes (e.g. blocks returning a
    tensor instead of a tuple). In ONE forward pass, compares the embedding and
    every block output with HF's ``output_hidden_states`` (the last block through
    the final norm, since HF's last entry is normed), then checks that the logit
    lens of the last block equals the logits. Raises AssertionError on mismatch;
    returns the max absolute deviations (expected ~0 in float32).
    """
    ids = model.tokenizer(text)["input_ids"]
    n = model.num_layers
    with model.trace([ids], output_hidden_states=True):
        emb = model.embed_tokens.output.save()
        ours = [model.layers[i].layer_output.save() for i in range(n)]
        normed = model.norm.output.save()
        logits = model.logits.save()
        hf = model.output.hidden_states.save()
    lens_last = model.project_on_vocab(ours[n - 1])  # documented to work on a saved value

    for i, h in enumerate(ours):
        assert isinstance(h, torch.Tensor), f"block {i} output is {type(h)}, expected a tensor"
        assert tuple(h.shape) == (1, len(ids), model.hidden_size), f"block {i} output has shape {tuple(h.shape)}"
    assert len(hf) == n + 1, f"HF returned {len(hf)} hidden states for {n} blocks"
    pairs = {"embedding": (emb, hf[0]), "final_norm": (normed, hf[n]), "logit_lens_vs_logits": (lens_last, logits)}
    pairs.update({f"block_{i}": (ours[i], hf[i + 1]) for i in range(n - 1)})
    dev = {}
    for key, (a, b) in pairs.items():
        dev[key] = (a.float() - b.float()).abs().max().item()
        assert torch.allclose(a.float(), b.float(), rtol=rtol, atol=atol), f"{key} deviates by {dev[key]:.3g}"
    return {"max_block_dev": max(v for k, v in dev.items() if k.startswith("block_")), **{k: v for k, v in dev.items() if not k.startswith("block_")}}
