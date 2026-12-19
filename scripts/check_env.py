"""Check the environment, and optionally that a model loads and passes the sanity checks.

    python scripts/check_env.py
    python scripts/check_env.py --model Qwen/Qwen2.5-0.5B

With --model, prints a VRAM estimate BEFORE downloading and refuses to load if
it exceeds the free GPU memory, unless --yes is given.
"""

from __future__ import annotations

import argparse
import json

from spaceword.runlog import hardware, versions

BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}


def estimate_gb(name: str, revision: str, dtype: str) -> float | None:
    """Weights-only memory from the Hub's safetensors parameter count (activations extra)."""
    try:
        from huggingface_hub import model_info

        info = model_info(name, revision=revision, files_metadata=False)
        return info.safetensors.total * BYTES[dtype] / 2**30 if info.safetensors else None
    except Exception as e:  # network or metadata missing
        print(f"could not read parameter count: {e}")
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--dtype", default="float32", choices=sorted(BYTES))
    ap.add_argument("--yes", action="store_true", help="load even if the estimate exceeds free VRAM")
    args = ap.parse_args()

    print(json.dumps({"versions": versions(), "hardware": hardware()}, indent=2))
    if not args.model:
        return

    import torch

    gb = estimate_gb(args.model, args.revision, args.dtype)
    free = torch.cuda.mem_get_info()[0] / 2**30 if torch.cuda.is_available() else 0.0
    print(f"estimated weights: {gb:.2f} GB ({args.dtype}); free VRAM: {free:.2f} GB" if gb else f"free VRAM: {free:.2f} GB")
    if gb and gb * 1.2 > free and not args.yes:
        raise SystemExit("estimate (+20% for activations) exceeds free VRAM; rerun with --yes to try anyway")

    from spaceword.modeling import ModelSpec, load_model, model_commit, sanity_check

    model = load_model(ModelSpec(args.model, args.revision, args.dtype))
    print(f"loaded {args.model} @ {model_commit(model)}: {model.num_layers} layers, hidden {model.hidden_size}")
    if args.dtype != "float32":
        print("note: sanity tolerances assume float32; lower precision may fail them without a real problem")
    print("sanity check (max abs deviations):", json.dumps(sanity_check(model), indent=2))
    if torch.cuda.is_available():
        print(f"peak VRAM: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    print("OK")


if __name__ == "__main__":
    main()
