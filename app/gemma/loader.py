from __future__ import annotations

import os
from functools import lru_cache

from app.gemma.config import HF_MODEL_ID, LOCAL_HF_CANDIDATES
from app.gemma.official import ensure_hf_env, hub_allowed, hub_cache_dir

_PROCESSOR = None


def _preferred_models() -> tuple[str, ...]:
    requested = os.getenv("UMBRA_LOCAL_MODEL", "").strip()
    if requested:
        return (requested,)
    models = [item for item in LOCAL_HF_CANDIDATES if item]
    seen: set[str] = set()
    ordered: list[str] = []
    for item in models:
        if item in seen:
            continue
        seen.add(item)
        ordered.append(item)
    cached = [name for name in ordered if hub_cache_dir(name).exists()]
    rest = [name for name in ordered if name not in cached]
    return tuple(cached + rest)


def _load_one(model_id: str):
    import torch
    from transformers import AutoTokenizer

    token = ensure_hf_env() or None
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    common = {"token": token, "trust_remote_code": True}
    processor = None
    try:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(model_id, **common)
        tokenizer = getattr(processor, "tokenizer", processor)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_id, **common)
    errors: list[str] = []
    model = None
    import transformers

    for name in ("AutoModelForImageTextToText", "AutoModelForCausalLM", "AutoModelForMultimodalLM"):
        cls = getattr(transformers, name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(
                model_id,
                torch_dtype=dtype,
                device_map=device if device == "cuda" else None,
                **common,
            )
            break
        except Exception as exc:
            errors.append(f"{name}:{exc}")
    if model is None:
        raise RuntimeError(" ".join(errors) or "no compatible loader")
    model.eval()
    if device == "cuda" and getattr(model, "device", None) is None:
        try:
            model.to(device)
        except Exception:
            pass
    return model, tokenizer, processor


@lru_cache(maxsize=1)
def load_gemma_270m() -> tuple[object | None, object | None, str]:
    """Load a vault-local Gemma. Prefer a cached Gemma 4 E4B, then Gemma 3 270M."""
    global _PROCESSOR
    ensure_hf_env()
    try:
        import transformers  # noqa: F401
    except Exception as exc:
        return None, None, f"transformers-unavailable:{exc}"
    last = "local-gemma-unavailable"
    for model_id in _preferred_models():
        if not hub_allowed(model_id):
            last = f"{model_id}:needs-HF_TOKEN-or-local-cache"
            continue
        if model_id == HF_MODEL_ID:
            from app.gemma.official_joint import load_gemma3_270m

            model, tokenizer, status = load_gemma3_270m()
            if model is not None:
                _PROCESSOR = None
                return model, tokenizer, model_id
            last = status
            continue
        try:
            model, tokenizer, processor = _load_one(model_id)
            _PROCESSOR = processor
            return model, tokenizer, model_id
        except Exception as exc:
            last = f"{model_id}-unavailable:{exc}"
            _PROCESSOR = None
    if not any(hub_allowed(model_id) for model_id in _preferred_models()):
        return None, None, f"{HF_MODEL_ID}-unavailable:HF_TOKEN unset and no local cache"
    return None, None, last


def local_generate(prompt: str, max_new_tokens: int = 220) -> str | None:
    model, tokenizer, _ = load_gemma_270m()
    if model is None or tokenizer is None:
        return None
    import torch

    device = getattr(model, "device", None)
    if device is None:
        try:
            device = next(model.parameters()).device
        except Exception:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text = prompt
    processor = _PROCESSOR
    source = processor or tokenizer
    if hasattr(source, "apply_chat_template"):
        try:
            text = source.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            try:
                text = source.apply_chat_template(
                    [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                text = prompt
    encode = processor if processor is not None and hasattr(processor, "__call__") else tokenizer
    try:
        inputs = encode(text, return_tensors="pt")
    except TypeError:
        inputs = tokenizer(text, return_tensors="pt")
    if hasattr(inputs, "to"):
        inputs = inputs.to(device)
        generate_kwargs = dict(inputs)
    else:
        generate_kwargs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        out = model.generate(**generate_kwargs, max_new_tokens=max_new_tokens, do_sample=False)
    decode = tokenizer.decode if hasattr(tokenizer, "decode") else source.decode
    return decode(out[0], skip_special_tokens=True)
