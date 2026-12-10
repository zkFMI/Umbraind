"""Plaintext probe for the official Gemma 3 270M MPC graph (gemma_official.mpc).

Diagnostic only. It never runs MPC and never changes the sealed circuit. It
replays the exact operator order of ``app/mpc/gemma_official.mpc`` in
float64 on the same 584 synthetic tokens and reports, per layer:

* agreement of the replica with the official float32 Transformers forward;
* the magnitude of every intermediate that MP-SPDZ sfix(k=48, f=24) must hold;
* whether a value leaves the signed sfix range |v| < 2**(k-f-1).

Modes
-----
``float``  float64 replica with float32-checkpoint weights (graph check).
``quant``  as ``float`` but public weights rounded to 2**-f (export encoding).
``fxp``    additionally rounds every secret intermediate to 2**-f and emulates
           sfix range violations by wrapping into the signed k-bit range,
           which is how out-of-range values break comparisons, bit
           decomposition (exp2/sqrt/division) and truncation in MP-SPDZ.

Usage (on a host with the cached checkpoint):
    python tools/fxp_probe.py BUNDLE_DIR --mode float --out probe-float.json
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

H, FF, HEADS, D, LAYERS = 640, 2048, 4, 256, 18
K_BITS, F_BITS = 48, 24
SFIX_LIMIT = 2.0 ** (K_BITS - F_BITS - 1)  # 8,388,608


class Recorder:
    def __init__(self, mode: str, f_bits: int, k_bits: int):
        self.mode = mode
        self.f = f_bits
        self.k = k_bits
        self.limit = 2.0 ** (k_bits - f_bits - 1)
        self.stats: dict[str, dict] = {}
        self.layer = -1

    def see(self, name: str, value):
        """Record magnitude; in fxp mode quantize and wrap like sfix."""
        import torch

        key = f"L{self.layer + 1:02d}.{name}" if self.layer >= 0 else name
        peak = float(value.abs().max())
        over = int((value.abs() >= self.limit).sum())
        entry = self.stats.setdefault(key, {"max_abs": 0.0, "over_limit": 0, "elements": 0})
        entry["max_abs"] = max(entry["max_abs"], peak)
        entry["over_limit"] += over
        entry["elements"] += int(value.numel())
        if self.mode != "fxp":
            return value
        scale = 2.0 ** self.f
        q = torch.round(value * scale)
        # Signed k-bit wrap: what bit decomposition / comparison observe.
        modulus = 2.0 ** self.k
        half = 2.0 ** (self.k - 1)
        q = torch.remainder(q + half, modulus) - half
        return q / scale


def rope_tables(seq: int, theta: float, torch):
    pos = torch.arange(seq, dtype=torch.float64)[:, None]
    dim = torch.arange(D // 2, dtype=torch.float64)[None, :]
    angle = pos * theta ** (-2 * dim / D)
    return torch.cos(angle), torch.sin(angle)


def run(bundle: Path, mode: str, out: Path, f_bits: int, k_bits: int, threads: int, exp2_mode: str = "exact", dump_rows: Path | None = None) -> dict:
    import torch
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(threads)
    receipt = json.loads((bundle / "export-receipt.json").read_text())
    input_ids = receipt["input_ids"]
    reference = np.array(receipt["reference_logits"], dtype=np.float64)
    seq = len(input_ids)
    lm_ids = [receipt["lm_head_rows"][letter]["token_id"] for letter in "ABCD"]

    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(
        "google/gemma-3-270m-it", revision=receipt["checkpoint_revision"], local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(snapshot, dtype=torch.float32, attn_implementation="eager")
    model.eval()

    ids = torch.tensor([input_ids])
    with torch.inference_mode():
        official = model(input_ids=ids, output_hidden_states=True, use_cache=False)
    official_hidden = [h[0].double() for h in official.hidden_states]  # 19 tensors
    official_logits = official.logits[0, -1, lm_ids].double().numpy()

    rec = Recorder(mode, f_bits, k_bits)
    scale = 2.0 ** f_bits
    row_dumps: list[dict] = []

    def w(tensor, add_one=False):
        value = tensor.detach().double()
        if add_one:
            value = value + 1.0
        if mode in ("quant", "fxp"):
            value = torch.round(value * scale) / scale
        return value

    def norm(x, weight, name):
        x = rec.see(f"{name}.in", x)
        squares = rec.see(f"{name}.squares", x * x)
        total = rec.see(f"{name}.sum_squares", squares.sum(-1, keepdim=True))
        variance = rec.see(f"{name}.variance", total / x.shape[-1])
        root = rec.see(f"{name}.sqrt", torch.sqrt(variance + 1e-6))
        inverse = rec.see(f"{name}.inverse", 1.0 / root)
        scaled = rec.see(f"{name}.scaled", x * inverse)
        output = rec.see(f"{name}.out", scaled * weight)
        if dump_rows is not None:
            variance_rows = (x * x).sum(-1) / x.shape[-1]
            index = int(torch.argmax(variance_rows))
            key = f"L{rec.layer + 1:02d}.{name}" if rec.layer >= 0 else name

            def pack(row_index: int) -> dict:
                return {
                    "index": row_index,
                    "variance": float(variance_rows[row_index]),
                    "max_abs_input": float(x[row_index].abs().max()),
                    "input": [float(value) for value in x[row_index].tolist()],
                    "output": [float(value) for value in output[row_index].tolist()],
                }

            entry = {
                "name": key,
                "rows": int(x.shape[0]),
                "dim": int(x.shape[-1]),
                "max": pack(index),
            }
            if x.shape[0] in (seq, 1):
                entry["last"] = pack(int(x.shape[0] - 1))
            row_dumps.append(entry)
        return output

    def affine(x, weight, name):
        # Products accumulated untruncated, one truncation per output.
        return rec.see(f"{name}.out", x @ weight.T)

    cos_l, sin_l = rope_tables(seq, 10000.0, torch)
    cos_f, sin_f = rope_tables(seq, 1000000.0, torch)

    def rope(x, heads, full, name):
        c, s = (cos_f, sin_f) if full else (cos_l, sin_l)
        x = x.view(seq, heads, D)
        a, b = x[..., : D // 2], x[..., D // 2 :]
        c, s = c[:, None, :], s[:, None, :]
        first = rec.see(f"{name}.a", a * c - b * s)
        second = rec.see(f"{name}.b", b * c + a * s)
        return torch.cat([first, second], -1).reshape(seq, heads * D)

    keys = torch.arange(seq)[None, :]
    rows = torch.arange(seq)[:, None]
    causal = keys <= rows
    sliding = causal & (keys > rows - 512)

    hidden = rec.see("embeddings", official_hidden[0].clone())
    core = model.model
    per_layer = []
    for layer_index, layer in enumerate(core.layers):
        rec.layer = layer_index
        attn_mod, mlp = layer.self_attn, layer.mlp
        full = (layer_index + 1) % 6 == 0
        x = norm(hidden, w(layer.input_layernorm.weight, True), "attn_norm")
        q = affine(x, w(attn_mod.q_proj.weight), "q")
        k = affine(x, w(attn_mod.k_proj.weight), "k")
        v = affine(x, w(attn_mod.v_proj.weight), "v")
        qn = norm(q.view(seq * HEADS, D), w(attn_mod.q_norm.weight, True), "q_norm").view(seq, HEADS * D)
        q = rope(qn, HEADS, full, "rope_q")
        k = rope(norm(k, w(attn_mod.k_norm.weight, True), "k_norm"), 1, full, "rope_k")
        mask = causal if full else sliding
        heads_out = []
        for head in range(HEADS):
            query = q[:, head * D : (head + 1) * D]
            scores = rec.see("scores_raw", query @ k.T)
            scaled = rec.see("scores", scores / 16)
            diagonal = torch.diagonal(scaled)[:, None].expand_as(scaled)
            masked = torch.where(mask, scaled, diagonal)
            maximum = masked.max(-1, keepdim=True).values
            arguments = rec.see("exp_arg", (masked - maximum) * math.log2(math.e))
            if exp2_mode == "mpspdz":
                # Pinned exp2_fx(zero_output=False) reads only n_int_bits of
                # the integer part; for a < 0 it returns
                # 2**frac * 2**(floor(a) mod 2**n) / 2**(2**n). Exponents below
                # -2**n therefore wrap to large values instead of ~0.
                n_int = int(math.ceil(math.log2(k_bits - f_bits)))
                period = 2 ** n_int
                whole = torch.floor(arguments)
                frac = arguments - whole
                wrapped = torch.exp2(frac + torch.remainder(whole, period) - period)
                exp_values = torch.where(arguments < 0, wrapped, torch.exp2(arguments))
                below = (arguments < -period) & mask
                counter = rec.stats.setdefault("exp_args_below_wrap", {"count": 0, "valid_count": 0, "most_negative": 0.0})
                counter["count"] += int(below.sum())
                counter["valid_count"] += int(mask.sum())
                counter["most_negative"] = min(counter["most_negative"], float(torch.where(mask, arguments, 0.0).min()))
            else:
                exp_values = torch.exp2(arguments)
            values = rec.see("exp", exp_values) * mask
            total = rec.see("softmax_sum", values.sum(-1, keepdim=True))
            inverse = rec.see("softmax_inv", 1.0 / total)
            probabilities = rec.see("probabilities", values * inverse)
            heads_out.append(rec.see("weighted", probabilities @ v))
        attn = affine(torch.cat(heads_out, -1), w(attn_mod.o_proj.weight), "o")
        hidden = rec.see("resid_attn", hidden + norm(attn, w(layer.post_attention_layernorm.weight, True), "post_attn_norm"))
        front = norm(hidden, w(layer.pre_feedforward_layernorm.weight, True), "ffn_norm")
        gate = affine(front, w(mlp.gate_proj.weight), "gate")
        up = affine(front, w(mlp.up_proj.weight), "up")
        cube = rec.see("gelu_cube", gate * gate * gate)
        inner = rec.see("gelu_inner", math.sqrt(2 / math.pi) * (gate + 0.044715 * cube))
        limit = math.log(2 ** (k_bits - f_bits - 2)) / 2
        e2x = rec.see("tanh_exp", torch.exp(2 * inner.clamp(-limit, limit)))
        tanh = torch.where(inner < -limit, -1.0, torch.where(inner > limit, 1.0, (e2x - 1) / (e2x + 1)))
        act = rec.see("gelu_mul", 0.5 * gate * (1 + tanh) * up)
        ff = affine(act, w(mlp.down_proj.weight), "down")
        hidden = rec.see("resid_ffn", hidden + norm(ff, w(layer.post_feedforward_layernorm.weight, True), "post_ffn_norm"))
        ref = official_hidden[layer_index + 1]
        if layer_index == LAYERS - 1:
            # HF applies the final norm to the last hidden state output.
            ref = None
        diff = None if ref is None else float((hidden - ref).abs().max())
        per_layer.append(
            {
                "layer": layer_index + 1,
                "full_attention": full,
                "max_abs_hidden": float(hidden.abs().max()),
                "max_abs_diff_vs_official": diff,
                "max_rel_diff_vs_official": None if ref is None else float(((hidden - ref).abs().max() / ref.abs().max())),
            }
        )
        print(json.dumps(per_layer[-1]), flush=True)

    rec.layer = -1
    last = hidden[seq - 1 : seq]
    final = norm(last, w(core.norm.weight, True), "final_norm")
    rows_lm = w(model.lm_head.weight[lm_ids])
    logits = affine(final, rows_lm, "logits")[0].numpy()

    over = {key: value for key, value in rec.stats.items() if value.get("over_limit")}
    top = sorted((item for item in rec.stats.items() if "max_abs" in item[1]), key=lambda item: -item[1]["max_abs"])[:40]
    result = {
        "mode": mode,
        "exp2_mode": exp2_mode,
        "f_bits": f_bits,
        "k_bits": k_bits,
        "sfix_limit": rec.limit,
        "sequence_length": seq,
        "reference_logits_receipt": reference.tolist(),
        "official_logits_recomputed": official_logits.tolist(),
        "replica_logits": logits.tolist(),
        "replica_max_abs_error_vs_receipt": float(np.max(np.abs(logits - reference))),
        "replica_class": "ABCD"[int(np.argmax(logits))],
        "per_layer": per_layer,
        "over_limit": over,
        "largest_intermediates": dict(top),
        "stats": rec.stats,
    }
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if dump_rows is not None:
        dump_rows.write_text(json.dumps(row_dumps) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--mode", choices=("float", "quant", "fxp"), default="float")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--f-bits", type=int, default=F_BITS)
    parser.add_argument("--k-bits", type=int, default=K_BITS)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--exp2", choices=("exact", "mpspdz"), default="exact",
                        help="mpspdz emulates pinned exp2_fx(zero_output=False) integer-bit wrap")
    parser.add_argument("--dump-rows", type=Path,
                        help="write the max-variance row, and the last token row, of every norm")
    args = parser.parse_args()
    started = time.time()
    result = run(args.bundle, args.mode, args.out, args.f_bits, args.k_bits, args.threads, args.exp2, args.dump_rows)
    summary = {key: result[key] for key in ("mode", "exp2_mode", "replica_logits", "replica_max_abs_error_vs_receipt", "replica_class")}
    summary["over_limit_ops"] = sorted(result["over_limit"])[:60]
    summary["exp_args_below_wrap"] = result["stats"].get("exp_args_below_wrap")
    summary["seconds"] = round(time.time() - started, 1)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
