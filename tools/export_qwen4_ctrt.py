#!/usr/bin/env python3
"""Metadata-driven Qwen4-35B-A3B -> CTRT-v1 exporter (docs/SPEC.md §3.2).

Reads exact model dimensions from a checkpoint's `config.json` (never hardcoded)
and builds a validated CTRT-v1 header (72 B LE) + tensor table layout (36 B/entry).
Use `--dry-run` to inspect dimensions & estimated DType::QG footprint against the
4 GiB RAM expert slot pool, or `--self-test` for CI verification.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_ctrt_fixture import (  # noqa: E402
    ENTRY_SIZE,
    HEADER_FMT,
    HEADER_SIZE,
    MAGIC,
    MAX_EXPERTS,
    MAX_LAYERS,
    MAX_TENSORS,
    VALID_GROUP_SIZES,
    VERSION,
    qg_block_bytes,
    validate_ctrt,
)

FOUR_GIB = 4 * 1024 * 1024 * 1024


def _pick(cfg: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in cfg and cfg[k] is not None:
            return cfg[k]
    return default


def parse_model_config(cfg: Dict[str, Any], group_size: int = 128) -> Dict[str, Any]:
    """Extract and validate CTRT-v1 header fields from a checkpoint config.json."""
    if group_size not in VALID_GROUP_SIZES:
        raise ValueError(f"group_size={group_size} not in {VALID_GROUP_SIZES}")

    n_layers = int(_pick(cfg, "num_hidden_layers", "n_layers"))
    n_experts = int(_pick(cfg, "num_experts", "num_local_experts", "n_experts", default=1))
    top_k = int(_pick(cfg, "num_experts_per_tok", "top_k", default=1))
    hidden_dim = int(_pick(cfg, "hidden_size", "hidden_dim"))
    ffn_dim = int(_pick(cfg, "moe_intermediate_size", "intermediate_size", "ffn_dim"))
    vocab_size = int(_pick(cfg, "vocab_size"))
    n_heads = int(_pick(cfg, "num_attention_heads", "n_heads"))
    n_kv_heads = int(_pick(cfg, "num_key_value_heads", "n_kv_heads", default=n_heads))
    head_dim = int(_pick(cfg, "head_dim", default=hidden_dim // n_heads))
    shared_expert_dim = int(_pick(cfg, "shared_expert_intermediate_size", "shared_expert_dim", default=0))
    rope_theta = float(_pick(cfg, "rope_theta", default=10000.0))
    rms_eps = float(_pick(cfg, "rms_norm_eps", "rms_eps", default=1e-6))

    if not (1 <= n_layers <= MAX_LAYERS):
        raise ValueError(f"n_layers={n_layers} out of range [1, {MAX_LAYERS}]")
    if not (1 <= n_experts <= MAX_EXPERTS):
        raise ValueError(f"n_experts={n_experts} out of range [1, {MAX_EXPERTS}]")
    if not (1 <= top_k <= n_experts):
        raise ValueError(f"top_k={top_k} out of range [1, {n_experts}]")
    if hidden_dim <= 0 or hidden_dim % group_size != 0:
        raise ValueError(f"hidden_dim={hidden_dim} must be > 0 and divisible by group_size={group_size}")
    if ffn_dim <= 0 or ffn_dim % group_size != 0:
        raise ValueError(f"ffn_dim={ffn_dim} must be > 0 and divisible by group_size={group_size}")
    if vocab_size <= 0:
        raise ValueError(f"vocab_size={vocab_size} must be > 0")
    if n_heads <= 0 or not (1 <= n_kv_heads <= n_heads) or n_heads % n_kv_heads != 0:
        raise ValueError(f"invalid GQA heads: n_heads={n_heads}, n_kv_heads={n_kv_heads}")
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim={head_dim} must be positive and even")
    if shared_expert_dim != 0 and shared_expert_dim % group_size != 0:
        raise ValueError(f"shared_expert_dim={shared_expert_dim} must be 0 or divisible by {group_size}")
    if not (math.isfinite(rope_theta) and rope_theta > 0.0):
        raise ValueError(f"rope_theta={rope_theta} must be finite and > 0")
    if not (math.isfinite(rms_eps) and rms_eps > 0.0):
        raise ValueError(f"rms_eps={rms_eps} must be finite and > 0")

    return {
        "n_layers": n_layers,
        "n_experts": n_experts,
        "top_k": top_k,
        "hidden_dim": hidden_dim,
        "ffn_dim": ffn_dim,
        "vocab_size": vocab_size,
        "group_size": group_size,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "shared_expert_dim": shared_expert_dim,
        "rope_theta": rope_theta,
        "rms_eps": rms_eps,
    }


def estimate_expert_slot_bytes(meta: Dict[str, Any], bits: int) -> Tuple[int, int]:
    """Return (bytes_per_routed_expert, total_routed_expert_bytes) for DType::QG."""
    g = meta["group_size"]
    h = meta["hidden_dim"]
    f = meta["ffn_dim"]
    blk = qg_block_bytes(g, bits)
    # 3 SwiGLU projections per expert: gate (f x h), up (f x h), down (h x f)
    gate_up = 2 * f * (h // g) * blk
    down = h * (f // g) * blk
    per_expert = gate_up + down
    total = meta["n_layers"] * meta["n_experts"] * per_expert
    return per_expert, total


def pack_header(meta: Dict[str, Any], n_tensors: int, data_offset: int) -> bytes:
    if n_tensors > MAX_TENSORS:
        raise ValueError(f"n_tensors={n_tensors} exceeds MAX_TENSORS={MAX_TENSORS}")
    return struct.pack(
        HEADER_FMT,
        MAGIC,
        VERSION,
        meta["n_layers"],
        meta["n_experts"],
        meta["top_k"],
        meta["hidden_dim"],
        meta["ffn_dim"],
        meta["vocab_size"],
        meta["group_size"],
        n_tensors,
        meta["n_heads"],
        meta["n_kv_heads"],
        meta["head_dim"],
        meta["shared_expert_dim"],
        meta["rope_theta"],
        meta["rms_eps"],
        data_offset,
    )


def self_test() -> None:
    # Synthetic MoE config shaped like a 35B-A3B class model (not claiming exact upstream values)
    mock_cfg = {
        "num_hidden_layers": 40,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "hidden_size": 2048,
        "moe_intermediate_size": 1024,
        "vocab_size": 151936,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "shared_expert_intermediate_size": 1024,
        "rope_theta": 1000000.0,
        "rms_norm_eps": 1e-6,
    }
    meta = parse_model_config(mock_cfg, group_size=128)
    hdr = pack_header(meta, n_tensors=0, data_offset=HEADER_SIZE)
    assert len(hdr) == HEADER_SIZE
    validate_ctrt(hdr)

    per_exp, total = estimate_expert_slot_bytes(meta, bits=4)
    max_slots_4g = FOUR_GIB // per_exp
    assert max_slots_4g >= meta["top_k"], "4 GiB slot pool must hold at least top_k experts"
    print(
        f"[PASS] mock header validated ({HEADER_SIZE}B), "
        f"per_expert_4bit={per_exp / (1024**2):.2f} MiB, "
        f"total_experts={total / (1024**3):.2f} GiB, "
        f"max_slots_in_4GiB={max_slots_4g}"
    )

    # Confirm invalid config (GQA mismatch) is rejected
    bad_cfg = dict(mock_cfg, num_key_value_heads=3)
    try:
        parse_model_config(bad_cfg, group_size=128)
    except ValueError as exc:
        print(f"[PASS] rejected invalid GQA config: {exc}")
    else:
        raise AssertionError("invalid GQA config was unexpectedly accepted!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Metadata-driven Qwen4-35B-A3B -> CTRT-v1 exporter.")
    parser.add_argument("--config", type=Path, help="Path to checkpoint config.json")
    parser.add_argument("--group-size", type=int, default=128, choices=VALID_GROUP_SIZES)
    parser.add_argument("--bits", type=int, default=4, choices=(1, 2, 3, 4))
    parser.add_argument("--dry-run", action="store_true", help="Validate config and print footprint estimate.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    if not args.config:
        parser.error("--config is required unless --self-test is passed")

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    meta = parse_model_config(cfg, group_size=args.group_size)
    per_exp, total = estimate_expert_slot_bytes(meta, bits=args.bits)
    max_slots = FOUR_GIB // per_exp
    print(json.dumps(meta, indent=2))
    print(f"Estimated {args.bits}-bit QG routed experts: {per_exp / (1024**2):.2f} MiB/expert, {total / (1024**3):.2f} GiB total")
    print(f"Hard 4 GiB RAM pool capacity: {max_slots} resident experts (top_k={meta['top_k']})")
    if not args.dry_run:
        print("Note: full safetensors weight packing runs on the Linux build/export host with model checkpoint weights.")


if __name__ == "__main__":
    main()
