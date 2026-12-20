#!/usr/bin/env python3
"""Generate tiny valid and 5 corrupt CTRT-v1 fixtures for Cautreo-RT CI/testing.

Implements the frozen v0.1 format from docs/SPEC.md:
  - Header: 72 bytes little-endian (`<4s13I2fQ`).
  - Tensor entry: 36 bytes little-endian (`<IIB3xIIQQ`):
      id: u32, dtype: u32, bits: u8, pad: [u8; 3],
      rows: u32, cols: u32, offset: u64, byte_len: u64.
    (Note: docs/SPEC.md line 74 states "n_tensors x 32 B", while the listed
     fields sum to 36 bytes. Reconcile SPEC.md before finalizing W2.2.)
  - DType::QG block: f16 scale (LE) + f16 zero (LE) + ceil(group*bits/8) bytes
    of LSB-first unsigned codes in [0, 2^bits - 1].
"""

from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

MAGIC = b"CTRT"
VERSION = 1
HEADER_FMT = "<4s13I2fQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 72 bytes
ENTRY_FMT = "<IIB3xIIQQ"
ENTRY_SIZE = struct.calcsize(ENTRY_FMT)  # 36 bytes

DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_QG = 2

VALID_GROUP_SIZES = (32, 64, 128)
MAX_LAYERS = 256
MAX_EXPERTS = 1024
MAX_TENSORS = 65536


def qg_payload_bytes(group: int, bits: int) -> int:
    return (group * bits + 7) // 8


def qg_block_bytes(group: int, bits: int) -> int:
    return 4 + qg_payload_bytes(group, bits)


def expected_byte_len(dtype: int, bits: int, rows: int, cols: int, group_size: int) -> int:
    if dtype == DTYPE_F32:
        return rows * cols * 4
    if dtype == DTYPE_F16:
        return rows * cols * 2
    if dtype == DTYPE_QG:
        if cols % group_size != 0:
            raise ValueError(f"cols={cols} is not a multiple of group_size={group_size}")
        blocks_per_row = cols // group_size
        return rows * blocks_per_row * qg_block_bytes(group_size, bits)
    raise ValueError(f"unknown dtype: {dtype}")


def pack_qg_payload(codes: Sequence[int], bits: int) -> bytes:
    """Pack unsigned codes into LSB-first little-endian bytes."""
    if bits not in (1, 2, 3, 4):
        raise ValueError(f"invalid bits={bits}; expected 1..4")
    mask = (1 << bits) - 1
    out = bytearray(qg_payload_bytes(len(codes), bits))
    for i, q in enumerate(codes):
        if not (0 <= q <= mask):
            raise ValueError(f"code q={q} out of range [0, {mask}] for bits={bits}")
        bit_off = i * bits
        byte_idx = bit_off // 8
        shift = bit_off % 8
        val = q << shift
        out[byte_idx] |= val & 0xFF
        if val >> 8:
            out[byte_idx + 1] |= (val >> 8) & 0xFF
    return bytes(out)


def extract_code(payload: bytes, bits: int, i: int) -> int:
    """Exact mirror of antt-specs/src/Qg.antt::extract_code."""
    bit_off = i * bits
    byte_idx = bit_off // 8
    shift = bit_off % 8
    b0 = payload[byte_idx] if byte_idx < len(payload) else 0
    b1 = payload[byte_idx + 1] if byte_idx + 1 < len(payload) else 0
    return ((b0 + 256 * b1) >> shift) % (1 << bits)


def pack_qg_tensor(rows: int, cols: int, group_size: int, bits: int, scale: float = 0.25, zero: float = -1.0) -> bytes:
    blocks_per_row = cols // group_size
    mask = (1 << bits) - 1
    sz = struct.pack("<ee", scale, zero)
    chunks: List[bytes] = []
    for r in range(rows):
        for b in range(blocks_per_row):
            codes = [(r * 7 + b * 3 + i) & mask for i in range(group_size)]
            chunks.append(sz + pack_qg_payload(codes, bits))
    return b"".join(chunks)


def build_valid_fixture() -> bytes:
    n_layers = 1
    n_experts = 2
    top_k = 1
    group_size = 32
    hidden_dim = 32
    ffn_dim = 32
    vocab_size = 16
    n_heads = 2
    n_kv_heads = 1
    head_dim = 16
    shared_expert_dim = 32
    rope_theta = 10000.0
    rms_eps = 1e-5

    specs: List[Tuple[int, int, int, int, int, bytes]] = []
    # (id, dtype, bits, rows, cols, data)
    for t_id, bits in enumerate((1, 2, 3, 4)):
        data = pack_qg_tensor(rows=4, cols=hidden_dim, group_size=group_size, bits=bits)
        specs.append((t_id, DTYPE_QG, bits, 4, hidden_dim, data))
    # One F32 norm vector
    norm_data = struct.pack(f"<{hidden_dim}f", *[1.0] * hidden_dim)
    specs.append((4, DTYPE_F32, 0, 1, hidden_dim, norm_data))

    n_tensors = len(specs)
    data_offset = HEADER_SIZE + n_tensors * ENTRY_SIZE

    table_chunks: List[bytes] = []
    payload_chunks: List[bytes] = []
    cursor = data_offset
    for t_id, dtype, bits, rows, cols, data in specs:
        exp_len = expected_byte_len(dtype, bits, rows, cols, group_size)
        assert len(data) == exp_len, f"tensor {t_id} length mismatch: {len(data)} != {exp_len}"
        table_chunks.append(struct.pack(ENTRY_FMT, t_id, dtype, bits, rows, cols, cursor, len(data)))
        payload_chunks.append(data)
        cursor += len(data)

    header = struct.pack(
        HEADER_FMT,
        MAGIC,
        VERSION,
        n_layers,
        n_experts,
        top_k,
        hidden_dim,
        ffn_dim,
        vocab_size,
        group_size,
        n_tensors,
        n_heads,
        n_kv_heads,
        head_dim,
        shared_expert_dim,
        rope_theta,
        rms_eps,
        data_offset,
    )
    return header + b"".join(table_chunks) + b"".join(payload_chunks)


def build_corrupt_fixtures(valid: bytes) -> Dict[str, bytes]:
    """Produce 5 distinct corrupt CTRT-v1 fixtures covering spec invariants."""
    # 1. Bad magic
    bad_magic = b"NOPE" + valid[4:]

    # 2. Unsupported version
    bad_version = valid[:4] + struct.pack("<I", 2) + valid[8:]

    # 3. data_offset before header + table end
    bad_data_offset = bytearray(valid)
    struct.pack_into("<Q", bad_data_offset, 64, HEADER_SIZE)

    # 4. Invalid GQA configuration (n_heads=3, n_kv_heads=2 -> not divisible)
    bad_gqa = bytearray(valid)
    struct.pack_into("<II", bad_gqa, 40, 3, 2)

    # 5. Tensor offset + byte_len overflow / past EOF
    bad_entry_oob = bytearray(valid)
    struct.pack_into("<QQ", bad_entry_oob, HEADER_SIZE + 20, (1 << 64) - 8, 16)

    return {
        "corrupt_bad_magic.ctrt": bad_magic,
        "corrupt_bad_version.ctrt": bytes(bad_version),
        "corrupt_bad_data_offset.ctrt": bytes(bad_data_offset),
        "corrupt_bad_gqa.ctrt": bytes(bad_gqa),
        "corrupt_entry_overflow.ctrt": bytes(bad_entry_oob),
    }


def validate_ctrt(buf: bytes) -> None:
    """Reference validator enforcing docs/SPEC.md invariants."""
    file_len = len(buf)
    if file_len < HEADER_SIZE:
        raise ValueError("file shorter than CTRT-v1 header")
    (
        magic,
        version,
        n_layers,
        n_experts,
        top_k,
        hidden_dim,
        ffn_dim,
        vocab_size,
        group_size,
        n_tensors,
        n_heads,
        n_kv_heads,
        head_dim,
        shared_expert_dim,
        rope_theta,
        rms_eps,
        data_offset,
    ) = struct.unpack_from(HEADER_FMT, buf, 0)

    if magic != MAGIC:
        raise ValueError(f"invalid magic: {magic!r}")
    if version != VERSION:
        raise ValueError(f"invalid version: {version}")
    if not (1 <= n_layers <= MAX_LAYERS):
        raise ValueError(f"invalid n_layers: {n_layers}")
    if not (1 <= n_experts <= MAX_EXPERTS):
        raise ValueError(f"invalid n_experts: {n_experts}")
    if not (1 <= top_k <= n_experts):
        raise ValueError(f"invalid top_k: {top_k}")
    if group_size not in VALID_GROUP_SIZES:
        raise ValueError(f"invalid group_size: {group_size}")
    if hidden_dim == 0 or hidden_dim % group_size != 0:
        raise ValueError(f"invalid hidden_dim: {hidden_dim}")
    if ffn_dim == 0 or ffn_dim % group_size != 0:
        raise ValueError(f"invalid ffn_dim: {ffn_dim}")
    if vocab_size == 0:
        raise ValueError("vocab_size must be > 0")
    if n_tensors > MAX_TENSORS:
        raise ValueError(f"n_tensors exceeds MAX_TENSORS: {n_tensors}")
    if n_heads == 0 or not (1 <= n_kv_heads <= n_heads) or n_heads % n_kv_heads != 0:
        raise ValueError(f"invalid GQA heads: n_heads={n_heads}, n_kv_heads={n_kv_heads}")
    if head_dim == 0 or head_dim % 2 != 0:
        raise ValueError(f"invalid head_dim: {head_dim}")
    if shared_expert_dim != 0 and shared_expert_dim % group_size != 0:
        raise ValueError(f"invalid shared_expert_dim: {shared_expert_dim}")
    if not (math.isfinite(rope_theta) and rope_theta > 0.0):
        raise ValueError(f"invalid rope_theta: {rope_theta}")
    if not (math.isfinite(rms_eps) and rms_eps > 0.0):
        raise ValueError(f"invalid rms_eps: {rms_eps}")

    table_end = HEADER_SIZE + n_tensors * ENTRY_SIZE
    if data_offset < table_end or data_offset > file_len:
        raise ValueError(f"invalid data_offset: {data_offset} (table_end={table_end}, file_len={file_len})")

    for i in range(n_tensors):
        t_id, dtype, bits, rows, cols, offset, byte_len = struct.unpack_from(
            ENTRY_FMT, buf, HEADER_SIZE + i * ENTRY_SIZE
        )
        if dtype == DTYPE_QG:
            if bits not in (1, 2, 3, 4):
                raise ValueError(f"tensor {t_id}: invalid QG bits={bits}")
        elif dtype in (DTYPE_F32, DTYPE_F16):
            if bits != 0:
                raise ValueError(f"tensor {t_id}: expected bits=0 for float dtype={dtype}")
        else:
            raise ValueError(f"tensor {t_id}: unknown dtype={dtype}")

        if offset < data_offset or offset > file_len or byte_len > file_len - offset:
            raise ValueError(f"tensor {t_id}: out-of-bounds offset={offset}, byte_len={byte_len}")
        exp = expected_byte_len(dtype, bits, rows, cols, group_size)
        if byte_len != exp:
            raise ValueError(f"tensor {t_id}: byte_len={byte_len} != expected={exp}")


def self_test() -> None:
    # 1. Verify QG pack/extract round-trip for bits 1..4
    for bits in (1, 2, 3, 4):
        mask = (1 << bits) - 1
        for group in VALID_GROUP_SIZES:
            codes = [(i * 5 + 3) & mask for i in range(group)]
            packed = pack_qg_payload(codes, bits)
            assert len(packed) == qg_payload_bytes(group, bits)
            unpacked = [extract_code(packed, bits, i) for i in range(group)]
            assert unpacked == codes, f"round-trip failed for bits={bits}, group={group}"

    # 2. Verify valid CTRT-v1 fixture passes
    valid = build_valid_fixture()
    validate_ctrt(valid)

    # 3. Verify all 5 corrupt fixtures fail validation
    corrupt = build_corrupt_fixtures(valid)
    assert len(corrupt) == 5
    for name, data in corrupt.items():
        try:
            validate_ctrt(data)
        except ValueError as exc:
            print(f"[PASS] rejected {name}: {exc}")
        else:
            raise AssertionError(f"corrupt fixture {name} was unexpectedly accepted!")

    print(f"[PASS] valid fixture ({len(valid)} bytes), QG 1..4-bit round-trip, 5/5 corrupt rejected.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CTRT-v1 CI fixtures.")
    parser.add_argument("--out-dir", type=Path, default=Path("fixtures/ctrt-v1"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    valid = build_valid_fixture()
    validate_ctrt(valid)
    (args.out_dir / "tiny_valid.ctrt").write_bytes(valid)
    for name, data in build_corrupt_fixtures(valid).items():
        (args.out_dir / name).write_bytes(data)
    print(f"Wrote tiny_valid.ctrt and 5 corrupt fixtures to {args.out_dir}")


if __name__ == "__main__":
    main()
