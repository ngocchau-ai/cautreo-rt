# Cautreo-RT — Formal Specification (`v0.1`, Frozen)

## 1. Identity, Scope & Non-Goals

**Cautreo-RT** is a standalone, minimal, formally verified CPU inference engine for quantized Mixture-of-Experts (MoE) and Transformer models, written in [Anthropic Rattle](https://github.com/anthropics/rattle) with specifications and proofs in AnTT.

- **Target platform:** `x86_64-linux` only (AVX2 baseline; optional `x86-64-v4+vbmi2+vnni+vpopcntdq` assembly kernels).
- **Trusted boundary goal:** **0 C/Rust FFI**, **0 foreign axioms**, **0 `mmap`**, **0 `io_uring`**, **0 `proved = False`** in verified release targets.
- **Standalone edition:** Cautreo-RT is a separate research edition. It does **not** replace, modify, or depend on the Rust/C11 production engines (`Cautreo (91sLab)` or `Cautreo (Vivy)`).

### Explicit Non-Goals
- No Windows, ARM, macOS, or GPU/Vulkan backend support.
- No HTTP server, desktop GUI, TPM 2.0 integration, or multi-node distributed serving.
- No full port of existing 43.6k-LoC Rust or 20k-LoC C11 codebases.
- No production security certification (Rattle/AnTT are unaudited research previews).

---

## 2. Verification Tiers

To keep proof effort tractable while proving what matters most, Cautreo-RT uses three explicit verification tiers:

| Tier | Scope | Guarantee | Required In |
|---|---|---|---|
| **Tier 1 — Exact** | Bit unpacking (`DType::QG`), integer dot-product accumulation, `CTRT-v1` binary parsing, tensor offset/byte-length arithmetic, pager slot capacity, eviction validity, `Logged::read_at` cache transparency, KV-cache bounds | Mathematical equality to AnTT spec, `#[total]` (no panic, terminates), 0 OOB, 0 integer overflow, 0 UB | **M1, M2, M3** (Mandatory) |
| **Tier 2 — Safety** | Float kernels (`RMSNorm`, `RoPE`, `Softmax`, `SwiGLU`, `Attention`, dequant-to-`f32` dot product) | Memory-safe, no UB, explicit NaN policy (`MaybeNan<f32>` or proven non-NaN preconditions), panic-free (`#[never_panics]` or explicit `panics_only_if`) | **M3** (Mandatory) |
| **Tier 3 — Numerical Bounds** | Rational rounding error bounds via `RattleFloats` for critical float ops | Result within certified tolerance `ε` of exact real formula | **M4+** (Optional) |

---

## 3. Data Format Specification

### 3.1 Quantized Block Format: `DType::QG`
Compatible with Cautreo's reference packer (`cautreo-quant::pack`):

- Each row of length `K` is partitioned into blocks of `group` elements (`group > 0`, `K % group == 0`; standard values: `32`, `64`, `128`).
- Bit width `bits ∈ {1, 2, 3, 4}`.
- **Packed block layout (little-endian):**
  - Bytes `[0..2)`: IEEE 754 binary16 scale `s` (`u16` LE).
  - Bytes `[2..4)`: IEEE 754 binary16 zero-point `z` (`u16` LE).
  - Bytes `[4 .. 4 + ceil(group * bits / 8))`: `group` unsigned integer codes `q[i] ∈ [0, 2^bits - 1]` packed **LSB-first** into little-endian bytes.
- **Bit extraction rule (exact spec):**
  For element index `i < group`, let `bit_off = i * bits`, `byte_idx = bit_off / 8`, `shift = bit_off % 8`.
  The code `q[i]` occupies the low `bits` bits of the 16-bit little-endian window starting at `byte_idx` shifted right by `shift`:
  `q[i] = ((b0 + 256 * b1) / 2^shift) % 2^bits` (treating `b1 = 0` past the block's end byte).
- **Dequantization rule:**
  `value[i] = decode_f16(s) * q[i] + decode_f16(z)`.
- **Integer dot-product rule (Tier 1 exact):**
  Given unpacked codes `q[i] ∈ [0, 2^bits - 1]` and quantized activations `a[i] ∈ ℤ` (e.g., `i8`),
  `dot_i32(q, a) = Σ_{i=0}^{group-1} q[i] * a[i]`, with precondition guaranteeing no `i32` accumulator overflow.

### 3.2 Binary Container Format: `CTRT-v1`
Minimal little-endian container designed for simple, total, overflow-proof parsing:

| Offset | Field | Type | Invariant |
|---|---|---|---|
| `0..4` | `magic` | `[u8; 4]` | Must equal `b"CTRT"` |
| `4..8` | `version` | `u32` LE | Must equal `1` |
| `8..12` | `n_layers` | `u32` LE | `1 <= n_layers <= MAX_LAYERS` |
| `12..16` | `n_experts` | `u32` LE | `1 <= n_experts <= MAX_EXPERTS` |
| `16..20` | `top_k` | `u32` LE | `1 <= top_k <= n_experts` |
| `20..24` | `hidden_dim` | `u32` LE | `hidden_dim > 0`, multiple of `group` |
| `24..28` | `ffn_dim` | `u32` LE | `ffn_dim > 0`, multiple of `group` |
| `28..32` | `vocab_size` | `u32` LE | `vocab_size > 0` |
| `32..36` | `group_size` | `u32` LE | `group_size ∈ {32, 64, 128}` |
| `36..40` | `n_tensors` | `u32` LE | `n_tensors <= MAX_TENSORS` |
| `40..44` | `n_heads` | `u32` LE | `n_heads > 0` |
| `44..48` | `n_kv_heads` | `u32` LE | `1 <= n_kv_heads <= n_heads`, `n_heads % n_kv_heads == 0` (GQA) |
| `48..52` | `head_dim` | `u32` LE | `head_dim > 0`, even (for RoPE pairs) |
| `52..56` | `shared_expert_dim` | `u32` LE | `0` if none, else multiple of `group_size` |
| `56..60` | `rope_theta_f32` | `f32` LE | Finite positive float (`> 0.0`) |
| `60..64` | `rms_eps_f32` | `f32` LE | Finite positive float (`> 0.0`) |
| `64..72` | `data_offset` | `u64` LE | `data_offset >= header_and_table_end`, `data_offset <= file_len` |
| `72..` | `table` | `n_tensors × 36 B` | Tensor entries: `id: u32`, `dtype: u32`, `bits: u8`, `pad: [u8; 3]`, `rows: u32`, `cols: u32`, `offset: u64`, `byte_len: u64` |

**Official Target Model Profile (`Qwen4-35B-A3B`):**
- Real-model validation & 3-way benchmark target (locked 2026-12-20): **`Qwen4-35B-A3B`** exported into `CTRT-v1` (`DType::QG`, hard **4 GiB RAM slot pool** for expert paging via `Logged::read_at`).
- Exact architecture dimensions (`n_layers`, `n_experts`, `top_k`, `hidden_dim`, `ffn_dim`, `shared_expert_dim`, `n_heads`, `n_kv_heads`, `head_dim`, `vocab_size`, `rope_theta`, `rms_eps`) are read directly from the checkpoint metadata by the `CTRT-v1` exporter in `W2.1` — never hardcoded blindly.
- A tiny synthetic `CTRT-v1` fixture is kept in parallel for fast CI/unit verification.

**Table validity predicate (`ValidTable`):**
For every entry `t`:
1. `t.bits ∈ {1, 2, 3, 4}` (for `QG`) or `0` (for `F32`/`F16`).
2. `t.offset >= data_offset` and `t.offset + t.byte_len <= file_len` (no `u64` overflow).
3. `t.byte_len == expected_byte_len(t.dtype, t.bits, t.rows, t.cols)`.
4. `t.id` entries are within declared model bounds.

---

## 4. Per-Crate Formal Contracts

Every crate sets `#![targets("x86_64-linux")]` and keeps its implementation `<= 1,000` LoC.

### 4.1 `cautreo-rt-spec`
Pure AnTT specs and reusable lemmas (no executable code):
- `QG` bit extraction (`extract_code`, `unpack_group`), `dot_int`, `block_bytes`.
- `Pager` predicates (`SlotCap`, `ValidEviction`, `CacheInvariant`, `ResidentMapsToDisk`).
- `CTRT-v1` header/table validity predicates.
- Shared `lemmas/` proven independently of any goal.

### 4.2 `cautreo-rt-quant`
- `#[total] pub fn unpack_qg_group(src: &[u8], bits: u8, group: usize, dst: &mut [u8])`
  - `requires`: `1 <= bits <= 4`, `group > 0`, `length src.now >= qg_payload_bytes group bits`, `length dst.old >= group`
  - `ensures`: `take group dst.new ≡ specs.unpack_group src.now bits group`
- `#[total] pub fn qg_dot_i32(codes: &[u8], acts: &[i8], len: usize) -> i32`
  - `requires`: `length codes.now >= len`, `length acts.now >= len`, `len * 15 * 128 < 2^31` (no `i32` overflow for `bits <= 4`)
  - `ensures`: `result ≡ specs.dot_int (take len codes.now) (take len acts.now)`
- `#[total] pub fn qg_gemv_i32(src: &[u8], bits: u8, group: usize, rows: usize, cols: usize, acts: &[i8], out: &mut [i32])`
  - `requires`: valid row/block sizes, non-overflowing accumulator bound, `length out.old >= rows`
  - `ensures`: every output element `out.new[r]` equals exact integer `dot_int` of unpacked row `r` with `acts`.
- **Shared-contract rule:** `plain`, `fast` (`Simd<T, N>` + `std::thread::join` over disjoint rows), and `asm` (`asm fn` AVX2 / optional AVX-512 VNNI) variants MUST satisfy the exact same `requires`/`ensures` contract text.

### 4.3 `cautreo-rt-format`
- `#[total] pub fn parse_header(buf: &[u8], file_len: u64) -> Option<ModelHeader>`
  - `ensures`: `Some h` implies `specs.ValidHeader h file_len`; `None` implies invalid magic, version, bounds, or length.
- `#[total] pub fn parse_tensor_entry(buf: &[u8], offset: usize, hdr: &ModelHeader, file_len: u64) -> Option<TensorMeta>`
  - `ensures`: `Some t` implies `specs.ValidTensorEntry t hdr file_len` (strictly in-bounds, exact byte length, no `u64` overflow).

### 4.4 `cautreo-rt-pager`
- **Pure heuristic policy (`ResidencyPolicy`):**
  - `#[total] pub fn pick_victims(resident: &[u32], scores: &[u64], need: usize, protect: &[u32], out: &mut [u32]) -> usize`
  - `ensures`:
    1. `result <= need` and `result <= length out.new`
    2. For every `v` in `take result out.new`: `Mem v resident.now` and `¬ Mem v protect.now`
    3. All returned victims are distinct.
  - Note: optimality of EMA/LRU heat scoring is intentionally **outside** the proof!
- **Verified slot pool + loader (`ExpertCache`):**
  - Backed by `Slot<ExpertBuf>` array of compile-time or bounded capacity `MAX_SLOTS`.
  - Struct ghost invariant: `length resident <= MAX_SLOTS`, distinct `UnitId`s across occupied slots, every occupied slot maps to a valid `TensorMeta`.
  - Uses `std::fs::logged::Logged` (`read_at`) — **zero `mmap`, zero FFI**.
  - `ensures`: **Cache transparency** — bytes returned by `fetch_expert(id)` equal the exact slice at `[meta.offset .. meta.offset + meta.byte_len]` of the underlying file model.

### 4.5 `cautreo-rt-engine`
- Minimal Transformer/MoE forward pass supporting `Qwen4-35B-A3B` architecture features: `RMSNorm` (`rms_eps`), GQA (`n_heads`/`n_kv_heads`, `head_dim`), `RoPE` (`rope_theta`), `Attention`, `Softmax`, `SwiGLU`, routed experts (`Router Top-K`), and optional shared expert (`shared_expert_dim > 0`).
- `KvCache` struct with ghost invariant `len <= max_seq_len` and `layer_stride` bounds.
- Tier 1 proofs for all index/offset/layer/GQA-head/expert-routing bounds (`top_k <= n_experts`, `expert_id < n_experts`, `kv_head < n_kv_heads`, `kv_pos < max_seq_len`).
- Tier 2 proofs (`MaybeNan<f32>` or explicit non-NaN bounds, panic-free execution) for all float ops.

### 4.6 `cautreo-rt-cli`
- `main()` is thin (`#[unconfined] #[partial]`) and delegates all logic to verified library entry points.
- Benchmark targets (`*_bench`) with `proved = False, o3 = True, whole_program = True` are strictly separated from verified targets (`*_verified`).

---

## 5. Anti-Cheat & Verification Gates

Every milestone passes **only** when all gates below are green:

1. **Zero shortcuts:** No `proved = False`, `unproved`, `axioms`, weakened `ensures`, or strengthened `requires` in any verified target.
2. **Zero axioms verdict:** `NAME.verdict.axioms` exists after a clean `bazel build` and contains zero axioms.
3. **Mandatory negative tests (bug planting):** For each crate, temporarily inject at least one realistic defect (e.g., off-by-one shift in `unpack_qg_group`, missing overflow check in `parse_tensor_entry`, returning a `protect` ID in `pick_victims`, exceeding `MAX_SLOTS`), run `bazel build`, confirm it **rejects** the code, revert, and record the rejection message.
4. **No vacuous clauses:** Never write `Some LIMIT` in a pattern (binds a fresh variable); always write `Some types.LIMIT`. Verify `requires` clauses are satisfiable via concrete passing tests.
5. **Clean-cache final build:** Delete stale `.cache` / outputs before issuing the milestone verdict.

---

## 6. Threat Model Disclosure

Aligned with upstream `rattle/docs/THREAT_MODEL.md`:
- Verified guarantees hold **only relative to Rattle's trusted computing base** (AnTT kernel/elaborator/cache, Rattle front-end source-to-MIR lowering, MIR semantics, stdlib contracts, x86-64/Linux model, self-hosted `rattle` executable, and Bazel build system).
- Stack overflow, heap exhaustion, or thread creation failure can still abort a verified binary (`SIGTRAP` / `SIGILL`).
- No formal claims are made about runtime latency, cache side channels, or OS-level disk durability.
- Do not use verified claims for untrusted/adversarial production deployment without independent security audit.
