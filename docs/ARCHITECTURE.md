# Cautreo-RT — System Architecture (`v0.1`)

## 1. Crate Dependency DAG

Every crate is intentionally kept at **`<= 1,000` LoC** so Bazel/Rattle incremental re-verification stays fast and each declaration remains well under AnTT's 50M-step limit.

```mermaid
flowchart TD
    SPEC["cautreo-rt-spec\n(AnTT specs + reusable lemmas)"]
    QUANT["cautreo-rt-quant\n(plain / Simd / asm fn AVX2+VNNI)"]
    FMT["cautreo-rt-format\n(CTRT-v1 header & table parser)"]
    PAGER["cautreo-rt-pager\n(pure policy + Slot pool + read_at)"]
    ENG["cautreo-rt-engine\n(MoE/Transformer + KV cache + BPE)"]
    CLI["cautreo-rt-cli\n(thin CLI + separate *_bench)"]

    SPEC --> QUANT
    SPEC --> FMT
    SPEC --> PAGER
    FMT --> PAGER
    QUANT --> ENG
    PAGER --> ENG
    ENG --> CLI
```

| Crate | Path | LoC Budget | Core Responsibility |
|---|---|---|---|
| `cautreo-rt-spec` | `crates/cautreo-rt-spec/` | ~400 `.antt` | Shared math specs (`QG`, `CTRT-v1`, `Pager`) and goal-independent lemmas (`lemmas/`) |
| `cautreo-rt-quant` | `crates/cautreo-rt-quant/` | ~600–900 `.rt` | 1/2/3/4-bit `DType::QG` unpack & GEMV (plain, `Simd`, optional `asm fn`) |
| `cautreo-rt-format` | `crates/cautreo-rt-format/` | ~400–600 `.rt` | Bounded little-endian `CTRT-v1` header & tensor-table parsing (`#[total]`) |
| `cautreo-rt-pager` | `crates/cautreo-rt-pager/` | ~600–800 `.rt` | Pure heuristic eviction policy + `Slot<ExpertBuf>` fixed-RAM `Logged::read_at` pool |
| `cautreo-rt-engine` | `crates/cautreo-rt-engine/` | ~900–1,000 `.rt` (split if larger) | Minimal Transformer/MoE forward pass, `KvCache`, greedy sampler, byte-level BPE |
| `cautreo-rt-cli` | `crates/cautreo-rt-cli/` | ~250 `.rt` | Thin `main()` wrapper + separate unproved `o3 = True` benchmark binaries |

> If `cautreo-rt-engine` approaches 1,000 LoC, split out `cautreo-rt-layers` (`RMSNorm`/`RoPE`/`Softmax`/`SwiGLU`) and `cautreo-rt-tok` (BPE tokenizer) rather than letting one crate balloon.

---

## 2. Key Architectural Patterns

### 2.1 Shared-Contract Multi-Backend Pattern (from `rattle/examples/zlib`)
`cautreo-rt-quant` provides up to three implementations satisfying the **exact same AnTT contract text**:
1. **`plain`:** Direct loop mirroring `specs/Qg.antt` line by line — acts as executable oracle and easiest proof target.
2. **`fast`:** Uses `Simd<T, N>` (up to 64 lanes) and `std::thread::join` over disjoint row slices (low proof cost; no locks needed).
3. **`asm` (optional M1.4):** Uses `asm fn` for `"x86-64-v3"` (AVX2) and optionally `"x86-64-v4+vbmi2+vnni+vpopcntdq"` (AVX-512 VNNI). Remember:
   - `asm fn` is never inlined (wrap whole hot loops, not single instructions).
   - Unproved builds execute the `asm fn` reference body — **always benchmark `asm fn` from a proved O3 build**.
   - Target CPU must match the declared processor string (otherwise `SIGILL`).

### 2.2 Zero-`mmap`, Zero-FFI MoE Paging
Because Rattle's `os::linux` lacks `mmap` and `io_uring`, `cautreo-rt-pager` intentionally adopts explicit positional reads:
- **File I/O:** `std::fs::logged::Logged::read_at` reads an expert shard directly from disk offset into a pre-allocated slot buffer.
- **Hard RAM ceiling:** Pre-allocate `MAX_SLOTS` buffers via `std::slot::Slot<ExpertBuf>` (or fixed-capacity `Vec`). Resident count never exceeds `MAX_SLOTS`, giving a **stronger** proven memory bound than kernel-managed `mmap` page cache.
- **Heuristic isolation:** `Ema` / `Lru` heat scores are treated as untrusted hints. Proofs only require that `pick_victims` terminates, stays in bounds, returns distinct IDs, and never returns a `protect`ed ID. Using `impl Model`, the cache's public contract exposes only the logical map `UnitId -> Bytes` (forgetting heat-score internals).

### 2.3 Separating Fast Iteration from Formal Verdict
Each binary crate defines **two** Bazel targets:
1. `NAME` (verified): default target, full proofs, `o3 = True`, verified `0` axioms.
2. `NAME_bench` (iteration only): `proved = False`, `o3 = True`, `whole_program = True`. Used ONLY to stabilize algorithms and measure speedups *before* spending proof effort.

---

## 3. Dual-Host Build & Verification Workflow

Rattle compiles and runs **only on `x86-64 Linux`**, whereas AnTT's standalone checker builds cleanly on Windows with Cargo.

```mermaid
flowchart LR
    W["Windows Workstation\n(Cargo `antt` + antt-specs/)"] -->|"Check pure math specs\n& proofs early"| L["x86-64 Linux Host\n(WSL2 / VM / GitHub Actions)"]
    L -->|"1. bazel run //PKG:NAME.dev\n(-- --only PREFIX)"| D["Fast Incremental Proof Loop"]
    D -->|"2. bazel build //PKG:NAME"| V["Verified O3 Binary\n+ NAME.verdict.axioms"]
    V -->|"3. Negative bug-planting\n+ 3-way benchmark"| R["Evidence & Report"]
```

- **Local Windows path (today):**
  - Build `antt`: `cargo build --release -p antt` inside `..\rattle\antt`.
  - Check standalone specs: `antt check --allow-holes src` and `antt check --no-cache src` inside `antt-specs\`.
- **Linux x86-64 path (M0–M4):**
  - Bazel version pinned to `9.3.1` via `.bazelversion`.
  - `MODULE.bazel` overrides `@rattle` to `../rattle/rattle`.
  - `.bazelrc` inherits `try-import %workspace%/../rattle/rattle/user.bazelrc`.
  - Bootstrap `rattle/build/rattle` once (4–6h on 12 cores, 32 GiB RAM); persist binary/cache for all future iterations.

---

## 4. Proof-Friendly Coding Rules

1. Always begin `.rt` crate roots with `#![targets("x86_64-linux")]` (otherwise goals must also hold for 32-bit `usize`).
2. Default crate posture: `#![total]` where possible; opt out explicitly only for IO/unbounded loops or `#[test]` functions (`#[partial]`).
3. Prefer `for &x in slice` (`now.x-iterator`) over index loops; when using index loops, label them (`'scan: while`) so proof field names stay stable.
4. Prefer `#[derive(Drop)]`, generics (`T: Drop`), and plain `match` arms (`=> return ...` in large matches) over iterator chains, closures capturing `&mut`, `dyn`, `Cell`, and raw pointers.
5. Keep `specs/` definitions `abbrev pub` (or `unfoldable pub` when large) so tactics can see through them cleanly.
6. Put reusable mathematical facts in `lemmas/` without citing any goal.
7. Split cold error paths out of hot loops and copy struct fields into locals so Rattle's O3 backend optimizes the hot loop cleanly.
