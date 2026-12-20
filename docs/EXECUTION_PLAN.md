# Cautreo-RT — Phased Execution Plan (`M0`–`M4`)

This plan is designed for an autonomous execution agent working sequentially across milestones while strictly enforcing anti-cheat verification gates.

## 1. Milestone Overview

| Milestone | Workstream | Est. LoC | Deliverable | Primary Exit Gate |
|---|---|---|---|---|
| **M0** | `W0` | ~150 `.antt` | Local `antt` binary + checked `antt-specs/` + Linux `rattle/build/rattle` | `antt check --no-cache src` exit 0; `bazel run //tests/programs/cat` exit 0 |
| **M1** | `W1` | ~600–900 `.rt` | `cautreo-rt-spec` + `cautreo-rt-quant` (`plain`, `fast` Simd, optional `asm fn`) | `bazel build //crates/cautreo-rt-quant` exit 0, 0 axioms, bug-plant rejected |
| **M2** | `W2` | ~1,000–1,400 `.rt` | `cautreo-rt-format` + `cautreo-rt-pager` (`CTRT-v1` + `read_at` fixed pool) | Both crates exit 0, 0 axioms, RAM cap + protection + transparency proved |
| **M3** | `W3` | ~1,200 `.rt` | `cautreo-rt-engine` + `cautreo-rt-cli` (end-to-end verified inference) | Verified CLI runs fixture model matching oracle, 0 axioms |
| **M4** | `W4` | Docs + scripts | Full audit, clean-cache rebuild, negative test log, 3-way benchmark report | Clean build exit 0, empty `.axioms`, reproducible benchmark CSV/MD |

---

## 2. Detailed Workstream Tasks

### W0 — Environment & Standalone AnTT Specs (Windows + Linux)
| Task | Action | Host | Pass Criteria |
|---|---|---|---|
| `W0.1` | Run `cargo build --release -p antt` in `../rattle/antt` | Windows | `antt.exe --help` exits 0 |
| `W0.2` | Run `antt check --allow-holes src` in `antt-specs/`, fix any syntax/import issues, finish starter lemmas so `antt check --no-cache src` passes | Windows | Exit 0, zero holes, zero errors |
| `W0.3` | Provision **Linux x86-64 VM** (primary: AVX2, 32 GiB RAM, 50–100 GB free disk) with Bazelisk `9.3.1`, `gcc`, `rustup target add x86_64-unknown-linux-musl`, plus configure **GitHub Actions** (`ubuntu-latest`, 4 vCPU / 16 GB RAM) workflow template for crate proof CI/experiments | Linux VM + GitHub Actions | `bazel --version` reports `9.3.1`; CI workflow dry-run valid |
| `W0.4` | Check for existing `rattle/build/rattle`; if missing, run `./bootstrap.sh` on the 32 GiB Linux VM (4–6h on 12 cores) and persist binary cache for reuse by VM/GitHub experiments. Smoke test `echo hello \| bazel run //tests/programs/cat` | Linux VM | Prints `hello`, exit 0 |

### W1 — Quantization & Verified Kernels (`cautreo-rt-quant`) — **Pilot Target**
| Task | Action | Pass Criteria |
|---|---|---|
| `W1.1` | Port verified `antt-specs/src/{Qg,Pager}.antt` into `crates/cautreo-rt-spec/` with `BUILD.bazel` and `lemmas/` | `bazel build //crates/cautreo-rt-spec` exit 0 |
| `W1.2` | Implement `plain` `unpack_qg_group`, `qg_dot_i32`, `qg_gemv_i32` in `crates/cautreo-rt-quant/` | `bazel build //crates/cautreo-rt-quant` exit 0, 0 axioms |
| `W1.3` | Add `fast` variant using `Simd<T, N>` + `std::thread::join` over disjoint row slices sharing the exact contract text | `bazel build` exit 0; matches `plain` oracle on random vectors |
| `W1.4` | *(Optional if AVX2/VNNI asm justified by bench)* Add `asm fn` kernel for `x86-64-v3` (and optional `x86-64-v4+vbmi2+vnni+vpopcntdq`) | Proved `Implements` against exact contract; benchmarked from **proved** O3 build |
| `W1.5` | Run negative tests (off-by-one shift, dropped accumulator bound check) & record kernel `GFLOP/s` vs Cautreo Rust & `llama.cpp` | Negative builds fail; benchmark table recorded |

### W2 — Weight Format & Zero-`mmap` MoE Pager (`cautreo-rt-format`, `cautreo-rt-pager`)
| Task | Action | Pass Criteria |
|---|---|---|
| `W2.1` | Write Python tools `tools/make_ctrt_fixture.py` (tiny valid + 5 corrupt `CTRT-v1` fixtures for CI) and `tools/export_qwen4_ctrt.py` (`Qwen4-35B-A3B` → `CTRT-v1` `DType::QG` exporter reading exact metadata from checkpoint) | Golden tiny fixture + 5 corrupt fixtures + verified `Qwen4-35B-A3B` exporter |
| `W2.2` | Implement & prove `parse_header` and `parse_tensor_entry` in `crates/cautreo-rt-format/` (`#[total]`) | Exits 0, 0 axioms; rejects all 5 corrupt fixtures |
| `W2.3` | Implement pure `pick_victims` (LRU / EMA) with bounds, distinctness, and `¬Mem v protect` proof | Exits 0, 0 axioms |
| `W2.4` | Implement `ExpertCache` using `Slot<ExpertBuf>` (`MAX_SLOTS`) + `Logged::read_at` (0 `mmap`, 0 FFI) | Proves `resident_count <= MAX_SLOTS` and exact-disk-bytes transparency |
| `W2.5` | Plant defects (skip `data_offset` check, evict protected ID, allow `resident_count > MAX_SLOTS`) | All 3 builds rejected |

### W3 — Minimal Verified Engine & CLI (`cautreo-rt-engine`, `cautreo-rt-cli`)
| Task | Action | Pass Criteria |
|---|---|---|
| `W3.1` | Implement byte-level BPE tokenizer and `KvCache` with explicit `len <= max_seq_len` ghost invariant | Compiles & verifies cleanly |
| `W3.2` | Implement Transformer/MoE forward pass (`RMSNorm`, `RoPE`, `Softmax`, `SwiGLU`, `Attention`, `Router Top-K`); keep crate ≤ 1,000 LoC (split if needed) | Tier-1 exact int/index/memory proofs + Tier-2 float safety proofs pass |
| `W3.3` | Wire thin `cautreo-rt-cli` (`#[unconfined] #[partial] fn main()`) calling verified engine library | `bazel build //crates/cautreo-rt-cli` exit 0 |
| `W3.4` | Validate output logits and greedy tokens against independent Python/Rust reference on **both** the tiny CI fixture and **`Qwen4-35B-A3B` (`CTRT-v1`, hard 4 GiB RAM slot pool)** | Exact token match on fixture; `Qwen4-35B-A3B` runs under `<= 4 GiB` RAM cap with documented float drift |

### W4 — Anti-Cheat Audit, Clean Rebuild & 3-Way Benchmark
| Task | Action | Pass Criteria |
|---|---|---|
| `W4.1` | Clear `.cache` and Bazel outputs; rebuild all verified targets from scratch | Exit 0 |
| `W4.2` | Inspect `NAME.verdict.axioms` for every verified binary | 0 axioms listed |
| `W4.3` | Execute & archive full negative bug-planting matrix | Every planted bug rejected with captured message |
| `W4.4` | Run 3-way benchmark (`llama.cpp` vs `Cautreo Rust` vs `Cautreo-RT`) on **`Qwen4-35B-A3B` with 4 GiB RAM cap** on the same Linux x86-64 VM (`tok/s`, peak RSS, binary size, cold start) | Report saved under `docs/BENCHMARK_REPORT.md` with honest Threat Model note |

---

## 3. Kill Criteria & Pivot Rules

1. **Same proof error fails 3 times:** Stop brute-forcing tactics. Re-check whether the contract is actually true from printed `known.*` facts, split into a smaller helper lemma, or simplify the Rust code structure (`for &x in xs`, labeled loop, remove `dyn`/iterator chains).
2. **AnTT `ResourceLimit` (50M steps) hit on a crate:** Do not hack around it — immediately split the crate below ~800 LoC, turn large `abbrev`s into `unfoldable`, and move math into goal-independent `lemmas/`.
3. **Bootstrap / Linux host blocked:** Keep making progress on `W0.1`–`W0.2` (pure AnTT specs & proofs on Windows) and `W2.1` (`make_ctrt_fixture.py`) until Linux host is provisioned.
4. **Slow `asm fn` proof ROI:** If `Simd<T, N>` already reaches ≥ 75% of Cautreo Rust kernel throughput, ship `W1` with `plain` + `Simd` and mark `asm fn` as an optional stretch task after `M3`.

---

## 4. 3-Way Benchmark Protocol (Fair Comparison)

- Same x86-64 Linux machine, CPU affinity pinned, same thread count, warm-up excluded, ≥ 5 interleaved runs reporting median & p95.
- Compare:
  1. `llama.cpp` (baseline reference)
  2. `Cautreo Rust` (unverified Rust release build)
  3. `Cautreo-RT` (verified `o3 = True`, 0 axioms)
- Record: kernel `GFLOP/s` (M1), decode `tok/s` & prefill `tok/s` (M3/M4), peak RSS bytes (verify `<= RAM cap`), binary size, and build/verify time.
