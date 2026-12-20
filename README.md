# Cautreo-RT

**Cautreo-RT** is a standalone research edition of a minimal, formally verified Mixture-of-Experts (MoE) CPU inference engine written in [Anthropic Rattle](https://github.com/anthropics/rattle) and AnTT.

> [!WARNING]
> **Research Preview Notice:** Rattle and AnTT are unmaintained, unaudited research previews. Cautreo-RT is a separate experimental project for formal-verification research and benchmarking — it is **not** intended for production deployment and does **not** replace the main Rust/C11 Cautreo engines.

## Goals

- Target **`x86_64-linux`** (AVX2 baseline; optional AVX-512 VNNI `asm fn` kernels).
- **Zero C/Rust FFI**, **zero foreign axioms**, **zero `mmap`**, **zero `io_uring`** in verified release targets.
- Exact Tier-1 proofs for `DType::QG` bit unpacking, integer dot-product/GEMV, `CTRT-v1` binary parsing, and fixed-RAM disk-backed MoE paging (`Logged::read_at` + `Slot<T>`).
- Safety Tier-2 proofs (panic-free, explicit NaN policy) for floating-point layers.
- Keep every crate `<= 1,000` LoC with shared-contract `plain` / `fast` (`Simd`) / `asm` variants.

## Documentation

| Document | Contents |
|---|---|
| [docs/SPEC.md](./docs/SPEC.md) | Frozen v0.1 formal specification, `DType::QG` & `CTRT-v1` formats, per-crate contracts, anti-cheat gates |
| [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) | Crate dependency DAG, zero-`mmap` paging design, dual-host Windows/Linux build workflow |
| [docs/EXECUTION_PLAN.md](./docs/EXECUTION_PLAN.md) | Phased milestones `M0`–`M4`, pass/fail gates, kill criteria, 3-way benchmark protocol |
| [AGENTS.md](./AGENTS.md) | Entry instructions for coding agents working in this repository |

## Quickstart

### 1. Standalone AnTT Specs (Windows or Linux)
```sh
# Build the AnTT checker from the sibling Rattle repository
cd ../rattle/antt && cargo build --release -p antt

# Check the standalone specs
cd ../../cautreo-rt/antt-specs
../../rattle/antt/target/release/antt check --allow-holes src
```

### 2. Rattle Crates (x86-64 Linux with Bazel `9.3.1` & bootstrapped `../rattle/rattle/build/rattle`)
```sh
# Incremental proof loop (example for M1)
bazel run //crates/cautreo-rt-quant:cautreo-rt-quant.dev

# Full verified build + axiom check
bazel build //crates/cautreo-rt-quant
```

## License

Intended under Apache-2.0 / MIT (compatible with upstream Rattle's Apache-2.0 license).
