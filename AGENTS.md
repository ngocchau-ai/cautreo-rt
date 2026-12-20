# Working with Cautreo-RT

`Cautreo-RT` is a **standalone** formally verified MoE CPU inference engine written in Anthropic Rattle and AnTT. It is completely separate from `Cautreo (91sLab)` (`../Cautreo`) and `Cautreo (Vivy)` (`D:\Vivy`). **Do not modify those repositories.**

## Read First (Mandatory)

1. Skill `rattle-programming` (`D:\2brain\skills\rattle-programming\SKILL.md` — also linked in `.agents/skills/` and global agent skill directories).
2. [docs/SPEC.md](./docs/SPEC.md) — frozen v0.1 formal specification & verification tiers.
3. [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) — crate DAG (`<= 1,000` LoC/crate) & design rules.
4. [docs/EXECUTION_PLAN.md](./docs/EXECUTION_PLAN.md) — `M0`–`M4` milestones, gates, kill criteria.
5. [.agent/mission/STATE.json](./.agent/mission/STATE.json) and [.agent/mission/GOAL_BRIEF.yaml](./.agent/mission/GOAL_BRIEF.yaml) — current execution state and mission scope.

## Hard Rules

- **Zero shortcuts:** Never weaken `ensures`, strengthen `requires`, or add `proved = False`, `unproved`, or `axioms` to any verified target.
- **Zero FFI / zero `mmap`:** Verified targets use `Logged::read_at` + fixed-capacity `Slot<T>` buffers only.
- **Always plant bugs:** Every crate must be verified against at least one deliberate defect that fails `bazel build`.
- **Check axioms:** Final verified binaries must have an empty `NAME.verdict.axioms`.
- **Respect host split:** Windows handles `cargo build --release -p antt` and `antt-specs/`; Rattle Bazel builds require `x86-64 Linux` (WSL2 / VM / GitHub Actions).
- **Keep public docs clean:** Never copy internal management rules, banners, or credentials into `README.md` or `docs/*.md`.
- **Never guess AnTT syntax or goal names:** Copy exact `known.*` names printed by `antt check` or `bazel run //PKG:NAME.dev`.
