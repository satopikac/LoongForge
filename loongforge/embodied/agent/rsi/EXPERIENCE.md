# Optional evidence-backed RSI experience

This is a small mechanism-level port inspired by ASPIRE's evidence-based skill
refinement, ENPIRE's fixed experiment contract and RAX's persistent experience.
It is **not** a vendored copy of those frameworks and does not reproduce their
reported benchmark results.

## Scope and default

The existing `rsi.loop` already writes `run(api)` programs, evaluates development
layouts, accepts improvements, rolls back regressions and fades runtime model
help. The optional experience layer retains the measured history across runs
and offers relevant old programs and failed changes to the next proposal.

**Default: disabled.** Without `--experience-dir`, no experience directory is
opened, no experience appendix is added, and the original selection behavior
remains unchanged. `pose` / `pose_delta`, `ProgramAPI`, model weights and robot
control are not modified. The store uses only Python's standard library; no
ASPIRE, ENPIRE, RAX, vector database, training stack or new model call is needed.
Prompt token usage can increase when enabled.

## Enable

From a LoongForge checkout with the existing RoboDojo, SAM3 and model endpoint
configured:

```bash
python -m loongforge.embodied.agent.rsi.loop \
  --task stack_bowls --dev 0-4 --holdout 5-9 --rounds 2 \
  --preset gpt-6-astra --max-help 10 \
  --experience-dir runs/experience/stack_bowls \
  --experience-top-k 3 \
  --experience-context robodojo-arx-rgb-calibration-v1 \
  --out runs/rsi_stack_bowls_001
```

For the next run, keep the same experience directory and deployment label but
use a **fresh** output directory, e.g. `runs/rsi_stack_bowls_002`. Existing run
outputs are rejected in optional mode: cached results must not validate a new
program. The deployment label is user supplied, not an automatic calibration
check. Change it after external simulator, perception, robot or calibration
changes. Retrieved code is always a suggestion and must be evaluated again.

To disable the feature, omit the three `--experience-*` options. Do not delete
old memory merely to disable it. Ordinary program execution still uses
`run.py --mode program --program <frozen-best.py>` and does not read this store.

## Boundaries

- `experience.py`: atomic, append-only JSON records, integrity checks, bounded
  retrieval, prompt rendering and complete-development-evidence validation.
- `loop.py`: optional lifecycle hooks only. Records initial and candidate dev
  evaluations; the final holdout and no-help reports do not enter the store.
- `evolve.py`: an optional user-prompt appendix, empty by default. The current
  system prompt and API remain authoritative.

Entries retain full source and SHA-256, the proposal plan, decision/reason,
per-layout measurements, runtime help use and artifact-directory references.
Both accepted and rejected candidates are kept. Infrastructure-invalid evidence
is retained for audit but not retrieved. Raw images and traces remain in the
usual run output; retain those outputs to preserve the referenced evidence.

Retrieval requires the same task, embodiment, model, RGB/depth configuration,
local code/prompt fingerprint and deployment context. Prior exposed layouts must
all remain within the current dev set. If a prior dev layout becomes holdout (or
falls outside the declared dev set), the entire old source and its notes are
excluded. This conservative rule preserves transitive exposure boundaries.
Recorded demonstrations are filtered to dev **before** selecting examples when
this option is enabled. Provenance of externally supplied seed programs or
manually edited memory cannot be established automatically.

The local contract is fingerprinted before/after evaluation; source edits during
evaluation abort the run. Optional-mode promotion also requires the exact dev
layout set, unique results, no infrastructure-invalid episodes and finite scores.
An invalid baseline is logged without promotion. The shared promotion gate also
requires complete evaluations on the same unique layouts when memory is disabled.

## What a status means

| Status | Meaning |
|---|---|
| `observed` | Complete development results; may fail, be rolled back, use help or have only one layout. |
| `dev_confirmed` | At least two distinct configured dev layouts all succeeded with zero measured runtime model calls. |
| `invalid` | Incomplete or invalid dev evidence; audit only, excluded from prompts. |

`dev_confirmed` is **not** independent verification, cross-task generalization,
a real-robot safety certification or a held-out result. No stored status can
promote a new candidate without a fresh evaluation.

The initial feature stores **whole-task programs**, not composable sub-task
skills. It does not automatically extract preconditions, learn recovery skills,
run ASPIRE-style multi-candidate search, merge a shared Git skill library, train
BC/RL weights or modify the agent's own source. Those need separate adapters and
validation; do not interpret this feature as unrestricted recursive self-editing.

## Safety

Generated Python in the current ProgramPlanner executes in process. Import
checks, local fingerprints and timeouts are **not a security sandbox** and do
not stop malicious code from accessing the host or fabricating records. Use
trusted programs and a controlled store, isolate simulation execution from
credentials and hardware, and do not place secrets in stored source or plans.

RAX's Linux bundle/bubblewrap isolation is a separate architecture and was not
ported here. Real-robot resets, reward/verifier rules, emergency stops and
physical motion authorization are likewise out of scope. No real robot, GPU
simulation or paid model experiment was run for this change.

## Validation

```bash
python -m pytest loongforge/embodied/agent/unit_tests/test_rsi.py \
  loongforge/embodied/agent/unit_tests/test_rsi_experience.py
```

Offline tests exercise default-off behavior, actual proposal messages, persistent
success/failure history, deduplication, split/context isolation, malformed and
non-finite records, complete-evidence gates, fresh-output checks, source/contract
mutation detection, demo filtering and a fake full RSI loop with held-out scoring.

## Primary-source provenance

Inspected on 2026-12-07; source pinned to the following commits:

| Project | Revision |
|---|---|
| `NVlabs/ASPIRE` | `fa00f0ef2bc1d91d594b9aa502c22133c9f538f7` |
| `NVlabs/ENPIRE` | `99ee90acf65b5b18957c8382ad580db999528be3` |
| `robot-agent-exploration/rax`, `main` | `db744f5950582c7c301f249192c0ed3c76517dd8` |
| `robot-agent-exploration/rax`, `robodojo-behavior/native` | `16e75db0d0258a4870935d0c4b2402ab618db11d` |

Relevant source files:

- ASPIRE: `.claude/skills/evosearch/skills/evosearch-iteration.md`,
  `.claude/skills/iterative-debugging/main-agent-prompt.md`,
  `src/cap_harness/validation/provenance.py`.
- ENPIRE: `enpire/policy/autoresearch_instruction.md`,
  `enpire/env/forge/cap/agent/skill_library.py`,
  `enpire/env/forge/cap/agent/assembly_generator_step.py`.
- RAX main: `skills/experience-memory/SKILL.md`,
  `skills/continual-learning/references/library-format.md`.
- RAX native: `services/controller/storage.py`,
  `services/controller/sandbox.py`, `services/exploration/research.py`.

These upstream repositories identify their own material as Apache-2.0; their
third-party components retain separate terms. The RAX paper landing repository
`hrh6666/RAX` identifies MIT, which must not be substituted for the harness's
license. No upstream code, instruction files or dependencies are vendored by this
change. Future direct source copies must preserve the actual file's attribution
and license notices and check bundled dependencies separately.

Official repository locations:

```text
https://github.com/NVlabs/ASPIRE
https://github.com/NVlabs/ENPIRE
https://github.com/robot-agent-exploration/rax
https://github.com/hrh6666/RAX
```
