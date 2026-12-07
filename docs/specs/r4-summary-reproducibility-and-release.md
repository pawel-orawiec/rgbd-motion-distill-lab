# Spec R4 — Script-generated report, reproducibility and release audit

- **Status:** Draft (2026-12-07). It is written under the draft Plan Brief `rgbd-r4`; every
  decision below is provisional until the owner approves that brief.
- **Gate:** `R4` (`docs/IMPLEMENTATION_PLAN.md`, cap 20 CCU; cumulative cap 330 CCU).
- **Inputs:** the committed evidence of R0–R3 (`artifacts/r0/` … `artifacts/r3/`) and
  ADR-0001 … ADR-0004. R4 creates no new measurement on `test_eval`.

## 1. Report generator

One command, `uv run --extra plots python -m rgbd_lab.report`, writes:

- `artifacts/summary/summary.json`: every number used in the report, each with
  `{"value", "source": "<repo-relative file>", "pointer": "<JSON path>"}`, and a `sources`
  list with the SHA-256 of every file read;
- `artifacts/summary/report.md`: the cross-gate engineering report;
- `artifacts/summary/figures/*.svg`: the five figures (§2), each with a sibling
  `*.json` holding exactly the plotted series.

Rules:

- The generator reads only committed JSON under `artifacts/`. It never reads per-frame
  files kept outside git, so a fresh clone can regenerate everything.
- It reads the committed outputs of the per-gate builders (`baselines_static.json`,
  `r1_summary.json`, `r2_summary.json`, `r3_summary.json`) rather than re-deriving numbers;
  each of those already lists the SHA-256 of the raw evidence it was built from. Pointers are
  RFC 6901 JSON pointers (`/` in a key is written `~1`).
- Output is deterministic:
  - sorted keys and fixed float formatting in JSON;
  - SVGs with a fixed hash salt and no date metadata.

  `summary.json` and `report.md` must be byte-identical across machines. The SVGs are
  byte-identical for a given matplotlib version, and their data JSON always is.
- Verdicts are copied from the evidence (`h4.verdict`, R2 `comparisons.json` verdicts, R1
  H1 record), never recomputed or reworded into a different outcome.

## 2. Figures

| # | Figure | Source |
|---|---|---|
| 1 | Centroid p95 (mm, with UCB95) against belt speed 0–250 mm/s; none / whole-frame / per-row correction; 3.0 mm line | R1 `stress_*.json`, R2 `stress_*.json` |
| 2 | F1@0.5 by regime (isolated, touching, thin/low) for the depth baseline, the Teacher and both students; the empty thin regime marked "no instances" | R0 `baselines_static.json`, R2 `comparisons.json` / `stress_*.json` |
| 3 | Static F1 against L4 end-to-end p99 for every R3 variant (record 2), with the 10 ms and 33.3 ms lines; the selected variant marked | R3 `variants_test.json` |
| 4 | Pre-processing p50 (R2 host path, PyTorch, Triton) and network-only p50 per variant on L4 and A100 | R3 `kernel_parity.json`, `roofline_*.json` |
| 5 | VLM agreement with the static answer, uncorrected vs. corrected, with paired CIs | R3 `vlm_crops.json` |

Every target line is drawn, and a point that misses its target is labelled as missed.

## 3. Fresh-clone check

`git clone` of the local repository into a fresh directory, then:
1. `uv sync`;
2. the four CPU quality gates with `CUDA_VISIBLE_DEVICES=""`;
3. the generator, then `git diff --exit-code artifacts/summary/summary.json
   artifacts/summary/report.md`.

The result is recorded in `artifacts/r4/fresh_clone.json`: commit, Python and `uv`
versions, every command's exit code and the test count.

## 4. L4 spot reproducibility (`val_tune` only)

- **Frames.** The first 64 `val_tune` frames of the frozen `motion-stress-v1` lock in its
  own order, × {static, `v250_t33.3/per_row`}.
- **Pipelines.**
  - `fp32_vendor` and `bf16_compile`, each in its own process, as in R3 run 4;
  - `bf16_compile` fed by the PyTorch pre-processing instead of the Triton kernel, which
    gives the paired kernel check R3 left weaker than planned.
- **Tolerances, fixed before the session:**

  | Measure | Tolerance against the committed run-4 value on the same frames |
  |---|---|
  | F1 | within ±0.005 absolute |
  | Centroid drift | `bf16_compile` drift p95 against `fp32_vendor` < 0.3 mm |
  | Latency | end-to-end p99 within ±10% |

  Run 4's per-frame file is kept outside git with its SHA-256, so the committed comparison
  values are extracted on the workstation, committed to `artifacts/r4/spot_reference.json`
  before the session, and checked by hash.
- **Kernel check.** Paired F1 and centroid-p95 differences between Triton and PyTorch prep,
  with scene-cluster bootstrap CIs. Pass: |ΔF1| CI includes 0 or lies within ±0.005, and
  drift p95 < 0.1 mm.
- **Budget.** One `rgbd-r4-l4` session, about 1–2 units, stopped and verified afterwards.

## 5. Release audit

- **Licences.** Every row of `benchmarks/PROVENANCE.md` is re-checked against its canonical
  page, and the date of the check is recorded. Also checked:
  - every package in `uv.lock` against the project's list (Apache-2.0, MIT, BSD, CC-BY,
    CC0). Any other licence, including permissive ones such as PSF or ISC and weak copyleft
    such as MPL-2.0, is listed for the owner's decision and never silently accepted;
  - `LICENSE` is Apache-2.0.
- **Privacy.**
  - **What is scanned:** the working tree and `git log -p` of the full history.
  - **Patterns in this repository** (`uv run python -m rgbd_lab.audit`): e-mail addresses
    other than no-reply forms, absolute home paths, private keys and common token formats.
  - **Private names and terms:** a separate scanner whose term list is kept outside this
    repository, so the list is never committed; only its outcome is reported here.
  - **Output:** `artifacts/r4/audit.json` holds counts and file paths, never the matched
    text, plus the licence check below.
- **Spend.** Cumulative CCU per gate from each gate's decision log and evidence README, ≤ 330.

## 6. Checklist

- [ ] Spec approved with the brief.
- [x] `rgbd_lab.report` generator, figures and CPU tests on synthetic evidence.
- [ ] Generated `summary.json`, `report.md`, figures committed.
- [ ] Fresh-clone record.
- [ ] Spot-reference extraction committed before the L4 session; spot check run.
- [ ] Licence and privacy audit records; release checklist. (`rgbd_lab.audit` written.)

## Decision log

- 2026-12-07 decision (provisional, draft brief rgbd-r4): figures are SVG with a fixed hash
  salt plus a data JSON per figure. Byte-identity is required for `summary.json` and
  `report.md`; for SVGs it holds only for one matplotlib version, so their data JSON is the
  checked artefact (why: font and backend differences change SVG bytes across machines,
  while the plotted numbers must not).
- 2026-12-07 decision (provisional, draft brief rgbd-r4): the generator uses the lockfile's
  existing `plots` extra (matplotlib), so no dependency change is needed.
- 2026-12-07 decision (provisional, draft brief rgbd-r4): figure 1 uses the deployed
  `student_motion_aware` at the 33.3 ms offset, with two panels: error against GT (the gate
  metric, every point above 3.0 mm, labelled missed) and motion-only error (the owner's primary
  H1 measure, 2026-12-04). Plotting only one of them would hide either the miss or the effect.
- 2026-12-07 decision (provisional, draft brief rgbd-r4): H2's numbers in the report come from
  `student_static`, the arm ADR-0003 judges H2 on, not from the deployed arm.
- 2026-12-07 decision (provisional, draft brief rgbd-r4): figure 3's F1 axis spans at least
  0.83–0.90, not the data's 0.884–0.889, so noise-level F1 differences between variants do not
  look like real gaps; the four FP8/INT8 PTQ points share one label because they lie within
  0.5 ms of each other.
- 2026-12-07 finding (provisional, draft brief rgbd-r4): first audit pass at `f694e26`. No
  hits in 195 tracked files or in any commit's diff or message; every author and committer
  address is the GitHub no-reply form. Licence metadata of 40 installed lockfile packages: 5
  carry terms outside the project's list and are listed for the owner (`torch`: Apache-2.0 plus
  BSL-1.0, ISC, Zlib and an LLVM exception; `numpy`: BSD plus Zlib and 0BSD; `matplotlib`: its
  PSF-style licence; `typing-extensions`: PSF-2.0; `pathspec`, a lint/type-check tool
  dependency: MPL-2.0). All are permissive or weak copyleft used unmodified; none is GPL, AGPL
  or non-commercial.
- 2026-12-07 finding (provisional, draft brief rgbd-r4): the out-of-repository private-term scan
  at `f694e26` (65 commits, full history) found no employer, contract, client or credential
  term. Its only hits are false positives: a number pattern matching float digits and test
  constants, and a workspace pattern matching this repository's own privacy rule in `AGENTS.md`
  and the plan's audit item. The scan is rerun at the final R4 head.
