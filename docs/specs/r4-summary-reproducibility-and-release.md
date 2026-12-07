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

Code: `benchmarks/colab/r4_spot_job.sh` (GPU) and `rgbd_lab.spot` (CPU).

- **Frames.** All 324 `val_tune` frames in lock order, × the three run-4 conditions (static,
  `v200_t33.3/per_row`, `v250_t33.3/per_row`): 972 timed frame-conditions per variant.
- **Pipelines.** `fp32_vendor` and `bf16_compile`, each in its own process, through R3's
  worker stage exactly as in run 4. `fp32_vendor` also scores its PyTorch-prep outputs (new
  opt-in worker flag `--score-torch-prep`; off, R3 behaviour is unchanged). The kernel is the
  same whatever network follows it, and run 4 already timed both prep paths for this variant.
- **Reference.** `artifacts/r4/spot_reference.json`, extracted on the CPU from run 4's merged
  per-frame file (outside git; its SHA-256 is checked against `artifacts/r3/README.md`) and
  committed before the session. Merging run 4's own worker files reproduces it exactly.
- **Tolerances, fixed before the session:**

  | Measure | Pass |
  |---|---|
  | F1@0.5, each variant and condition | within ±0.005 absolute of run 4 |
  | Drift p95, `bf16_compile` against `fp32_vendor`, each condition | < 0.3 mm |
  | End-to-end p99, each variant | within ±10% of run 4 on the same frames |
  | Kernel: paired F1 difference, Triton − PyTorch prep (scene-cluster bootstrap) | CI includes 0, or lies within ±0.005 |
  | Kernel: centroid drift p95 between the two prep paths, each condition | < 0.1 mm |

  A miss is reported as a miss with the VM's versions; committed R3 numbers do not move.
- **Budget.** One `rgbd-r4-l4` session, about 1 unit (setup dominates; about 100 s of frames
  per variant), stopped and verified afterwards.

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

  | Gate | Cap | Spent | Source |
  |---|---|---|---|
  | R0 | 50 | ≈ 10–12 | `docs/IMPLEMENTATION_PLAN.md` decision log, 2026-12-04 (balance read at gate close) |
  | R1 | 80 | ≤ 9.27 | `docs/IMPLEMENTATION_PLAN.md` decision log, 2026-12-05 |
  | R2 | 120 | ≈ 101.3 | `artifacts/r2/README.md` |
  | R3 | 60 | 19.57 | `artifacts/r3/README.md` (balance 99.72 → 80.15) |
  | R4 | 20 | 0.23 | `artifacts/r4/README.md` (balance 79.35 → 79.12) |
  | **Total** | **330** | **≈ 140–142** | |

  R0 is a range because other Colab work drew on the same balance in parallel; the R0 spec's
  decision log bounds it at 22.0 units even counting that work, so the total is at most 152.

## 6. Checklist

- [x] Spec approved with the brief (owner, 2026-12-07).
- [x] `rgbd_lab.report` generator, figures and CPU tests on synthetic evidence.
- [x] Generated `summary.json`, `report.md`, figures committed (`4973f6e`, both roofline
  platforms).
- [x] Fresh-clone record (`artifacts/r4/fresh_clone.json`, Python 3.12.3, 164 passed).
- [x] Spot-reference extraction committed before the L4 session; spot check run
  (2026-12-07, 0.23 units): accuracy and kernel check reproduce, latency **missed**.
- [x] Licence and privacy audit records (`artifacts/r4/audit.json`); release checklist (§7).

## 7. Release checklist

Publishing, pushing and any visibility change are the owner's decisions; nothing below does
them.

| Item | State | Evidence |
|---|---|---|
| `LICENSE` is Apache-2.0 | done | `artifacts/r4/audit.json` (`repository_licence_apache_2_0`) |
| Datasets and checkpoints still permissive at their canonical pages | done, 2026-12-07 | decision log; `benchmarks/PROVENANCE.md` |
| Library licences outside the project's list (numpy, torch bundled parts: Zlib, BSL-1.0, ISC, 0BSD; pillow MIT-CMU; typing-extensions PSF-2.0; pathspec MPL-2.0 via mypy, dev only; matplotlib's own PSF-style licence, plots extra only) | accepted by the owner, 2026-12-07 | `artifacts/r4/audit.json` (`licences.flagged`); `benchmarks/PROVENANCE.md` |
| No e-mail addresses, home paths, keys or tokens in the tree | done | `audit.json` (`privacy_tree`: 0 files) |
| History: only reviewed synthetic test fixtures; every author and committer address is a no-reply form | done | `audit.json` (`privacy_history`: 0 unexplained, 0 disallowed addresses) |
| Private names and terms (scanner kept outside the repository) | done, no real hits | outcome only; the term list never enters this repository |
| Fresh clone installs, passes the gates and regenerates the report byte for byte | done | `artifacts/r4/fresh_clone.json` |
| README states results, reproduction and data credit | done | `README.md` |
| L4 spot reproducibility | run; accuracy reproduces, latency missed (fp32_vendor p99 +10.9%) | §4; `artifacts/r4/spot_reference.json` |
| Cumulative spend ≤ 330 units | done, ≈ 140–142 | §5 |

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
- 2026-12-07 decision (provisional, draft brief rgbd-r4): the spot check uses all 324
  `val_tune` frames instead of the first 64. The first 72 frames are easy isolated scenes where
  both variants score F1 1.0, so an F1 tolerance there would check nothing; the extra frames
  cost about 100 s per variant on L4.
- 2026-12-07 decision (provisional, draft brief rgbd-r4): the paired kernel check runs on
  `fp32_vendor`, not `bf16_compile`. Both spot workers then keep run 4's exact configuration;
  `bf16_compile` did not time the PyTorch path in run 4, and adding it would change what is
  being reproduced.
- 2026-12-07 finding (provisional, draft brief rgbd-r4): canonical pages re-checked
  2026-12-07. T-LESS is CC BY 4.0 (BOP datasets page and the Hugging Face card); SAM 2.1
  Hiera-L, Qwen3-VL-2B-Instruct and EfficientViT-SAM are Apache-2.0 (Hugging Face cards);
  RF-DETR-Seg, every size, is Apache-2.0 for weights and code (README licence table; the
  separate platform licence covers only some detection sizes, not Seg). Nothing has changed
  since PROVENANCE.md was written.
- 2026-12-07 finding (provisional, draft brief rgbd-r4): two library rows in PROVENANCE.md
  understate their licences. The installed `torch` wheel declares
  `Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND
  BSL-1.0 AND ISC AND MIT AND Zlib`, not only BSD-3-Clause; `pillow` is recorded as HPND
  (MIT-CMU), which is outside the project's list. Both are permissive; they are listed for the
  owner's decision. PROVENANCE.md will be corrected under R4.
- 2026-12-07 finding (provisional, draft brief rgbd-r4): the audit's own CPU test matched its
  patterns: a made-up address, three made-up home folders and a `\n` before `+@` in the
  source text. The test now assembles these at run time and the tree scans clean. Commit
  `0c040fb` keeps the old literals in history; they are synthetic test inputs, not personal
  data, and history is not rewritten (the brief forbids it). The audit record lists that commit
  as a known fixture hit.
- 2026-12-07 finding (provisional, draft brief rgbd-r4): the first fresh clone (at `257582b`)
  passed every step: 164 tests passed, 1 skipped, and the summary and report came out
  byte-identical. But it ran on Python 3.13.12, because the repository had no
  `.python-version` and `uv` took the newest interpreter, while `AGENTS.md` names 3.12.
  `.python-version` now pins 3.12, the lockfile is unchanged, and the recorded check is
  re-run on 3.12. The 3.13 pass is kept here as evidence that the code also runs on 3.13.
- 2026-12-07 decision (provisional, draft brief rgbd-r4): the README now states status through
  R3, one row per hypothesis with its verdict and source, CPU reproduction steps and the
  T-LESS credit that CC BY 4.0 requires (why: it was frozen at R2 and a public release needs
  the results and the attribution on the landing page). H1's row uses R1's Teacher numbers
  (2.1 mm, UCB95 ≤ 1.06 mm), not the later student's.
- 2026-12-07 decision (provisional, draft brief rgbd-r4): release checklist added as §7; the
  flagged library licences are listed there for the owner and are not accepted by the agent.
- 2026-12-07 decision (owner): brief `rgbd-r4` approved as drafted; the provisional R4 work
  was re-checked against the approved text, which is unchanged, so it stands. The library
  licences outside the project's list (numpy and torch bundled parts, pillow MIT-CMU,
  typing-extensions PSF-2.0, pathspec MPL-2.0, matplotlib) are accepted.
- 2026-12-07 decision: the spot job gives each worker one restart (the sweep resumes from its
  file, as R3's runner does) and creates the work directory. A CPU dry run on 2 `val_tune`
  frames ran both workers and merged them, and the comparison and the paired kernel check ran
  on the result (why: catch wiring errors before spending units). Colab balance before the
  session: 79.35.
- 2026-12-07 finding: L4 spot check (`c49f763`, one session, 0.23 units, `pip freeze`
  byte-identical to R3, same driver and torch). Accuracy reproduces exactly: F1 identical to
  four decimals in all six variant-cell pairs, drift p95 ≤ 0.058 mm. The paired Triton vs.
  PyTorch prep check passes in every cell (F1 difference CI includes 0, drift p95 ≈ 0.013 mm),
  which closes R3's weaker kernel check. Latency **missed** its tolerance: `fp32_vendor` p99
  11.16 → 12.37 ms (+10.9% against ±10%); `bf16_compile` 9.56 → 10.48 ms (+9.7%, inside the
  tolerance but above 10 ms), with p50 only +3% and 2.9% of frames over 10 ms (0.4% in run 4).
  The software is the same, so this is VM-to-VM variation on Colab L4. Not re-run to chase a
  pass. H4's committed verdict stands, but the report states that its 0.46 ms margin is
  smaller than this variation.
- 2026-12-07 decision: `spot.compare` also records per-stage latency percentiles for both
  runs, read from the SHA-checked run-4 file, as a diagnostic outside the pass rule. The
  generator adds section 6 (reproducibility) when the R4 spot files exist (why: the latency
  finding belongs in the public report with its sources, not only in a decision log).
