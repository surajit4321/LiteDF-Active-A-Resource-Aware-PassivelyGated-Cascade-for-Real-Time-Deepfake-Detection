# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.0.0] — 2026-12-14

First public release: the state the manuscript reports.

### Results of record

Measured by `notebooks/11_reevaluate.ipynb` on the held-out test split
(n = 13,743 clips).

| | |
|---|---|
| Accuracy / balanced accuracy | 83.10 % / 80.18 % |
| AUC | 0.8872 |
| Precision / recall / F1 | 97.37 % / 85.16 % / 90.86 % |
| Parameters | 79,300 |
| Throughput, Stage 1 / Stage 2 | 885 / 328.8 FPS, one CPU thread |
| Cascade: Stage-1 escalation | 29.56 % (budget ≤ 30 %) |
| Cascade: Stage-3 escalation | 4.88 % (budget ≤ 5 %) |
| Cascade: self-resolved accuracy | 95.81 % (floor ≥ 95 %) |
| Genuine callers challenged | 6.83 % |
| Cost of the cascade | −0.0113 balanced accuracy |

Dataset: 18 DFDC parts, 41,334 videos indexed, 31,923 retained (77.2 %),
136,737 identity-disjoint clips across 5,496 identity groups.

### Added

- `ldf/calibration.py` — selective-prediction diagnostics, temperature scaling,
  risk–coverage curves, AURC against random and oracle gates.
- `ldf/teacher.py` — EfficientNet-B0 + BiGRU teacher, 5,604,480 parameters,
  with staged backbone unfreezing.
- `ldf/variants.py` — model-family ladder (`xs` 79,300 → `l` 2,451,060) with
  `s_scr` / `s_pre` isolating initialisation at identical size.
- `corrected_config()` in `ldf/train.py` — the training preset that fixes the
  truncated-schedule failure described below.
- Notebooks `02b` (failure recovery), `07`–`15` (calibration, metadata, teacher
  and distillation, re-evaluation, five-seed ablation, retention diagnosis,
  incremental parts, model family).
- `scripts/check_install.py` — confirms the patched modules are the ones loaded
  and that only one shard root is in play.
- `scripts/verify_cuda_fork.py` — reproduces the fork/CUDA defect in isolation.
- `scripts/stable_split_v2.py` — hash-plus-ledger split assignment, so adding
  DFDC parts does not reshuffle existing assignments.
- `tests/` — 41 tests asserting the parameter counts, MFCC front end,
  identity-disjoint splitting, config fingerprinting and NumPy-version safety.
- CI covering a torch-free install, the full suite, lint, and a check that
  notebooks carry no stored outputs.

### Fixed

- **CUDA contexts are not inheritable across `fork()`.** MTCNN raised in every
  worker, and a bare `except: pass` recorded each fault as an absent face. The
  run reported a 0 % error rate while discarding 53 % of the dataset.
  `ldf/runner.py` now uses the `spawn` start method when `cfg.device` begins
  with `cuda`; `ldf/faces.py` counts faults (`n_errors`, `first_error`) and
  `health_check()` probes the detector at worker start-up and raises. Retention
  rose from 47 % to 77 %, and balanced accuracy by 13.9 points across the
  programme.
- **Truncated learning-rate schedule.** Early stopping on noisy
  `balanced_accuracy` fired at epoch 10 of a 35-epoch OneCycle schedule, leaving
  the learning rate near 85 % of peak with the anneal phase unrun. Addressed by
  `corrected_config()`.
- **`np.savez_compressed` broke atomic renames** by appending `.npz` to the temp
  path. Now passes an open file handle. Caught by the smoke test before any real
  run.
- **Config did not propagate between stages**, so `build_manifest` computed a
  different fingerprint from defaults and reported zero shards after a full
  preprocessing pass. Added `Config.resolve()`, which reads `config.used.yaml`
  from the out_root.
- **Greedy split filling overshot** the small partitions badly. Replaced with
  deficit-based assignment; exact proportions verified.
- **`np.trapezoid` / `np.trapz`** — the former does not exist on NumPy 1.x, the
  latter was removed in 2.x, and the obvious `getattr(np, "trapezoid", np.trapz)`
  raises at import time on 2.x. Resolved with a double `getattr` and a
  pure-Python fallback; all three paths are tested.
- **Degenerate cascade calibration.** Minimising escalation has a trivial
  optimum — never escalate — which is often wrong. Calibration now maximises
  self-resolved accuracy within the escalation budget, subject to an accuracy
  floor, and reports infeasibility rather than relaxing constraints.
- **`measure_cpu_fps` left the model on CPU**, so any later `predict()` on CUDA
  raised a device mismatch. The device is now restored.
- **`diagnose_faces.py` crashed on an empty sample**; it now reports what it
  could not find.
- **Dataset counts were inconsistent** across the manuscript — 129,010 clips and
  "approximately 72 % retention" in some places, 136,737 and 77.2 % in others.
  Table 3 is the one that adds up and matches the test split the results are
  computed on, so 136,737 / 77.2 % is now used throughout, and Figure 3 was
  regenerated because the stale numbers were drawn inside the image.

### Changed

- `import ldf` is now lazy (PEP 562), so the preprocessing half runs on a
  machine without PyTorch.
- Notebook 11 is the model of record. Notebooks 06 and 07 evaluate whichever run
  directory they are pointed at, which in the published run was a superseded
  checkpoint.

### Known issues

- **22.8 % of videos remain discarded in preprocessing.** A controlled retry
  recovered 100 % of a 30-video sample in a single process and 16.8 % of 9,411
  videos through the worker pool, under identical settings on identical files.
  The loss is a property of the pipeline, not the footage, and the worker
  execution context has not yet been isolated. This is the open issue.
- Detection and cascade figures rest on a single evaluation run, so they carry no
  variance estimate; only the ablation uses multiple seeds.
- GFLOPs are unavailable — the framework's flop counter returned no value for
  either path.
- Stage-3 compliance scorers are proxies, so no compliance-accuracy figure is
  reported.
- Ablations A1, A2 and A4, the adversarial gate check and the degradation sweep
  are outstanding.

### Reported as a null result

Knowledge distillation from the 5.6M-parameter teacher (0.9827 AUC on identical
shards) conferred no distinguishable benefit on the 79,300-parameter student
over five paired seeds: ΔAUC −0.0037 ± 0.0141 (t = −0.59), Δbalanced accuracy
+0.0034 ± 0.0131 (t = +0.58). The two metrics disagree in sign. An earlier
single-seed comparison suggesting +0.0099 combined a dataset confound with one
favourable seed.
