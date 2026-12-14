<!-- markdownlint-disable MD033 MD041 -->

# LiteDF-Active

**A resource-aware, passively-gated cascade for real-time deepfake detection on common consumer devices.**

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000)](https://github.com/psf/black)

Most published real-time deepfake detectors need a data-centre GPU. The person
who actually needs one — someone verifying a video call on a laptop — does not
have a data-centre GPU. LiteDF-Active is a **79,300-parameter** multi-modal
classifier that runs at **328.8 FPS on a single CPU thread**, wrapped in a
three-stage cascade that escalates to an interactive challenge only when its own
confidence says it cannot decide.

This repository contains the complete pipeline, the notebooks that produce every
reported number, and the manuscript those numbers appear in.

---

## The result, stated honestly

| | |
|---|---|
| Clip accuracy / balanced accuracy | 83.10 % / 80.18 % |
| AUC | 0.8872 |
| Parameters | 79,300 (0.317 MB, fp32) |
| Throughput, Stage 1 / Stage 2 | 885 / 328.8 FPS, one thread, Xeon 8352M |
| Genuine callers challenged | **6.83 %** (vs 100 % for unconditional challenge systems) |
| Cost of the cascade | **−1.13 points of balanced accuracy** vs always running Stage 2 |

Measured on an 18-part subset of DFDC: 136,737 identity-disjoint clips from
31,923 videos.

**What this is not.** The accuracy is well short of published lightweight
baselines such as LightFakeDetect (98.2 % F1). Those run at 0.14–1.25 FPS on an
A100 and report on full benchmarks. The contribution here is the *cascade* and a
measurement of whether confidence gating pays for itself — not state-of-the-art
detection. See [`docs/RESULTS.md`](docs/RESULTS.md) for what is and is not
claimed.

**Two null results are reported as nulls.** Knowledge distillation from a
5.6M-parameter teacher at 0.9827 AUC produced no distinguishable benefit over
five paired seeds (ΔAUC −0.0037 ± 0.0141, t = −0.59). And 22.8 % of videos were
lost in preprocessing to a defect that is diagnosed but not yet repaired.

---

## The idea in one picture

![The cascade](paper/figures/f1_cascade.png)

Each stage runs only if the previous one was uncertain:

1. **Stage 1** — a depthwise-separable CNN on a single 112×112 face crop. Runs on
   every frame. Resolves 71.8 % of clips alone, at 95.81 % accuracy on those.
2. **Stage 2** — an 8-frame window through a GRU, fused with a 40-coefficient
   MFCC audio branch. Invoked for 23.4 %.
3. **Stage 3** — an active challenge–response: the system asks the caller to do
   something a real-time generator struggles to synthesise. Reached for 4.8 % of
   clips, and by **6.83 % of genuine callers**.

The premise — *a tiny model's confidence is informative enough to decide when to
escalate* — was written down as a falsifiable prediction with thresholds fixed
in advance, then tested. It held, at a measured price. Section 7 of the paper
localises that price to the confidence gap between Stages 1 and 2.

---

## Install

```bash
git clone https://github.com/<you>/litedf-active.git
cd litedf-active

python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate

# PyTorch first, matched to your CUDA build — see https://pytorch.org/get-started/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip install -e ".[full]"
```

`ffmpeg` and `ffprobe` must be on `PATH` (`apt-get install ffmpeg`, or `brew
install ffmpeg`). Audio extraction fails without them.

Then confirm the install is sound:

```bash
python scripts/verify_setup.py      # environment, ffmpeg, CUDA, imports
python scripts/check_install.py     # confirms the patched modules are live
python scripts/smoke_test.py        # 30 invariants on synthetic data, no DFDC needed
```

`check_install.py` is not boilerplate — read
[why it exists](#the-defect-that-cost-half-a-dataset) before skipping it.

### Preprocessing-only install

The data half does not need PyTorch:

```bash
pip install -e .          # numpy, OpenCV, pandas, PyYAML, tqdm, matplotlib
```

`import ldf` resolves submodules lazily, so this works even with torch absent.

---

## Run the pipeline

Point `config.yaml` at your DFDC copy, then work through the notebooks in order.
They are the primary interface; the scripts under `scripts/` are the same steps
without a kernel.

```yaml
dfdc_root: /data/dfdc            # contains dfdc_train_part_00 .. _49
out_root:  /data/litedf_shards
device:    cuda
workers:   6
```

| Notebook | Does | Needs |
|---|---|---|
| `00_setup` | verify environment, resolve paths | — |
| `01_index` | parse `metadata.json`, build identity groups | DFDC |
| `02_preprocess` | decode, crop faces, extract MFCC → `.npz` shards | GPU helps |
| `02b_recover_failures` | retry videos the first pass discarded | — |
| `03_manifest` | identity-disjoint train/val/test split | — |
| `04_dataloader` | sanity-check batches, class balance, leakage | — |
| `05_train` | train LiteDF (use `corrected_config()`) | GPU |
| `06_evaluate` | detection metrics, threshold selection | — |
| `07_calibration` | selective prediction, temperature scaling, risk–coverage | — |
| `08_metadata` / `09_make_metadata` | build and validate DFDC-schema metadata | — |
| `10_teacher_distill` | train the EfficientNet-B0 teacher, then distil | GPU |
| `11_reevaluate` | **the model of record** — every headline number | — |
| `12_ablation_a3` | five-seed paired distillation ablation | GPU, ~9 h |
| `13_retention_diagnosis` | controlled diagnosis of preprocessing loss | — |
| `14_add_parts` | extend to further DFDC parts incrementally | GPU |
| `15_model_family` | capacity ladder, xs → l, scratch vs pretrained | GPU |

[`docs/STEP_BY_STEP.md`](docs/STEP_BY_STEP.md) walks the whole thing with
expected timings. [`docs/RUNBOOK.md`](docs/RUNBOOK.md) is the operational
reference.

> **Notebook 11, not 06, is the model of record.** Notebooks 06 and 07 evaluate
> whatever run directory they are pointed at, and in the published run that was a
> superseded checkpoint. Notebook 11 hard-points `RUN_DIR` at `litedf_kd`. Every
> number in the paper and in this README comes from notebook 11.

---

## The defect that cost half a dataset

Worth reading even if you never run this code, because the failure is silent by
construction.

MTCNN face detection was parallelised with a multiprocessing pool. The default
start method on Linux is `fork`. **CUDA contexts are not inheritable across
`fork()`**, so the detector raised in every worker. The exception handler looked
like this:

```python
try:
    boxes, probs = detector.detect(frame)
except Exception:
    boxes, probs = None, None      # <-- recorded as "no face in this frame"
```

Every GPU fault was recorded as an absent face. The run completed normally,
reported a 0 % error rate, and threw away 53 % of the dataset.

Two changes fixed it, both in this repository:

- `ldf/runner.py` uses `get_context("spawn")` whenever `cfg.device` starts with
  `cuda`, so each worker builds its own CUDA context.
- `ldf/faces.py` counts detector faults (`n_errors`, `first_error`) instead of
  swallowing them, and `health_check()` probes the detector at worker start-up
  and raises rather than degrading quietly.

Retention went from 47 % to 77 %, and balanced accuracy improved by 13.9 points
across the programme.

**The remaining 22.8 % is still lost, and the cause is known but unrepaired.**
A controlled retry of discarded videos recovered 100 % in a single process and
16.8 % through the worker pool — identical thresholds, identical files.

![Retention diagnosis](paper/figures/f10_retention.png)

So the discarded videos are not undetectable; the pipeline loses them. The
evaluated population is *the subset this pipeline succeeded on*, not a random
subset of DFDC, and that bounds how far the results transfer. See
[`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) and `scripts/verify_cuda_fork.py`.

---

## Repository layout

```
ldf/                 the package
  config.py          Config dataclass, SHA-256 fingerprinting, out_root resolution
  index.py           DFDC metadata.json -> index with identity groups
  media.py           frame decode (keyframe seek + linear fallback), ffmpeg audio
  features.py        numpy MFCC, verified against scipy.fftpack.dct to 4.8e-07
  faces.py           MTCNN wrapper: fault counting + start-up health check
  preprocess.py      per-video worker -> one .npz shard, written atomically
  runner.py          multiprocessing driver; spawn when CUDA is in play
  manifest.py        identity-disjoint splits by deficit-based assignment
  dataset.py         Dataset, LRU shard cache, class-balanced sampler
  model.py           LiteDF reference implementation, 79,300 parameters
  variants.py        xs/s/s_scr/s_pre/m/l ladder for capacity ablations
  teacher.py         EfficientNet-B0 + BiGRU teacher, 5,604,480 parameters
  train.py           supervised + distillation loops; corrected_config()
  metrics.py         detection metrics, video aggregation, GFLOPs, CPU FPS
  cascade.py         threshold calibration, cascade inference, escalation report
  calibration.py     selective prediction, temperature scaling, risk–coverage
  qc.py              matplotlib quality control

scripts/             command-line equivalents + diagnostics
notebooks/           00–15, the guided workflow
tests/               pytest suite (no DFDC required)
docs/                runbook, step-by-step, results, troubleshooting
paper/               manuscript, title page, submission checklist, figures
```

---

## Reproducing the reported numbers

Every figure and table maps to an artifact. The full mapping is Appendix A of
the manuscript; the short version:

| Number | Artifact | Produced by |
|---|---|---|
| 41,334 videos indexed | `index.csv` | `01_index` |
| 77.2 % retention | `failures.csv`, `retention_analysis.json` | `02_preprocess`, `13_retention_diagnosis` |
| 136,737 clips, split hashes | `manifests/*.csv` | `03_manifest` |
| 79,300 parameters | `report_model_size` output | `05_train` |
| All detection + cascade metrics | `results_test.json` | `11_reevaluate` |
| Selective-prediction diagnostics | `calibration_summary.json` | `11_reevaluate` |
| Five-seed ablation | `a3_summary.json` | `12_ablation_a3` |

Manifests carry a SHA-256 hash and shards carry a config fingerprint, so a run
cannot silently mix incompatible shard generations — `build_manifest.py` refuses
rather than proceeding.

Split assignment is deterministic given `split_seed`. `scripts/stable_split_v2.py`
assigns by hash plus a ledger, so adding DFDC parts later does not reshuffle
existing assignments.

---

## Known limitations

These are stated in the paper as limitations, not hidden in a footnote:

- **22.8 % of videos discarded** in preprocessing; diagnosed as a pipeline
  artefact, not yet resolved. Bounds generalisation claims.
- **18 of 50 DFDC parts.** Not directly comparable to full-benchmark results.
- **Single evaluation run** for the detection and cascade figures (the ablation
  uses five seeds), so those carry no variance estimate.
- **GFLOPs unavailable** — the framework's flop counter returned no value for
  either path, and estimating it would be worse than omitting it.
- **Stage-3 compliance scorers are proxies.** The escalation rates say how often
  Stage 3 is *reached*, not how accurately it decides. No compliance-accuracy
  figure is reported because none was measured.
- **Ablations A1, A2 and A4**, the adversarial gate check and the degradation
  sweep remain outstanding. A1 needs per-modality labels, i.e. a dataset such as
  FakeAVCeleb.

---

## Paper

The manuscript is in [`paper/`](paper/), formatted for MECS Press
(IJMECS / IJWMT — the two templates are identical):

- `LiteDF-Active_MECS_Manuscript_Anonymized.docx` — anonymised for double-blind review
- `LiteDF-Active_MECS_TitlePage.docx` — title page, submitted separately
- `SUBMISSION_CHECKLIST.md` — the ten checklist items and what remains open

If you use this work, see [`CITATION.cff`](CITATION.cff).

---

## Data

DFDC is **not** redistributed here. Obtain it from its distributor under the
academic licence: <https://ai.meta.com/datasets/dfdc/>.

No data were collected from human subjects for this work. Deployment carries
accessibility implications — a caller who cannot comply with a challenge for
reasons of disability, language or environment must not thereby be classified as
an impersonator — and at the 15.5 % false-positive rate measured here, a
deployed system would regularly flag real family members. Section 9 of the
manuscript discusses this.

---

## License

MIT — see [LICENSE](LICENSE). The DFDC dataset is governed by its own licence,
which this one does not override.
