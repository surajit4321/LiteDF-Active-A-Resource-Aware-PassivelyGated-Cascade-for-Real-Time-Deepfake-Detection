# Dataset

Everything about the data: what it is, how to get it, what this project used,
what the pipeline writes, and — most importantly — what the data does **not**
support claiming.

No dataset is redistributed in this repository. See
[Licence and redistribution](#9-licence-redistribution-and-ethics).

---

## 1. The dataset: DFDC

The **DeepFake Detection Challenge (DFDC) dataset**, released by Facebook AI
(now Meta AI) in 2020, is the only dataset used for the results reported here.

| | |
|---|---|
| Total videos released | 128,154 |
| **Training set (what this project uses)** | **119,154 clips, 50 parts** |
| Synthetic share of the training set | ~83.9 % |
| Unique subjects in the training set | 486 |
| Consenting subjects across the release | 960 |
| Source actors filmed | 3,426 paid actors |
| Clip length | 10 seconds |
| Source footage | 48,190 videos, ~68.8 s mean, mostly 1080p, >25 TB raw |
| Synthesis methods | 8 (DFAE at 128 and 256 px, MM/NN, NTH, FSGAN, StyleGAN, a refinement stage, and audio voice conversion) |
| Public test (validation) set | 4,000 clips, 50 % fake, 214 subjects, disjoint from training |
| Private test set | 10,000 clips, 50 % fake; half organic internet content, not released |

**Why DFDC.** It is the only large public benchmark that ships **audio with the
video**, which a multi-modal detector needs, and its metadata names each fake's
source video, which is what makes identity-disjoint splitting possible at all.
Celeb-DF v2, the other common choice, is video-only.

**Obtain it from the distributor**, under its academic licence:
<https://ai.meta.com/datasets/dfdc/>

**Cite the dataset paper**, not this repository, when you use the data:

> B. Dolhansky, J. Bitton, B. Pflaum, J. Lu, R. Howes, M. Wang, and C. C.
> Ferrer, "The DeepFake Detection Challenge (DFDC) dataset," arXiv:2006.07397,
> 2020.

### Two numbers that are routinely confused

- **3,426** is the number of paid actors who were *filmed*. **960** is the number
  whose footage was *released*, and **486** appear in the training set. Papers
  that report "3,426 subjects" for the released data are wrong.
- The abstract says "over 100,000 clips"; Table 1 of the same paper says
  128,154 videos. The first counts deepfakes, the second counts everything.

---

## 2. What this project actually used

**18 of the 50 training parts** — `dfdc_train_part_00` through
`dfdc_train_part_17`. Not the full benchmark, and not the official test sets.

| | Videos | REAL share |
|---|---|---|
| Indexed from 18 parts | 41,334 | 14.0 % |
| Retained after preprocessing | **31,923** (77.2 %) | 13.1 % |
| Clips produced | **136,737** | ~13 % (≈ 87 % FAKE) |
| Identity groups | **5,496** | — |

Roughly 2,300 videos per part, which is consistent with 119,154 across 50.

**This is why no result here is comparable to a full-benchmark number.**
LightFakeDetect and DefakeHop++ report on complete benchmarks; the figures in
[RESULTS.md](RESULTS.md) are on a subset of a subset, and the paper says so in
the abstract rather than in a footnote.

To extend coverage, use `notebooks/14_add_parts.ipynb` — it adds parts
incrementally without reshuffling existing split assignments (see
[§6](#6-splits)).

### Class balance, and why balanced accuracy is the headline metric

The training set is about 87 % FAKE, so **a classifier that predicts FAKE on
every input scores 87 % raw accuracy** and has learned nothing. Every table in
this project leads with balanced accuracy and AUC for that reason; raw accuracy
appears only for comparability with papers that report it.

`ldf/dataset.py` applies a `WeightedRandomSampler` so training batches come out
near 50/50. The *evaluation* split keeps the natural prior, because that is what
a deployed system faces.

---

## 3. Directory layout the pipeline expects

```
$dfdc_root/
├── dfdc_train_part_00/
│   ├── metadata.json
│   ├── aaqaifqrwn.mp4
│   ├── aayrffkzxn.mp4
│   └── ...
├── dfdc_train_part_01/
│   ├── metadata.json
│   └── ...
└── ...
```

Set `dfdc_root` in `config.yaml`. Each part is roughly 10 GB, so 18 parts is
about 170 GB and all 50 around 470 GB — confirm against the distributor before
provisioning.

**Every part must contain `metadata.json`.** A part with videos but no metadata
is **silently skipped** by `01_index`, and you lose ~2,300 videos without being
told. `notebooks/08_metadata.ipynb` sweeps every part and reports which are
intact; this is gate 1 of the [runbook](RUNBOOK.md).

> Do **not** synthesise metadata for a part that is missing it. The REAL/FAKE
> labels and `original` back-references are ground truth held by the dataset
> authors; nothing in the video files recovers them, and fabricated labels pass
> silently through every downstream metric. Re-extract the part from its
> archive instead. `scripts/make_metadata.py` exists to *validate* metadata and
> to build it for **your own** footage, not to invent DFDC labels.

---

## 4. `metadata.json` schema

One file per part. Keys are filenames; three fields, one of them conditional.

```json
{
  "owxbbpjpch.mp4": {
    "label": "FAKE",
    "split": "train",
    "original": "wynotylpnm.mp4"
  },
  "vpmyeepbep.mp4": {
    "label": "REAL",
    "split": "train"
  }
}
```

| Field | Type | Present on | Meaning |
|---|---|---|---|
| `label` | `"REAL"` \| `"FAKE"` | all | ground truth |
| `split` | `"train"` | all | DFDC's own split marker; constant within the training set and **not** used by this project |
| `original` | filename | FAKE only | the REAL video this fake was derived from |

`original` is the field everything depends on. It is absent on REAL entries, and
on a FAKE it may name a video that lives in **a different part** — or in a part
you did not download.

### Identity groups

A group is one REAL video plus every FAKE derived from it:

```
group "wynotylpnm"  ->  wynotylpnm.mp4 (REAL)
                        owxbbpjpch.mp4 (FAKE)
                        htorvhbcae.mp4 (FAKE)
                        ...
```

`ldf/index.py` builds these by following `original`. A FAKE whose `original` is
not in the indexed set becomes **its own group** and is flagged `orphan=True` —
which is why there are 5,496 groups for a smaller number of retained REAL
videos. Count them with:

```python
import pandas as pd
idx = pd.read_csv("index.csv")
print(idx.groupby("orphan").size())
```

Orphans are kept, not discarded: a fake is still a fake. But an orphan group has
no REAL counterpart, so it contributes only positive examples.

**Why groups matter more than they look.** Many DFDC fakes share a background,
a room and a subject with their source. Split on individual *videos* and the
model memorises the scene, scoring well on a test set that contains the same
rooms it trained on. Split on *groups* and that route is closed.
`03_manifest` asserts zero groups span two splits, and `ldf/qc.py:check_leakage`
re-checks it independently.

---

## 5. What the pipeline writes

### `index.csv` — one row per video, written by `01_index`

| Column | Meaning |
|---|---|
| `filename` | e.g. `aaqaifqrwn.mp4` |
| `path` | absolute path to the video |
| `part` | e.g. `dfdc_train_part_00` |
| `label` | `0` = REAL, `1` = FAKE |
| `original` | source filename, empty for REAL |
| `group` | identity group key (stem of the REAL video) |
| `orphan` | `True` if `original` was not found in the indexed set |

Reads metadata only, so it takes seconds — which is the point. It catches a
wrong `dfdc_root` before you commit hours to preprocessing.

### Shards — one `.npz` per video, written by `02_preprocess`

```
$out_root/shards/dfdc_train_part_00/aaqaifqrwn.npz
```

| Key | Type / shape | Meaning |
|---|---|---|
| `frames_jpeg` | object `(K, T)` | JPEG-encoded 112×112 RGB bytes |
| `mfcc` | float16 `(K, 40, 101)` | MFCCs over a 1 s window centred on each clip |
| `voicing` | float32 `(K,)` | fraction of voiced audio frames per clip |
| `start_frame` | int32 `(K,)` | each clip's first frame in the source |
| `centre_s` | float32 `(K,)` | clip centre, seconds |
| `label` | int8 scalar | 0 = REAL, 1 = FAKE |
| `group`, `part`, `filename` | str | provenance |
| `fps` | float32 | source frame rate |
| `has_audio` | bool | whether audio extraction succeeded |
| `fingerprint` | str | SHA-256 of every shard-affecting setting |

With `clips_per_video: 4` and `clip_len: 8`, that is K = 4 clips of T = 8 frames
each, spanning 15 source frames (`frame_stride: 2`), about 0.5 s at 30 fps.

**Frames are stored as JPEG, not raw uint8.** That costs a decode at training
time and saves about an order of magnitude on disk: ~100–150 kB per shard
instead of ~1.2 MB. For the 18 parts used here that is roughly **4 GB** rather
than 40 GB; for all 50 parts, roughly 15 GB rather than 150 GB.

**`fingerprint` is not decoration.** Change `n_mfcc`, `frame_size`, `clip_len`,
`min_face_conf` or any other setting marked `[fingerprinted]` in `config.yaml`,
and `build_manifest.py` **refuses** the old shards rather than mixing
generations. If it reports zero shards right after a successful preprocessing
pass, that is the mechanism working — see
[TROUBLESHOOTING.md §3](TROUBLESHOOTING.md).

### `manifests/{train,val,test}.csv` — one row per clip, written by `03_manifest`

| Column | Meaning |
|---|---|
| `shard` | path to the `.npz` |
| `clip_index` | which of the K clips in that shard |
| `label` | 0 = REAL, 1 = FAKE |
| `group` | identity group |
| `part` | source part |
| `filename` | source video |
| `voicing` | voiced fraction for this clip |
| `has_audio` | whether this clip has usable audio |

### `failures.csv` — one row per discarded video

| Column | Meaning |
|---|---|
| `filename` | the video |
| `reason` | why it was dropped |

In the reported run, **every** discarded video carried the same reason — `no
clip retained a face`. That uniformity is itself the clue (see
[§7](#7-retention-and-selection-bias)).

---

## 6. Splits

80 / 10 / 10 by clip count, assigned **over identity groups**, deterministic
given `split_seed`.

| Split | Clips | Videos | Identity groups | Manifest SHA-256 (first 16) |
|---|---|---|---|---|
| Train | 109,328 | 25,607 | 4,382 | `794a4eaaa0231644` |
| Validation | 13,666 | 3,091 | 552 | `0e74d06cf860ac46` |
| Test | 13,743 | 3,225 | 562 | — |
| **Total** | **136,737** | **31,923** | **5,496** | |

Hashes are recorded because ablation A3 compares two training arms, and that
comparison is only valid if both saw byte-identical splits.

Groups are whole and unequal in size, so exact fractions are impossible;
assignment fills by **deficit** rather than greedily, which an earlier version
got wrong — the greedy fill overshot the small splits badly.
`tests/test_package.py` pins the resulting proportions so a regression is caught.

**Adding parts later.** `scripts/stable_split_v2.py` assigns by hash plus a
ledger, so a group's split is a property of the group, not of the order it was
indexed. Add parts 18–35 and the existing 5,496 groups keep their assignments —
which matters, because reshuffling them would invalidate every trained
checkpoint and every number in the paper.

---

## 7. Retention and selection bias

**Read this before quoting any accuracy figure from this project.**

Preprocessing retained **31,923 of 41,334 videos (77.2 %)**. The loss is close
to class-neutral — REAL 72.2 %, FAKE 78.0 %, shifting the REAL share from 14.0 %
to 13.1 % — so the evaluated class balance is not materially distorted. But
retention ranges from **39 % to 100 % across parts**, which is not what a
uniform difficulty distribution looks like.

![Retention diagnosis](../paper/figures/f10_retention.png)

A controlled retry settled what was going on:

| Condition | Videos retried | Recovered |
|---|---|---|
| Single process | 30 | **100 %** |
| Worker pool | 9,411 | **16.8 %** |

Identical thresholds, identical files, identical configuration. **The discarded
videos are not intrinsically undetectable; the pipeline loses them.**

Two consequences, both of which the paper states rather than buries:

1. **The evaluated population is the subset this pipeline succeeded on, not a
   random subset of DFDC.** That bounds how far any accuracy figure transfers to
   the full benchmark.
2. **The 16.8 % recovery rate is a property of this pipeline under
   investigation** — not of DFDC, and not of MTCNN. It should not be cited as a
   dataset or detector characteristic.

An earlier run lost 53 % to a fully diagnosed cause: CUDA contexts are not
inheritable across `fork()`, so MTCNN raised in every worker and a bare
`except` recorded each fault as an absent face. The run reported a 0 % error
rate. Fixing the start method and counting faults took retention from 47 % to
77 % and improved balanced accuracy by 13.9 points. The residual 22.8 % has the
same shape and is **the open issue in this project** — see
[TROUBLESHOOTING.md §1](TROUBLESHOOTING.md) and
`notebooks/13_retention_diagnosis.ipynb`.

Reported retention rates are, in our reading, largely absent from the
lightweight-detector literature this work compares against. We report ours.

---

## 8. What DFDC does not support

Limitations of the **data**, distinct from limitations of the method.

**No per-modality labels.** DFDC marks a video FAKE without saying whether the
video, the audio, or both were manipulated. A fake with untouched audio and a
fake with converted audio carry the same label. This is why **ablation A1 — the
audio branch's contribution — cannot be run on DFDC**, and why `voicing` is
recorded per clip: it at least lets the audio branch be evaluated on clips that
contain speech. A1 needs a dataset with per-modality annotation, such as
FakeAVCeleb.

**Eight synthesis methods, all from 2019–2020.** Generative methods have moved
on considerably. Same-domain accuracy on DFDC says little about footage from a
2026 generator, and the NTIRE 2026 challenge report documents how far detectors
still degrade under unseen manipulations.

**486 subjects in the training set.** Demographic coverage is limited, and the
dataset paper itself notes only 960 of roughly 3,500 filmed identities were
released. Nothing in this project measures per-demographic error rates, so no
fairness claim is made — and none should be inferred.

**Acted scenarios, not real calls.** Subjects were filmed for the dataset.
Lighting, framing and behaviour differ from a laptop webcam in a kitchen, which
is the deployment target this work argues for.

**Ten-second clips.** The cascade is evaluated per clip, not over a call lasting
minutes. Whether confidence gating behaves the same way over a long interaction
is untested.

---

## 9. Licence, redistribution and ethics

**Nothing in this repository redistributes DFDC.** Not the videos, not the
frames, not the shards, not the manifests. `.gitignore` excludes `data/`,
`*.npz`, `*.mp4`, `manifests/`, `index.csv` and `failures.csv` so that an
accidental `git add -A` cannot leak them.

The dataset is governed by the terms you accept at the distributor. The MIT
licence on this code grants no rights to the data.

**Ethics.** No data were collected from human subjects for this work, and no
identifiable personal information was gathered by the authors. All footage came
from DFDC, whose participants consented to the collection and release of their
likenesses under that dataset's own ethical framework. No ethics-committee
approval was required, and the manuscript states this with reasons rather than
leaving it blank.

If you collect your own challenge–response data, that changes: it becomes human
subjects research, and needs institutional review and informed consent. PITCH
(arXiv:2402.18085) describes a process worth following.

**Two deployment cautions**, carried here because they are properties of the
data as much as of the method. A system that challenges call participants has
accessibility implications — a caller who cannot comply for reasons of
disability, language or environment must not thereby be classified as an
impersonator. And at the **15.5 % false-positive rate** measured here, a
deployed system would regularly flag real family members.

---

## 10. Other datasets, and what each would add

| Dataset | Audio? | Per-modality labels? | Would enable |
|---|---|---|---|
| **DFDC** (used here) | yes | no | the current results |
| **Celeb-DF v2** | no | n/a | cross-dataset generalisation for the visual path; the standard transfer benchmark |
| **FakeAVCeleb** | yes | **yes** | **ablation A1** — the audio branch's contribution, currently unmeasurable |
| **DF-Platter / NTIRE 2026 sets** | varies | varies | robustness to manipulations unseen in training |

If you extend this work, **FakeAVCeleb is the highest-value addition**: it
removes the single data limitation that blocks a named, pre-specified ablation,
rather than adding more of what is already here.

Cross-dataset evaluation on Celeb-DF v2 is the second: nothing in this project
measures generalisation beyond DFDC, and DefakeHop++ shows how far same-domain
accuracy can overstate it — 56–62 % cross-domain AUC against competitive
same-domain numbers.

---

## Sources

- [The DeepFake Detection Challenge (DFDC) Dataset](https://arxiv.org/abs/2006.07397) — Dolhansky et al., arXiv:2006.07397
- [DFDC dataset page](https://ai.meta.com/datasets/dfdc/) — Meta AI, access and licence terms
- [ar5iv rendering of the DFDC paper](https://ar5iv.labs.arxiv.org/html/2006.07397) — the statistics in §1 are from Table 1 and §3
