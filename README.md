# VenusREM-Harness

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Academic-green)](LICENSE)
[![GitHub](https://img.shields.io/badge/github-tyang816%2FVenusREM--Harness-black)](https://github.com/tyang816/VenusREM-Harness)
![Status](https://img.shields.io/badge/dashboard-preview-orange)

A General Harness for Protein Foundation Model Fitness Prediction

**VenusREM-Harness** (`vrh` / `remharness`) is a frozen-PLM readout that recalibrates substitution scores (no fine-tuning).

- Calibrate any frozen PLM (ESM-2, SaProt, ProSST, ProteinMPNN, …).
- Score substitution mutants from FASTA, PDB, or a dataset directory.
- Select top-ranked variants in a local dashboard preview.

| Name | Description |
|------|-------------|
| **vrh** | Calibration recipe. Applies to ESM-2, SaProt, ProSST, ProteinMPNN, … CLI: `vrh` / `remharness`. |
| **VenusREM2** | vrh on the six official ProSST checkpoints (`--model venusrem2`). |

Python import: `vrh`. Default backbone: ESM-2 650M.

> [!NOTE]
> vrh scores are for ranking, not ΔΔG. Experimental validation is required
> before any wet-lab decision. The dashboard is a local preview and may change.

## News

- **2026.09** VenusREM2 reaches a ProteinGym Average Spearman of **0.556**, the highest score on the [substitution leaderboard](https://proteingym.org/benchmarks). See the [preprint](https://arxiv.org/abs/2609.34654).
- **2026.09** Local dashboard preview (`vrh dashboard`) at http://127.0.0.1:8765.
- **2026.09** Package and CLI released as `vrh` (`remharness` is the same command).
- **2026.07** VenusREM frozen on `v1.0.0`.
- **2025.07** VenusREM in [Bioinformatics](https://academic.oup.com/bioinformatics/article/41/Supplement_1/i401/8199374).
- **2025.04** Ranked 1st on the [ProteinGym](https://proteingym.org/benchmarks) substitution leaderboard.

## Installation

vrh does **not** depend on PyTorch in `pyproject.toml`. That keeps pip / uv from replacing a working CUDA wheel with the CPU build on PyPI. Bring your own `torch>=2.1` from [pytorch.org](https://pytorch.org/get-started/locally/). ESM-2 650M needs about ≥10 GB VRAM; `vrh demo` (ESM-2 8M) can run on CPU.

`pip install vrh` is CLI + dashboard (`remharness` is an alias). Other deps use lower bounds only. Backbone stacks (ProSST, S3F, CARP, ESM-3) stay opt-in.

**Existing env** (torch already installed):

```bash
pip install "vrh @ git+https://github.com/tyang816/VenusREM-Harness.git"
# or: uv pip install "vrh @ git+https://github.com/tyang816/VenusREM-Harness.git"
vrh doctor          # or: remharness doctor
```

**New env** — install a CUDA torch first, then vrh:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124   # pick your CUDA
pip install "vrh @ git+https://github.com/tyang816/VenusREM-Harness.git"
vrh demo
vrh dashboard
```

`[cli]`, `[dashboard]`, and `[all]` are aliases of that default. They do **not** pull extra backbones.

```bash
# when you actually use that model — these extras can clash with a custom torch
pip install "vrh[prosst]"    # VenusREM2 / ProSST (torch-geometric / torch-scatter / scikit-learn)
pip install "vrh[s3f]"       # S3F / S2F (Python <3.11)
pip install "vrh[carp]"
pip install "vrh[esm3]"
```

If `torch-geometric` is already in the env, use `pip install "vrh[prosst]" --no-deps` or skip the extra.

Editable: `pip install -e .` then add a backbone extra as needed.

| Extra | Use |
|-------|-----|
| (core) / `[all]` | ESM-2 scoring, `vrh` CLI, local dashboard |
| `[cli]` / `[dashboard]` / `[recommended]` | aliases of the default install |
| `[prosst]` | VenusREM2 / ProSST, including scikit-learn for structure tokens |
| `[carp]`, `[esm3]`, `[s3f]` | other backbones (`[s3f]`: Python &lt; 3.11) |
| `[dev]` | pytest / ruff |

## Quick start

### 1. Check the install, then run the demo

```bash
vrh doctor
vrh demo
```

`vrh doctor` reports torch, extras, and cache. `vrh demo` scores a bundled ProteinGym assay with ESM-2 8M.

### 2. Score mutants from the CLI or Python

```bash
# single protein
vrh --fasta prot.fasta --mutants mutants.csv
vrh --fasta prot.fasta --mutants mutants.csv --pdb prot.pdb

# SaProt / ProSST / VenusREM2: PDB is enough (sequence is read from the structure)
vrh --model saprot --pdb prot.pdb --mutants mutants.csv
vrh --model prosst-2048 --pdb prot.pdb --mutants mutants.csv

# single-site saturation (omit --mutants)
vrh --fasta prot.fasta
vrh --model saprot --pdb prot.pdb

# dataset
vrh --base_dir data/my_assay
vrh --model venusrem2 --base_dir data/proteingym_v1
```

```python
from vrh import score

df = score("prot.fasta", mutants="mutants.csv", pdb="prot.pdb")
df = score(pdb="prot.pdb", mutants="mutants.csv", model="saprot")
summary = score(base_dir="data/my_assay")
```

Outputs (default `result/`):

```
result/scores/<protein>.csv    # mutants + vrh column
result/summary_performance.csv # Spearman vs DMS_score, if present
result/run_meta.json
```

Score column: `{backbone}__vrh` (e.g. `esm2_t33_650M_UR50D__vrh`). VenusREM2 writes per-K columns plus a z-mean `VenusREM2`. Higher = more preferred by the calibrated model. Use for ranking; this is not a ΔΔG.

### 3. Open the local dashboard

```bash
vrh dashboard
```

Opens a local console at http://127.0.0.1:8765. This is a preview, not a hosted service. Included in `pip install vrh`.

## Dashboard

Local predict / select / benchmark console (preview) at http://127.0.0.1:8765.

```bash
vrh dashboard
```

Typical loop:

1. **New prediction** — FASTA, PDB, and optional MSA. Paste a UniProt / PDB id and **Fetch**, or upload files. **Demo** loads the bundled 2L6Q assay.
2. **Review** — ranked table, 3D structure, and per-residue evidence. Tick variants and export a CSV shortlist.
3. **Benchmarks** — ProteinGym paired raw vs +vrh (MutHub / ViroHub when those tables are present). Filter by metric, property, and input type.

<p align="center"><img src="img/predict.png" alt="New prediction: inputs on the left, model families on the right" width="100%"></p>

**New prediction.** Sequence / structure / MSA on the left; model family on the right. The checklist ticks FASTA, PDB, and MSA once a file is uploaded or an id is fetched.

<p align="center"><img src="img/review.png" alt="Review: ranked mutants, structure, and residue evidence" width="100%"></p>

**Review.** Ranked candidates next to a PyMOL-style viewer. Crystal PDBs have no pLDDT (B-factor is a temperature factor); fetch an AFDB model to color by confidence.

<p align="center"><img src="img/benchmark.png" alt="Benchmarks: ProteinGym raw vs +vrh leaderboard" width="100%"></p>

**Benchmarks.** Same-backbone raw vs +vrh bars. Scores rank variants; they are not ΔΔG.

CLI scoring still writes `result/scores/`. Dashboard sessions keep working files under `~/.cache/vrh/dashboard`. Extra backbones still need their extras (`[prosst]`, `[s3f]`, …).

## Data

**Single protein.** Mutants CSV needs a `mutant` column (`A42G`; multi-site `A42G:L10M`). Optional `DMS_score` is only for Spearman. SaProt / ProSST / VenusREM2 can take `--pdb` without `--fasta`.

**Dataset** (`--base_dir`):

```
data/my_assay/
  substitutions/         # mutant CSV
  aa_seq/                # optional if pdbs/ is present
  pdbs/
  aa_seq_aln_a2m_af2cf/  # MSA (optional)
  struc_seq/             # optional; built from pdbs/ if missing, then reused
```

**Downloads.** Hugging Face data stay at [`tyang816/VenusREM2`](https://huggingface.co/datasets/tyang816/VenusREM2) (not this Git repo). Private repos: `HF_TOKEN` or `hf auth login`. Weights: `~/.cache/vrh/weights` or `$VRH_CACHE`.

```bash
vrh download                 # ProteinGym → data/proteingym_v1
vrh download VenusMutHub
vrh download VenusViroHub
vrh download benchmark-all
vrh download example
vrh download esm2
vrh download venusrem2
vrh download model-all
```

**Structures.** RSA from any PDB. pLDDT uses the B-factor on predicted models only (AlphaFold / ColabFold / ESMFold).

**Combinatorial libraries.** Double/triple mutants need an explicit site list. Libraries larger than `--max_mutants` (default 1e6) are refused.

```bash
vrh --fasta prot.fasta --pdb prot.pdb \
    --mutant_sites 1,2,3 --positions 10,11,12,13,14
```

## Method

Default recipe (all terms on when the files exist):

1. **MSA fusion** — mix column frequencies into the logits. α is **dynamic** (entropy-adaptive per protein; `--alpha entropy`). No MSA → α = 0. Compute fail → α = 0.8, β = 0.2. `--alpha 0.8` is the fixed-blend ablation.
2. **CCD** — z-score AA background on raw logits, gated by `bg_scale = max(0, bg_consistency)`; β = 1 − α.
3. **RSA** — down-weight solvent-exposed positions (stability-like assays). `--task_type surface` reverses the sign (binding / surface phenotypes).
4. **pLDDT** — down-weight low-confidence predicted structure. Skipped on experimental PDBs.

Scoring mode: `calibrated_margin`. Formula: [`docs/scoring_formula.md`](docs/scoring_formula.md). Forwards (`wt` / `mask` / `tf`): [`docs/models.md`](docs/models.md).

Raw PLM baseline (no vrh extras):

```bash
vrh --fasta prot.fasta --mutants m.csv --alpha 0 --scoring_mode log_odds \
    --no_rsa_decay --no_plddt_decay --background_weight 0
```

### Reusing intermediates

Raw logits and structure-token FASTAs were already reusable. The subgraph cache in this section is new. A second run uses them to skip work the first run already did.

**Raw logits** (`--logits_cache_dir`, `--write_logits_cache`, `--reuse_logits_cache`, `--logits_cache_stage`). The default stage is `raw`: the file is the backbone forward, before MSA fusion and CCD. A later run with the same model, stage, and `--logits_cache_tag` loads that tensor and applies a different head without another GPU forward. `--cache_miss_policy error` refuses to recompute when a file is missing.

```bash
# 1. Raw backbone once (no VRH). Writes per-protein logits.
vrh --model prosst-2048 --base_dir data/proteingym_v1 \
    --alpha 0 --scoring_mode log_odds --background_weight 0 \
    --no_rsa_decay --no_plddt_decay \
    --logits_cache_dir cache/prosst2048 --write_logits_cache \
    --logits_cache_stage raw \
    --out_scores_dir result/prosst2048_raw

# 2. Full VRH recipe. The GPU forward is skipped on cache hit.
vrh --model prosst-2048 --base_dir data/proteingym_v1 \
    --logits_cache_dir cache/prosst2048 --reuse_logits_cache \
    --logits_cache_stage raw \
    --out_scores_dir result/prosst2048_vrh
```

The same pair works for any backbone. ESM-2, with an explicit tag so two checkpoints cannot share a file:

```bash
CACHE="--logits_cache_dir cache/esm2 --logits_cache_tag esm2_v1 --logits_cache_stage raw"
vrh --base_dir data/my_assay $CACHE --write_logits_cache --out_scores_dir result/raw --alpha 0
vrh --base_dir data/my_assay $CACHE --reuse_logits_cache --out_scores_dir result/vrh
```

**Structure tokens** (`--struc_seq_dir`). ProSST does not read a raw PDB at score time. If `struc_seq/` (or the directory you pass) already has `<K>/<protein>.fasta`, that file is used and the token build is skipped. Tokens built because the directory was missing are copied back into it, so the next run reuses them. A single-protein run keeps them under `<out>/_inputs/struc_seq` unless you pass `--struc_seq_dir`.

**Subgraph cache** (`--subgraph_cache_dir`, or `VRH_SUBGRAPH_CACHE_DIR`) is new. The token pipeline is: subgraphs from the PDB, one shared autoencoder (`AE.pt`), then a per-K KMeans (`{K}.joblib`). Subgraphs and the autoencoder do not depend on K. One build emits every requested K (VenusREM2's six codebooks) from a single subgraph pass and a single autoencoder forward. Point a later K at the same cache and the subgraph step is skipped; that K still runs the autoencoder and its own KMeans. The cache can be large.

```bash
vrh --model prosst-2048 --base_dir data/proteingym_v1 \
    --subgraph_cache_dir cache/prosst_subgraphs \
    --struc_build_workers 16
vrh --model prosst-4096 --base_dir data/proteingym_v1 \
    --subgraph_cache_dir cache/prosst_subgraphs \
    --struc_seq_dir data/proteingym_v1/struc_seq
```

**CPU scoring** (`--score_workers` / `VRH_SCORE_WORKERS`, `--no_cuda` / `VRH_NO_CUDA`). After logits are cached, the with-VRH pass does not run the backbone. For each assay it loads the raw logits, mixes in the MSA count matrix, and applies CCD plus RSA/pLDDT decay. That work is CPU-only and independent across the 217 ProteinGym assays. `--score_workers` (default `min(cpu_count, 16)`; `0` or `1` = sequential) spreads it over processes. A VenusREM2 run gives each worker every requested K for its protein, so the K-independent MSA count matrix (20 amino acids) is built or loaded once and reused. With cached logits, with-VRH scoring and the offline z-mean re-ensemble are GPU-free and scale near-linearly across CPU cores, bounded by the single heaviest assay and by disk I/O.

`--no_cuda` (or `VRH_NO_CUDA=1`) never initializes a CUDA context: the CLI clears `CUDA_VISIBLE_DEVICES` before importing torch, weights stay on CPU (`device=cpu`, logits `map_location=cpu`), and the process does not call `torch.cuda.manual_seed_all`. Because the parent has no CUDA context, `--score_workers` forks across assays even on a machine that has a GPU. If a backbone forward is still required, it runs on CPU (slower) instead of failing. Seeding CUDA, which the default run does when a GPU is present, forces `spawn` instead of `fork`; `--no_cuda` is what keeps the fork path.

Recommended two-stage pipeline on one GPU box:

```bash
# Stage 1 — GPU. Write raw backbone logits once.
vrh --model venusrem2 --base_dir data/proteingym_v1 \
    --alpha 0 --scoring_mode log_odds --background_weight 0 \
    --no_rsa_decay --no_plddt_decay \
    --logits_cache_dir cache/venusrem2 --write_logits_cache \
    --logits_cache_stage raw \
    --out_scores_dir result/venusrem2_raw

# Stage 2 — CPU, same machine. No CUDA context, so workers fork.
vrh --model venusrem2 --base_dir data/proteingym_v1 \
    --logits_cache_dir cache/venusrem2 --reuse_logits_cache \
    --no_cuda --score_workers 16 \
    --out_scores_dir result/venusrem2_vrh
```

Parallel and sequential runs write the same score files. If logits still have to be computed, scoring stays in this process (GPU by default, CPU with `--no_cuda`). If CUDA is already initialized, CPU reuse uses `spawn` instead of `fork` (the structure-token build always spawns, for the same CUDA-context reason). Experimental DMS scores also request a raw-backbone column; cache that tensor too, or pass `--no_print_compare_spearman`, or the run stays in-process.

Offline re-ensembling does not need a GPU or another `vrh` run. Stage 2 already writes each ProSST K column and the z-mean `VenusREM2` column. A later script in the style of `recompute_ensemble.py` only reads those score CSVs and re-averages the per-model columns.

## Models

`vrh --list-models` lists backbones. ESM-2 650M is ~2.5 GB on first download.

`--scoring_strategy`: `wt` (default), `mask`, or `tf` (ProteinMPNN). ProSST / VenusREM2 are wt only.

| `--model` | Backbone | Requirements |
|-----------|----------|--------------|
| `venusrem2` | official ProSST ensemble (K=20/128/512/1024/2048/4096) | `struc_seq/` + `[prosst]` |
| `venusrem` | VenusREM v1: ProSST-2048 + fixed α=0.8 + log_odds | `struc_seq/` + `[prosst]` |
| `prosst`, `prosst-20`, `prosst-128`, `prosst-512`, `prosst-1024`, `prosst-2048`, `prosst-4096` | single ProSST-K (aliases: `prosst_k4096`, …) | `struc_seq/` + `[prosst]` |
| `esm2` | ESM-2 650M (default). Also `esm2-8m`, `esm2-35m`, `esm2-150m`, `esm2-3b` | FASTA |
| `esm1b`, `esm1v` | ESM-1b; ESM-1v 5-seed | FASTA |
| `saprot`, `saprot-35m-af2`, `saprot-650m-pdb` | SaProt AF2 650M / 35M / PDB 650M | PDB (Foldseek on first use) |
| `carp`, `carp-600k`, `carp-38m`, `carp-76m` | CARP-640M (default) and smaller Zenodo checkpoints | FASTA + `[carp]` |
| `esm3`, `esmc`, `esmc-600m` | ESM3 small / ESM-C 300M / 600M | FASTA + `[esm3]` |
| `protssn`, `protssn-ensemble` | ProtSSN 9-model ensemble. Singles: `protssn-k20-h512` (k=10/20/30 × h=512/768/1280) | PDB |
| `s3f` | S3F | PDB + `[s3f]` |
| `esm_if`, `esmif`, `mifst` | ESM-IF1; MIF-ST | PDB (`[carp]` for MIF-ST) |
| `protein_mpnn`, `proteinmpnn-020` | ProteinMPNN `v_48_020` (tf). Also `proteinmpnn-002` / `010` / `030` and `proteinmpnn-soluble-*` | PDB |
| `progen2`, `progen2-s`, `progen2-m`, `progen2-b`, `progen2-xl` | ProGen2 (default L) | FASTA |
| `progen3`, `progen3-112m`, `progen3-219m`, `progen3-339m`, `progen3-762m`, `progen3-3b` | ProGen3 (default 1B) | FASTA |
| `rita`, `rita-s`, `rita-m`, `rita-l` | RITA (default XL) | FASTA |
| `auto` | any Hugging Face masked LM | `--model_id` |

ProSST scores structure tokens, not a raw PDB. Missing tokens are built from `pdbs/` on CPU (`--struc_build_workers`, default `min(cpu_count, 16)`; `VRH_STRUC_BUILD_WORKERS=1` or `--struc_build_workers 1` is the sequential build). Parallel and sequential builds write the same tokens. With cached logits, `--score_workers` (default `min(cpu_count, 16)`; `VRH_SCORE_WORKERS=0` or `1` is the sequential scoring loop) runs the with-VRH head across assays on CPU. Inverse-folding and causal LMs cannot use `--scoring_strategy masked-marginals`.

| Flag | Default |
|------|---------|
| `--model` | `esm2` |
| `--scoring_strategy` | `wt-marginals` (`masked-marginals` on MASK=yes models) |
| `--alpha` | `entropy` (dynamic α, per protein) |
| `--background_weight` | `one_minus_alpha` (β = 1 − α) |
| `--scoring_mode` | `calibrated_margin` |
| `--calibrate_on_raw` | on (CCD on raw logits; coherence gate on) |
| `--rsa_decay_mode` / `--plddt_decay_mode` | `above_mean` |
| `--task_type` | `default` |
| `--out_scores_dir` | `result` |
| `--struc_build_workers` | `min(cpu_count, 16)` (`1` = sequential; env `VRH_STRUC_BUILD_WORKERS`) |
| `--score_workers` | `min(cpu_count, 16)` (`0` or `1` = sequential; env `VRH_SCORE_WORKERS`) |
| `--no_cuda` | off (env `VRH_NO_CUDA=1` forces CPU and skips CUDA init) |
| `--subgraph_cache_dir` | unset (env `VRH_SUBGRAPH_CACHE_DIR`) |
| `--logits_cache_stage` | `raw` |
| `--no_auto_download` | off (download if missing) |

`--disable_adaptive_ccd` turns the coherence gate off (`bg_scale = 1`). `--no_rsa_decay` / `--no_plddt_decay` drop those terms. ProteinGym ablation stages:

```bash
# raw
vrh --alpha 0 --scoring_mode log_odds --background_weight 0 --no_rsa_decay --no_plddt_decay
# + MSA (dynamic α)
vrh --alpha entropy --scoring_mode log_odds --background_weight 0 --no_rsa_decay --no_plddt_decay
# + MSA + gated CCD
vrh --no_rsa_decay --no_plddt_decay
# full vrh (package default)
vrh
```

Offline: `--no_auto_download`. All flags: `vrh --help`.

## ProteinGym (217 proteins)

Default: dynamic α, β = 1 − α, `calibrated_margin`. `--alpha 0.8` is a fixed-blend ablation.

### VenusREM2 (ProSST ensemble)

| Variant | Scoring | Alpha | RSA | pLDDT | Mean Spearman |
|---------|---------|-------|-----|-------|---------------|
| Raw backbone | log_odds | — | - | - | 0.524 |
| + MSA | log_odds | dynamic | - | - | 0.542 |
| + MSA + CCD | calibrated_margin | dynamic | - | - | 0.550 |
| + MSA + CCD + RSA | calibrated_margin | dynamic | above_mean | - | 0.554 |
| **Full vrh** | calibrated_margin | dynamic | above_mean | above_mean | **0.556** |

### vrh on ESM-2 (650M, wt-marginals)

| Variant | Scoring | Alpha | RSA | pLDDT | Mean Spearman |
|---------|---------|-------|-----|-------|---------------|
| Raw backbone | log_odds | — | - | - | 0.418 |
| + MSA | log_odds | dynamic | - | - | 0.429 |
| + MSA + CCD | calibrated_margin | dynamic | - | - | 0.440 |
| + MSA + CCD + RSA | calibrated_margin | dynamic | above_mean | - | 0.465 |
| **Full vrh** | calibrated_margin | dynamic | above_mean | above_mean | **0.468** |

### vrh on SaProt (AF-650M, wt-marginals)

| Variant | Scoring | Alpha | RSA | pLDDT | Mean Spearman |
|---------|---------|-------|-----|-------|---------------|
| Raw backbone | log_odds | — | - | - | 0.424 |
| + MSA | log_odds | dynamic | - | - | 0.427 |
| + MSA + CCD | calibrated_margin | dynamic | - | - | 0.433 |
| + MSA + CCD + RSA | calibrated_margin | dynamic | above_mean | - | 0.452 |
| **Full vrh** | calibrated_margin | dynamic | above_mean | above_mean | **0.454** |

### vrh on ESM-1v (5-seed, wt-marginals)

| Variant | Scoring | Alpha | RSA | pLDDT | Mean Spearman |
|---------|---------|-------|-----|-------|---------------|
| Raw backbone | log_odds | — | - | - | 0.410 |
| + MSA | log_odds | dynamic | - | - | 0.419 |
| + MSA + CCD | calibrated_margin | dynamic | - | - | 0.433 |
| + MSA + CCD + RSA | calibrated_margin | dynamic | above_mean | - | 0.455 |
| **Full vrh** | calibrated_margin | dynamic | above_mean | above_mean | **0.457** |

## VenusREM

VenusREM is frozen on **`v1.0.0`**. Closest command here:

```bash
vrh --model prosst-2048 --base_dir data/proteingym_v1 \
    --alpha 0.8 --scoring_mode log_odds
```

## Development

```bash
pip install -e ".[dev]"
pip install -e ".[prosst,dev]"    # if you also test VenusREM2
pytest test/ -v
```

Dashboard tests live in `test/test_dashboard.py` and `test/test_dashboard_flows.py`.

**Publish to PyPI.** First upload creates the `vrh` project. Preferred: [Trusted Publisher](https://docs.pypi.org/trusted-publishers/) so no API token sits in the repo.

1. On [pypi.org](https://pypi.org) → Publishing → add a pending publisher: project `vrh`, owner `tyang816`, repo `VenusREM-Harness`, workflow `publish-pypi.yml`, environment `pypi`.
2. In GitHub: Settings → Environments → create `pypi`.
3. Bump `version` in `pyproject.toml` and `vrh/__init__.py` together, then tag:

```bash
git tag v0.1.0
git push origin v0.1.0
```

The tag workflow builds the wheel and uploads it. After that, anyone can `pip install vrh`. A TestPyPI dry run: `python -m build && twine upload --repository testpypi dist/*`.

## Citation

VenusREM2:

```bibtex
@article{tan2026venusrem2,
    title={A General Harness for Protein Foundation Model Fitness Prediction},
    author={Tan, Yang and Tian, Qijia and Sun, Gangyu and Zhong, Bozitao and Li, Mingchen and Yu, Yuanxi and Dong, Nanqing and Hong, Liang},
    year={2026},
    eprint={2609.34654},
    archivePrefix={arXiv},
    primaryClass={cs.AI},
    url={https://arxiv.org/abs/2609.34654},
}
```

VenusREM:

```bibtex
@article{tan2025venusrem,
    author = {Tan, Yang and Wang, Ruilin and Wu, Banghao and Hong, Liang and Zhou, Bingxin},
    title = {From high-throughput evaluation to wet-lab studies: advancing mutation effect prediction with a retrieval-enhanced model},
    journal = {Bioinformatics},
    volume = {41},
    number = {Supplement_1},
    pages = {i401-i409},
    year = {2025},
    month = {07},
    doi = {10.1093/bioinformatics/btaf189},
    url = {https://doi.org/10.1093/bioinformatics/btaf189},
}
```

Related: [VenusFactory2](https://github.com/ai4protein/VenusFactory2), [web server](https://venusfactory.bio/), [technical report](https://arxiv.org/abs/2603.27303).

## License

Academic, non-profit, and government research: free under the [VenusREM2 Academic License](LICENSE). Commercial or fee-for-service use needs a separate license — contact [tanyang.august@sjtu.edu.cn](mailto:tanyang.august@sjtu.edu.cn).

Computational scores are for ranking only and are not a substitute for wet-lab validation. Experimental confirmation is required before any laboratory or clinical use.
