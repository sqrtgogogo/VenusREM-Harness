"""CPU score workers: policy, scheduling, and byte-identical assay scores."""

from __future__ import annotations

import os
from argparse import Namespace
from pathlib import Path

import pytest
import torch

import vrh.scoring.assay_score as assay_score
from vrh.config import create_parser, postprocess_args
from vrh.naming import fill_model_out_names
from vrh.scoring.alignment_enhancer import (
    load_alignment_count_matrix,
    process_count_cache_builds,
    use_process_count_cache,
)
from vrh.scoring.assay_score import parallel_score_decision
from vrh.scoring.score_protein import build_logits_cache_path
from vrh.scoring.score_workers import (
    iter_score_map,
    pin_score_worker_threads,
    resolve_score_start_method,
    resolve_score_workers,
)

MODEL_IDS = ["AI4Protein/ProSST-20", "AI4Protein/ProSST-128"]
AA = "ACDEFGHIKLMNPQRSTVWY"


class _StubTokenizer:
    pad_token_id = 0
    vocab_size = 21

    def get_vocab(self):
        vocab = {aa: i + 1 for i, aa in enumerate(AA)}
        vocab["<pad>"] = 0
        return vocab


STUB = _StubTokenizer()


class _Adapter:
    spec = type("Spec", (), {"extras": "", "name": "esm2"})()

    def __init__(self, state):
        self.state = state

    @classmethod
    def load(cls, model_id=None, device="cpu", cache_dir=None, args=None, logger=None):
        from vrh.backbone import BaselineState

        return cls(
            BaselineState(
                model=None,
                tokenizer=STUB,
                model_max_residue_len=None,
                baseline_type="esm2",
            )
        )

    def create_forward_fn(self, *args, **kwargs):
        return None

    def create_native_scorer_fn(self, *args, **kwargs):
        return None


def _fake_get_model(key):
    return _Adapter


def _fake_load_tokenizer(model_name, args, logger, adapter_cls):
    return STUB


@pytest.fixture(autouse=True)
def _clear_score_env(monkeypatch):
    monkeypatch.delenv("VRH_SCORE_WORKERS", raising=False)
    monkeypatch.delenv("VRH_NO_CUDA", raising=False)


def test_default_workers_follow_cpu_count_and_cap(monkeypatch):
    monkeypatch.setattr("vrh.scoring.score_workers.os.cpu_count", lambda: 32)
    assert resolve_score_workers() == 16
    monkeypatch.setattr("vrh.scoring.score_workers.os.cpu_count", lambda: 4)
    assert resolve_score_workers() == 4
    monkeypatch.setattr("vrh.scoring.score_workers.os.cpu_count", lambda: None)
    assert resolve_score_workers() == 1


def test_env_and_explicit_workers(monkeypatch):
    monkeypatch.setenv("VRH_SCORE_WORKERS", "3")
    assert resolve_score_workers() == 3
    assert resolve_score_workers(1) == 1
    assert resolve_score_workers(0) == 0
    assert resolve_score_workers(8) == 8
    with pytest.raises(ValueError, match="sequential"):
        resolve_score_workers(-1)
    with pytest.raises(ValueError, match="integer"):
        resolve_score_workers("nope")


def test_start_method_forks_only_for_cpu_reuse():
    assert resolve_score_start_method(needs_gpu_forward=False, cuda_initialized=False) == "fork"
    assert resolve_score_start_method(needs_gpu_forward=False, cuda_initialized=True) == "spawn"
    assert resolve_score_start_method(needs_gpu_forward=True, cuda_initialized=False) == "sequential"
    assert resolve_score_start_method(needs_gpu_forward=True, cuda_initialized=True) == "sequential"


def test_zero_workers_and_gpu_forward_stay_sequential(tmp_path):
    args = Namespace(
        score_workers=0,
        model_name=["AI4Protein/ProSST-2048"],
        model_out_name=None,
        precomputed_logits_dir=None,
        logits_cache_dir=None,
        backbone_mode="plain_mlm",
        baseline_type="esm2",
    )
    run, method, workers, reason = parallel_score_decision(args, ["a", "b"])
    assert (run, method, workers, reason) == (False, "sequential", 0, "workers<=1")

    args.score_workers = 4
    run, method, workers, reason = parallel_score_decision(args, ["only"])
    assert run is False and reason == "single-assay"

    args.reuse_logits_cache = False
    args.cache_miss_policy = "forward"
    args.no_print_compare_spearman = True
    args.write_logits_cache = False
    args.out_scores_dir = str(tmp_path / "out")
    args.mutant_dir = str(tmp_path / "substitutions")
    os.makedirs(args.mutant_dir, exist_ok=True)
    (tmp_path / "substitutions" / "a.csv").write_text("mutant,DMS_score\nA1G,0.1\nC2D,0.2\n", encoding="utf-8")
    (tmp_path / "substitutions" / "b.csv").write_text("mutant,DMS_score\nA1G,0.1\nC2D,0.4\n", encoding="utf-8")
    run, _method, _workers, reason = parallel_score_decision(args, ["a", "b"])
    assert run is False and reason == "gpu-forward"


def test_no_cuda_seed_does_not_touch_cuda(monkeypatch):
    calls = []

    class _Cudnn:
        deterministic = False
        benchmark = False

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: calls.append(seed))
    monkeypatch.setattr(torch.backends, "cudnn", _Cudnn())
    from vrh.scoring.run_utils import set_deterministic_inference

    set_deterministic_inference(7, cuda=False)
    assert calls == []
    set_deterministic_inference(7, cuda=True)
    # torch.manual_seed seeds CUDA, then the cuda=True path seeds it again.
    assert calls == [7, 7]


def test_cli_hides_cuda_before_importing_torch():
    import subprocess
    import sys

    script = """
import os, sys, types
os.environ.pop("CUDA_VISIBLE_DEVICES", None)
assert "torch" not in sys.modules
seen = {}

def run_score(argv):
    seen["visible"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    seen["torch"] = "torch" in sys.modules
    raise SystemExit(0)

fake = types.ModuleType("vrh.cli_run")
fake.run_score = run_score
sys.modules["vrh.cli_run"] = fake
from vrh.cli import main
try:
    main(["--model", "esm2", "--fasta", "x.fasta", "--no_cuda"])
except SystemExit:
    pass
assert seen.get("visible") == "", seen
assert seen.get("torch") is False
import torch
assert torch.cuda.is_initialized() is False
"""
    subprocess.check_call([sys.executable, "-c", script])


def test_pin_blas_threads_sets_env(monkeypatch):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.delenv(name, raising=False)
    pin_score_worker_threads()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        assert os.environ[name] == "1"


def test_iter_score_map_is_ordered_and_chunked(monkeypatch):
    import multiprocessing

    captured = {}

    class _Pool:
        def __init__(self, processes, initializer=None):
            captured["processes"] = processes
            captured["initializer"] = initializer

        def imap(self, func, data, chunksize=None):
            captured["chunksize"] = chunksize
            return map(func, list(data))

        def close(self):
            return None

        def join(self):
            return None

    class _Ctx:
        def __init__(self, method):
            captured["method"] = method

        def Pool(self, processes, initializer=None):
            return _Pool(processes, initializer)

    monkeypatch.setattr(multiprocessing, "get_context", lambda method: _Ctx(method))
    values = list(range(6))
    assert list(iter_score_map(lambda item: item * 2, values, 1, "fork")) == [i * 2 for i in values]
    assert "chunksize" not in captured
    assert list(iter_score_map(lambda item: item, values, 3, "fork")) == values
    assert captured["method"] == "fork"
    assert captured["processes"] == 3
    assert captured["chunksize"] == 1
    assert captured["initializer"] is not None


def test_process_count_cache_builds_once(tmp_path):
    msa = tmp_path / "prot.a2m"
    msa.write_text(">prot/1-4\nACDE\n>h1/1-4\nAGDE\n", encoding="utf-8")
    use_process_count_cache(True)
    try:
        first = load_alignment_count_matrix(str(msa), STUB)
        second = load_alignment_count_matrix(str(msa), STUB)
        assert process_count_cache_builds() == 1
        assert torch.equal(first[0], second[0])
        assert first[1:] == second[1:]
    finally:
        use_process_count_cache(False)


def _aa3(aa: str) -> str:
    return {
        "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
        "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
        "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
        "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
    }[aa]


def _write_pdb(path: Path, sequence: str) -> None:
    lines = ["REMARK ALPHAFOLD pLDDT model\n"]
    serial = 1
    for index, aa in enumerate(sequence, start=1):
        bfactor = 40.0 + (index % 7) * 8.0
        x = index * 3.8
        name = _aa3(aa)
        for atom, dx in (("N", 0.0), ("CA", 0.5), ("C", 1.0), ("O", 1.2)):
            lines.append(
                f"ATOM  {serial:5d}  {atom:<3}{name:>4} A{index:4d}    "
                f"{x + dx:8.3f}{0.2:8.3f}{0.1:8.3f}{1.00:6.2f}{bfactor:6.2f}           {atom[0]:>2}\n"
            )
            serial += 1
    path.write_text("".join(lines), encoding="utf-8")


def _write_assay(root: Path, name: str, sequence: str, mutants: list[tuple[str, float]]) -> None:
    (root / "aa_seq").mkdir(parents=True, exist_ok=True)
    (root / "substitutions").mkdir(parents=True, exist_ok=True)
    (root / "aa_seq_aln_a2m").mkdir(parents=True, exist_ok=True)
    (root / "pdbs").mkdir(parents=True, exist_ok=True)
    (root / "aa_seq" / f"{name}.fasta").write_text(f">{name}\n{sequence}\n", encoding="utf-8")
    rows = ["mutant,DMS_score"]
    rows.extend(f"{mutant},{score}" for mutant, score in mutants)
    (root / "substitutions" / f"{name}.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    # Vary a few columns so the count matrix is not a one-hot of the query.
    alt = list(sequence)
    alt[1] = "A" if sequence[1] != "A" else "G"
    alt[-1] = "G" if sequence[-1] != "G" else "A"
    span = f"1-{len(sequence)}"
    msa = (
        f">{name}/{span}\n{sequence}\n"
        f">h1/{span}\n{''.join(alt)}\n"
        f">h2/{span}\n{sequence}\n"
    )
    (root / "aa_seq_aln_a2m" / f"{name}.a2m").write_text(msa, encoding="utf-8")
    _write_pdb(root / "pdbs" / f"{name}.pdb", sequence)


def _install_stubs(monkeypatch):
    real = __import__("vrh.models.resolve", fromlist=["apply_model_defaults"]).apply_model_defaults

    def wrapped(args, model_name, cache_dir=None, logger=None):
        real(args, model_name, cache_dir=cache_dir, logger=logger)
        args.model_name = list(MODEL_IDS)
        args.model_out_name = None
        args.backbone_mode = "plain_mlm"
        fill_model_out_names(args, model_name)
        return args.cache_dir

    monkeypatch.setattr("vrh.cli_run.apply_model_defaults", wrapped)
    monkeypatch.setattr("vrh.cli_run.get_model", _fake_get_model)
    monkeypatch.setattr("vrh.scoring.assay_score.load_tokenizer", _fake_load_tokenizer)


def _scoring_args(root: Path, cache: Path, out: Path, workers: str):
    argv = [
        "--model", "esm2",
        "--base_dir", str(root),
        "--logits_cache_dir", str(cache),
        "--reuse_logits_cache",
        "--logits_cache_stage", "raw",
        "--cache_miss_policy", "error",
        "--out_scores_dir", str(out),
        "--score_workers", workers,
        "--no_color",
        "--disable_tqdm",
        "--no_auto_download",
    ]
    args = postprocess_args(create_parser().parse_args(argv))
    from vrh.models.resolve import apply_model_defaults

    apply_model_defaults(args, "esm2")
    args.model_name = list(MODEL_IDS)
    args.model_out_name = None
    args.backbone_mode = "plain_mlm"
    fill_model_out_names(args, "esm2")
    return args


def _write_logits(args, name: str, sequence: str, model_name: str, seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(len(sequence), STUB.vocab_size, generator=generator)
    for variant in ("raw_backbone", "venusrem2_main"):
        path = build_logits_cache_path(args, name, model_name, variant)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {"sequence": sequence, "logits": logits, "cache_stage": "raw"},
            path,
        )


def _score_bytes(out: Path) -> dict[str, bytes]:
    files = {}
    scores = out / "scores"
    for path in sorted(scores.glob("*.csv")):
        files[str(path.relative_to(out))] = path.read_bytes()
    summary = out / "summary_performance.csv"
    if summary.is_file():
        files[summary.name] = summary.read_bytes()
    return files


def test_parallel_scores_match_sequential(tmp_path, monkeypatch):
    """Two assays, two ProSST Ks, cached logits: workers>1 matches workers=1 byte for byte."""
    torch.set_num_threads(os.cpu_count() or 1)
    root = tmp_path / "assay"
    short = "ACDEFGHIK"
    long = AA + AA
    _write_assay(
        root,
        "short",
        short,
        [("A1G", 0.2), ("C2D", -0.4), ("F5K", 0.7), ("K9A", 0.1)],
    )
    _write_assay(
        root,
        "long",
        long,
        [("A1C", 0.3), ("D3E", -0.8), ("M11R", 0.5), ("Y20A", 1.1), ("A21G", -0.2), ("W39G", 0.4)],
    )
    cache = tmp_path / "logits"
    serial_out = tmp_path / "serial"
    parallel_out = tmp_path / "parallel"
    serial_args = _scoring_args(root, cache, serial_out, "1")
    seed = 100
    for model_name in MODEL_IDS:
        for protein, sequence in (("short", short), ("long", long)):
            _write_logits(serial_args, protein, sequence, model_name, seed)
            seed += 1

    _install_stubs(monkeypatch)
    from vrh.cli_run import run_score

    run_score([
        "--model", "esm2",
        "--base_dir", str(root),
        "--logits_cache_dir", str(cache),
        "--reuse_logits_cache",
        "--logits_cache_stage", "raw",
        "--cache_miss_policy", "error",
        "--out_scores_dir", str(serial_out),
        "--score_workers", "1",
        "--no_color",
        "--disable_tqdm",
        "--no_auto_download",
    ])
    assert assay_score.LAST_SCORE_WORKER_STATS["parallel"] is False

    run_score([
        "--model", "esm2",
        "--base_dir", str(root),
        "--logits_cache_dir", str(cache),
        "--reuse_logits_cache",
        "--logits_cache_stage", "raw",
        "--cache_miss_policy", "error",
        "--out_scores_dir", str(parallel_out),
        "--score_workers", "2",
        "--no_color",
        "--disable_tqdm",
        "--no_auto_download",
    ])
    stats = assay_score.LAST_SCORE_WORKER_STATS
    assert stats["parallel"] is True
    assert stats["workers"] == 2
    assert stats["method"] in {"fork", "spawn"}
    assert [row["protein"] for row in stats["assays"]] == ["long", "short"]
    assert [row["count_matrix_builds"] for row in stats["assays"]] == [1, 1]

    serial_files = _score_bytes(serial_out)
    parallel_files = _score_bytes(parallel_out)
    assert serial_files.keys() == parallel_files.keys()
    assert serial_files
    for name in serial_files:
        assert parallel_files[name] == serial_files[name], name

    # A GPU box initializes CUDA in set_deterministic_inference unless --no_cuda.
    # That context would force spawn. --no_cuda must keep it uninitialized and fork.
    cuda_state = {"initialized": False, "seed_calls": 0}

    def _available():
        return True

    def _initialized():
        return cuda_state["initialized"]

    def _manual_seed_all(_seed):
        cuda_state["initialized"] = True
        cuda_state["seed_calls"] += 1

    import importlib

    score_protein_mod = importlib.import_module("vrh.scoring.score_protein")
    monkeypatch.setattr(torch.cuda, "is_available", _available)
    monkeypatch.setattr(torch.cuda, "is_initialized", _initialized)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", _manual_seed_all)
    monkeypatch.setattr("vrh.cli_run.device", "cuda")
    monkeypatch.setattr(score_protein_mod, "device", "cuda")

    no_cuda_out = tmp_path / "no_cuda"
    run_score([
        "--model", "esm2",
        "--base_dir", str(root),
        "--logits_cache_dir", str(cache),
        "--reuse_logits_cache",
        "--logits_cache_stage", "raw",
        "--cache_miss_policy", "error",
        "--out_scores_dir", str(no_cuda_out),
        "--no_cuda",
        "--score_workers", "2",
        "--no_color",
        "--disable_tqdm",
        "--no_auto_download",
    ])
    stats = assay_score.LAST_SCORE_WORKER_STATS
    assert cuda_state["initialized"] is False
    assert cuda_state["seed_calls"] == 0
    assert torch.cuda.is_initialized() is False
    assert stats["parallel"] is True
    assert stats["workers"] == 2
    assert stats["method"] == "fork"
    assert [row["count_matrix_builds"] for row in stats["assays"]] == [1, 1]
    import vrh.cli_run as cli_run

    assert cli_run.device == "cpu"
    assert score_protein_mod.device == "cpu"
    no_cuda_files = _score_bytes(no_cuda_out)
    assert no_cuda_files.keys() == serial_files.keys()
    for name in serial_files:
        assert no_cuda_files[name] == serial_files[name], name
