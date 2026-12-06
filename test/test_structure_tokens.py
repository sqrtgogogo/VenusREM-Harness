"""ProSST structure-token build: worker policy, multi-K, parallel identity."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from vrh.baseline.prosst.structure_tokens import (
    _ensure_subgraph_cache,
    generate_struc_seq_from_pdbs,
    resolve_struc_build_workers,
    resolve_subgraph_cache_dir,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_PDB = (
    ROOT
    / "vrh/examples/HCP_LAMBD_Tsuboyama_2023_2L6Q/pdbs/HCP_LAMBD_Tsuboyama_2023_2L6Q.pdb"
)
TRP_PDB = ROOT / "test/fixtures/trp_cage/pdbs/trp_cage.pdb"


@pytest.fixture(autouse=True)
def _clear_struc_env(monkeypatch):
    monkeypatch.delenv("VRH_STRUC_BUILD_WORKERS", raising=False)
    monkeypatch.delenv("VRH_SUBGRAPH_CACHE_DIR", raising=False)


def test_default_workers_follow_cpu_count_and_cap(monkeypatch):
    monkeypatch.setattr(
        "vrh.baseline.prosst.structure_tokens.os.cpu_count", lambda: 32
    )
    assert resolve_struc_build_workers() == 16
    monkeypatch.setattr(
        "vrh.baseline.prosst.structure_tokens.os.cpu_count", lambda: 4
    )
    assert resolve_struc_build_workers() == 4
    monkeypatch.setattr(
        "vrh.baseline.prosst.structure_tokens.os.cpu_count", lambda: None
    )
    assert resolve_struc_build_workers() == 1


def test_env_and_explicit_workers(monkeypatch):
    monkeypatch.setenv("VRH_STRUC_BUILD_WORKERS", "3")
    assert resolve_struc_build_workers() == 3
    assert resolve_struc_build_workers(1) == 1
    assert resolve_struc_build_workers(8) == 8
    with pytest.raises(ValueError, match="sequential"):
        resolve_struc_build_workers(0)
    with pytest.raises(ValueError, match="positive"):
        resolve_struc_build_workers("nope")


def test_subgraph_cache_dir_env(monkeypatch, tmp_path):
    assert resolve_subgraph_cache_dir(None) is None
    assert resolve_subgraph_cache_dir("") is None
    monkeypatch.setenv("VRH_SUBGRAPH_CACHE_DIR", str(tmp_path / "from-env"))
    assert resolve_subgraph_cache_dir(None) == str(tmp_path / "from-env")
    assert resolve_subgraph_cache_dir(str(tmp_path / "cli")) == str(tmp_path / "cli")


def test_subgraph_cache_meta_mismatch(tmp_path):
    cache = tmp_path / "subgraphs"
    cache.mkdir()
    (cache / "vrh_subgraph_cache.json").write_text(
        '{"format": 1, "max_distance": 99, "subgraph_depth": null}\n',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="subgraph cache"):
        _ensure_subgraph_cache(str(cache))


def _install_fake_predictor(monkeypatch):
    inits = []
    predicts = []

    class FakePredictor:
        def __init__(self, **kwargs):
            inits.append(kwargs)

        def predict_from_pdb(self, pdb_files, error_file=None, cache_subgraph_dir=None):
            predicts.append((list(pdb_files), cache_subgraph_dir, error_file))
            rows = []
            for pdb in pdb_files:
                row = {"name": os.path.basename(pdb)}
                for name in self_cluster_names(inits[-1]):
                    vocab = os.path.splitext(os.path.basename(name))[0]
                    row[f"{vocab}_sst_seq"] = [int(vocab) % 10, 1]
                rows.append(row)
            return rows

    def self_cluster_names(kwargs):
        return list(kwargs["cluster_model"])

    monkeypatch.setattr(
        "vrh.baseline.prosst.get_sst_seq.SSTPredictor", FakePredictor
    )
    monkeypatch.setattr(
        "vrh.baseline.prosst.structure_tokens._resolve_cluster_models",
        lambda vocabs: ("/static", [f"{vocab}.joblib" for vocab in vocabs]),
    )
    return inits, predicts


def test_multi_k_is_one_pass_and_parallel_workers_are_split(monkeypatch, tmp_path):
    inits, predicts = _install_fake_predictor(monkeypatch)
    pdb_a = tmp_path / "a.pdb"
    pdb_b = tmp_path / "b.pdb"
    pdb_a.write_text("ATOM\n", encoding="utf-8")
    pdb_b.write_text("ATOM\n", encoding="utf-8")
    dest = tmp_path / "out"
    cache = tmp_path / "cache"
    generate_struc_seq_from_pdbs(
        [(str(pdb_a), "protA"), (str(pdb_b), "protB")],
        str(dest),
        [2048, 4096],
        workers=4,
        cache_subgraph_dir=str(cache),
    )
    assert len(inits) == 1
    assert inits[0]["cluster_model"] == ["2048.joblib", "4096.joblib"]
    assert inits[0]["num_processes"] == 2
    assert inits[0]["num_threads"] == 1
    assert predicts[0][1] == str(cache.resolve())
    assert (dest / "2048" / "protA.fasta").read_text(encoding="utf-8") == ">protA\n8,1\n"
    assert (dest / "4096" / "protB.fasta").read_text(encoding="utf-8") == ">protB\n6,1\n"
    assert not (dest / "protA.fasta").exists()
    generate_struc_seq_from_pdbs(
        [(str(pdb_a), "protA"), (str(pdb_b), "protB")],
        str(dest),
        [2048, 4096],
        workers=4,
        cache_subgraph_dir=str(cache),
    )
    assert len(inits) == 1


def test_single_protein_uses_threads_and_keeps_existing_k(monkeypatch, tmp_path):
    inits, predicts = _install_fake_predictor(monkeypatch)
    pdb = tmp_path / "only.pdb"
    pdb.write_text("ATOM\n", encoding="utf-8")
    dest = tmp_path / "out"
    nested = dest / "2048"
    nested.mkdir(parents=True)
    (nested / "only.fasta").write_text(">only\n9,9\n", encoding="utf-8")
    generate_struc_seq_from_pdbs(
        [(str(pdb), "only")],
        str(dest),
        [2048, 4096],
        workers=4,
    )
    assert inits[0]["num_processes"] == 1
    assert inits[0]["num_threads"] == 4
    assert inits[0]["cluster_model"] == ["4096.joblib"]
    assert (dest / "2048" / "only.fasta").read_text(encoding="utf-8") == ">only\n9,9\n"
    assert (dest / "4096" / "only.fasta").read_text(encoding="utf-8") == ">only\n6,1\n"
    assert predicts[0][1] is None


def test_sequential_workers_stay_one_process(monkeypatch, tmp_path):
    inits, _predicts = _install_fake_predictor(monkeypatch)
    pdb_a = tmp_path / "a.pdb"
    pdb_b = tmp_path / "b.pdb"
    pdb_a.write_text("ATOM\n", encoding="utf-8")
    pdb_b.write_text("ATOM\n", encoding="utf-8")
    generate_struc_seq_from_pdbs(
        [(str(pdb_a), "a"), (str(pdb_b), "b")],
        str(tmp_path / "out"),
        [2048],
        workers=1,
    )
    assert inits[0]["num_processes"] == 1
    assert inits[0]["num_threads"] == 1
    text = (tmp_path / "out" / "a.fasta").read_text(encoding="utf-8")
    assert text == ">a\n8,1\n"


def test_result_order_mismatch_raises(monkeypatch, tmp_path):
    class Swapped:
        def __init__(self, **kwargs):
            pass

        def predict_from_pdb(self, pdb_files, error_file=None, cache_subgraph_dir=None):
            return [
                {"name": os.path.basename(pdb_files[1]), "2048_sst_seq": [0]},
                {"name": os.path.basename(pdb_files[0]), "2048_sst_seq": [1]},
            ]

    monkeypatch.setattr("vrh.baseline.prosst.get_sst_seq.SSTPredictor", Swapped)
    monkeypatch.setattr(
        "vrh.baseline.prosst.structure_tokens._resolve_cluster_models",
        lambda vocabs: ("/static", ["2048.joblib"]),
    )
    pdb_a = tmp_path / "a.pdb"
    pdb_b = tmp_path / "b.pdb"
    pdb_a.write_text("ATOM\n", encoding="utf-8")
    pdb_b.write_text("ATOM\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="order"):
        generate_struc_seq_from_pdbs(
            [(str(pdb_a), "a"), (str(pdb_b), "b")],
            str(tmp_path / "out"),
            [2048],
            workers=1,
        )


def test_spawn_imap_preserves_order():
    pytest.importorskip("multiprocess")
    from vrh.baseline.prosst.parallel import _echo, iter_spawn_map

    values = list(range(12))
    assert list(iter_spawn_map(_echo, values, 1)) == values
    assert list(iter_spawn_map(_echo, values, 3)) == values


def _need_subgraph_stack():
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    pytest.importorskip("torch_scatter")
    pytest.importorskip("Bio")
    pytest.importorskip("biotite")
    pytest.importorskip("multiprocess")
    from vrh.baseline.prosst.get_sst_seq import _subgraph_job, process_pdb_file
    from vrh.baseline.prosst.parallel import iter_spawn_map

    return process_pdb_file, _subgraph_job, iter_spawn_map


def _equal_graphs(left, right):
    import torch

    assert len(left) == len(right)
    for graph_a, graph_b in zip(left, right):
        for key in ("node_s", "node_v", "edge_index", "edge_s", "edge_v"):
            assert torch.equal(getattr(graph_a, key), getattr(graph_b, key)), key


def test_parallel_subgraphs_match_sequential(tmp_path):
    """Spawn and threaded subgraph builds match the single-process graphs.

    This is the CPU step that dominates a ProteinGym ProSST run. Token identity
    follows when these graphs match: the encoder batches are shuffle=False and
    imap keeps PDB order.
    """
    process_pdb_file, subgraph_job, iter_spawn_map = _need_subgraph_stack()
    import torch

    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    pdbs = [str(EXAMPLE_PDB), str(TRP_PDB)]
    serial = [process_pdb_file(pdb, None, 10, 1, None)[0] for pdb in pdbs]
    jobs = [(pdb, None, 10, 1, None) for pdb in pdbs]
    parallel_rows = list(iter_spawn_map(subgraph_job, jobs, 2))
    assert [row[1]["name"] for row in parallel_rows] == [os.path.basename(pdb) for pdb in pdbs]
    for left, row in zip(serial, parallel_rows):
        _equal_graphs(left, row[0])

    threaded = process_pdb_file(pdbs[0], None, 10, 2, None)[0]
    _equal_graphs(serial[0], threaded)

    cache = tmp_path / "sub"
    cache.mkdir()
    returned, info, _count = process_pdb_file(pdbs[0], None, 10, 1, str(cache))
    assert isinstance(returned, str)
    payload = torch.load(returned, weights_only=False)
    cached = [payload[key] for key in sorted(payload)]
    _equal_graphs(serial[0], cached)
    assert info["name"] == os.path.basename(pdbs[0])


def _fasta_bytes(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*.fasta"))
    }


def _prosst_weights_ready() -> bool:
    try:
        from vrh.models.weights import bundled_prosst_static, resolve_existing_weight
    except ImportError:
        return False
    for name in ("AE.pt", "2048.joblib", "4096.joblib"):
        if bundled_prosst_static(name):
            continue
        if resolve_existing_weight("prosst", "static", name):
            continue
        return False
    return True


def test_parallel_tokens_match_sequential(tmp_path):
    """Parallel, sequential, and cached-subgraph tokens are the same bytes.

    Runs when ProSST ``AE.pt`` / ``2048.joblib`` / ``4096.joblib`` are cached,
    or when ``VRH_RUN_PROSST_TOKEN_CHECK=1`` (that downloads them).
    Example structures: the bundled 2L6Q assay and the trp-cage fixture.
    """
    if os.environ.get("VRH_RUN_PROSST_TOKEN_CHECK") != "1" and not _prosst_weights_ready():
        pytest.skip("ProSST AE.pt and KMeans files are not cached")
    pytest.importorskip("sklearn")
    _need_subgraph_stack()
    items = [
        (str(EXAMPLE_PDB), "example_2L6Q"),
        (str(TRP_PDB), "trp_cage"),
    ]
    serial = tmp_path / "serial"
    parallel = tmp_path / "parallel"
    cached = tmp_path / "cached"
    fresh_k = tmp_path / "fresh4096"
    cache = tmp_path / "subgraphs"
    generate_struc_seq_from_pdbs(items, str(serial), [2048], workers=1, device="cpu")
    generate_struc_seq_from_pdbs(items, str(parallel), [2048], workers=2, device="cpu")
    assert _fasta_bytes(serial) == _fasta_bytes(parallel)
    generate_struc_seq_from_pdbs(
        items,
        str(cached),
        [2048, 4096],
        workers=2,
        cache_subgraph_dir=str(cache),
        device="cpu",
    )
    assert (cached / "2048" / "example_2L6Q.fasta").read_bytes() == (
        serial / "2048" / "example_2L6Q.fasta"
    ).read_bytes()
    assert (cached / "2048" / "trp_cage.fasta").read_bytes() == (
        serial / "2048" / "trp_cage.fasta"
    ).read_bytes()
    # Same cache, K=4096 only: subgraphs are reused; tokens must match a fresh build.
    generate_struc_seq_from_pdbs(items, str(fresh_k), [4096], workers=1, device="cpu")
    assert (cached / "4096" / "example_2L6Q.fasta").read_bytes() == (
        fresh_k / "4096" / "example_2L6Q.fasta"
    ).read_bytes()
    assert (cached / "4096" / "trp_cage.fasta").read_bytes() == (
        fresh_k / "4096" / "trp_cage.fasta"
    ).read_bytes()
