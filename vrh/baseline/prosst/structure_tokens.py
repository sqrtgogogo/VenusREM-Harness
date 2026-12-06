import inspect
import json
import os

import torch

from vrh.env import first_env

# Cap so a 128-core host does not spawn one subgraph process per core
# (each process imports torch). Override with --struc_build_workers / the env var.
STRUC_BUILD_WORKER_CAP = 16
STRUC_BUILD_WORKERS_ENV = "VRH_STRUC_BUILD_WORKERS"
SUBGRAPH_CACHE_DIR_ENV = "VRH_SUBGRAPH_CACHE_DIR"
_SUBGRAPH_CACHE_META = "vrh_subgraph_cache.json"
# Must match SSTPredictor defaults. The cache is K-independent: subgraphs
# are built once, then each K is a different KMeans on the same AE embedding.
_SUBGRAPH_CACHE_SPEC = {"format": 1, "max_distance": 10, "subgraph_depth": None}


def tokenize_structure_sequence(structure_sequence):
    shift_structure_sequence = [i + 3 for i in structure_sequence]
    shift_structure_sequence = [1, *shift_structure_sequence, 2]
    return torch.tensor([shift_structure_sequence], dtype=torch.long)


def backbone_supports_structure_tokens(model):
    if model is None:
        return False
    try:
        signature = inspect.signature(model.forward)
    except (TypeError, ValueError):
        return False
    return "ss_input_ids" in signature.parameters


def infer_structure_vocab_subdir(model_name):
    name = model_name.split("/")[-1]
    if "ProSST-" in name:
        return name.split("-")[-1]
    return None


def resolve_structure_fasta_path(args, protein_name, model_name):
    if args.struc_seq_dir is None:
        return None
    if args.backbone_mode == "plain_mlm":
        return None

    subdir = args.structure_vocab_subdir
    if subdir is None:
        subdir = infer_structure_vocab_subdir(model_name)

    if subdir is not None:
        candidate = f"{args.struc_seq_dir}/{subdir}/{protein_name}.fasta"
        if os.path.exists(candidate):
            return candidate
    candidate = f"{args.struc_seq_dir}/{protein_name}.fasta"
    if os.path.exists(candidate):
        return candidate
    return None


_PROSST_VOCABS = {20, 64, 128, 512, 1024, 2048, 4096}


def needed_structure_vocab_sizes(model_key, args=None):
    from vrh.naming import PROSST_ENSEMBLE_SIZES, is_ensemble_model_key

    if is_ensemble_model_key(model_key):
        return list(PROSST_ENSEMBLE_SIZES)
    sizes = []
    for mid in getattr(args, "model_name", None) or []:
        sub = infer_structure_vocab_subdir(str(mid))
        if sub and str(sub).isdigit() and int(sub) in _PROSST_VOCABS:
            sizes.append(int(sub))
    if not sizes:
        for token in str(model_key or "").lower().replace("_", "-").split("-"):
            if token.isdigit() and int(token) in _PROSST_VOCABS:
                sizes.append(int(token))
    return sizes or [2048]


def write_struc_seq_fasta(path, name, tokens):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f">{name}\n")
        handle.write(",".join(str(i) for i in tokens))
        handle.write("\n")


def _token_paths(dest_dir, protein_name, vocab, vocab_sizes):
    nested = os.path.join(dest_dir, str(vocab), f"{protein_name}.fasta")
    flat = os.path.join(dest_dir, f"{protein_name}.fasta")
    return nested, flat if len(vocab_sizes) == 1 else None


def _default_struc_build_workers() -> int:
    cpus = os.cpu_count() or 1
    return max(1, min(int(cpus), STRUC_BUILD_WORKER_CAP))


def resolve_struc_build_workers(workers=None) -> int:
    """Worker count for the ProSST structure-token build.

    Explicit argument, then ``VRH_STRUC_BUILD_WORKERS``, then
    ``min(cpu_count, 16)``. ``1`` forces the sequential build.
    """
    if workers is None:
        env = first_env(STRUC_BUILD_WORKERS_ENV)
        if not env:
            return _default_struc_build_workers()
        workers = env
    try:
        count = int(workers)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{STRUC_BUILD_WORKERS_ENV} / --struc_build_workers must be a positive "
            f"integer (1 = sequential), got {workers!r}"
        ) from exc
    if count < 1:
        raise ValueError(
            f"{STRUC_BUILD_WORKERS_ENV} / --struc_build_workers must be >= 1 "
            f"(1 = sequential), got {count}"
        )
    return count


def resolve_subgraph_cache_dir(cache_dir=None):
    """Absolute subgraph cache, or None.

    Explicit argument wins over ``VRH_SUBGRAPH_CACHE_DIR``.
    """
    if cache_dir is None or cache_dir == "":
        cache_dir = first_env(SUBGRAPH_CACHE_DIR_ENV) or None
    if not cache_dir:
        return None
    return os.path.abspath(os.path.expanduser(str(cache_dir)))


def _split_build_workers(n_proteins: int, workers: int) -> tuple[int, int]:
    """Return ``(processes, threads)`` that use ``workers`` CPUs.

    Many proteins: one process per protein (the ProteinGym case) and a single
    thread inside each, so cores are not oversubscribed. One protein: one
    process and threads across residues. ``imap`` / the anchor sort keep
    token order identical to the sequential build.
    """
    workers = max(1, int(workers))
    if n_proteins <= 1:
        return 1, workers
    return min(workers, n_proteins), 1


def _ensure_subgraph_cache(cache_dir: str) -> str:
    """Create ``cache_dir`` and refuse a cache built with other cutoffs."""
    os.makedirs(cache_dir, exist_ok=True)
    meta_path = os.path.join(cache_dir, _SUBGRAPH_CACHE_META)
    if os.path.isfile(meta_path):
        with open(meta_path, encoding="utf-8") as handle:
            found = json.load(handle)
        if (
            found.get("format") != _SUBGRAPH_CACHE_SPEC["format"]
            or found.get("max_distance") != _SUBGRAPH_CACHE_SPEC["max_distance"]
            or found.get("subgraph_depth") != _SUBGRAPH_CACHE_SPEC["subgraph_depth"]
        ):
            raise RuntimeError(
                f"ProSST subgraph cache {cache_dir} was built with {found}, "
                f"which does not match {_SUBGRAPH_CACHE_SPEC}. "
                "Point --subgraph_cache_dir at a new directory."
            )
        return cache_dir
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(_SUBGRAPH_CACHE_SPEC, handle, indent=2)
        handle.write("\n")
    return cache_dir


def _resolve_cluster_models(vocab_sizes):
    """Return ``(cluster_dir, [K.joblib, ...])`` for one multi-K encode."""
    from vrh.models.weights import resolve_prosst_static_file

    paths = [resolve_prosst_static_file(f"{int(vocab)}.joblib") for vocab in vocab_sizes]
    parents = {os.path.dirname(path) for path in paths}
    if len(parents) == 1:
        return parents.pop(), [os.path.basename(path) for path in paths]
    # os.path.join drops the directory when the next part is absolute.
    return "", paths


def _missing_vocabs(dest_dir, protein_name, vocab_sizes):
    missing = []
    for vocab in vocab_sizes:
        nested, flat = _token_paths(dest_dir, protein_name, vocab, vocab_sizes)
        if os.path.exists(nested) or (flat and os.path.exists(flat)):
            continue
        missing.append(vocab)
    return missing


def generate_struc_seq_from_pdbs(
    items,
    dest_dir,
    vocab_sizes,
    workers=None,
    cache_subgraph_dir=None,
    device=None,
):
    """Build ProSST tokens for ``[(pdb_path, protein_name), ...]``. Returns dest_dir.

    Every requested K is emitted from one subgraph build and one autoencoder
    forward (KMeans assignment is per K). ``workers`` parallelizes the CPU
    subgraph build across proteins; ``1`` is the sequential build. Results
    match that sequential build: subgraphs are deterministic per PDB, and
    ``imap`` preserves PDB order (``shuffle=False`` on the encoder batches).

    ``cache_subgraph_dir`` stores those subgraphs. A later K (for example
    4096 after 2048) reuses them instead of reparsing PDBs. The autoencoder
    forward for the new K still runs.
    """
    from vrh.baseline.prosst.get_sst_seq import SSTPredictor

    dest_dir = os.path.abspath(dest_dir)
    os.makedirs(dest_dir, exist_ok=True)
    vocab_sizes = [int(vocab) for vocab in vocab_sizes]
    workers = resolve_struc_build_workers(workers)
    cache_dir = resolve_subgraph_cache_dir(cache_subgraph_dir)

    pending = []
    union = []
    for pdb_path, protein_name in items:
        missing = _missing_vocabs(dest_dir, protein_name, vocab_sizes)
        if not missing:
            continue
        pending.append((os.path.abspath(pdb_path), protein_name, missing))
        for vocab in missing:
            if vocab not in union:
                union.append(vocab)
    if not pending:
        return dest_dir
    if cache_dir is not None:
        cache_dir = _ensure_subgraph_cache(cache_dir)

    n_proc, n_threads = _split_build_workers(len(pending), workers)
    cluster_dir, cluster_names = _resolve_cluster_models(union)
    predictor_kwargs = {
        "structure_vocab_size": int(union[0]),
        "cluster_dir": cluster_dir,
        "cluster_model": cluster_names,
        "num_processes": n_proc,
        "num_threads": n_threads,
    }
    if device is not None:
        predictor_kwargs["device"] = device
    predictor = SSTPredictor(**predictor_kwargs)
    pdb_files = [pdb_path for pdb_path, _, _ in pending]
    results = predictor.predict_from_pdb(pdb_files, cache_subgraph_dir=cache_dir)
    if len(results) != len(pending):
        raise RuntimeError(
            f"ProSST tokenizer returned {len(results)} results for {len(pending)} PDBs "
            f"(K={','.join(str(vocab) for vocab in union)})"
        )
    for (pdb_path, protein_name, missing), result in zip(pending, results):
        expected = pdb_path.split("/")[-1]
        if result.get("name") != expected:
            raise RuntimeError(
                "ProSST tokenizer result order does not match inputs "
                f"(expected {expected}, got {result.get('name')})"
            )
        for vocab in missing:
            key = f"{vocab}_sst_seq"
            if key not in result:
                raise RuntimeError(
                    f"ProSST tokenizer did not return {key} for {protein_name}"
                )
            tokens = result[key]
            nested, flat = _token_paths(dest_dir, protein_name, vocab, vocab_sizes)
            write_struc_seq_fasta(nested, protein_name, tokens)
            if flat:
                write_struc_seq_fasta(flat, protein_name, tokens)
    return dest_dir


def generate_struc_seq_from_pdb(
    pdb_path,
    dest_dir,
    protein_name,
    vocab_sizes,
    workers=None,
    cache_subgraph_dir=None,
    device=None,
):
    """Build ProSST structure-token FASTAs from a PDB. Returns dest_dir."""
    return generate_struc_seq_from_pdbs(
        [(str(pdb_path), protein_name)],
        dest_dir,
        vocab_sizes,
        workers=workers,
        cache_subgraph_dir=cache_subgraph_dir,
        device=device,
    )
