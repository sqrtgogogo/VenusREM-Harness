"""One-assay scoring shared by the sequential CLI loop and score workers.

The worker scores every requested checkpoint for its protein before the next
assay. The MSA count matrix does not depend on ProSST K, so the worker builds
or loads it once and reuses it across those checkpoints.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from vrh.scoring.alignment_enhancer import (
    process_count_cache_builds,
    use_process_count_cache,
)
from vrh.scoring.score_workers import (
    CpuReuseModel,
    VocabTokenizer,
    iter_score_map,
    pin_score_worker_threads,
    resolve_score_start_method,
    resolve_score_workers,
)

# Filled by the parent after a scoring pass so tests can see which start
# method ran and how many count matrices each assay built.
LAST_SCORE_WORKER_STATS = {
    "method": "sequential",
    "workers": 1,
    "parallel": False,
    "reason": "",
    "assays": [],
}


class _SilentLogger:
    """Drop worker logs. The parent prints summaries in assay order."""

    use_color = False

    def info(self, *args, **kwargs):
        return None

    def warn(self, *args, **kwargs):
        return None

    def debug(self, *args, **kwargs):
        return None

    def error(self, *args, **kwargs):
        return None

    def success(self, *args, **kwargs):
        return None

    def section(self, *args, **kwargs):
        return None

    def _paint(self, text, key):
        return text


def _model_out_name(args, model_idx, model_name) -> str:
    if args.model_out_name:
        return args.model_out_name[model_idx]
    return model_name.split("/")[-1]


def _display_name(args, model_idx, model_name) -> str:
    if args.model_out_name:
        return args.model_out_name[model_idx]
    return model_name.split("/")[-1]


def score_one_protein_model(
    args,
    logger,
    protein_names,
    protein_name,
    idx,
    model_name,
    model_idx,
    state,
    adapter,
    corrs,
    raw_corrs,
    compare_state,
    show_progress=None,
):
    """Score one protein with one checkpoint and append that assay's CSV.

    This is the historical per-assay body of ``run_score``. Parallel workers
    call it once per checkpoint, in checkpoint order, so the CSV matches the
    sequential write/read cycle.
    """
    from vrh.backbone import resolve_structure_fasta_path
    from vrh.cli_run import device, finite_spearman
    from vrh.scoring import (
        build_logits_cache_path,
        has_experimental_dms,
        print_compare_table_header,
        print_compare_table_row,
        print_score_preview,
        score_protein,
    )
    from vrh.scoring.mutant_parse import MutantParseError

    if show_progress is None:
        show_progress = args.show_progress
    model = state.model
    tokenizer = state.tokenizer
    model_max_residue_len = state.model_max_residue_len

    logger.info(f"Scoring protein {idx+1}/{len(protein_names)}", protein=protein_name)

    residue_fasta = f"{args.aa_seq_dir}/{protein_name}.fasta"
    structure_fasta = resolve_structure_fasta_path(args, protein_name, model_name)
    pdb_file = (
        f"{args.pdb_dir}/{protein_name}.pdb"
        if args.pdb_dir and os.path.exists(f"{args.pdb_dir}/{protein_name}.pdb")
        else None
    )
    mutant_file = f"{args.mutant_dir}/{protein_name}.csv"

    aa_seq_aln_file = None
    struc_seq_aln_file = None
    if args.logit_mode is not None:
        aln_dir = getattr(args, "aa_seq_aln_dir", None)
        if "aa_seq_aln" in args.logit_mode and aln_dir:
            for suffix in (".a2m", ".a3m", ".fasta"):
                cand = os.path.join(aln_dir, f"{protein_name}{suffix}")
                if os.path.exists(cand):
                    aa_seq_aln_file = cand
                    break
        struc_aln_dir = getattr(args, "struc_seq_aln_dir", None)
        if "struc_seq_aln" in args.logit_mode and struc_aln_dir:
            cand = os.path.join(struc_aln_dir, f"{protein_name}.fasta")
            if os.path.exists(cand):
                struc_seq_aln_file = cand

    if not os.path.exists(residue_fasta):
        raise SystemExit(f"Missing FASTA: {residue_fasta}")
    if os.path.exists(f"{args.out_scores_dir}/scores/{protein_name}.csv"):
        mutant_file = f"{args.out_scores_dir}/scores/{protein_name}.csv"
    if not os.path.exists(mutant_file):
        raise SystemExit(f"Missing mutants CSV: {mutant_file}")
    mutant_df = pd.read_csv(mutant_file)
    if "mutant" not in mutant_df.columns:
        raise SystemExit(f"{mutant_file} needs a 'mutant' column (e.g. A42G)")

    model_out_name = _model_out_name(args, model_idx, model_name)
    backbone_name = model_name.split("/")[-1]
    raw_col = f"{backbone_name}__raw_backbone"
    venusrem2_col = model_out_name
    raw_logits_cache_path = build_logits_cache_path(
        args=args, protein_name=protein_name,
        model_name=model_name, variant_label="raw_backbone",
    )
    venusrem2_logits_cache_path = build_logits_cache_path(
        args=args, protein_name=protein_name,
        model_name=model_name, variant_label="venusrem2_main",
    )

    if adapter is not None:
        baseline_fwd_fn = adapter.create_forward_fn(
            protein_name, pdb_file, structure_fasta, idx, logger
        )
        native_scorer = (
            None
            if getattr(args, "disable_native_scorer", False)
            else adapter.create_native_scorer_fn(protein_name, logger)
        )
    else:
        from vrh.backbone.baseline_dispatch import (
            create_baseline_forward_fn,
            create_native_scorer_fn,
        )
        baseline_fwd_fn = create_baseline_forward_fn(
            state, args, protein_name, pdb_file, structure_fasta, idx, device, logger
        )
        native_scorer = (
            None
            if getattr(args, "disable_native_scorer", False)
            else create_native_scorer_fn(
                state, args, protein_name, device, logger
            )
        )

    score_kwargs = dict(
        model=model,
        tokenizer=tokenizer,
        residue_fasta=residue_fasta,
        structure_fasta=structure_fasta,
        mutant_df=mutant_df,
        sample_size=args.sample_size,
        sample_ratio=args.sample_ratio,
        sample_times=args.sample_times,
        protein_name=protein_name,
        backbone_mode=args.backbone_mode,
        pdb_file=pdb_file,
        max_residue_len=model_max_residue_len,
        long_seq_mode=args.long_seq_mode,
        long_seq_overlap=args.long_seq_overlap,
        show_progress=show_progress,
        logger=logger,
        scoring_mode=args.scoring_mode,
        background_weight=args.background_weight,
        reuse_logits_cache=args.reuse_logits_cache,
        write_logits_cache=args.write_logits_cache,
        cache_miss_policy=args.cache_miss_policy,
        logits_cache_stage=args.logits_cache_stage,
        calibrate_on_raw=args.calibrate_on_raw,
        precomputed_logits_dir=args.precomputed_logits_dir,
        use_rsa_decay=args.use_rsa_decay,
        rsa_decay_mode=args.rsa_decay_mode,
        pdb_dir=args.pdb_dir,
        use_plddt_decay=args.use_plddt_decay,
        plddt_decay_mode=args.plddt_decay_mode,
        task_type=args.task_type,
        disable_adaptive_ccd=getattr(args, "disable_adaptive_ccd", False),
        baseline_forward_fn=baseline_fwd_fn,
        aln_count_cache_dir=args.aln_count_cache_dir,
        native_scorer_fn=native_scorer,
        skip_mutant_scoring=getattr(args, "skip_mutant_scoring", False),
    )

    has_dms = has_experimental_dms(mutant_df)
    compare_spearman = has_dms and not getattr(
        args, "no_print_compare_spearman", False
    )
    raw_corr = float("nan")
    if compare_spearman:
        if raw_col not in mutant_df.columns:
            raw_kwargs = dict(score_kwargs)
            raw_kwargs.update(
                alpha=0.0,
                scoring_mode="log_odds",
                background_weight=0.0,
                use_rsa_decay=False,
                use_plddt_decay=False,
                calibrate_on_raw=False,
                aa_seq_aln_file=None,
                struc_seq_aln_file=None,
                quiet=True,
                logits_cache_path=raw_logits_cache_path,
            )
            raw_scores = score_protein(**raw_kwargs)
            mutant_df[raw_col] = raw_scores
        raw_corr = finite_spearman(
            mutant_df, "DMS_score", raw_col, logger, protein_name, raw_col
        )

    need_forward = venusrem2_col not in mutant_df.columns or (
        getattr(args, "write_logits_cache", False)
        and venusrem2_logits_cache_path
        and not os.path.exists(venusrem2_logits_cache_path)
    )
    if need_forward:
        try:
            scores = score_protein(
                **score_kwargs,
                alpha=args.alpha,
                aa_seq_aln_file=aa_seq_aln_file,
                struc_seq_aln_file=struc_seq_aln_file,
                quiet=False,
                logits_cache_path=venusrem2_logits_cache_path,
            )
        except (MutantParseError, FileNotFoundError, ValueError) as exc:
            raise SystemExit(f"{protein_name}: {exc}") from exc
        mutant_df[venusrem2_col] = scores

    if has_dms:
        corr = finite_spearman(
            mutant_df, "DMS_score", venusrem2_col, logger, protein_name, venusrem2_col
        )
    else:
        corr = float("nan")
    corrs.append(corr)
    raw_corrs.append(raw_corr if compare_spearman else float("nan"))
    if compare_spearman:
        if not compare_state["printed"]:
            logger.info("Spearman: raw backbone vs vrh  (Δ = vrh − raw)")
            print_compare_table_header(
                logger, include_venus=False,
                raw_label="raw", current_label="vrh",
            )
            compare_state["printed"] = True
        print_compare_table_row(
            logger=logger, protein_name=protein_name,
            raw_corr=raw_corr, venusrem2_corr=corr, venus_corr=None,
        )
        delta = corr - raw_corr if np.isfinite(corr) and np.isfinite(raw_corr) else float("nan")
        logger.success(
            f"Spearman raw={raw_corr:.4f}  vrh={corr:.4f}  Δ={delta:+.4f}",
            protein=protein_name,
        )
    elif has_dms:
        logger.success(f"{model_out_name} Spearman={corr:.4f}", protein=protein_name)
    else:
        logger.success(
            f"Wrote {len(mutant_df)} mutant scores (no experimental DMS; Spearman skipped)",
            protein=protein_name,
        )
    score_path = f"{args.out_scores_dir}/scores/{protein_name}.csv"
    mutant_df.to_csv(score_path, index=False)
    if idx == 0:
        preview_cols = [c for c in (raw_col, venusrem2_col) if c in mutant_df.columns]
        print_score_preview(
            logger,
            mutant_df,
            preview_cols or venusrem2_col,
            protein_name,
            n=5,
            path=score_path,
        )
        if len(protein_names) > 1:
            logger.info(
                f"Remaining {len(protein_names) - 1} assays write the same columns "
                f"under {args.out_scores_dir}/scores/"
            )


def write_model_summary(
    args, logger, protein_names, model_out_name, corrs, raw_corrs, compare_table_printed
):
    """Average Spearman and ``summary_performance.csv`` for one checkpoint."""
    if compare_table_printed:
        logger.info("+" + "-" * 42 + "+" + "-" * 11 + "+" + "-" * 11 + "+" + "-" * 10 + "+")
    mean_corr = pd.Series(corrs, dtype="float64").mean(skipna=True)
    mean_raw = pd.Series(raw_corrs, dtype="float64").mean(skipna=True)
    if np.isfinite(mean_raw):
        mean_delta = mean_corr - mean_raw if np.isfinite(mean_corr) else float("nan")
        logger.section(
            f"average Spearman  raw={mean_raw:.4f}  vrh={mean_corr:.4f}  Δ={mean_delta:+.4f}"
        )
    elif np.isfinite(mean_corr):
        logger.section(f"{model_out_name} average Spearman: {mean_corr:.4f}")
    else:
        logger.section("Scores written (no experimental DMS; Spearman skipped)")
    if any(np.isfinite(v) for v in corrs):
        summary_df_path = f"{args.out_scores_dir}/summary_performance.csv"
        payload = {"protein": protein_names, model_out_name: corrs}
        if any(np.isfinite(v) for v in raw_corrs):
            payload[f"{model_out_name}__raw"] = raw_corrs
        new_rows = pd.DataFrame(payload)
        if os.path.exists(summary_df_path):
            summary_df = pd.read_csv(summary_df_path).set_index("protein")
            incoming = new_rows.set_index("protein")
            for name, row in incoming.iterrows():
                summary_df.loc[name, model_out_name] = row[model_out_name]
            summary_df = summary_df.reset_index()
        else:
            summary_df = new_rows
        summary_df.to_csv(summary_df_path, index=False)


def _mutant_frame(args, protein_name):
    out_csv = f"{args.out_scores_dir}/scores/{protein_name}.csv"
    path = out_csv if os.path.exists(out_csv) else f"{args.mutant_dir}/{protein_name}.csv"
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def _logits_available(args, cache_path, protein_name) -> bool:
    if getattr(args, "reuse_logits_cache", False) and cache_path and os.path.exists(cache_path):
        return True
    pre_dir = getattr(args, "precomputed_logits_dir", None)
    if pre_dir and protein_name:
        precomputed = os.path.join(pre_dir, f"{protein_name}.pt")
        if os.path.exists(precomputed):
            return True
    return False


def scoring_needs_gpu_forward(args, protein_names) -> bool:
    """True when any assay would still run a backbone forward."""
    from vrh.scoring import build_logits_cache_path, has_experimental_dms

    miss_forwards = getattr(args, "cache_miss_policy", "forward") != "error"
    compare_allowed = not getattr(args, "no_print_compare_spearman", False)
    for model_idx, model_name in enumerate(args.model_name):
        model_out_name = _model_out_name(args, model_idx, model_name)
        raw_col = f"{model_name.split('/')[-1]}__raw_backbone"
        vrh_path_label = "venusrem2_main"
        for protein_name in protein_names:
            frame = _mutant_frame(args, protein_name)
            if frame is None:
                return True
            has_dms = has_experimental_dms(frame)
            if compare_allowed and has_dms and raw_col not in frame.columns:
                raw_path = build_logits_cache_path(
                    args, protein_name, model_name, "raw_backbone"
                )
                if not _logits_available(args, raw_path, protein_name) and miss_forwards:
                    return True
            vrh_path = build_logits_cache_path(
                args, protein_name, model_name, vrh_path_label
            )
            need_vrh = model_out_name not in getattr(frame, "columns", []) or (
                getattr(args, "write_logits_cache", False)
                and vrh_path
                and not os.path.exists(vrh_path)
            )
            if need_vrh and not _logits_available(args, vrh_path, protein_name) and miss_forwards:
                return True
    return False


def load_tokenizer(model_name, args, logger, adapter_cls):
    """Tokenizer for a CPU-reuse worker, without a second copy of the weights.

    ProSST / ESM-2 / a plain masked LM use ``AutoTokenizer`` on the same id
    the forward used. Other backbones load through the adapter once on CPU
    and keep only the tokenizer.
    """
    baseline = getattr(args, "baseline_type", "auto") or "auto"
    name = str(model_name or "")
    hf_tokenizer = baseline in {"auto", "esm2", "esm1b"} or "prosst" in name.lower()
    if hf_tokenizer:
        from transformers import AutoTokenizer

        from vrh.backbone.baseline_dispatch import should_trust_remote_code

        trust = True if baseline in {"esm2", "esm1b"} else should_trust_remote_code(name, args)
        return AutoTokenizer.from_pretrained(name, trust_remote_code=trust)

    saved_names = list(getattr(args, "model_name", None) or [])
    try:
        adapter = adapter_cls.load(
            model_id=name,
            device="cpu",
            cache_dir=getattr(args, "cache_dir", None),
            args=args,
            logger=logger,
        )
    finally:
        args.model_name = saved_names
    tokenizer = adapter.state.tokenizer
    adapter.state.model = None
    return tokenizer


def _vocab_payload(tokenizer) -> dict:
    vocab = dict(tokenizer.get_vocab())
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    vocab_size = getattr(tokenizer, "vocab_size", None)
    if vocab_size is None:
        vocab_size = (max(vocab.values()) + 1) if vocab else 0
    return {
        "vocab": vocab,
        "pad_token_id": pad_token_id,
        "vocab_size": int(vocab_size),
    }


def _state_from_spec(spec, args):
    from vrh.backbone import BaselineState

    payload = spec["tokenizer"]
    tokenizer = VocabTokenizer(
        payload["vocab"], payload["pad_token_id"], payload["vocab_size"]
    )
    model = CpuReuseModel() if getattr(args, "backbone_mode", None) == "prosst" else None
    return BaselineState(
        model=model,
        tokenizer=tokenizer,
        model_max_residue_len=getattr(args, "max_residue_len", None),
        baseline_type=getattr(args, "baseline_type", "auto") or "auto",
        extra={},
    )


def _assay_worker(job):
    """Score every checkpoint for one protein. Picklable pool target."""
    pin_score_worker_threads()
    import vrh.cli_run as cli_mod
    import vrh.scoring.score_protein as score_mod

    cli_mod.device = "cpu"
    score_mod.device = "cpu"
    use_process_count_cache(True)
    try:
        args = job["args"]
        logger = _SilentLogger()
        protein_name = job["protein_name"]
        protein_names = job["protein_names"]
        idx = job["idx"]
        rows = []
        for spec in job["models"]:
            state = _state_from_spec(spec, args)
            corrs = []
            raw_corrs = []
            compare_state = {"printed": False}
            score_one_protein_model(
                args,
                logger,
                protein_names,
                protein_name,
                idx,
                spec["model_name"],
                spec["model_idx"],
                state,
                None,
                corrs,
                raw_corrs,
                compare_state,
                show_progress=False,
            )
            rows.append({
                "model_idx": spec["model_idx"],
                "model_out_name": spec["model_out_name"],
                "display_name": spec["display_name"],
                "corr": corrs[0],
                "raw_corr": raw_corrs[0],
            })
        return {
            "protein_name": protein_name,
            "models": rows,
            "count_matrix_builds": process_count_cache_builds(),
        }
    except SystemExit as exc:
        message = exc.code if isinstance(exc.code, str) else (str(exc) or "scoring failed")
        raise RuntimeError(message) from exc
    finally:
        use_process_count_cache(False)


def _record_stats(**payload) -> None:
    global LAST_SCORE_WORKER_STATS
    LAST_SCORE_WORKER_STATS = payload


def parallel_score_decision(args, protein_names) -> tuple[bool, str, int, str]:
    """Return ``(run_parallel, start_method, workers, reason)``."""
    try:
        requested = resolve_score_workers(getattr(args, "score_workers", None))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if requested <= 1:
        return False, "sequential", requested, "workers<=1"
    if len(protein_names) <= 1:
        return False, "sequential", requested, "single-assay"
    # This mode swaps in an ESM-2 tokenizer instead of the backbone tokenizer.
    # Keep it in the parent so the vocab stays the one that wrote the logits.
    if (
        getattr(args, "precomputed_logits_dir", None)
        and getattr(args, "backbone_mode", None) == "plain_mlm"
        and (getattr(args, "baseline_type", None) or "auto") == "auto"
    ):
        return False, "sequential", requested, "precomputed-tokenizer"
    needs_gpu = scoring_needs_gpu_forward(args, protein_names)
    method = resolve_score_start_method(needs_gpu_forward=needs_gpu)
    if method == "sequential":
        return False, "sequential", requested, "gpu-forward"
    workers = min(requested, len(protein_names))
    return True, method, workers, ""


def score_assays_parallel(args, logger, protein_names, adapter_cls, method: str, workers: int):
    """Score assays in worker processes. One worker owns every K of its protein."""
    model_specs = []
    vocab_cache = {}
    for model_idx, model_name in enumerate(args.model_name):
        if model_name not in vocab_cache:
            tokenizer = load_tokenizer(model_name, args, logger, adapter_cls)
            vocab_cache[model_name] = _vocab_payload(tokenizer)
        model_specs.append({
            "model_idx": model_idx,
            "model_name": model_name,
            "model_out_name": _model_out_name(args, model_idx, model_name),
            "display_name": _display_name(args, model_idx, model_name),
            "tokenizer": vocab_cache[model_name],
        })
    jobs = [
        {
            "protein_name": protein_name,
            "idx": idx,
            "protein_names": list(protein_names),
            "args": args,
            "models": model_specs,
        }
        for idx, protein_name in enumerate(protein_names)
    ]
    checkpoint_note = ""
    if len(model_specs) > 1:
        checkpoint_note = f"; {len(model_specs)} checkpoints per assay"
    logger.info(
        f"Score workers: {workers} ({method}) across {len(protein_names)} assays"
        f"{checkpoint_note}"
    )
    results = []
    try:
        for result in iter_score_map(_assay_worker, jobs, workers, method):
            expected = protein_names[len(results)]
            if result.get("protein_name") != expected:
                raise RuntimeError(
                    "score worker result order does not match inputs "
                    f"(expected {expected}, got {result.get('protein_name')})"
                )
            results.append(result)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    _record_stats(
        method=method,
        workers=workers,
        parallel=True,
        reason="",
        assays=[
            {
                "protein": row["protein_name"],
                "count_matrix_builds": row["count_matrix_builds"],
            }
            for row in results
        ],
    )

    by_model = {
        spec["model_idx"]: {
            "corrs": [],
            "raw_corrs": [],
            "model_out_name": spec["model_out_name"],
            "display_name": spec["display_name"],
            "model_name": spec["model_name"],
        }
        for spec in model_specs
    }
    for result in results:
        for row in result["models"]:
            bucket = by_model[row["model_idx"]]
            bucket["corrs"].append(row["corr"])
            bucket["raw_corrs"].append(row["raw_corr"])
    for model_idx, model_name in enumerate(args.model_name):
        bucket = by_model[model_idx]
        logger.section(
            f"Run {model_idx+1}/{len(args.model_name)}: {bucket['display_name']}"
        )
        write_model_summary(
            args,
            logger,
            protein_names,
            bucket["model_out_name"],
            bucket["corrs"],
            bucket["raw_corrs"],
            False,
        )
