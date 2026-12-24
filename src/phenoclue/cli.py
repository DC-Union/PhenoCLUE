"""Command-line entry point for PhenoCLUE.

Subcommands
-----------
``build-concept``
    Curate HPO concepts, select distractors, and write the definition /
    synonym / direct-parent benchmark.
``build-disease``
    Build the paired preferred-term / synonym-replaced disease inference
    benchmark.
``evaluate``
    Run a benchmark against one model configuration with optional filtering,
    dry-run, retries, checkpointing and resume.
``analyze``
    Score a result JSONL file and write JSON + Markdown reports.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path
from typing import Any

from phenoclue.analysis import (
    analyze_concept_results,
    analyze_disease_results,
    render_concept_markdown,
    render_disease_markdown,
)
from phenoclue.benchmark import (
    build_concept_benchmark,
    build_disease_benchmark,
    write_benchmark,
)
from phenoclue.benchmark.constants import (
    BENCHMARK_DISEASE,
    CONCEPT_TASKS,
    PAIRED_EXPRESSIONS,
)
from phenoclue.config import (
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_DATA_DIR,
    BenchmarkConfig,
    CurationConfig,
    EvaluationConfig,
    resolve_disease_file,
    resolve_hpo_file,
    resolve_hpoa_file,
)
from phenoclue.evaluation import (
    AsyncChatClient,
    EvaluationRunner,
    MissingEnvironmentError,
    resolve_model_config,
)
from phenoclue.knowledge import DiseaseKnowledgeBase, HPOKnowledgeBase
from phenoclue.logging_utils import close_logging, configure_logging
from phenoclue.preparation import (
    run_prepare_clinical_descriptions,
    run_prepare_noise_diseases,
    run_prepare_synonym_profiles,
)
from phenoclue.utils import (
    ensure_parent,
    read_json_records,
    write_json_atomic,
)


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level argument parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="phenoclue",
        description="PhenoCLUE: phenotype concept-level understanding evaluation for LLMs",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ── prepare-clinical-descriptions ───────────────────────────────────
    clinical_parser = subparsers.add_parser(
        "prepare-clinical-descriptions",
        help="Generate preferred-term clinical descriptions from phenotype.hpoa",
    )
    clinical_parser.add_argument(
        "--hpoa",
        type=Path,
        default=None,
        help="Path to phenotype.hpoa (default: Data/phenotype.hpoa)",
    )
    clinical_parser.add_argument(
        "--hp-json",
        type=Path,
        default=None,
        help="Path to the HPO graph JSON (default: Data/hp.json)",
    )
    clinical_parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_DATA_DIR / "disease_clinical_descriptions.json",
        help="Output JSON path",
    )

    # ── prepare-synonym-profiles ────────────────────────────────────────
    synonym_parser = subparsers.add_parser(
        "prepare-synonym-profiles",
        help="Add synonym replacements to the preferred-term descriptions",
    )
    synonym_parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_DATA_DIR / "disease_clinical_descriptions.json",
        help="Input JSON from prepare-clinical-descriptions",
    )
    synonym_parser.add_argument(
        "--synonym-table",
        type=Path,
        default=None,
        help="Pipe-delimited synonym table (default: auto-detect *.RRF under Data/)",
    )
    synonym_parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_DATA_DIR / "disease_clinical_descriptions_with_synonyms.json",
        help="Output JSON path",
    )

    # ── prepare-noise-diseases ─────────────────────────────────────────
    noise_parser = subparsers.add_parser(
        "prepare-noise-diseases",
        help="Add three embedding-similar distractor diseases per record",
    )
    noise_parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_DATA_DIR / "disease_clinical_descriptions_with_synonyms.json",
        help="Input JSON from prepare-synonym-profiles",
    )
    noise_parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to the TeaBERT sentence-embedding model directory",
    )
    noise_parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_DATA_DIR / "disease_clinical_descriptions_with_noise.json",
        help="Output JSON path",
    )
    noise_parser.add_argument("--device", type=str, default="auto", help="auto / cpu / cuda")
    noise_parser.add_argument("--batch-size", type=int, default=32)
    noise_parser.add_argument("--max-length", type=int, default=512)
    noise_parser.add_argument("--top-k", type=int, default=3)

    # ── build-concept ────────────────────────────────────────────────────
    concept_parser = subparsers.add_parser(
        "build-concept",
        help="Build the phenotype concept understanding benchmark",
    )
    concept_parser.add_argument("--hpo", type=Path, default=None, help="HPO graph JSON path")
    concept_parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR / "benchmarks" / "concept_understanding.jsonl",
        help="Output benchmark path (.jsonl recommended)",
    )
    concept_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of items to build per task (for smoke tests)",
    )
    concept_parser.add_argument("--seed", type=int, default=2026, help="Deterministic seed")
    concept_parser.add_argument(
        "--options-per-item", type=int, default=4, help="Number of options per MCQ item"
    )
    concept_parser.add_argument("--min-label-length", type=int, default=2)
    concept_parser.add_argument("--max-label-length", type=int, default=120)
    concept_parser.add_argument("--min-definition-length", type=int, default=20)
    concept_parser.add_argument(
        "--synonym-predicates",
        type=str,
        default="exact",
        help="Comma-separated HPO synonym relations: exact,broad,narrow,related",
    )

    # ── build-disease ────────────────────────────────────────────────────
    disease_parser = subparsers.add_parser(
        "build-disease",
        help="Build the paired phenotype-to-disease inference benchmark",
    )
    disease_parser.add_argument(
        "--diseases",
        type=Path,
        default=None,
        help="Disease master JSON path (default: Data/disease_clinical_descriptions_with_noise.json)",
    )
    disease_parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR / "benchmarks" / "phenotype_to_disease.jsonl",
        help="Output benchmark path (.jsonl recommended)",
    )
    disease_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of disease pairs to build",
    )
    disease_parser.add_argument("--seed", type=int, default=2026, help="Deterministic seed")

    # ── evaluate ─────────────────────────────────────────────────────────
    eval_parser = subparsers.add_parser(
        "evaluate", help="Evaluate a benchmark with one OpenAI-compatible model"
    )
    eval_parser.add_argument("--benchmark", type=Path, required=True)
    eval_parser.add_argument(
        "--model-name",
        type=str,
        required=True,
        help="Model id sent to the OpenAI-compatible chat-completions API",
    )
    eval_parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="API base URL (default: OPENAI_BASE_URL env or the SDK default endpoint)",
    )
    eval_parser.add_argument(
        "--api-key-env",
        type=str,
        default="OPENAI_API_KEY",
        help="Environment variable holding the API key (default: OPENAI_API_KEY)",
    )
    eval_parser.add_argument(
        "--request-kwargs",
        type=str,
        default=None,
        help="Optional JSON object of extra chat-completion request parameters",
    )
    eval_parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional label stored with the results (default: model name)",
    )
    eval_parser.add_argument("--output", type=Path, default=None, help="Result JSONL path")
    eval_parser.add_argument(
        "--task",
        type=str,
        choices=CONCEPT_TASKS,
        default=None,
        help="Only evaluate one concept task",
    )
    eval_parser.add_argument(
        "--expression",
        type=str,
        choices=PAIRED_EXPRESSIONS,
        default=None,
        help="Only evaluate one disease profile expression",
    )
    eval_parser.add_argument("--limit", type=int, default=None, help="Limit number of items")
    eval_parser.add_argument("--concurrency", type=int, default=EvaluationConfig.concurrency)
    eval_parser.add_argument(
        "--timeout", type=float, default=EvaluationConfig.request_timeout_seconds
    )
    eval_parser.add_argument("--max-retries", type=int, default=EvaluationConfig.max_retries)
    eval_parser.add_argument(
        "--checkpoint-every", type=int, default=EvaluationConfig.checkpoint_every
    )
    eval_parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Do not load already completed items from an existing output file",
    )
    eval_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the first prompt and item counts without calling any model API",
    )

    # ── analyze ──────────────────────────────────────────────────────────
    analyze_parser = subparsers.add_parser(
        "analyze", help="Analyze an evaluation result JSONL file"
    )
    analyze_parser.add_argument("--results", type=Path, required=True)
    analyze_parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR / "reports",
        help="Directory for JSON and Markdown reports",
    )
    analyze_parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Report base name (default: results file stem)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, dispatch the subcommand, and manage logging."""
    args = build_parser().parse_args(argv)
    command = args.command
    logger, _log_path = configure_logging(command)
    try:
        if command == "build-concept":
            return _handle_build_concept(args, logger)
        if command == "build-disease":
            return _handle_build_disease(args, logger)
        if command == "prepare-clinical-descriptions":
            return _handle_prepare_clinical_descriptions(args, logger)
        if command == "prepare-synonym-profiles":
            return _handle_prepare_synonym_profiles(args, logger)
        if command == "prepare-noise-diseases":
            return _handle_prepare_noise_diseases(args, logger)
        if command == "evaluate":
            return _handle_evaluate(args, logger)
        if command == "analyze":
            return _handle_analyze(args, logger)
        raise ValueError(f"Unknown command: {command}")
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - CLI reports any failure with traceback in log
        logger.exception("Command %s failed: %s", command, exc)
        return 1
    finally:
        close_logging(logger)


def _parse_request_kwargs(raw: str | None) -> dict[str, Any]:
    """Parse ``--request-kwargs`` as a JSON object of request parameters."""
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--request-kwargs must be valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("--request-kwargs must be a JSON object")
    return parsed


def _safe_filename_part(value: str) -> str:
    """Turn a model/run name into a filesystem-safe filename component."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned.strip("_ .") or "model"


def _parse_synonym_predicates(raw: str) -> tuple[str, ...]:
    """Parse a comma-separated synonym relation list and validate values."""
    allowed = {"exact", "broad", "narrow", "related"}
    values = tuple(part.strip().lower() for part in raw.split(",") if part.strip())
    unknown = [value for value in values if value not in allowed]
    if unknown:
        raise ValueError(f"Unknown synonym predicates: {unknown}; allowed: {sorted(allowed)}")
    if not values:
        raise ValueError("At least one synonym predicate is required")
    return values


def _handle_build_concept(args: argparse.Namespace, logger: Any) -> int:
    """Handle ``build-concept``."""
    hpo_path = resolve_hpo_file(args.hpo)
    logger.info("Loading HPO knowledge base from %s", hpo_path)
    kb = HPOKnowledgeBase.from_file(hpo_path)
    logger.info("Loaded %d HPO concepts", len(kb))

    curation_config = CurationConfig(
        min_label_length=args.min_label_length,
        max_label_length=args.max_label_length,
        min_definition_length=args.min_definition_length,
        synonym_predicates=_parse_synonym_predicates(args.synonym_predicates),
    )
    benchmark_config = BenchmarkConfig(seed=args.seed, options_per_item=args.options_per_item)
    result = build_concept_benchmark(
        kb,
        curation_config=curation_config,
        benchmark_config=benchmark_config,
        limit_per_task=args.limit,
    )
    output_path = write_benchmark(result, args.output)
    summary = {
        "output": str(output_path),
        "total_items": result.meta.get("total_items"),
        "built_by_task": result.meta.get("stats", {}).get("built_by_task"),
        "skipped_by_task": result.meta.get("stats", {}).get("skipped_by_task"),
        "curation": result.meta.get("stats", {}).get("curation"),
    }
    logger.info("Concept benchmark built: %s", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _handle_build_disease(args: argparse.Namespace, logger: Any) -> int:
    """Handle ``build-disease``."""
    disease_path = resolve_disease_file(args.diseases)
    logger.info("Loading phenotype-disease knowledge base from %s", disease_path)
    kb = DiseaseKnowledgeBase.from_file(disease_path)
    logger.info(
        "Loaded %d unique disease records (source stats: %s)",
        len(kb),
        kb.stats,
    )
    benchmark_config = BenchmarkConfig(seed=args.seed)
    result = build_disease_benchmark(
        kb, benchmark_config=benchmark_config, limit_pairs=args.limit
    )
    output_path = write_benchmark(result, args.output)
    stats = result.meta.get("stats", {})
    summary = {
        "output": str(output_path),
        "total_items": result.meta.get("total_items"),
        "pairs_built": stats.get("pairs_built"),
        "skipped_identical_profiles": stats.get("skipped_identical_profiles"),
        "skipped_duplicate_options": stats.get("skipped_duplicate_options"),
        "skipped_insufficient_options": stats.get("skipped_insufficient_options"),
    }
    logger.info("Disease benchmark built: %s", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _handle_prepare_clinical_descriptions(args: argparse.Namespace, logger: Any) -> int:
    """Handle ``prepare-clinical-descriptions``."""
    hpoa_path = resolve_hpoa_file(args.hpoa)
    hp_json_path = resolve_hpo_file(args.hp_json)
    logger.info("Building clinical descriptions from %s and %s", hpoa_path, hp_json_path)
    stats = run_prepare_clinical_descriptions(hpoa_path, hp_json_path, args.output)
    summary = {"output": str(args.output), **stats}
    logger.info("Clinical descriptions written: %s", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _handle_prepare_synonym_profiles(args: argparse.Namespace, logger: Any) -> int:
    """Handle ``prepare-synonym-profiles``."""
    logger.info("Adding synonym replacements to %s", args.input)
    stats = run_prepare_synonym_profiles(args.input, args.output, args.synonym_table)
    summary = {"output": str(args.output), **stats}
    logger.info("Synonym-replaced profiles written: %s", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _handle_prepare_noise_diseases(args: argparse.Namespace, logger: Any) -> int:
    """Handle ``prepare-noise-diseases``."""
    logger.info("Adding distractor diseases to %s", args.input)
    stats = run_prepare_noise_diseases(
        args.input,
        args.output,
        args.model,
        device=args.device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        top_k=args.top_k,
    )
    summary = {"output": str(args.output), **stats}
    logger.info("Disease master with distractors written: %s", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _default_results_path(args: argparse.Namespace) -> Path:
    """Derive a readable default results filename when ``--output`` is omitted."""
    benchmark_stem = args.benchmark.stem
    filter_suffix = ""
    if args.task:
        filter_suffix += f"_{args.task}"
    if args.expression:
        filter_suffix += f"_{args.expression}"
    model_part = _safe_filename_part(args.run_name or args.model_name)
    return (
        DEFAULT_ARTIFACT_DIR
        / "results"
        / f"results_{benchmark_stem}_{model_part}{filter_suffix}.jsonl"
    )


def _handle_evaluate(args: argparse.Namespace, logger: Any) -> int:
    """Handle ``evaluate`` (dry-run or live API calls)."""
    items = read_json_records(args.benchmark)
    if args.task:
        items = [item for item in items if item.get("task") == args.task]
    if args.expression:
        items = [item for item in items if item.get("expression") == args.expression]
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be >= 1")
        items = items[: args.limit]
    if not items:
        raise ValueError("No benchmark items matched the selected filters")

    output_path = args.output or _default_results_path(args)
    if args.dry_run:
        preview = items[0]["question"][:1000]
        summary = {
            "dry_run": True,
            "benchmark": str(args.benchmark),
            "model_name": args.model_name,
            "base_url": args.base_url,
            "n_items": len(items),
            "output_would_be": str(output_path),
            "first_prompt_preview": preview,
        }
        logger.info("Dry run: %d items, no API calls made", len(items))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    try:
        resolved = resolve_model_config(
            model_name=args.model_name,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            request_kwargs=_parse_request_kwargs(args.request_kwargs),
            run_label=args.run_name,
        )
    except MissingEnvironmentError as exc:
        logger.error("%s", exc)
        print(str(exc))
        return 2

    logger.info(
        "Prepared evaluation: model=%s endpoint=%s items=%d output=%s",
        resolved.model,
        resolved.base_url or "default",
        len(items),
        output_path,
    )

    async def execute() -> Any:
        client = AsyncChatClient(resolved)
        try:
            runner = EvaluationRunner(
                client,
                output_path,
                model_label=resolved.config_label,
                model_name=resolved.model,
                concurrency=args.concurrency,
                request_timeout=args.timeout,
                max_retries=args.max_retries,
                checkpoint_every=args.checkpoint_every,
                resume=not args.no_resume,
                logger=logger,
            )
            return await runner.run(items)
        finally:
            await client.close()

    summary = asyncio.run(execute())
    payload = summary.as_dict()
    payload["model"] = resolved.model
    payload["model_label"] = resolved.config_label
    logger.info("Evaluation summary: %s", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _handle_analyze(args: argparse.Namespace, logger: Any) -> int:
    """Handle ``analyze`` and write JSON + Markdown reports."""
    records = read_json_records(args.results)
    if not records:
        raise ValueError("Results file contains no records")
    run_label = str(records[0].get("model_label") or args.results.stem)
    is_disease = any(
        record.get("pair_id")
        or record.get("expression") in PAIRED_EXPRESSIONS
        or record.get("benchmark") == BENCHMARK_DISEASE
        for record in records
    )
    if is_disease:
        report = analyze_disease_results(records, run_label=run_label)
        markdown = render_disease_markdown(report)
    else:
        report = analyze_concept_results(records, run_label=run_label)
        markdown = render_concept_markdown(report)

    base_name = args.name or args.results.stem
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{base_name}.report.json"
    md_path = output_dir / f"{base_name}.report.md"
    write_json_atomic(json_path, report)
    ensure_parent(md_path)
    md_path.write_text(markdown, encoding="utf-8")
    logger.info("Report written: %s and %s", json_path, md_path)
    print(
        json.dumps(
            {
                "report_json": str(json_path),
                "report_markdown": str(md_path),
                "benchmark": report.get("benchmark"),
                "n_records": report.get("n_records"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
