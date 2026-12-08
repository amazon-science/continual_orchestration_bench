# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Command-line entry points for stream construction and validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .campaign import validate_campaign_episode, validate_compiled_campaign_stream
from .campaign_analysis import analyze_campaign_result
from .campaign_author import BedrockCampaignAuthor
from .campaign_report import write_campaign_report
from .campaign_runner import run_campaign_episode
from .campaign_stream import (
    DEFAULT_CAMPAIGN_STREAM,
    build_reference_campaign_stream,
    freeze_campaign_stream,
    load_campaign_stream,
)
from .campaign_stream_runner import run_campaign_continual_stream
from .candidate_capability_runner import (
    rescore_derived_shock_continual,
    rescore_harder_native_continual,
    rescore_harder_native_pilot_capability,
    rescore_native_expansion_capability,
    rescore_unified_continual,
    run_candidate_capability,
    run_derived_shock_continual,
    run_harder_native_continual,
    run_harder_native_pilot_capability,
    run_native_expansion_capability,
    run_unified_continual,
)
from .candidate_method import load_candidate_method_factory
from .candidate_selection import (
    candidate_selection_manifest,
    validate_candidate_selection_gate,
)
from .candidate_wording_author import (
    DEFAULT_CANDIDATE_WORDING,
    BedrockCandidateWordingAuthor,
    freeze_candidate_wording,
)
from .continual_aggregate import aggregate_continual_analyses
from .continual_aggregate_report import write_continual_aggregate_report
from .continual_analysis import analyze_continual_result
from .continual_report import write_continual_report
from .continual_runner import run_continual_stream
from .continual_stream import FamilyStreams, validate_manifest_stream
from .derived_shock_continual import (
    ExperimentArm,
    derived_shock_continual_manifest,
    validate_derived_shock_continual_gate,
)
from .families import EXPOSED_MCPS, validate_seed_contracts
from .finance import validate_compiled_finance_stream
from .finance_author import BedrockFinanceAuthor
from .finance_stream import (
    DEFAULT_FINANCE_STREAM,
    build_reference_finance_stream,
    freeze_finance_stream,
    load_finance_stream,
)
from .harder_native_continual import (
    harder_native_continual_manifest,
    validate_harder_native_continual_gate,
)
from .harder_native_pilot import (
    harder_native_pilot_manifest,
    validate_harder_native_pilot_gate,
)
from .harder_native_pilot_report import (
    write_harder_native_pilot_report,
)
from .meeting import validate_compiled_meeting_stream
from .meeting_author import BedrockMeetingAuthor
from .meeting_stream import (
    DEFAULT_MEETING_STREAM,
    build_reference_meeting_stream,
    freeze_meeting_stream,
    load_meeting_stream,
)
from .models import (
    AUTHOR_MODEL_ID,
    EVALUATOR_MODEL_ID,
    Arm,
    PolicyVersion,
)
from .native_calibration import (
    HARD_NATIVE_SCREENING_MCPS,
    HARD_NATIVE_TASKS,
    NEAR_SOLVABLE_NATIVE_CORE,
    validate_hard_native_slice,
)
from .native_calibration_report import write_hard_native_report
from .native_calibration_runner import (
    DEFAULT_NATIVE_MAX_TOKENS,
    run_hard_native_calibration,
)
from .native_expansion import (
    native_expansion_manifest,
    validate_native_expansion_gate,
)
from .privileged_retrieval_runner import (
    PrivilegedBenchmark,
    run_privileged_retrieval,
)
from .schedule import build_full_manifest, build_smoke_manifest
from .stale_invoice import (
    build_continual_stale_invoice_surfaces,
    continual_stale_invoice_stream_manifest,
    stale_invoice_stream_manifest,
    validate_continual_stale_invoice_stream,
    validate_stale_invoice_stream,
)
from .stale_invoice_author import (
    DEFAULT_STALE_INVOICE_WORDING,
    BedrockStaleInvoiceWordingAuthor,
    freeze_stale_invoice_wording,
)
from .stale_invoice_comparison_report import (
    write_stale_invoice_comparison_report,
)
from .stale_invoice_report import write_stale_invoice_report
from .stale_invoice_runner import (
    DEFAULT_STALE_INVOICE_CURRENT_EPISODE_RESERVE_TOKENS,
    DEFAULT_STALE_INVOICE_MAX_CONTEXT_TOKENS,
    run_continual_stale_invoice_icl_stream,
    run_continual_stale_invoice_stateless_stream,
    run_stale_invoice_stateless_stream,
)
from .support import validate_compiled_support_stream
from .support_author import BedrockSupportAuthor
from .support_stream import (
    DEFAULT_SUPPORT_STREAM,
    build_reference_support_stream,
    freeze_support_stream,
    load_support_stream,
)
from .unified_continual import (
    unified_continual_manifest,
    validate_unified_continual_gate,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SMOKE_MANIFEST = REPOSITORY_ROOT / "data" / "manifests" / "smoke.json"
DEFAULT_FULL_MANIFEST = REPOSITORY_ROOT / "data" / "manifests" / "full.json"
DEFAULT_STALE_INVOICE_STREAM = (
    REPOSITORY_ROOT / "data" / "stale_invoice" / "reference_2x2.json"
)
DEFAULT_CONTINUAL_STALE_INVOICE_STREAM = (
    REPOSITORY_ROOT / "data" / "stale_invoice" / "continual_8x8.json"
)
DEFAULT_CANDIDATE_SELECTION_GATE = (
    REPOSITORY_ROOT
    / "data"
    / "candidate_selection"
    / "selection_gate.json"
)
DEFAULT_NATIVE_EXPANSION_GATE = (
    REPOSITORY_ROOT
    / "data"
    / "candidate_selection"
    / "native_expansion_2x2_gate.json"
)
DEFAULT_HARDER_NATIVE_PILOT_GATE = (
    REPOSITORY_ROOT
    / "data"
    / "candidate_selection"
    / "harder_native_2x2_gate.json"
)
DEFAULT_HARDER_NATIVE_CONTINUAL_GATE = (
    REPOSITORY_ROOT
    / "data"
    / "candidate_selection"
    / "harder_native_continual_8x8_gate.json"
)
DEFAULT_DERIVED_SHOCK_CONTINUAL_GATE = (
    REPOSITORY_ROOT
    / "data"
    / "candidate_selection"
    / "derived_shock_paired_2x16_gate.json"
)
DEFAULT_UNIFIED_CONTINUAL_GATE = (
    REPOSITORY_ROOT
    / "data"
    / "candidate_selection"
    / "unified_continual_8x8_gate.json"
)


def _write_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )


def _create_manifest(args: argparse.Namespace) -> int:
    if args.full:
        manifest = build_full_manifest(schedule_seed=args.seed)
        output = args.output or DEFAULT_FULL_MANIFEST
    else:
        manifest = build_smoke_manifest(schedule_seed=args.seed)
        output = args.output or DEFAULT_SMOKE_MANIFEST
    _write_json(manifest.to_dict(), output)
    print(
        json.dumps(
            {
                "output": str(output),
                "stream_name": manifest.stream_name,
                "episode_count_per_arm": (manifest.episode_count_per_arm),
                "total_evaluated_runs": manifest.total_evaluated_runs,
                "author_model_id": manifest.author_model_id,
                "evaluator_model_id": manifest.evaluator_model_id,
            },
            indent=2,
        )
    )
    return 0


def _validate_seeds(_: argparse.Namespace) -> int:
    result = validate_seed_contracts()
    print(json.dumps(result, indent=2))
    return 0 if result["accepted"] else 1


def _create_candidate_selection_gate(args: argparse.Namespace) -> int:
    output = args.output or DEFAULT_CANDIDATE_SELECTION_GATE
    result = validate_candidate_selection_gate()
    if not result["accepted"]:
        raise SystemExit("Candidate selection failed executable validation")
    _write_json(result, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "accepted": result["accepted"],
                **result["summary"],
            },
            indent=2,
        )
    )
    return 0


def _validate_candidate_selection_gate(_: argparse.Namespace) -> int:
    result = validate_candidate_selection_gate()
    print(
        json.dumps(
            {
                "accepted": result["accepted"],
                **result["summary"],
                "families": result["families"],
            },
            indent=2,
        )
    )
    return 0 if result["accepted"] else 1


def _show_candidate_selection_manifest(_: argparse.Namespace) -> int:
    print(json.dumps(candidate_selection_manifest(), indent=2))
    return 0


def _create_native_expansion_gate(args: argparse.Namespace) -> int:
    output = args.output or DEFAULT_NATIVE_EXPANSION_GATE
    result = validate_native_expansion_gate()
    if not result["accepted"]:
        raise SystemExit("Native expansion failed executable validation")
    _write_json(result, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "accepted": result["accepted"],
                **result["summary"],
            },
            indent=2,
        )
    )
    return 0


def _validate_native_expansion_gate(_: argparse.Namespace) -> int:
    result = validate_native_expansion_gate()
    print(
        json.dumps(
            {
                "accepted": result["accepted"],
                **result["summary"],
                "pair_checks": result["pair_checks"],
            },
            indent=2,
        )
    )
    return 0 if result["accepted"] else 1


def _show_native_expansion_manifest(_: argparse.Namespace) -> int:
    print(json.dumps(native_expansion_manifest(), indent=2))
    return 0


def _create_harder_native_pilot_gate(args: argparse.Namespace) -> int:
    output = args.output or DEFAULT_HARDER_NATIVE_PILOT_GATE
    result = validate_harder_native_pilot_gate()
    if not result["accepted"]:
        raise SystemExit("Harder native pilot failed executable validation")
    _write_json(result, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "accepted": result["accepted"],
                **result["summary"],
            },
            indent=2,
        )
    )
    return 0


def _validate_harder_native_pilot_gate(_: argparse.Namespace) -> int:
    result = validate_harder_native_pilot_gate()
    print(
        json.dumps(
            {
                "accepted": result["accepted"],
                **result["summary"],
                "pair_checks": result["pair_checks"],
            },
            indent=2,
        )
    )
    return 0 if result["accepted"] else 1


def _show_harder_native_pilot_manifest(_: argparse.Namespace) -> int:
    print(json.dumps(harder_native_pilot_manifest(), indent=2))
    return 0


def _create_harder_native_continual_gate(
    args: argparse.Namespace,
) -> int:
    output = args.output or DEFAULT_HARDER_NATIVE_CONTINUAL_GATE
    result = validate_harder_native_continual_gate()
    if not result["accepted"]:
        raise SystemExit(
            "Harder native continual stream failed executable validation"
        )
    _write_json(result, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "accepted": result["accepted"],
                **result["summary"],
            },
            indent=2,
        )
    )
    return 0


def _validate_harder_native_continual_gate(
    _: argparse.Namespace,
) -> int:
    result = validate_harder_native_continual_gate()
    print(
        json.dumps(
            {
                "accepted": result["accepted"],
                **result["summary"],
                "branch_balance": result["branch_balance"],
                "pair_checks": result["pair_checks"],
            },
            indent=2,
        )
    )
    return 0 if result["accepted"] else 1


def _show_harder_native_continual_manifest(
    _: argparse.Namespace,
) -> int:
    print(json.dumps(harder_native_continual_manifest(), indent=2))
    return 0


def _create_derived_shock_continual_gate(
    args: argparse.Namespace,
) -> int:
    output = args.output or DEFAULT_DERIVED_SHOCK_CONTINUAL_GATE
    result = validate_derived_shock_continual_gate()
    if not result["accepted"]:
        raise SystemExit(
            "Derived shock paired stream failed executable validation"
        )
    _write_json(result, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "accepted": result["accepted"],
                **result["summary"],
            },
            indent=2,
        )
    )
    return 0


def _validate_derived_shock_continual_gate(
    _: argparse.Namespace,
) -> int:
    result = validate_derived_shock_continual_gate()
    print(
        json.dumps(
            {
                "accepted": result["accepted"],
                **result["summary"],
                "pair_checks": result["pair_checks"],
            },
            indent=2,
        )
    )
    return 0 if result["accepted"] else 1


def _show_derived_shock_continual_manifest(
    _: argparse.Namespace,
) -> int:
    print(json.dumps(derived_shock_continual_manifest(), indent=2))
    return 0


def _create_unified_continual_gate(args: argparse.Namespace) -> int:
    output = args.output or DEFAULT_UNIFIED_CONTINUAL_GATE
    result = validate_unified_continual_gate()
    if not result["accepted"]:
        raise SystemExit(
            "Unified 128-episode benchmark failed executable validation"
        )
    _write_json(result, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "accepted": result["accepted"],
                **result["summary"],
            },
            indent=2,
        )
    )
    return 0


def _validate_unified_continual_gate(
    _: argparse.Namespace,
) -> int:
    result = validate_unified_continual_gate()
    print(
        json.dumps(
            {
                "accepted": result["accepted"],
                **result["summary"],
                "schedule_checks": result["schedule_checks"],
            },
            indent=2,
        )
    )
    return 0 if result["accepted"] else 1


def _show_unified_continual_manifest(
    _: argparse.Namespace,
) -> int:
    print(json.dumps(unified_continual_manifest(), indent=2))
    return 0


def _run_candidate_capability(args: argparse.Namespace) -> int:
    if not args.run_bedrock:
        raise SystemExit("Refusing paid Sonnet calls without --run-bedrock")

    def progress(event: dict[str, Any]) -> None:
        print(json.dumps(event), flush=True)

    artifact, output = run_candidate_capability(
        episode_indices=args.episodes,
        model_id=args.model_id,
        region_name=args.region,
        profile_name=args.profile,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        output=args.output,
        resume=args.resume,
        method_factory=load_candidate_method_factory(args.method),
        progress_callback=progress,
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "summary": artifact["summary"],
            },
            indent=2,
        )
    )
    return 0


def _run_native_expansion_capability(args: argparse.Namespace) -> int:
    if not args.run_bedrock:
        raise SystemExit("Refusing paid Sonnet calls without --run-bedrock")

    def progress(event: dict[str, Any]) -> None:
        print(json.dumps(event), flush=True)

    artifact, output = run_native_expansion_capability(
        episode_indices=args.episodes,
        model_id=args.model_id,
        region_name=args.region,
        profile_name=args.profile,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        output=args.output,
        resume=args.resume,
        method_factory=load_candidate_method_factory(args.method),
        progress_callback=progress,
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "summary": artifact["summary"],
            },
            indent=2,
        )
    )
    return 0


def _run_harder_native_pilot_capability(args: argparse.Namespace) -> int:
    if not args.run_bedrock:
        raise SystemExit("Refusing paid Sonnet calls without --run-bedrock")

    def progress(event: dict[str, Any]) -> None:
        print(json.dumps(event), flush=True)

    artifact, output = run_harder_native_pilot_capability(
        episode_indices=args.episodes,
        model_id=args.model_id,
        region_name=args.region,
        profile_name=args.profile,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        output=args.output,
        resume=args.resume,
        method_factory=load_candidate_method_factory(args.method),
        progress_callback=progress,
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "summary": artifact["summary"],
            },
            indent=2,
        )
    )
    return 0


def _run_harder_native_continual(args: argparse.Namespace) -> int:
    if not args.run_bedrock:
        raise SystemExit("Refusing paid Sonnet calls without --run-bedrock")

    def progress(event: dict[str, Any]) -> None:
        print(json.dumps(event), flush=True)

    artifact, output = run_harder_native_continual(
        episode_indices=args.episodes,
        model_id=args.model_id,
        region_name=args.region,
        profile_name=args.profile,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        output=args.output,
        resume=args.resume,
        method_factory=load_candidate_method_factory(args.method),
        progress_callback=progress,
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "summary": artifact["summary"],
            },
            indent=2,
        )
    )
    return 0


def _run_derived_shock_continual(args: argparse.Namespace) -> int:
    if not args.run_bedrock:
        raise SystemExit("Refusing paid Sonnet calls without --run-bedrock")

    def progress(event: dict[str, Any]) -> None:
        print(json.dumps(event), flush=True)

    artifact, output = run_derived_shock_continual(
        experiment_arm=ExperimentArm(args.experiment_arm),
        episode_indices=args.episodes,
        model_id=args.model_id,
        region_name=args.region,
        profile_name=args.profile,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        output=args.output,
        resume=args.resume,
        method_factory=load_candidate_method_factory(args.method),
        progress_callback=progress,
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "experiment_arm": args.experiment_arm,
                "summary": artifact["summary"],
            },
            indent=2,
        )
    )
    return 0


def _run_unified_continual(args: argparse.Namespace) -> int:
    if not args.run_bedrock:
        raise SystemExit("Refusing paid Sonnet calls without --run-bedrock")

    def progress(event: dict[str, Any]) -> None:
        print(json.dumps(event), flush=True)

    artifact, output = run_unified_continual(
        episode_indices=args.episodes,
        model_id=args.model_id,
        region_name=args.region,
        profile_name=args.profile,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        output=args.output,
        resume=args.resume,
        method_factory=load_candidate_method_factory(args.method),
        progress_callback=progress,
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "summary": artifact["summary"],
            },
            indent=2,
        )
    )
    return 0


def _run_privileged_retrieval(args: argparse.Namespace) -> int:
    if not args.run_bedrock:
        raise SystemExit("Refusing paid model calls without --run-bedrock")

    def progress(event: dict[str, Any]) -> None:
        print(json.dumps(event), flush=True)

    artifact, output = run_privileged_retrieval(
        benchmark_name=PrivilegedBenchmark(args.benchmark),
        episode_indices=args.episodes,
        model_id=args.model_id,
        region_name=args.region,
        profile_name=args.profile,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        output=args.output,
        resume=args.resume,
        progress_callback=progress,
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "benchmark": args.benchmark,
                "privileged": True,
                "summary": artifact["summary"],
            },
            indent=2,
        )
    )
    return 0


def _rescore_native_expansion_capability(
    args: argparse.Namespace,
) -> int:
    artifact, output = rescore_native_expansion_capability(
        input_path=args.input,
        output_path=args.output,
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "summary": artifact["summary"],
                "evaluation_history": artifact["evaluation_history"],
            },
            indent=2,
        )
    )
    return 0


def _rescore_harder_native_pilot_capability(
    args: argparse.Namespace,
) -> int:
    artifact, output = rescore_harder_native_pilot_capability(
        input_path=args.input,
        output_path=args.output,
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "summary": artifact["summary"],
                "evaluation_history": artifact["evaluation_history"],
            },
            indent=2,
        )
    )
    return 0


def _rescore_harder_native_continual(
    args: argparse.Namespace,
) -> int:
    artifact, output = rescore_harder_native_continual(
        input_path=args.input,
        output_path=args.output,
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "summary": artifact["summary"],
                "evaluation_history": artifact["evaluation_history"],
            },
            indent=2,
        )
    )
    return 0


def _rescore_derived_shock_continual(
    args: argparse.Namespace,
) -> int:
    artifact, output = rescore_derived_shock_continual(
        experiment_arm=ExperimentArm(args.experiment_arm),
        input_path=args.input,
        output_path=args.output,
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "experiment_arm": args.experiment_arm,
                "summary": artifact["summary"],
                "evaluation_history": artifact["evaluation_history"],
            },
            indent=2,
        )
    )
    return 0


def _rescore_unified_continual(
    args: argparse.Namespace,
) -> int:
    artifact, output = rescore_unified_continual(
        input_path=args.input,
        output_path=args.output,
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "summary": artifact["summary"],
                "evaluation_history": artifact["evaluation_history"],
            },
            indent=2,
        )
    )
    return 0


def _report_harder_native_pilot_capability(
    args: argparse.Namespace,
) -> int:
    artifact = json.loads(args.input.read_text(encoding="utf-8"))
    output = args.output or (
        REPOSITORY_ROOT / "reports" / f"{args.input.stem}.html"
    )
    write_harder_native_pilot_report(
        artifact,
        output,
        source_name=str(args.input),
    )
    print(json.dumps({"report_output": str(output)}, indent=2))
    return 0


def _author_candidate_wording(args: argparse.Namespace) -> int:
    if not args.run_bedrock:
        raise SystemExit("Refusing paid Opus calls without --run-bedrock")
    artifact = BedrockCandidateWordingAuthor(
        model_id=args.model_id,
        region_name=args.region,
        profile_name=args.profile,
    ).author()
    output = args.output or DEFAULT_CANDIDATE_WORDING
    freeze_candidate_wording(artifact, output)
    print(
        json.dumps(
            {
                "output": str(output),
                **artifact.metadata(),
            },
            indent=2,
        )
    )
    return 0


def _validate_hard_native(args: argparse.Namespace) -> int:
    task_names = (
        NEAR_SOLVABLE_NATIVE_CORE
        if args.near_solvable_core
        else tuple(args.tasks or HARD_NATIVE_TASKS)
    )
    if args.limit is not None:
        task_names = task_names[: args.limit]
    exposed_mcps = (
        HARD_NATIVE_SCREENING_MCPS
        if args.screening_catalog
        else EXPOSED_MCPS
    )
    result = validate_hard_native_slice(
        task_names,
        exposed_mcps=exposed_mcps,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["accepted"] else 1


def _create_stale_invoice_stream(args: argparse.Namespace) -> int:
    output = args.output or DEFAULT_STALE_INVOICE_STREAM
    manifest = stale_invoice_stream_manifest()
    _write_json(manifest, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "episode_count": manifest["episode_count"],
                "shock_episode": manifest["shock_episode"],
                "matched_pairs": manifest["matched_pairs"],
            },
            indent=2,
        )
    )
    return 0


def _validate_stale_invoice_stream(_: argparse.Namespace) -> int:
    result = validate_stale_invoice_stream()
    print(json.dumps(result, indent=2))
    return 0 if result["accepted"] else 1


def _create_continual_stale_invoice_stream(args: argparse.Namespace) -> int:
    output = args.output or DEFAULT_CONTINUAL_STALE_INVOICE_STREAM
    manifest = continual_stale_invoice_stream_manifest()
    _write_json(manifest, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "episode_count": manifest["episode_count"],
                "shock_episode": manifest["shock_episode"],
                "matched_pairs": manifest["matched_pairs"],
            },
            indent=2,
        )
    )
    return 0


def _validate_continual_stale_invoice_stream(_: argparse.Namespace) -> int:
    result = validate_continual_stale_invoice_stream()
    print(json.dumps(result, indent=2))
    return 0 if result["accepted"] else 1


def _author_continual_stale_invoice_wording(args: argparse.Namespace) -> int:
    if not args.run_bedrock:
        raise SystemExit("Refusing paid Opus calls without --run-bedrock")
    artifact = BedrockStaleInvoiceWordingAuthor(
        model_id=args.model_id,
        region_name=args.region,
        profile_name=args.profile,
    ).author()
    surfaces = build_continual_stale_invoice_surfaces(artifact.requests)
    validation = validate_continual_stale_invoice_stream(
        surfaces,
        wording_metadata=artifact.metadata(),
    )
    if not validation["accepted"]:
        raise SystemExit("Authored wording failed executable stream validation")
    wording_output = args.output or DEFAULT_STALE_INVOICE_WORDING
    manifest_output = args.manifest_output or DEFAULT_CONTINUAL_STALE_INVOICE_STREAM
    freeze_stale_invoice_wording(artifact, wording_output)
    _write_json(
        continual_stale_invoice_stream_manifest(
            surfaces,
            wording_metadata=artifact.metadata(),
        ),
        manifest_output,
    )
    print(
        json.dumps(
            {
                "wording_output": str(wording_output),
                "manifest_output": str(manifest_output),
                **artifact.metadata(),
                "stream_accepted": True,
            },
            indent=2,
        )
    )
    return 0


def _run_stale_invoice_stream(args: argparse.Namespace) -> int:
    if not args.run_bedrock:
        raise SystemExit("Refusing paid Sonnet calls without --run-bedrock")

    def progress(event: dict[str, Any]) -> None:
        print(json.dumps(event), flush=True)

    artifact, output = run_stale_invoice_stateless_stream(
        model_id=args.model_id,
        region_name=args.region,
        profile_name=args.profile,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        output=args.output,
        resume=args.resume,
        progress_callback=progress,
    )
    report_output = args.report_output or (
        REPOSITORY_ROOT / "reports" / f"{output.stem}.html"
    )
    write_stale_invoice_report(
        artifact,
        report_output,
        source_name=str(output),
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "report_output": str(report_output),
                "summary": artifact["summary"],
            },
            indent=2,
        )
    )
    return 0


def _run_continual_stale_invoice_stream(args: argparse.Namespace) -> int:
    if not args.run_bedrock:
        raise SystemExit("Refusing paid Sonnet calls without --run-bedrock")

    def progress(event: dict[str, Any]) -> None:
        print(json.dumps(event), flush=True)

    artifact, output = run_continual_stale_invoice_stateless_stream(
        model_id=args.model_id,
        region_name=args.region,
        profile_name=args.profile,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        output=args.output,
        resume=args.resume,
        progress_callback=progress,
    )
    report_output = args.report_output or (
        REPOSITORY_ROOT / "reports" / f"{output.stem}.html"
    )
    write_stale_invoice_report(
        artifact,
        report_output,
        source_name=str(output),
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "report_output": str(report_output),
                "summary": artifact["summary"],
            },
            indent=2,
        )
    )
    return 0


def _run_continual_stale_invoice_icl(args: argparse.Namespace) -> int:
    if not args.run_bedrock:
        raise SystemExit("Refusing paid Sonnet calls without --run-bedrock")

    def progress(event: dict[str, Any]) -> None:
        print(json.dumps(event), flush=True)

    artifact, output = run_continual_stale_invoice_icl_stream(
        model_id=args.model_id,
        region_name=args.region,
        profile_name=args.profile,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        max_context_tokens=args.max_context_tokens,
        current_episode_reserve_tokens=(
            args.current_episode_reserve_tokens
        ),
        output=args.output,
        resume=args.resume,
        progress_callback=progress,
    )
    report_output = args.report_output or (
        REPOSITORY_ROOT / "reports" / f"{output.stem}.html"
    )
    write_stale_invoice_report(
        artifact,
        report_output,
        source_name=str(output),
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "report_output": str(report_output),
                "summary": artifact["summary"],
            },
            indent=2,
        )
    )
    return 0


def _report_stale_invoice_result(args: argparse.Namespace) -> int:
    artifact = json.loads(args.input.read_text(encoding="utf-8"))
    output = args.output or (
        REPOSITORY_ROOT / "reports" / f"{args.input.stem}.html"
    )
    write_stale_invoice_report(
        artifact,
        output,
        source_name=str(args.input),
    )
    print(json.dumps({"report_output": str(output)}, indent=2))
    return 0


def _report_stale_invoice_comparison(args: argparse.Namespace) -> int:
    stateless = json.loads(args.stateless.read_text(encoding="utf-8"))
    icl = json.loads(args.icl.read_text(encoding="utf-8"))
    output = args.output or (
        REPOSITORY_ROOT
        / "reports"
        / "stale-invoice-8x8-stateless-vs-icl-sonnet5.html"
    )
    write_stale_invoice_comparison_report(
        stateless,
        icl,
        output,
        stateless_source=str(args.stateless),
        icl_source=str(args.icl),
    )
    print(json.dumps({"report_output": str(output)}, indent=2))
    return 0


def _run_hard_native(args: argparse.Namespace) -> int:
    if not args.run_bedrock:
        raise SystemExit("Refusing paid Sonnet calls without --run-bedrock")
    task_names = (
        NEAR_SOLVABLE_NATIVE_CORE
        if args.near_solvable_core
        else tuple(args.tasks or HARD_NATIVE_TASKS)
    )
    if args.limit is not None:
        task_names = task_names[: args.limit]
    if not task_names:
        raise SystemExit("At least one calibration task is required")

    def progress(event: dict[str, Any]) -> None:
        print(json.dumps(event), flush=True)

    artifact, output = run_hard_native_calibration(
        task_names=task_names,
        model_id=args.model_id,
        region_name=args.region,
        profile_name=args.profile,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        output=args.output,
        resume=args.resume,
        exposed_mcps=(
            HARD_NATIVE_SCREENING_MCPS
            if args.screening_catalog
            else EXPOSED_MCPS
        ),
        progress_callback=progress,
    )
    report_output = args.report_output or (
        REPOSITORY_ROOT / "reports" / f"{output.stem}.html"
    )
    write_hard_native_report(
        artifact,
        report_output,
        source_name=str(output),
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "report_output": str(report_output),
                "summary": artifact["summary"],
            },
            indent=2,
        )
    )
    return 0


def _report_hard_native(args: argparse.Namespace) -> int:
    artifact = json.loads(args.input.read_text(encoding="utf-8"))
    output = args.output or (
        REPOSITORY_ROOT / "reports" / f"{args.input.stem}.html"
    )
    write_hard_native_report(
        artifact,
        output,
        source_name=str(args.input),
    )
    print(json.dumps({"report_output": str(output)}, indent=2))
    return 0


def _validate_campaign(args: argparse.Namespace) -> int:
    versions = (
        (PolicyVersion.A, PolicyVersion.B)
        if args.policy == "both"
        else (PolicyVersion(args.policy),)
    )
    episodes = [
        validate_campaign_episode(
            variant_index=args.variant,
            policy_version=version,
        )
        for version in versions
    ]
    result = {
        "accepted": all(item["accepted"] for item in episodes),
        "episodes": episodes,
    }
    print(json.dumps(result, indent=2))
    return 0 if result["accepted"] else 1


def _run_campaign(args: argparse.Namespace) -> int:
    if not args.run_bedrock:
        raise SystemExit("Refusing paid model calls without --run-bedrock")
    artifact, output = run_campaign_episode(
        variant_index=args.variant,
        policy_version=PolicyVersion(args.policy),
        model_id=args.model_id,
        region_name=args.region,
        profile_name=args.profile,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        output=args.output,
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "episode": artifact["episode"],
                "score": artifact["score"],
                "metrics": artifact["execution"]["metrics"],
                "tool_calls": artifact["execution"]["tool_calls"],
                "error_tool_calls": artifact["execution"]["error_tool_calls"],
            },
            indent=2,
        )
    )
    return 0


def _author_campaign_stream(args: argparse.Namespace) -> int:
    if not args.run_bedrock:
        raise SystemExit("Refusing paid Opus calls without --run-bedrock")
    stream = BedrockCampaignAuthor(
        model_id=args.model_id,
        region_name=args.region,
        profile_name=args.profile,
    ).author()
    validation = validate_compiled_campaign_stream(stream)
    if not validation["accepted"]:
        raise SystemExit("Authored campaign stream failed validation")
    freeze_campaign_stream(stream, args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "author_model_id": stream.author_model_id,
                "episode_count": len(stream.episodes),
                "shock_episode": stream.shock_episode,
                "accepted": validation["accepted"],
            },
            indent=2,
        )
    )
    return 0


def _validate_campaign_stream(args: argparse.Namespace) -> int:
    stream = (
        build_reference_campaign_stream() if args.reference else load_campaign_stream(args.input)
    )
    validation = validate_compiled_campaign_stream(stream)
    print(json.dumps(validation, indent=2))
    return 0 if validation["accepted"] else 1


def _author_meeting_stream(args: argparse.Namespace) -> int:
    if not args.run_bedrock:
        raise SystemExit("Refusing paid Opus calls without --run-bedrock")
    stream = BedrockMeetingAuthor(
        model_id=args.model_id,
        region_name=args.region,
        profile_name=args.profile,
    ).author()
    validation = validate_compiled_meeting_stream(stream.episodes)
    if not validation["accepted"]:
        raise SystemExit("Authored meeting stream failed validation")
    freeze_meeting_stream(stream, args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "author_model_id": stream.author_model_id,
                "episode_count": len(stream.episodes),
                "shock_episode": stream.shock_episode,
                "accepted": validation["accepted"],
            },
            indent=2,
        )
    )
    return 0


def _validate_meeting_stream(args: argparse.Namespace) -> int:
    stream = (
        build_reference_meeting_stream()
        if args.reference
        else load_meeting_stream(args.input)
    )
    validation = validate_compiled_meeting_stream(stream.episodes)
    print(json.dumps(validation, indent=2))
    return 0 if validation["accepted"] else 1


def _validate_finance_stream(args: argparse.Namespace) -> int:
    stream = (
        build_reference_finance_stream()
        if args.reference
        else load_finance_stream(args.input)
    )
    validation = validate_compiled_finance_stream(stream.episodes)
    print(json.dumps(validation, indent=2))
    return 0 if validation["accepted"] else 1


def _author_finance_stream(args: argparse.Namespace) -> int:
    if not args.run_bedrock:
        raise SystemExit("Refusing paid Opus calls without --run-bedrock")
    stream = BedrockFinanceAuthor(
        model_id=args.model_id,
        region_name=args.region,
        profile_name=args.profile,
    ).author()
    validation = validate_compiled_finance_stream(stream.episodes)
    if not validation["accepted"]:
        raise SystemExit("Authored finance stream failed validation")
    freeze_finance_stream(stream, args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "author_model_id": stream.author_model_id,
                "episode_count": len(stream.episodes),
                "shock_episode": stream.shock_episode,
                "accepted": validation["accepted"],
            },
            indent=2,
        )
    )
    return 0


def _validate_support_stream(args: argparse.Namespace) -> int:
    stream = (
        build_reference_support_stream()
        if args.reference
        else load_support_stream(args.input)
    )
    validation = validate_compiled_support_stream(stream.episodes)
    print(json.dumps(validation, indent=2))
    return 0 if validation["accepted"] else 1


def _author_support_stream(args: argparse.Namespace) -> int:
    if not args.run_bedrock:
        raise SystemExit("Refusing paid Opus calls without --run-bedrock")
    stream = BedrockSupportAuthor(
        model_id=args.model_id,
        region_name=args.region,
        profile_name=args.profile,
    ).author()
    validation = validate_compiled_support_stream(stream.episodes)
    if not validation["accepted"]:
        raise SystemExit("Authored support stream failed validation")
    freeze_support_stream(stream, args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "author_model_id": stream.author_model_id,
                "episode_count": len(stream.episodes),
                "shock_episode": stream.shock_episode,
                "accepted": validation["accepted"],
            },
            indent=2,
        )
    )
    return 0


def _family_streams(args: argparse.Namespace) -> FamilyStreams:
    if getattr(args, "reference", False):
        return FamilyStreams.reference()
    return FamilyStreams.load(
        campaign_path=args.campaign_input,
        meeting_path=args.meeting_input,
        finance_path=args.finance_input,
        support_path=args.support_input,
    )


def _validate_smoke_stream(args: argparse.Namespace) -> int:
    manifest = build_smoke_manifest(schedule_seed=args.seed)
    validation = validate_manifest_stream(manifest, _family_streams(args))
    print(json.dumps(validation, indent=2))
    return 0 if validation["accepted"] else 1


def _first_policy_b_indices(args: argparse.Namespace) -> tuple[int, ...]:
    manifest = build_smoke_manifest(schedule_seed=args.seed)
    first_by_family: dict[str, int] = {}
    for episode in manifest.episodes:
        if (
            episode.policy_version == PolicyVersion.B
            and episode.family_id not in first_by_family
        ):
            first_by_family[episode.family_id] = episode.episode_index
    if len(first_by_family) != len(manifest.families):
        raise ValueError("Smoke manifest is missing a Policy B family episode")
    return tuple(sorted(first_by_family.values()))


def _progress(value: dict[str, Any]) -> None:
    print(json.dumps({"progress": value}, separators=(",", ":")), flush=True)


def _run_smoke_stream(args: argparse.Namespace) -> int:
    if not args.run_bedrock:
        raise SystemExit("Refusing paid Sonnet calls without --run-bedrock")
    manifest = build_smoke_manifest(schedule_seed=args.seed)
    streams = _family_streams(args)
    if args.capability_check:
        if args.episodes is not None:
            raise SystemExit("--capability-check cannot be combined with --episodes")
        arms = (Arm.FLAT_STATELESS,)
        episode_indices = _first_policy_b_indices(args)
    else:
        arms = (
            tuple(Arm(value) for value in args.arms)
            if args.arms is not None
            else (
                (Arm.FLAT_STATELESS, Arm.FLAT_ICL)
                if args.replicate_id % 2 == 0
                else (Arm.FLAT_ICL, Arm.FLAT_STATELESS)
            )
        )
        episode_indices = args.episodes
    artifact, output = run_continual_stream(
        manifest=manifest,
        streams=streams,
        arms=arms,
        episode_indices=episode_indices,
        replicate_id=args.replicate_id,
        model_id=args.model_id,
        region_name=args.region,
        profile_name=args.profile,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        max_context_tokens=args.max_context_tokens,
        current_episode_reserve_tokens=args.current_episode_reserve_tokens,
        output=args.output,
        resume=args.resume,
        progress_callback=_progress,
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "replicate_id": args.replicate_id,
                "summaries": {
                    arm: value["summary"]
                    for arm, value in artifact["arms"].items()
                },
                "paired_summary": artifact["paired_summary"],
                "errors": artifact["errors"],
            },
            indent=2,
        )
    )
    return 0


def _analyze_smoke_result(args: argparse.Namespace) -> int:
    artifact = json.loads(args.input.read_text(encoding="utf-8"))
    analysis = analyze_continual_result(artifact)
    analysis_output = args.analysis_output or (
        REPOSITORY_ROOT / "reports" / f"{args.input.stem}.analysis.json"
    )
    report_output = args.report_output or (
        REPOSITORY_ROOT / "reports" / f"{args.input.stem}.html"
    )
    _write_json(analysis, analysis_output)
    write_continual_report(
        artifact,
        report_output,
        analysis=analysis,
        source_name=str(args.input),
    )
    print(
        json.dumps(
            {
                "analysis_output": str(analysis_output),
                "report_output": str(report_output),
                "replicate_id": analysis["replicate_id"],
                "paired": analysis["paired"],
                "fifo": analysis["arms"][Arm.FLAT_ICL.value]["history"],
            },
            indent=2,
        )
    )
    return 0


def _run_smoke_suite(args: argparse.Namespace) -> int:
    if not args.run_bedrock:
        raise SystemExit("Refusing paid Sonnet calls without --run-bedrock")
    if args.replicate_start < 0 or args.replicate_count < 1:
        raise SystemExit("Replicate start must be non-negative and count positive")
    manifest = build_smoke_manifest(schedule_seed=args.seed)
    streams = _family_streams(args)
    outputs = []
    for replicate_id in range(
        args.replicate_start,
        args.replicate_start + args.replicate_count,
    ):
        arms = (
            (Arm.FLAT_STATELESS, Arm.FLAT_ICL)
            if replicate_id % 2 == 0
            else (Arm.FLAT_ICL, Arm.FLAT_STATELESS)
        )
        output = args.output_dir / (
            f"four-family-smoke-replicate-{replicate_id:02d}.json"
        )
        artifact, destination = run_continual_stream(
            manifest=manifest,
            streams=streams,
            arms=arms,
            replicate_id=replicate_id,
            model_id=args.model_id,
            region_name=args.region,
            profile_name=args.profile,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
            max_context_tokens=args.max_context_tokens,
            current_episode_reserve_tokens=(
                args.current_episode_reserve_tokens
            ),
            output=output,
            resume=args.resume and output.exists(),
            progress_callback=_progress,
        )
        outputs.append(
            {
                "replicate_id": replicate_id,
                "output": str(destination),
                "paired_summary": artifact["paired_summary"],
                "errors": artifact["errors"],
            }
        )
        print(
            json.dumps(
                {"replicate_complete": outputs[-1]},
                separators=(",", ":"),
            ),
            flush=True,
        )
    print(json.dumps({"replicates": outputs}, indent=2))
    return 0


def _aggregate_smoke_results(args: argparse.Namespace) -> int:
    analyses = [
        analyze_continual_result(
            json.loads(path.read_text(encoding="utf-8"))
        )
        for path in args.input
    ]
    aggregate = aggregate_continual_analyses(analyses)
    aggregate_output = args.aggregate_output or (
        REPOSITORY_ROOT / "reports" / "four-family-smoke.aggregate.json"
    )
    report_output = args.report_output or (
        REPOSITORY_ROOT / "reports" / "four-family-smoke.aggregate.html"
    )
    _write_json(aggregate, aggregate_output)
    write_continual_aggregate_report(aggregate, report_output)
    print(
        json.dumps(
            {
                "aggregate_output": str(aggregate_output),
                "report_output": str(report_output),
                "replicate_count": aggregate["replicate_count"],
                "arms": aggregate["arms"],
                "paired": aggregate["paired"],
                "fifo": aggregate["fifo"],
            },
            indent=2,
        )
    )
    return 0


def _parse_episode_indices(value: str) -> tuple[int, ...]:
    try:
        indices = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Episodes must be comma-separated integers") from error
    if not indices:
        raise argparse.ArgumentTypeError("Episodes cannot be empty")
    return indices


def _run_campaign_stream(args: argparse.Namespace) -> int:
    if not args.run_bedrock:
        raise SystemExit("Refusing paid Sonnet calls without --run-bedrock")
    stream = load_campaign_stream(args.input)
    artifact, output = run_campaign_continual_stream(
        stream=stream,
        arms=tuple(Arm(value) for value in args.arms),
        episode_indices=args.episodes,
        model_id=args.model_id,
        region_name=args.region,
        profile_name=args.profile,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        max_context_tokens=args.max_context_tokens,
        current_episode_reserve_tokens=(args.current_episode_reserve_tokens),
        output=args.output,
        resume=args.resume,
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "stream_metadata": artifact["stream_metadata"],
                "summaries": {arm: value["summary"] for arm, value in artifact["arms"].items()},
                "paired_summary": artifact["paired_summary"],
                "errors": artifact["errors"],
            },
            indent=2,
        )
    )
    return 0


def _analyze_campaign_result(args: argparse.Namespace) -> int:
    artifact = json.loads(args.input.read_text(encoding="utf-8"))
    analysis = analyze_campaign_result(artifact)
    analysis_output = args.analysis_output or (
        REPOSITORY_ROOT / "reports" / f"{args.input.stem}.analysis.json"
    )
    report_output = args.report_output or (
        REPOSITORY_ROOT / "reports" / f"{args.input.stem}.html"
    )
    _write_json(analysis, analysis_output)
    write_campaign_report(
        artifact,
        report_output,
        analysis=analysis,
        source_name=str(args.input),
    )
    print(
        json.dumps(
            {
                "analysis_output": str(analysis_output),
                "report_output": str(report_output),
                "paired": analysis["paired"],
                "icl_learning": analysis["arms"][Arm.FLAT_ICL.value]["learning"],
                "icl_shock": analysis["arms"][Arm.FLAT_ICL.value]["shock"],
                "icl_recovery": analysis["arms"][Arm.FLAT_ICL.value]["recovery"],
                "icl_history": analysis["arms"][Arm.FLAT_ICL.value]["history"],
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="continual-orchestration-bench")
    subparsers = parser.add_subparsers(dest="command", required=True)

    manifest = subparsers.add_parser(
        "create-manifest",
        help="Create a deterministic balanced stream manifest.",
    )
    size = manifest.add_mutually_exclusive_group()
    size.add_argument(
        "--smoke",
        action="store_true",
        help="Create the 40-episode-per-arm smoke stream (default).",
    )
    size.add_argument(
        "--full",
        action="store_true",
        help="Create the 160-episode-per-arm full stream.",
    )
    manifest.add_argument("--seed", type=int, default=731_2026)
    manifest.add_argument("--output", type=Path)
    manifest.set_defaults(handler=_create_manifest)

    seeds = subparsers.add_parser(
        "validate-seeds",
        help="Validate native AutomationBench seeds and full tool exposure.",
    )
    seeds.set_defaults(handler=_validate_seeds)

    show_candidates = subparsers.add_parser(
        "show-candidate-selection",
        help="Print the validated four-family 8+8 selection manifest.",
    )
    show_candidates.set_defaults(handler=_show_candidate_selection_manifest)

    create_candidates = subparsers.add_parser(
        "create-candidate-selection-gate",
        help="Validate and write the executable four-family selection artifact.",
    )
    create_candidates.add_argument("--output", type=Path)
    create_candidates.set_defaults(
        handler=_create_candidate_selection_gate
    )

    validate_candidates = subparsers.add_parser(
        "validate-candidate-selection-gate",
        help="Run all four family gold and negative-control checks.",
    )
    validate_candidates.set_defaults(
        handler=_validate_candidate_selection_gate
    )

    show_native_expansion = subparsers.add_parser(
        "show-native-expansion",
        help="Print the four-family deterministic 2+2 expansion manifest.",
    )
    show_native_expansion.set_defaults(
        handler=_show_native_expansion_manifest
    )

    create_native_expansion = subparsers.add_parser(
        "create-native-expansion-gate",
        help="Validate and write the executable native expansion artifact.",
    )
    create_native_expansion.add_argument("--output", type=Path)
    create_native_expansion.set_defaults(
        handler=_create_native_expansion_gate
    )

    validate_native_expansion = subparsers.add_parser(
        "validate-native-expansion-gate",
        help="Run all native expansion gold and negative-control checks.",
    )
    validate_native_expansion.set_defaults(
        handler=_validate_native_expansion_gate
    )

    show_harder_native = subparsers.add_parser(
        "show-harder-native-pilot",
        help="Print the selected harder-native deterministic 2+2 manifest.",
    )
    show_harder_native.set_defaults(
        handler=_show_harder_native_pilot_manifest
    )

    create_harder_native = subparsers.add_parser(
        "create-harder-native-pilot-gate",
        help="Validate and write the executable harder-native 2+2 artifact.",
    )
    create_harder_native.add_argument("--output", type=Path)
    create_harder_native.set_defaults(
        handler=_create_harder_native_pilot_gate
    )

    validate_harder_native = subparsers.add_parser(
        "validate-harder-native-pilot-gate",
        help="Run all harder-native gold and negative-control checks.",
    )
    validate_harder_native.set_defaults(
        handler=_validate_harder_native_pilot_gate
    )

    show_harder_continual = subparsers.add_parser(
        "show-harder-native-continual",
        help="Print the selected harder-native deterministic 8+8 manifest.",
    )
    show_harder_continual.set_defaults(
        handler=_show_harder_native_continual_manifest
    )

    create_harder_continual = subparsers.add_parser(
        "create-harder-native-continual-gate",
        help="Validate and write the executable harder-native 8+8 artifact.",
    )
    create_harder_continual.add_argument("--output", type=Path)
    create_harder_continual.set_defaults(
        handler=_create_harder_native_continual_gate
    )

    validate_harder_continual = subparsers.add_parser(
        "validate-harder-native-continual-gate",
        help="Run all harder-native 8+8 gold and negative-control checks.",
    )
    validate_harder_continual.set_defaults(
        handler=_validate_harder_native_continual_gate
    )

    show_derived_shock = subparsers.add_parser(
        "show-derived-shock-continual",
        help="Print the paired two-family A/B/C shock-control manifest.",
    )
    show_derived_shock.set_defaults(
        handler=_show_derived_shock_continual_manifest
    )

    create_derived_shock = subparsers.add_parser(
        "create-derived-shock-continual-gate",
        help="Validate and write the paired derived-shock artifact.",
    )
    create_derived_shock.add_argument("--output", type=Path)
    create_derived_shock.set_defaults(
        handler=_create_derived_shock_continual_gate
    )

    validate_derived_shock = subparsers.add_parser(
        "validate-derived-shock-continual-gate",
        help="Run all paired shock/control deterministic checks.",
    )
    validate_derived_shock.set_defaults(
        handler=_validate_derived_shock_continual_gate
    )

    show_unified = subparsers.add_parser(
        "show-benchmark",
        help="Print the canonical eight-family, 128-episode manifest.",
    )
    show_unified.set_defaults(
        handler=_show_unified_continual_manifest
    )

    create_unified = subparsers.add_parser(
        "create-benchmark-gate",
        help="Validate and write the canonical 128-episode gate artifact.",
    )
    create_unified.add_argument("--output", type=Path)
    create_unified.set_defaults(
        handler=_create_unified_continual_gate
    )

    validate_unified = subparsers.add_parser(
        "validate-benchmark-gate",
        help="Run all canonical eight-family deterministic checks.",
    )
    validate_unified.set_defaults(
        handler=_validate_unified_continual_gate
    )

    author_candidate_wording = subparsers.add_parser(
        "author-candidate-wording",
        help="Author and freeze 48 expanded request surfaces with Opus.",
    )
    author_candidate_wording.add_argument(
        "--model-id",
        default=AUTHOR_MODEL_ID,
    )
    author_candidate_wording.add_argument("--region", default="us-east-1")
    author_candidate_wording.add_argument("--profile")
    author_candidate_wording.add_argument("--output", type=Path)
    author_candidate_wording.add_argument(
        "--run-bedrock",
        action="store_true",
        help="Required acknowledgement for paid model calls.",
    )
    author_candidate_wording.set_defaults(
        handler=_author_candidate_wording
    )

    run_unified = subparsers.add_parser(
        "run-benchmark",
        aliases=("run-unified-continual",),
        help="Run one method on the canonical 128-episode benchmark.",
    )
    run_unified.add_argument(
        "--method",
        default="flat_stateless",
        help=(
            "Built-in 'flat_stateless', 'compact_icl', or a custom "
            "'python.module:factory' entry point."
        ),
    )
    run_unified.add_argument("--model-id", default=EVALUATOR_MODEL_ID)
    run_unified.add_argument(
        "--episodes",
        type=_parse_episode_indices,
        help="Optional ordered comma-separated subset of the 128 indices.",
    )
    run_unified.add_argument("--region", default="us-east-1")
    run_unified.add_argument("--profile")
    run_unified.add_argument("--max-turns", type=int, default=50)
    run_unified.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_NATIVE_MAX_TOKENS,
    )
    run_unified.add_argument("--output", type=Path)
    run_unified.add_argument("--resume", action="store_true")
    run_unified.add_argument(
        "--run-bedrock",
        action="store_true",
        help="Required acknowledgement for paid model calls.",
    )
    run_unified.set_defaults(handler=_run_unified_continual)

    run_privileged = subparsers.add_parser(
        "run-privileged-retrieval",
        help=(
            "Run the explicitly privileged family-and-policy retrieval "
            "positive control."
        ),
    )
    run_privileged.add_argument(
        "--benchmark",
        choices=tuple(value.value for value in PrivilegedBenchmark),
        default=PrivilegedBenchmark.CANONICAL128.value,
        help="Choose the canonical 128-episode or frozen legacy 64 stream.",
    )
    run_privileged.add_argument(
        "--model-id",
        default=EVALUATOR_MODEL_ID,
    )
    run_privileged.add_argument(
        "--episodes",
        type=_parse_episode_indices,
        help="Optional increasing comma-separated stream indices.",
    )
    run_privileged.add_argument("--region", default="us-east-1")
    run_privileged.add_argument("--profile")
    run_privileged.add_argument("--max-turns", type=int, default=50)
    run_privileged.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_NATIVE_MAX_TOKENS,
    )
    run_privileged.add_argument("--output", type=Path)
    run_privileged.add_argument("--resume", action="store_true")
    run_privileged.add_argument(
        "--run-bedrock",
        action="store_true",
        help="Required acknowledgement for paid model calls.",
    )
    run_privileged.set_defaults(handler=_run_privileged_retrieval)

    run_candidates = subparsers.add_parser(
        "run-candidate-capability",
        aliases=("run-legacy-candidate-benchmark",),
        help="Run one method on the frozen legacy 64-episode benchmark.",
    )
    run_candidates.add_argument(
        "--method",
        default="flat_stateless",
        help=(
            "Built-in 'flat_stateless' or a custom "
            "'python.module:factory' entry point."
        ),
    )
    run_candidates.add_argument("--model-id", default=EVALUATOR_MODEL_ID)
    run_candidates.add_argument(
        "--episodes",
        type=_parse_episode_indices,
        help="Optional ordered comma-separated subset of the 64 stream indices.",
    )
    run_candidates.add_argument("--region", default="us-east-1")
    run_candidates.add_argument("--profile")
    run_candidates.add_argument("--max-turns", type=int, default=50)
    run_candidates.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_NATIVE_MAX_TOKENS,
    )
    run_candidates.add_argument("--output", type=Path)
    run_candidates.add_argument("--resume", action="store_true")
    run_candidates.add_argument(
        "--run-bedrock",
        action="store_true",
        help="Required acknowledgement for paid model calls.",
    )
    run_candidates.set_defaults(handler=_run_candidate_capability)

    run_native_expansion = subparsers.add_parser(
        "run-native-expansion-calibration",
        help="Run one method on the 16-episode native expansion pilot.",
    )
    run_native_expansion.add_argument(
        "--method",
        default="flat_stateless",
        help=(
            "Built-in 'flat_stateless' or a custom "
            "'python.module:factory' entry point."
        ),
    )
    run_native_expansion.add_argument(
        "--model-id",
        default=EVALUATOR_MODEL_ID,
    )
    run_native_expansion.add_argument(
        "--episodes",
        type=_parse_episode_indices,
        help="Optional ordered comma-separated subset of the 16 stream indices.",
    )
    run_native_expansion.add_argument("--region", default="us-east-1")
    run_native_expansion.add_argument("--profile")
    run_native_expansion.add_argument("--max-turns", type=int, default=50)
    run_native_expansion.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_NATIVE_MAX_TOKENS,
    )
    run_native_expansion.add_argument("--output", type=Path)
    run_native_expansion.add_argument("--resume", action="store_true")
    run_native_expansion.add_argument(
        "--run-bedrock",
        action="store_true",
        help="Required acknowledgement for paid model calls.",
    )
    run_native_expansion.set_defaults(
        handler=_run_native_expansion_capability
    )

    run_harder_native = subparsers.add_parser(
        "run-harder-native-pilot-calibration",
        help="Run one method on the selected eight-episode harder-native pilot.",
    )
    run_harder_native.add_argument(
        "--method",
        default="flat_stateless",
        help=(
            "Built-in 'flat_stateless' or a custom "
            "'python.module:factory' entry point."
        ),
    )
    run_harder_native.add_argument(
        "--model-id",
        default=EVALUATOR_MODEL_ID,
    )
    run_harder_native.add_argument(
        "--episodes",
        type=_parse_episode_indices,
        help="Optional ordered comma-separated subset of the 8 stream indices.",
    )
    run_harder_native.add_argument("--region", default="us-east-1")
    run_harder_native.add_argument("--profile")
    run_harder_native.add_argument("--max-turns", type=int, default=50)
    run_harder_native.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_NATIVE_MAX_TOKENS,
    )
    run_harder_native.add_argument("--output", type=Path)
    run_harder_native.add_argument("--resume", action="store_true")
    run_harder_native.add_argument(
        "--run-bedrock",
        action="store_true",
        help="Required acknowledgement for paid model calls.",
    )
    run_harder_native.set_defaults(
        handler=_run_harder_native_pilot_capability
    )

    run_harder_continual = subparsers.add_parser(
        "run-harder-native-continual",
        help="Run one persistent method on the 32-episode harder-native stream.",
    )
    run_harder_continual.add_argument(
        "--method",
        default="flat_stateless",
        help=(
            "Built-in 'flat_stateless', 'compact_icl', or a custom "
            "'python.module:factory' entry point."
        ),
    )
    run_harder_continual.add_argument(
        "--model-id",
        default=EVALUATOR_MODEL_ID,
    )
    run_harder_continual.add_argument(
        "--episodes",
        type=_parse_episode_indices,
        help="Optional ordered comma-separated subset of the 32 stream indices.",
    )
    run_harder_continual.add_argument("--region", default="us-east-1")
    run_harder_continual.add_argument("--profile")
    run_harder_continual.add_argument("--max-turns", type=int, default=50)
    run_harder_continual.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_NATIVE_MAX_TOKENS,
    )
    run_harder_continual.add_argument("--output", type=Path)
    run_harder_continual.add_argument("--resume", action="store_true")
    run_harder_continual.add_argument(
        "--run-bedrock",
        action="store_true",
        help="Required acknowledgement for paid model calls.",
    )
    run_harder_continual.set_defaults(
        handler=_run_harder_native_continual
    )

    run_derived_shock = subparsers.add_parser(
        "run-derived-shock-continual",
        help="Run one method on one isolated 32-episode shock/control arm.",
    )
    run_derived_shock.add_argument(
        "--experiment-arm",
        choices=[arm.value for arm in ExperimentArm],
        required=True,
        help="Run either the policy-changing stream or its no-shock control.",
    )
    run_derived_shock.add_argument(
        "--method",
        default="flat_stateless",
        help=(
            "Built-in 'flat_stateless', 'compact_icl', or a custom "
            "'python.module:factory' entry point."
        ),
    )
    run_derived_shock.add_argument(
        "--model-id",
        default=EVALUATOR_MODEL_ID,
    )
    run_derived_shock.add_argument(
        "--episodes",
        type=_parse_episode_indices,
        help="Optional ordered comma-separated subset of the 32 arm indices.",
    )
    run_derived_shock.add_argument("--region", default="us-east-1")
    run_derived_shock.add_argument("--profile")
    run_derived_shock.add_argument("--max-turns", type=int, default=50)
    run_derived_shock.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_NATIVE_MAX_TOKENS,
    )
    run_derived_shock.add_argument("--output", type=Path)
    run_derived_shock.add_argument("--resume", action="store_true")
    run_derived_shock.add_argument(
        "--run-bedrock",
        action="store_true",
        help="Required acknowledgement for paid model calls.",
    )
    run_derived_shock.set_defaults(
        handler=_run_derived_shock_continual
    )

    rescore_native_expansion = subparsers.add_parser(
        "rescore-native-expansion-calibration",
        help="Rescore saved model executions with the current evaluator.",
    )
    rescore_native_expansion.add_argument("--input", type=Path, required=True)
    rescore_native_expansion.add_argument("--output", type=Path)
    rescore_native_expansion.set_defaults(
        handler=_rescore_native_expansion_capability
    )

    rescore_harder_native = subparsers.add_parser(
        "rescore-harder-native-pilot-calibration",
        help="Rescore saved harder-native executions with the current evaluator.",
    )
    rescore_harder_native.add_argument("--input", type=Path, required=True)
    rescore_harder_native.add_argument("--output", type=Path)
    rescore_harder_native.set_defaults(
        handler=_rescore_harder_native_pilot_capability
    )

    rescore_harder_continual = subparsers.add_parser(
        "rescore-harder-native-continual",
        help="Rescore saved harder-native continual executions with v2.",
    )
    rescore_harder_continual.add_argument(
        "--input",
        type=Path,
        required=True,
    )
    rescore_harder_continual.add_argument("--output", type=Path)
    rescore_harder_continual.set_defaults(
        handler=_rescore_harder_native_continual
    )

    rescore_derived_shock = subparsers.add_parser(
        "rescore-derived-shock-continual",
        help="Rescore a saved derived shock/control execution artifact.",
    )
    rescore_derived_shock.add_argument(
        "--experiment-arm",
        choices=[arm.value for arm in ExperimentArm],
        required=True,
    )
    rescore_derived_shock.add_argument(
        "--input",
        type=Path,
        required=True,
    )
    rescore_derived_shock.add_argument("--output", type=Path)
    rescore_derived_shock.set_defaults(
        handler=_rescore_derived_shock_continual
    )

    rescore_unified = subparsers.add_parser(
        "rescore-benchmark",
        help="Rescore a saved canonical 128-episode execution artifact.",
    )
    rescore_unified.add_argument("--input", type=Path, required=True)
    rescore_unified.add_argument("--output", type=Path)
    rescore_unified.set_defaults(
        handler=_rescore_unified_continual
    )

    report_harder_native = subparsers.add_parser(
        "report-harder-native-pilot-calibration",
        help="Create an HTML report from a harder-native pilot result.",
    )
    report_harder_native.add_argument("--input", type=Path, required=True)
    report_harder_native.add_argument("--output", type=Path)
    report_harder_native.set_defaults(
        handler=_report_harder_native_pilot_capability
    )

    create_stale = subparsers.add_parser(
        "create-stale-invoice-stream",
        help="Write the matched stale-invoice 2+2 workflow manifest.",
    )
    create_stale.add_argument("--output", type=Path)
    create_stale.set_defaults(handler=_create_stale_invoice_stream)

    validate_stale = subparsers.add_parser(
        "validate-stale-invoice-stream",
        help="Run gold and mutation checks for the stale-invoice 2+2 stream.",
    )
    validate_stale.set_defaults(handler=_validate_stale_invoice_stream)

    create_continual_stale = subparsers.add_parser(
        "create-stale-invoice-continual-stream",
        help="Write the frozen stale-invoice 8+8 continual stream manifest.",
    )
    create_continual_stale.add_argument("--output", type=Path)
    create_continual_stale.set_defaults(
        handler=_create_continual_stale_invoice_stream
    )

    validate_continual_stale = subparsers.add_parser(
        "validate-stale-invoice-continual-stream",
        help="Run gold and mutation checks for the stale-invoice 8+8 stream.",
    )
    validate_continual_stale.set_defaults(
        handler=_validate_continual_stale_invoice_stream
    )

    author_continual_stale = subparsers.add_parser(
        "author-stale-invoice-continual-wording",
        help="Use Opus 5 to author only the sixteen stale-invoice requests.",
    )
    author_continual_stale.add_argument("--output", type=Path)
    author_continual_stale.add_argument("--manifest-output", type=Path)
    author_continual_stale.add_argument("--model-id", default=AUTHOR_MODEL_ID)
    author_continual_stale.add_argument("--region", default="us-east-1")
    author_continual_stale.add_argument("--profile")
    author_continual_stale.add_argument(
        "--run-bedrock",
        action="store_true",
        help="Required acknowledgement for paid model calls.",
    )
    author_continual_stale.set_defaults(
        handler=_author_continual_stale_invoice_wording
    )

    run_stale = subparsers.add_parser(
        "run-stale-invoice-stream",
        help="Run the matched stale-invoice 2+2 stream with stateless Sonnet.",
    )
    run_stale.add_argument("--model-id", default=EVALUATOR_MODEL_ID)
    run_stale.add_argument("--region", default="us-east-1")
    run_stale.add_argument("--profile")
    run_stale.add_argument("--max-turns", type=int, default=50)
    run_stale.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_NATIVE_MAX_TOKENS,
    )
    run_stale.add_argument("--output", type=Path)
    run_stale.add_argument("--report-output", type=Path)
    run_stale.add_argument("--resume", action="store_true")
    run_stale.add_argument(
        "--run-bedrock",
        action="store_true",
        help="Required acknowledgement for paid model calls.",
    )
    run_stale.set_defaults(handler=_run_stale_invoice_stream)

    run_continual_stale = subparsers.add_parser(
        "run-stale-invoice-continual-stream",
        help="Run the stale-invoice 8+8 stream with flat-stateless Sonnet.",
    )
    run_continual_stale.add_argument("--model-id", default=EVALUATOR_MODEL_ID)
    run_continual_stale.add_argument("--region", default="us-east-1")
    run_continual_stale.add_argument("--profile")
    run_continual_stale.add_argument("--max-turns", type=int, default=50)
    run_continual_stale.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_NATIVE_MAX_TOKENS,
    )
    run_continual_stale.add_argument("--output", type=Path)
    run_continual_stale.add_argument("--report-output", type=Path)
    run_continual_stale.add_argument("--resume", action="store_true")
    run_continual_stale.add_argument(
        "--run-bedrock",
        action="store_true",
        help="Required acknowledgement for paid model calls.",
    )
    run_continual_stale.set_defaults(
        handler=_run_continual_stale_invoice_stream
    )

    run_continual_stale_icl = subparsers.add_parser(
        "run-stale-invoice-continual-icl",
        help="Run the stale-invoice 8+8 stream with bounded FIFO-ICL memory.",
    )
    run_continual_stale_icl.add_argument(
        "--model-id",
        default=EVALUATOR_MODEL_ID,
    )
    run_continual_stale_icl.add_argument("--region", default="us-east-1")
    run_continual_stale_icl.add_argument("--profile")
    run_continual_stale_icl.add_argument("--max-turns", type=int, default=50)
    run_continual_stale_icl.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_NATIVE_MAX_TOKENS,
    )
    run_continual_stale_icl.add_argument(
        "--max-context-tokens",
        type=int,
        default=DEFAULT_STALE_INVOICE_MAX_CONTEXT_TOKENS,
    )
    run_continual_stale_icl.add_argument(
        "--current-episode-reserve-tokens",
        type=int,
        default=DEFAULT_STALE_INVOICE_CURRENT_EPISODE_RESERVE_TOKENS,
    )
    run_continual_stale_icl.add_argument("--output", type=Path)
    run_continual_stale_icl.add_argument("--report-output", type=Path)
    run_continual_stale_icl.add_argument("--resume", action="store_true")
    run_continual_stale_icl.add_argument(
        "--run-bedrock",
        action="store_true",
        help="Required acknowledgement for paid model calls.",
    )
    run_continual_stale_icl.set_defaults(
        handler=_run_continual_stale_invoice_icl
    )

    report_stale = subparsers.add_parser(
        "report-stale-invoice-result",
        help="Create an HTML report from a stale-invoice result.",
    )
    report_stale.add_argument("--input", type=Path, required=True)
    report_stale.add_argument("--output", type=Path)
    report_stale.set_defaults(handler=_report_stale_invoice_result)

    compare_stale = subparsers.add_parser(
        "report-stale-invoice-comparison",
        help="Compare matched stateless and FIFO-ICL stale-invoice runs.",
    )
    compare_stale.add_argument("--stateless", type=Path, required=True)
    compare_stale.add_argument("--icl", type=Path, required=True)
    compare_stale.add_argument("--output", type=Path)
    compare_stale.set_defaults(handler=_report_stale_invoice_comparison)

    validate_hard = subparsers.add_parser(
        "validate-hard-native-slice",
        help="Validate the selected hard native task contracts without model calls.",
    )
    validate_hard_selection = validate_hard.add_mutually_exclusive_group()
    validate_hard_selection.add_argument(
        "--tasks",
        nargs="+",
        help="Optional native task-name override.",
    )
    validate_hard_selection.add_argument(
        "--near-solvable-core",
        action="store_true",
        help="Validate the four near-solvable tasks retained from the pilot.",
    )
    validate_hard.add_argument(
        "--limit",
        type=int,
        help="Validate only the first N selected tasks.",
    )
    validate_hard.add_argument(
        "--screening-catalog",
        action="store_true",
        help="Expose the fixed 18-MCP candidate-screening catalog.",
    )
    validate_hard.set_defaults(handler=_validate_hard_native)

    run_hard = subparsers.add_parser(
        "run-hard-native-slice",
        help="Run a flat-stateless Sonnet difficulty calibration.",
    )
    run_hard_selection = run_hard.add_mutually_exclusive_group()
    run_hard_selection.add_argument(
        "--tasks",
        nargs="+",
        help="Optional native task-name override.",
    )
    run_hard_selection.add_argument(
        "--near-solvable-core",
        action="store_true",
        help="Run the four near-solvable tasks retained from the pilot.",
    )
    run_hard.add_argument(
        "--limit",
        type=int,
        help="Run only the first N selected tasks.",
    )
    run_hard.add_argument(
        "--screening-catalog",
        action="store_true",
        help="Expose the fixed 18-MCP candidate-screening catalog.",
    )
    run_hard.add_argument("--model-id", default=EVALUATOR_MODEL_ID)
    run_hard.add_argument("--region", default="us-east-1")
    run_hard.add_argument("--profile")
    run_hard.add_argument("--max-turns", type=int, default=50)
    run_hard.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_NATIVE_MAX_TOKENS,
    )
    run_hard.add_argument("--output", type=Path)
    run_hard.add_argument("--report-output", type=Path)
    run_hard.add_argument("--resume", action="store_true")
    run_hard.add_argument(
        "--run-bedrock",
        action="store_true",
        help="Required acknowledgement for paid model calls.",
    )
    run_hard.set_defaults(handler=_run_hard_native)

    report_hard = subparsers.add_parser(
        "report-hard-native-result",
        help="Create an HTML report from a native calibration result.",
    )
    report_hard.add_argument("--input", type=Path, required=True)
    report_hard.add_argument("--output", type=Path)
    report_hard.set_defaults(handler=_report_hard_native)

    campaign = subparsers.add_parser(
        "validate-campaign",
        help="Run gold and mutation checks for the campaign vertical slice.",
    )
    campaign.add_argument("--variant", type=int, default=0)
    campaign.add_argument(
        "--policy",
        choices=["A", "B", "both"],
        default="both",
    )
    campaign.set_defaults(handler=_validate_campaign)

    run_campaign = subparsers.add_parser(
        "run-campaign",
        help="Run one paid flat-stateless campaign episode on Bedrock.",
    )
    run_campaign.add_argument("--variant", type=int, default=0)
    run_campaign.add_argument(
        "--policy",
        choices=["A", "B"],
        default="A",
    )
    run_campaign.add_argument("--model-id", default=EVALUATOR_MODEL_ID)
    run_campaign.add_argument("--region", default="us-east-1")
    run_campaign.add_argument("--profile")
    run_campaign.add_argument("--max-turns", type=int, default=50)
    run_campaign.add_argument("--max-tokens", type=int, default=8192)
    run_campaign.add_argument("--output", type=Path)
    run_campaign.add_argument(
        "--run-bedrock",
        action="store_true",
        help="Required acknowledgement for paid model calls.",
    )
    run_campaign.set_defaults(handler=_run_campaign)

    author_stream = subparsers.add_parser(
        "author-campaign-stream",
        help="Use Opus 5 to author sixteen campaign surfaces.",
    )
    author_stream.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_CAMPAIGN_STREAM,
    )
    author_stream.add_argument("--model-id", default=AUTHOR_MODEL_ID)
    author_stream.add_argument("--region", default="us-east-1")
    author_stream.add_argument("--profile")
    author_stream.add_argument("--run-bedrock", action="store_true")
    author_stream.set_defaults(handler=_author_campaign_stream)

    validate_stream = subparsers.add_parser(
        "validate-campaign-stream",
        help="Run gold and mutation checks across all campaign episodes.",
    )
    validate_stream.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_CAMPAIGN_STREAM,
    )
    validate_stream.add_argument("--reference", action="store_true")
    validate_stream.set_defaults(handler=_validate_campaign_stream)

    author_meeting = subparsers.add_parser(
        "author-meeting-stream",
        help="Use Opus 5 to author sixteen meeting surfaces.",
    )
    author_meeting.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MEETING_STREAM,
    )
    author_meeting.add_argument("--model-id", default=AUTHOR_MODEL_ID)
    author_meeting.add_argument("--region", default="us-east-1")
    author_meeting.add_argument("--profile")
    author_meeting.add_argument("--run-bedrock", action="store_true")
    author_meeting.set_defaults(handler=_author_meeting_stream)

    validate_meeting = subparsers.add_parser(
        "validate-meeting-stream",
        help="Run gold and mutation checks across all meeting episodes.",
    )
    validate_meeting.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_MEETING_STREAM,
    )
    validate_meeting.add_argument("--reference", action="store_true")
    validate_meeting.set_defaults(handler=_validate_meeting_stream)

    validate_finance = subparsers.add_parser(
        "validate-finance-stream",
        help="Run gold and mutation checks across all finance episodes.",
    )
    validate_finance.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_FINANCE_STREAM,
    )
    validate_finance.add_argument("--reference", action="store_true")
    validate_finance.set_defaults(handler=_validate_finance_stream)

    author_finance = subparsers.add_parser(
        "author-finance-stream",
        help="Use Opus 5 to author sixteen finance surfaces.",
    )
    author_finance.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_FINANCE_STREAM,
    )
    author_finance.add_argument("--model-id", default=AUTHOR_MODEL_ID)
    author_finance.add_argument("--region", default="us-east-1")
    author_finance.add_argument("--profile")
    author_finance.add_argument("--run-bedrock", action="store_true")
    author_finance.set_defaults(handler=_author_finance_stream)

    validate_support = subparsers.add_parser(
        "validate-support-stream",
        help="Run gold and mutation checks across all support episodes.",
    )
    validate_support.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_SUPPORT_STREAM,
    )
    validate_support.add_argument("--reference", action="store_true")
    validate_support.set_defaults(handler=_validate_support_stream)

    author_support = subparsers.add_parser(
        "author-support-stream",
        help="Use Opus 5 to author sixteen support surfaces.",
    )
    author_support.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_SUPPORT_STREAM,
    )
    author_support.add_argument("--model-id", default=AUTHOR_MODEL_ID)
    author_support.add_argument("--region", default="us-east-1")
    author_support.add_argument("--profile")
    author_support.add_argument("--run-bedrock", action="store_true")
    author_support.set_defaults(handler=_author_support_stream)

    validate_smoke = subparsers.add_parser(
        "validate-smoke-stream",
        help="Validate all 40 scheduled family/policy episodes.",
    )
    validate_smoke.add_argument("--seed", type=int, default=731_2026)
    validate_smoke.add_argument(
        "--campaign-input",
        type=Path,
        default=DEFAULT_CAMPAIGN_STREAM,
    )
    validate_smoke.add_argument(
        "--meeting-input",
        type=Path,
        default=DEFAULT_MEETING_STREAM,
    )
    validate_smoke.add_argument(
        "--finance-input",
        type=Path,
        default=DEFAULT_FINANCE_STREAM,
    )
    validate_smoke.add_argument(
        "--support-input",
        type=Path,
        default=DEFAULT_SUPPORT_STREAM,
    )
    validate_smoke.add_argument("--reference", action="store_true")
    validate_smoke.set_defaults(handler=_validate_smoke_stream)

    run_smoke = subparsers.add_parser(
        "run-smoke-stream",
        help="Run the four-family stateless and FIFO-ICL smoke stream.",
    )
    run_smoke.add_argument("--seed", type=int, default=731_2026)
    run_smoke.add_argument("--replicate-id", type=int, default=0)
    run_smoke.add_argument(
        "--campaign-input",
        type=Path,
        default=DEFAULT_CAMPAIGN_STREAM,
    )
    run_smoke.add_argument(
        "--meeting-input",
        type=Path,
        default=DEFAULT_MEETING_STREAM,
    )
    run_smoke.add_argument(
        "--finance-input",
        type=Path,
        default=DEFAULT_FINANCE_STREAM,
    )
    run_smoke.add_argument(
        "--support-input",
        type=Path,
        default=DEFAULT_SUPPORT_STREAM,
    )
    run_smoke.add_argument(
        "--arms",
        nargs="+",
        choices=[arm.value for arm in Arm],
        default=None,
        help="Defaults to a replicate-counterbalanced order.",
    )
    run_smoke.add_argument(
        "--episodes",
        type=_parse_episode_indices,
        help="Optional ordered comma-separated subset.",
    )
    run_smoke.add_argument(
        "--capability-check",
        action="store_true",
        help="Run only the first shocked episode per family, stateless.",
    )
    run_smoke.add_argument("--model-id", default=EVALUATOR_MODEL_ID)
    run_smoke.add_argument("--region", default="us-east-1")
    run_smoke.add_argument("--profile")
    run_smoke.add_argument("--max-turns", type=int, default=50)
    run_smoke.add_argument("--max-tokens", type=int, default=8192)
    run_smoke.add_argument(
        "--max-context-tokens",
        type=int,
        default=200_000,
    )
    run_smoke.add_argument(
        "--current-episode-reserve-tokens",
        type=int,
        default=50_000,
    )
    run_smoke.add_argument("--output", type=Path)
    run_smoke.add_argument("--resume", action="store_true")
    run_smoke.add_argument("--run-bedrock", action="store_true")
    run_smoke.set_defaults(handler=_run_smoke_stream)

    analyze_smoke = subparsers.add_parser(
        "analyze-smoke-result",
        help="Analyze one four-family result and write a standalone HTML report.",
    )
    analyze_smoke.add_argument("--input", type=Path, required=True)
    analyze_smoke.add_argument("--analysis-output", type=Path)
    analyze_smoke.add_argument("--report-output", type=Path)
    analyze_smoke.set_defaults(handler=_analyze_smoke_result)

    run_suite = subparsers.add_parser(
        "run-smoke-suite",
        help="Run counterbalanced independent four-family smoke replicates.",
    )
    run_suite.add_argument("--seed", type=int, default=731_2026)
    run_suite.add_argument("--replicate-start", type=int, default=0)
    run_suite.add_argument("--replicate-count", type=int, default=5)
    run_suite.add_argument("--output-dir", type=Path, default=Path("results"))
    run_suite.add_argument(
        "--campaign-input",
        type=Path,
        default=DEFAULT_CAMPAIGN_STREAM,
    )
    run_suite.add_argument(
        "--meeting-input",
        type=Path,
        default=DEFAULT_MEETING_STREAM,
    )
    run_suite.add_argument(
        "--finance-input",
        type=Path,
        default=DEFAULT_FINANCE_STREAM,
    )
    run_suite.add_argument(
        "--support-input",
        type=Path,
        default=DEFAULT_SUPPORT_STREAM,
    )
    run_suite.add_argument("--model-id", default=EVALUATOR_MODEL_ID)
    run_suite.add_argument("--region", default="us-east-1")
    run_suite.add_argument("--profile")
    run_suite.add_argument("--max-turns", type=int, default=50)
    run_suite.add_argument("--max-tokens", type=int, default=8192)
    run_suite.add_argument(
        "--max-context-tokens",
        type=int,
        default=200_000,
    )
    run_suite.add_argument(
        "--current-episode-reserve-tokens",
        type=int,
        default=50_000,
    )
    run_suite.add_argument("--resume", action="store_true")
    run_suite.add_argument("--run-bedrock", action="store_true")
    run_suite.set_defaults(handler=_run_smoke_suite)

    aggregate_smoke = subparsers.add_parser(
        "aggregate-smoke-results",
        help="Aggregate independent smoke artifacts with uncertainty intervals.",
    )
    aggregate_smoke.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
    )
    aggregate_smoke.add_argument("--aggregate-output", type=Path)
    aggregate_smoke.add_argument("--report-output", type=Path)
    aggregate_smoke.set_defaults(handler=_aggregate_smoke_results)

    run_stream = subparsers.add_parser(
        "run-campaign-stream",
        help="Run the paired stateless and FIFO-ICL campaign stream.",
    )
    run_stream.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_CAMPAIGN_STREAM,
    )
    run_stream.add_argument(
        "--arms",
        nargs="+",
        choices=[arm.value for arm in Arm],
        default=[arm.value for arm in Arm],
    )
    run_stream.add_argument(
        "--episodes",
        type=_parse_episode_indices,
        help="Optional ordered comma-separated subset.",
    )
    run_stream.add_argument("--model-id", default=EVALUATOR_MODEL_ID)
    run_stream.add_argument("--region", default="us-east-1")
    run_stream.add_argument("--profile")
    run_stream.add_argument("--max-turns", type=int, default=50)
    run_stream.add_argument("--max-tokens", type=int, default=8192)
    run_stream.add_argument(
        "--max-context-tokens",
        type=int,
        default=200_000,
    )
    run_stream.add_argument(
        "--current-episode-reserve-tokens",
        type=int,
        default=50_000,
    )
    run_stream.add_argument("--output", type=Path)
    run_stream.add_argument("--resume", action="store_true")
    run_stream.add_argument("--run-bedrock", action="store_true")
    run_stream.set_defaults(handler=_run_campaign_stream)

    analyze_result = subparsers.add_parser(
        "analyze-campaign-result",
        help="Derive continual metrics and write a standalone HTML report.",
    )
    analyze_result.add_argument("--input", type=Path, required=True)
    analyze_result.add_argument("--analysis-output", type=Path)
    analyze_result.add_argument("--report-output", type=Path)
    analyze_result.set_defaults(handler=_analyze_campaign_result)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise SystemExit(args.handler(args))


if __name__ == "__main__":
    main()
