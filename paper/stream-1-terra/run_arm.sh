#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
# Stream-1, GPT-5.6 Terra: the paper's model-sensitivity appendix (Table 8).
# Same 64 episodes, 171-tool catalog, and limits as stream-1 with Sonnet 5.
#
# Usage:
#   paper/stream-1-terra/run_arm.sh <stateless|compact_icl|full_icl|mem0|privileged>
#   paper/stream-1-terra/run_arm.sh my_package.my_method:build_method
#
# The original Terra runs called the same run_candidate_capability() entry
# point through a supervisor that recorded every Bedrock call. These CLI
# invocations use the identical stream, catalog, limits, and method code.
#
# The Terra Mem0 arm (methods/flat_mem0.py) needs audited writer and embedder
# Bedrock client views that the original supervisor injected. mem0_terra.py
# attaches a reconstruction of them (methods/mem0_views.py) and runs the same
# method code. Its audit log may differ in format from the original run's. The
# mem0 arm needs the optional mem0 extra and the Titan embedding model
# (amazon.titan-embed-text-v2:0) in the same region. Its output is
# raw/flat_mem0.json, with state under state/ and audit logs under audit/.
#
# This makes paid Amazon Bedrock calls. Credentials come from the standard AWS
# chain; set AWS_PROFILE to use a named profile and BEDROCK_REGION to change
# the region (default us-east-1).
set -euo pipefail

if [[ "$#" -ne 1 ]]; then
  echo "usage: $0 <stateless|compact_icl|full_icl|mem0|privileged|module:function>" >&2
  exit 2
fi

ARM="$1"
case "$ARM" in
  stateless | compact_icl | full_icl | mem0 | privileged) ;;
  *:*) ;;
  *)
    echo "unknown arm: $ARM (use a built-in arm or module:function)" >&2
    exit 2
    ;;
esac
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
MODEL_ID="${MODEL_ID:-us.openai.gpt-5.6-terra}"
# The paper ran in us-east-1. Override with BEDROCK_REGION (not AWS_REGION,
# which is often set for unrelated reasons).
REGION="${BEDROCK_REGION:-us-east-1}"
export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION"
PROFILE_ARGS=()
if [[ -n "${AWS_PROFILE:-}" ]]; then
  PROFILE_ARGS=(--profile "$AWS_PROFILE")
fi
COMMON_ARGS=(
  --model-id "$MODEL_ID"
  --region "$REGION"
  --max-turns 50
  --max-tokens 15000
  --resume
  --run-bedrock
)

mkdir -p "$HERE/raw"
cd "$REPO"

case "$ARM" in
  stateless)
    uv run --frozen continual-orchestration-bench run-candidate-capability \
      --method flat_stateless --output "$HERE/raw/flat.json" \
      ${PROFILE_ARGS[@]+"${PROFILE_ARGS[@]}"} "${COMMON_ARGS[@]}"
    ;;
  compact_icl)
    uv run --frozen continual-orchestration-bench run-candidate-capability \
      --method compact_icl --output "$HERE/raw/composite_icl.json" \
      ${PROFILE_ARGS[@]+"${PROFILE_ARGS[@]}"} "${COMMON_ARGS[@]}"
    ;;
  full_icl)
    PYTHONPATH="$HERE:$REPO${PYTHONPATH:+:$PYTHONPATH}" \
      uv run --frozen continual-orchestration-bench run-candidate-capability \
      --method methods.flat_icl:build_method --output "$HERE/raw/flat_icl.json" \
      ${PROFILE_ARGS[@]+"${PROFILE_ARGS[@]}"} "${COMMON_ARGS[@]}"
    ;;
  mem0)
    # Attaches the audited writer/embedder views flat_mem0 requires, then runs
    # methods.flat_mem0:build_method. TERRA56_PHASE selects the state/audit
    # subdirectories (paper/stream-1-terra/{state,audit}/<phase>/).
    TERRA56_PHASE="${TERRA56_PHASE:-full}" \
    MEM0_TELEMETRY=false \
    PYTHONPATH="$HERE:$REPO${PYTHONPATH:+:$PYTHONPATH}" \
      uv run --frozen --extra mem0 python "$HERE/mem0_terra.py" \
      --output "$HERE/raw/flat_mem0.json" \
      ${PROFILE_ARGS[@]+"${PROFILE_ARGS[@]}"} "${COMMON_ARGS[@]}"
    ;;
  privileged)
    # Terra returns reasoning as bytes; privileged_terra.py wraps only the actor
    # so the unmodified runner can store and replay those transcripts.
    uv run --frozen python "$HERE/privileged_terra.py" \
      --benchmark legacy64 --output "$HERE/raw/privileged_retrieval.json" \
      ${PROFILE_ARGS[@]+"${PROFILE_ARGS[@]}"} "${COMMON_ARGS[@]}"
    ;;
  *)
    NAME="$(printf '%s' "$ARM" | tr -c 'A-Za-z0-9_' '-')"
    PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" \
      uv run --frozen continual-orchestration-bench run-candidate-capability \
      --method "$ARM" --output "$HERE/raw/custom-$NAME.json" \
      ${PROFILE_ARGS[@]+"${PROFILE_ARGS[@]}"} "${COMMON_ARGS[@]}"
    ;;
esac
