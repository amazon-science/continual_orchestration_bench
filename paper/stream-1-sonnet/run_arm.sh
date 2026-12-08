#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
# Stream-1, Sonnet 5: the paper's main comparison (Tables 3 and 6).
# 64 episodes over stale invoice cleanup, refund processing, calendar conflict,
# and annual review (32 Policy A, then 32 Policy B), with the fixed 171-tool
# catalog, 50 model turns, and 15,000 output tokens per turn.
#
# Usage:
#   paper/stream-1-sonnet/run_arm.sh <stateless|compact_icl|mem0|privileged>
#   paper/stream-1-sonnet/run_arm.sh my_package.my_method:build_method
#
# A module:function argument evaluates your own method factory on exactly the
# paper's setup. Your module must be importable (installed, or on PYTHONPATH);
# the repository root is added to PYTHONPATH so examples.* also works.
#
# This makes paid Amazon Bedrock calls. Credentials come from the standard AWS
# chain; set AWS_PROFILE to use a named profile, MODEL_ID to change the base
# model, and BEDROCK_REGION to change the region (default us-east-1).
# Re-running the identical command resumes from the last completed
# episode.
set -euo pipefail

if [[ "$#" -ne 1 ]]; then
  echo "usage: $0 <stateless|compact_icl|mem0|privileged|module:function>" >&2
  exit 2
fi

ARM="$1"
case "$ARM" in
  stateless | compact_icl | mem0 | privileged) ;;
  *:*) ;;
  *)
    echo "unknown arm: $ARM (use a built-in arm or module:function)" >&2
    exit 2
    ;;
esac
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
MODEL_ID="${MODEL_ID:-us.anthropic.claude-sonnet-5}"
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

mkdir -p "$HERE/raw" "$HERE/state" "$HERE/audit"
cd "$REPO"

case "$ARM" in
  stateless)
    uv run --frozen continual-orchestration-bench run-candidate-capability \
      --method flat_stateless \
      --output "$HERE/raw/flat_stateless.json" \
      ${PROFILE_ARGS[@]+"${PROFILE_ARGS[@]}"} "${COMMON_ARGS[@]}"
    ;;
  compact_icl)
    uv run --frozen continual-orchestration-bench run-candidate-capability \
      --method compact_icl \
      --output "$HERE/raw/compact_icl.json" \
      ${PROFILE_ARGS[@]+"${PROFILE_ARGS[@]}"} "${COMMON_ARGS[@]}"
    ;;
  mem0)
    MEM0_TELEMETRY=false \
    MEM0_DIR="$HERE/state/mem0_config" \
    LISBON_AUDIT_PATH="$HERE/audit/mem0_audit.jsonl" \
    PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" \
      uv run --frozen --extra mem0 continual-orchestration-bench run-candidate-capability \
      --method methods.mem0_baseline:build_method \
      --output "$HERE/raw/mem0.json" \
      ${PROFILE_ARGS[@]+"${PROFILE_ARGS[@]}"} "${COMMON_ARGS[@]}"
    ;;
  privileged)
    uv run --frozen continual-orchestration-bench run-privileged-retrieval \
      --benchmark legacy64 \
      --output "$HERE/raw/privileged_retrieval.json" \
      ${PROFILE_ARGS[@]+"${PROFILE_ARGS[@]}"} "${COMMON_ARGS[@]}"
    ;;
  *)
    NAME="$(printf '%s' "$ARM" | tr -c 'A-Za-z0-9_' '-')"
    PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" \
      uv run --frozen continual-orchestration-bench run-candidate-capability \
      --method "$ARM" \
      --output "$HERE/raw/custom-$NAME.json" \
      ${PROFILE_ARGS[@]+"${PROFILE_ARGS[@]}"} "${COMMON_ARGS[@]}"
    ;;
esac
