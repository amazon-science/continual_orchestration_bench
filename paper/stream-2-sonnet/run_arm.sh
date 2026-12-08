#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
# Stream-2, Sonnet 5: 64 episodes over CSAT follow-up, churn-risk analysis,
# event-registration consent, and GDPR scoped authority (32 interleaved
# Policy A episodes, then their 32 Policy B matches), drawn from the canonical
# 128-episode stream, with the fixed 226-tool catalog, 50 model turns, and
# 15,000 output tokens per turn.
#
# Usage:
#   paper/stream-2-sonnet/run_arm.sh <stateless|compact_icl|mem0|privileged>
#   paper/stream-2-sonnet/run_arm.sh my_package.my_method:build_method
#
# A module:function argument evaluates your own method factory on exactly the
# paper's setup. Your module must be importable (installed, or on PYTHONPATH);
# the repository root is added to PYTHONPATH so examples.* also works.
#
# This makes paid Amazon Bedrock calls. Credentials come from the standard AWS
# chain; set AWS_PROFILE to use a named profile, MODEL_ID to change the base
# model, and BEDROCK_REGION to change the region (default us-east-1).
# Re-running the identical command resumes from the last completed
# episode. Arms may run concurrently; episodes within one arm stay serial.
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
# Stream-2 run indices within the canonical 128-episode stream.
EPISODES="3,4,5,7,8,9,10,15,16,19,20,22,25,27,28,29,32,33,36,38,41,42,45,47,51,52,53,54,57,59,60,61,64,65,67,71,73,75,76,79,82,83,85,87,89,92,93,95,96,100,102,103,107,108,109,111,112,113,117,119,120,125,126,127"
if [[ "$ARM" == *:* ]]; then
  RUN_NAME="custom-$(printf '%s' "$ARM" | tr -c 'A-Za-z0-9_' '-')"
else
  RUN_NAME="$ARM"
fi
RUN_ROOT="$HERE/runs/$RUN_NAME"
PROFILE_ARGS=()
if [[ -n "${AWS_PROFILE:-}" ]]; then
  PROFILE_ARGS=(--profile "$AWS_PROFILE")
fi
COMMON_ARGS=(
  --episodes "$EPISODES"
  --model-id "$MODEL_ID"
  --region "$REGION"
  --max-turns 50
  --max-tokens 15000
  --output "$RUN_ROOT/raw/result.json"
  --resume
  --run-bedrock
)

mkdir -p "$RUN_ROOT/raw" "$RUN_ROOT/state" "$RUN_ROOT/audit"
cd "$REPO"

case "$ARM" in
  stateless | compact_icl)
    METHOD="flat_stateless"
    [[ "$ARM" == "compact_icl" ]] && METHOD="compact_icl"
    uv run --frozen continual-orchestration-bench run-benchmark \
      --method "$METHOD" ${PROFILE_ARGS[@]+"${PROFILE_ARGS[@]}"} "${COMMON_ARGS[@]}"
    ;;
  mem0)
    MEM0_TELEMETRY=false \
    MEM0_DIR="$RUN_ROOT/state/mem0_config" \
    LISBON_AUDIT_PATH="$RUN_ROOT/audit/mem0_audit.jsonl" \
    MEM0_BASELINE_SCOPE="manchester_new4_64_sonnet5_mem0_v5" \
    PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" \
      uv run --frozen --extra mem0 continual-orchestration-bench run-benchmark \
      --method methods.mem0_baseline:build_method \
      ${PROFILE_ARGS[@]+"${PROFILE_ARGS[@]}"} "${COMMON_ARGS[@]}"
    ;;
  privileged)
    uv run --frozen continual-orchestration-bench run-privileged-retrieval \
      --benchmark canonical128 ${PROFILE_ARGS[@]+"${PROFILE_ARGS[@]}"} "${COMMON_ARGS[@]}"
    ;;
  *)
    PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" \
      uv run --frozen continual-orchestration-bench run-benchmark \
      --method "$ARM" ${PROFILE_ARGS[@]+"${PROFILE_ARGS[@]}"} "${COMMON_ARGS[@]}"
    ;;
esac
