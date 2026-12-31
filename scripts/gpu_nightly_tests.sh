#!/usr/bin/env bash
# scripts/gpu_nightly_tests.sh — runs every `#[ignore]`d GPU test, one at a time,
# each pointed at the model/fixture it needs, and prints a PASS/FAIL/SKIP table.
#
# The test list is discovered (`cargo test -- --ignored --list`), not hardcoded, so a
# newly added GPU test runs automatically. Tests whose prerequisite file is absent are
# reported as SKIP with the reason -- never silently dropped. A test this script has no
# rule for runs against the dense model; if it really needs something else it fails
# loudly, which is the signal to add a rule below.
#
# Usage: scripts/gpu_nightly_tests.sh           (from the repo root, on a CUDA machine)
# Environment:
#   DENSE_GGUF     required  dense Qwen3 GGUF, e.g. Qwen3-0.6B-Q4_K_M.gguf
#   HYBRID_GGUF    optional  a non-MTP Qwen3.5 hybrid GGUF, e.g. Qwen3.5-0.8B-Q4_K_M.gguf
#                            (ggml-org's Q8_0/BF16/Q4_0 carry MTP heads and are rejected)
#   IQ_GGUF        optional  a GGUF containing IQ-family tensors
#   MLA_REAL_GGUF  optional  the real DeepSeek-V2-Lite GGUF (~17 GB; see docs/DEVELOPMENT.md)
#   QWEN2_GGUF     optional  a real Qwen2.5 Q4_K_M GGUF with Q4_K matmuls, e.g.
#                            qwen2.5-1.5b-instruct-q4_k_m.gguf (the 0.5B has none)
#   GRANITE_GGUF   optional  a real Granite 4.0-H (granitehybrid) GGUF, e.g.
#                            granite-4.0-h-350m-Q8_0.gguf
#   SPM_GGUF       optional  a real SentencePiece-tokenizer chat GGUF, e.g.
#                            tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf
#   EMBED_GGUF     optional  a real Nemotron-3.5-Embed-1B GGUF (mistral3 encoder), with
#   EMBED_REF                its HF reference embeddings (test-data/nemotron-3.5-embed-ref.tsv,
#                            from test-data/tiny-mistral3-embed-src.tar.gz's hf_reference.py)
#   DECISION_NEMO_GGUF optional  a real Nemotron-3.5-Decision-8B GGUF (mistral3 decision
#                            encoder), e.g. NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf
#   test-data/*.gguf         optional synthetic fixtures (see docs/DEVELOPMENT.md "Known
#                            test-fixture limitations"); tests needing them SKIP if absent
#   CARGO_TEST_FLAGS         default "--release --features ipc"
#   LOG_DIR                  default bench-results/gpu-tests-<timestamp>
#   GITHUB_STEP_SUMMARY      if set, the table is appended there too
# Exit status: 1 if any test failed (or ran zero tests), else 0.

set -uo pipefail

: "${DENSE_GGUF:?set DENSE_GGUF to a dense Qwen3 GGUF path}"
HYBRID_GGUF="${HYBRID_GGUF:-}"
IQ_GGUF="${IQ_GGUF:-}"
MLA_REAL_GGUF="${MLA_REAL_GGUF:-}"
QWEN2_GGUF="${QWEN2_GGUF:-}"
GRANITE_GGUF="${GRANITE_GGUF:-}"
SPM_GGUF="${SPM_GGUF:-}"
EMBED_GGUF="${EMBED_GGUF:-}"
EMBED_REF="${EMBED_REF:-test-data/nemotron-3.5-embed-ref.tsv}"
export EMBED_GGUF EMBED_REF
DECISION_NEMO_GGUF="${DECISION_NEMO_GGUF:-}"
export DECISION_NEMO_GGUF
read -r -a cargo_flags <<<"${CARGO_TEST_FLAGS:---release --features ipc}"
LOG_DIR="${LOG_DIR:-bench-results/gpu-tests-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$LOG_DIR"

# Prints "<env-model-path>|<required-file>|<how to provide it>" for a test: the
# REFLEX_TEST_GGUF value to pass (may be empty), the file that must exist for the test
# to run, and what to set when it is missing.
requirement() {
  case "$1" in
    *::prefill_hybrid_batched_matches_sequential|model::hybrid_system1_tests::hybrid_*|*::ipc_kv_f16_file_hybrid_model_*|model::kv_f16_tests::hybrid_*|model::kv_cache_f16_tests::hybrid_*) echo "$HYBRID_GGUF|$HYBRID_GGUF|set HYBRID_GGUF" ;;
    *::iq_dequant_kernel_matches_host_on_real_tensors) echo "$IQ_GGUF|$IQ_GGUF|set IQ_GGUF" ;;
    *::prefill_mla_batched_matches_sequential_real_moe_checkpoint) echo "$MLA_REAL_GGUF|$MLA_REAL_GGUF|set MLA_REAL_GGUF" ;;
    *::qwen2_real_model_*) echo "$QWEN2_GGUF|$QWEN2_GGUF|set QWEN2_GGUF" ;;
    *::qwen2_fixture_lora_*) echo "|test-data/tiny-qwen2-lora.gguf|fixture missing" ;;
    model::qwen2_tests::*) echo "|test-data/tiny-qwen2.gguf|fixture missing" ;;
    *::granite_real_model_*) echo "$GRANITE_GGUF|$GRANITE_GGUF|set GRANITE_GGUF" ;;
    *::ipc_kv_relay_spm_model_*|*::ipc_json_schema_spm_model_*|*::ipc_system1_resumed_spm_model_*|*::ipc_kv_f16_file_spm_model_*|*::f16_kv_cache_spm_model_*) echo "$SPM_GGUF|$SPM_GGUF|set SPM_GGUF" ;;
    model::granite_hybrid_tests::*) echo "|test-data/tiny-granitehybrid.gguf|fixture missing" ;;
    *::nemotron_embed_real_model_*) echo "$EMBED_GGUF|$EMBED_GGUF|set EMBED_GGUF" ;;
    *::nemotron_decision_real_model_*) echo "$DECISION_NEMO_GGUF|$DECISION_NEMO_GGUF|set DECISION_NEMO_GGUF" ;;
    model::encoder_tests::*|*::ipc_embed_fixture_*) echo "|test-data/tiny-mistral3-embed.gguf|fixture missing" ;;
    model::mla_widening_tests::*) echo "|test-data/tiny-mla-v3.gguf|fixture missing" ;;
    lora::moe_expert_lora_fixture_tests::*) echo "|test-data/tiny-qwen3moe-lora.gguf|fixture missing" ;;
    *::qwen3moe_fixture_*) echo "|test-data/tiny-qwen3moe.gguf|fixture missing" ;;
    *::qwen35moe_fixture_*|model::kv_f16_tests::upload_state_*) echo "|test-data/tiny-qwen35moe.gguf|fixture missing" ;;
    # ipc_kv_f16_file_granite_and_gemma4_fixtures_reject opens tiny-gemma4.gguf as well.
    *::ipc_kv_relay_granite_fixture_*|*::ipc_kv_f16_file_granite_and_gemma4_*|*::ipc_pinned_prefix_granite_fixture_*|*::ipc_json_schema_granite_fixture_*|*::ipc_system1_resumed_granite_fixture_*|*::ipc_label_logits_granite_fixture_*) echo "|test-data/tiny-granitehybrid.gguf|fixture missing" ;;
    *::ipc_pinned_prefix_gemma4_fixture_*|*::ipc_json_schema_gemma4_fixture_*|*::ipc_system1_resumed_gemma4_fixture_*) echo "|test-data/tiny-gemma4.gguf|fixture missing" ;;
    *::ipc_pinned_prefix_qwen2_fixture_*) echo "|test-data/tiny-qwen2.gguf|fixture missing" ;;
    *::ipc_pinned_prefix_kolibri1_fixture_*) echo "|test-data/tiny-kolibri1-f32.gguf|fixture missing" ;;
    model::mla_batching_tests::*|*::mla_fixture_f16_kv_cache_*|*::online_attention_matches_legacy_kernels_mla|*::ipc_kv_relay_mla_fixture_*|*::ipc_kv_f16_file_mla_fixture_*|*::ipc_pinned_prefix_mla_fixture_*|*::ipc_json_schema_mla_fixture_*|*::ipc_system1_resumed_mla_fixture_*) echo "|test-data/deepseek-tiny-mla.gguf|fixture missing" ;;
    *::gemma4_quant_resident_matches_dequantized) echo "|test-data/tiny-gemma4-q8_0.gguf|fixture missing (llama-quantize tiny-gemma4.gguf to Q8_0)" ;;
    model::gemma4_model_tests::*|*::quant_resident_q8_0_*|model::attention_tiled_tests::*|*::f16_kv_cache_is_rejected_where_unsupported) echo "|test-data/tiny-gemma4.gguf|fixture missing" ;;
    *::label_logits_tiny_lev_*) echo "|test-data/tiny-lev.gguf|fixture missing (test-data/tiny-lev-src.tar.gz)" ;;
    model::label_logits_tests::*|*::ipc_label_logits_tinyopenjev_fixture_*) echo "|test-data/tinyopenjev-for-testing-Q8_0.gguf|fixture missing (ggml-org/tinyopenjev-for-testing-gguf)" ;;
    model::rmsnorm_tests::*) echo "|test-data/tiny-qwen3moe.gguf|fixture missing" ;;
    *::kolibri1_q4km_fixture_generates|model::kolibri_config_tests::kolibri1_*|model::quant_resident_tests::kolibri1_*) echo "|test-data/tiny-kolibri1.gguf|fixture missing" ;;
    # kolibri1_batched_prefill_matches_sequential opens tiny-kolibri1.gguf as well.
    model::kolibri_forward_tests::*) echo "|test-data/tiny-kolibri1-f32.gguf|fixture missing" ;;
    model::muse_forward_tests::*) echo "|test-data/tiny-muse-f32.gguf|fixture missing (test-data/tiny-muse-src.tar.gz)" ;;
    *) echo "$DENSE_GGUF|$DENSE_GGUF|DENSE_GGUF path does not exist" ;;
  esac
}

echo "building test binary (${cargo_flags[*]})..." >&2
if ! cargo test "${cargo_flags[@]}" --lib --no-run >"$LOG_DIR/build.log" 2>&1; then
  echo "error: test build failed, see $LOG_DIR/build.log" >&2
  tail -30 "$LOG_DIR/build.log" >&2
  exit 1
fi

mapfile -t tests < <(cargo test "${cargo_flags[@]}" --lib -- --ignored --list 2>/dev/null \
  | sed -n 's/: test$//p')
if [[ ${#tests[@]} -eq 0 ]]; then
  echo "error: found no #[ignore]d tests -- the listing itself is broken" >&2
  exit 1
fi

pass=0 fail=0 skip=0
rows=""
for t in "${tests[@]}"; do
  IFS='|' read -r model need hint <<<"$(requirement "$t")"
  if [[ -z "$need" || ! -e "$need" ]]; then
    skip=$((skip + 1))
    rows+="| \`$t\` | SKIP | prerequisite not available (${hint}${need:+: $need}) |"$'\n'
    continue
  fi
  log="$LOG_DIR/${t//::/__}.log"
  start=$(date +%s)
  # --nocapture: keep what passing tests print (measured errors such as rel_l2=) in the log.
  REFLEX_TEST_GGUF="$model" cargo test "${cargo_flags[@]}" --lib -- --ignored --exact "$t" \
    --test-threads=1 --nocapture >"$log" 2>&1
  status=$?
  secs=$(( $(date +%s) - start ))
  # Exactly one test must have run: a filter that matches nothing also "passes".
  if [[ $status -eq 0 ]] && grep -q "test result: ok. 1 passed" "$log"; then
    pass=$((pass + 1))
    rows+="| \`$t\` | PASS | ${secs}s |"$'\n'
  else
    fail=$((fail + 1))
    reason=$(grep -m1 -A1 "panicked at" "$log" | tail -1 | cut -c1-160 | tr '|' '/')
    rows+="| \`$t\` | **FAIL** | ${reason:-exit $status, see log} |"$'\n'
  fi
done

report="### GPU tests: $pass passed, $fail failed, $skip skipped

| test | result | detail |
|---|---|---|
$rows
Per-test logs: \`$LOG_DIR/\`
"
echo "$report"
[[ -n "${GITHUB_STEP_SUMMARY:-}" ]] && echo "$report" >>"$GITHUB_STEP_SUMMARY"
[[ $fail -eq 0 && $pass -gt 0 ]]
