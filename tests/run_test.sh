#!/usr/bin/env bash
# Run the full cosmos-rl unit-test suite.
#
# Each entry below is invoked through `run` so that:
#   * a failure in any single test does NOT stop the rest of the suite, and
#   * a failure in any single test still makes the script exit non-zero so
#     GitLab CI marks the job as failed (the previous flat command list let
#     the script exit 0 whenever the LAST test happened to pass, masking
#     real failures).
#
# Use `bash tests/run_test.sh` (not `sh ...`) — we rely on bash arrays.

set -uo pipefail

FAILED=()

SKIPPED=()
RUN_IDX=0
# Per-suite logs land here and are KEPT.  Override with TEST_LOG_DIR to put
# them somewhere the scheduler collects; the default sits beside the repo so a
# local run keeps them too.
TEST_LOG_DIR="${TEST_LOG_DIR:-${PWD}/test-logs}"
mkdir -p "${TEST_LOG_DIR}"
echo "Per-suite logs: ${TEST_LOG_DIR}"
# Ceiling on any ONE suite, so a hang costs that suite instead of the run.
# Without it a suite that wedges -- CUDA init stalling on a shared runner, a
# collective waiting on a peer that never arrives -- consumes whatever is left
# of the outer job timeout, and the script is killed before it can print a
# summary: every later suite goes unrun and the log ends mid-import with no
# indication of which suite was to blame.
# 20m is >2x the slowest legitimate suite (test_integration.py --stream, 593s).
SUITE_TIMEOUT="${SUITE_TIMEOUT:-20m}"
run() {
    RUN_IDX=$((RUN_IDX + 1))
    local rc log slug
    # Every suite's output goes to its OWN file, always, in full.  Nothing is
    # buffered in memory and nothing is filtered on the way in: a suite killed
    # by the outer timeout must still leave everything it printed on disk, and
    # what turns out to matter is never known in advance.  An earlier version
    # captured into a shell variable and echoed it afterwards -- the echo never
    # runs when the process is killed, so a 2h timeout produced a log
    # containing nothing but the RUN banner.
    slug="$(printf '%s' "$*" | tr -cs 'A-Za-z0-9_.-' '_' | cut -c1-80)"
    log="${TEST_LOG_DIR}/$(printf '%03d' "${RUN_IDX}")_${slug}.log"

    echo
    echo "================ RUN: $* ================"
    echo "---- log: ${log} ----"
    # --kill-after: a suite ignoring SIGTERM (a wedged CUDA context often
    # does) must still die, or the ceiling buys nothing.
    timeout --kill-after=30s "${SUITE_TIMEOUT}" "$@" 2>&1 | tee "${log}"
    rc=${PIPESTATUS[0]}

    # Classify by reading the FILE, not a copy held in memory.
    if (( rc == 0 )); then
        if grep -qE "OK \(skipped=[0-9]+\)|^Ran 0 tests" "${log}"; then
            echo "---- SKIP: $* ----"
            SKIPPED+=("$*")
        else
            echo "---- PASS: $* ----"
        fi
    elif (( rc == 124 || rc == 137 )); then
        # 124 = timeout fired, 137 = SIGKILL from --kill-after.  Called out
        # separately because "hung" and "asserted" want different responses,
        # and the suite log ends mid-run rather than at a failure.
        echo "---- TIMEOUT(${SUITE_TIMEOUT}): $* ----"
        FAILED+=("$* [timed out after ${SUITE_TIMEOUT}]")
    else
        echo "---- FAIL(rc=${rc}): $* ----"
        FAILED+=("$*")
    fi
}

# FP8 requires GPU compute capability >= 8.9 (Ada/Hopper, e.g. L40S/H100).
# On older GPUs (e.g. A100, cc 8.0) it errors out, so skip it there instead of
# recording a spurious failure. Set COSMOS_FORCE_FP8=1 to run it regardless.
gpu_supports_fp8() {
    [[ "${COSMOS_FORCE_FP8:-0}" == "1" ]] && return 0
    python - <<'PY'
import sys
try:
    import torch
    if not torch.cuda.is_available():
        sys.exit(1)
    major, minor = torch.cuda.get_device_capability(0)
    sys.exit(0 if (major, minor) >= (8, 9) else 1)
except Exception:
    sys.exit(1)
PY
}

run python -c "from cosmos_rl._version import version; print(version)"
run python -c "import cosmos_rl, os; print('cosmos_rl imported from:', cosmos_rl.__file__)"
run python -m pytest -q tests/test_colocated_prompt_prefetch.py
run torchrun --standalone --nproc-per-node=2 tests/colocated_prompt_prefetch_canary.py --benchmark
run env COSMOS_TEST_TEACHER_BACKEND=nccl python -m pytest -q tests/test_teacher_update.py -k two_replicas
run python tests/execution_workflow_canary.py

# run tests
run python -m pytest -q -s tests/test_nccl_payload_schedule.py
run python tests/test_video_decode.py
run python -m pytest -q tests/test_deterministic_attention.py
run python tests/microbatch_numerics_probe.py --output "${TEST_LOG_DIR}/microbatch-numerics"
run python -m pytest -q tests/test_slurm_ci_job.py
run python -m pytest -q tests/test_high_availability_nccl_harness.py
run python -m pytest -q tests/test_distributed_kv_store.py
run python -m pytest -q tests/test_collective_operation.py
run python -m pytest -q tests/test_collective_error_reporting.py
run python -m pytest -q tests/test_training_collective_contract.py
run python -m pytest -q tests/test_weight_adoption.py
run env COSMOS_WEIGHT_DEVICE=cuda:0 python -m pytest -q tests/test_weight_adoption.py -k 'not native_weight_peer_stall'
run torchrun --standalone --nproc-per-node=2 tests/weight_adoption_canary.py
run torchrun --standalone --nproc-per-node=2 tests/weight_adoption_canary.py --packed
run python -m pytest -q tests/test_rollout_generation_mixin.py
run python -m pytest -q tests/test_mpi_rank.py
run python -m pytest -q tests/test_empty_rollout_batch.py
run torchrun --standalone --nproc-per-node=2 tests/empty_rollout_batch_canary.py
run python -m pytest -q tests/test_rollout_only.py tests/test_rollout_only_results.py tests/test_application_callbacks.py
run python -m pytest -q tests/test_rollout_phase_boundaries.py
run python -m pytest -q tests/test_r2r_command_selection.py
run python -m pytest -q tests/test_multi_turn_termination.py
run python -m pytest -q tests/test_multi_turn_distillation_guard.py
run python -m pytest -q tests/test_async_rollout_phases.py
run python -m pytest -q tests/test_reward_completion_wait.py
run python -m pytest -q tests/test_p2r_temporary_queue.py tests/test_p2r_copyback_lifetime.py
run python -m pytest -q tests/test_async_generation_lifetime.py
run python -m pytest -q tests/test_async_weight_pause.py
run python -m pytest -q tests/test_sft_ack_progress.py
run python -m pytest -q tests/test_simulator_shutdown.py tests/test_vla_shutdown.py
run python -m pytest -q tests/test_state_tensor_roundtrip.py
run python -m pytest -q tests/test_rollout_heartbeat_shutdown.py
run python -m pytest -q tests/test_vla_weight_converter.py
run python -m pytest -q tests/test_optimizer_unused_resume.py
run python -m pytest -q tests/test_scheduler_continuity.py
run python -m pytest -q tests/test_reference_reset_continuity.py
run python -m pytest -q tests/test_colocated_first_checkpoint.py
run python -m pytest -q tests/test_vla_optional_simulator.py
run python -m pytest -q tests/test_cpu_model_import.py
run python -m pytest -q tests/test_checkpoint_discovery.py
run python -m pytest -q tests/test_checkpoint_retention_tiers.py
run python -m pytest -q tests/test_checkpoint_commit_contract.py
run python -m pytest -q tests/test_checkpoint_immutable_step.py
run python -m pytest -q tests/test_resume_selection_contract.py
run python -m pytest -q tests/test_resume_execution_fence.py
run python -m pytest -q tests/test_checkpoint_snapshot.py
run python -m pytest -q tests/test_checkpoint_replay.py tests/test_controller_resume_adapter.py tests/test_resume_metadata_fail_fast.py
run python -m pytest -q tests/test_requested_stop.py tests/test_generic_requested_stop.py tests/test_rl_worker_shutdown.py tests/test_colocated_command_poll.py
run torchrun --standalone --nproc-per-node=2 tests/test_colocated_command_poll.py
run python -m pytest -q tests/test_sft_membership.py
run python -m pytest -q tests/test_dispatch_staleness.py
run python -m pytest -q tests/test_running_dispatch_barrier.py
run python -m pytest -q tests/test_trainer_batching_contract.py
run python -m pytest -q tests/test_trainer_sample_alignment.py
run python -m pytest -q tests/test_grpo_numerical_contract.py
run python -m pytest -q tests/test_distributed_gradient_reduction.py tests/test_p2p_batching_e2e.py
run python -m pytest -q tests/test_pipeline_objective_normalization.py
run python -m pytest -q tests/test_grpo_pipeline_normalization.py
run torchrun --standalone --nproc-per-node=2 tests/grpo_pipeline_canary.py --cpu
run python -m pytest -q tests/test_dpo_reference_policy.py
run python -m pytest -q tests/test_prepared_training_prefetch.py
run python -m pytest -q tests/test_prefetch_completion_deadline.py
run python -m pytest -q tests/test_training_payload_lifetime.py
run python -m pytest -q tests/test_model_export_lifecycle.py
run python -m pytest -q tests/test_export_file_permissions.py
run python -m pytest -q tests/test_dispatch_collection_count.py
run python -m pytest -q tests/test_trainer_payload_prefetch.py
run python -m pytest -q tests/test_training_receive_lifecycle.py
run python -m pytest -q tests/test_prefetch_initialization_order.py
run python -m pytest -q tests/test_trainer_prefetch_lifecycle.py
run python -m pytest -q tests/test_trainer_prefetch_notifications.py
run python -m pytest -q tests/test_trainer_prefetch_publication.py
run torchrun --standalone --nproc-per-node=4 tests/trainer_prefetch_cohort_canary.py --cpu
run python -m pytest -q tests/test_nccl_prefetch_failfast.py
run python -m pytest -q tests/test_transport_lifecycle.py tests/test_transport_failure_supervisor.py tests/test_unregister_best_effort.py
run python -m pytest -q tests/test_receive_memory.py tests/test_receive_memory_cuda.py
run python -m pytest -q tests/test_receive_rejection_outcomes.py
if python -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() and torch.cuda.device_count() >= 2 else 1)'; then
    run torchrun --standalone --nproc-per-node=2 tests/receive_outcome_canary.py
    run torchrun --standalone --nproc-per-node=2 tests/rank_dispatch_canary.py --backend nccl
else
    echo "SKIP: receive outcome canary requires two CUDA devices"
    SKIPPED+=("tests/receive_outcome_canary.py [requires two CUDA devices]")
fi
run python -m pytest -q tests/test_initial_weight_sync_check.py
run python -m pytest -q tests/test_p2r_weight_version.py
run python -m pytest -q tests/test_inflight_ceiling.py
run python -m pytest -q tests/test_r2r_group_tensors.py
run python -m pytest -q tests/test_p2r_auto_grouping.py
run python -m pytest -q tests/test_p2r_round_schedule.py
if python -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() and torch.cuda.device_count() >= 4 else 1)'; then
    run python tests/p2r_mixed_grouping_canary.py --case auto
    run python tests/p2r_mixed_grouping_canary.py --case uneven
else
    echo "SKIP: P2R mixed grouping canary requires four CUDA devices"
    SKIPPED+=("tests/p2r_mixed_grouping_canary.py [requires four CUDA devices]")
fi
run python -m pytest -q tests/test_rollout_unsynced_wait.py
run python -m pytest -q tests/test_rollout_failure_exit.py
run python -m pytest -q tests/test_application_hooks.py
run torchrun --standalone --nproc-per-node=2 tests/trainer_batching_canary.py --cpu
run python tests/test_apex.py
run python tests/test_cosmos_hf_precision.py
run python -m pytest -q tests/test_context_parallel_comparison.py
run /bin/bash -c "CP_SIZE=2 TP_SIZE=1 DP_SIZE=2 torchrun --nproc_per_node=4 tests/test_context_parallel.py"
run python tests/test_cache.py
run python tests/test_comm.py
if gpu_supports_fp8; then
    run python tests/test_fp8.py
else
    echo
    echo "================ SKIP: python tests/test_fp8.py (GPU compute capability < 8.9) ================"
fi
run python tests/test_lora.py
run python tests/test_freeze_pattern.py
# run python tests/test_grad_allreduce.py
run python tests/test_high_availability_nccl.py
run python tests/test_nccl_collectives.py
run python tests/test_nccl_timeout.py
run python tests/test_pynccl_phase_observer.py
run python tests/test_pynccl_raw_call_timeout.py
run python tests/test_pynccl_dtype_agnostic.py
run python tests/test_parallel_map.py
run python tests/test_policy_to_policy.py
run python tests/test_policy_to_rollout.py
run python -m pytest -q tests/test_p2r_ci_harness.py
run python tests/test_multirank_shutdown.py
run python -m pytest -q tests/test_worker_supervision.py
run python tests/test_policy_shutdown_deadline.py

# Only end-to-end guard for the NCCL payload transport; it was referenced by no
# workflow, so it had never executed anywhere until a targeted Slurm probe, where
# it PASSED. It self-skips unless it finds >=2 GPUs and a Redis, and starts its
# own redis-server when nothing is listening -- so it needs no setup here.
run python tests/test_nccl_e2e.py

# The payload transport's CPU unit tests.  run_test.sh names every file it
# runs, and these 16 were never named -- so ~340 tests covering the wire
# format, rendezvous, comm cache, buffer registry, slot rotation and both
# consumer/producer paths have never executed in CI, including the ones added
# alongside the transport itself.  They are fast and CPU-only; the cost of
# listing them is far below the cost of a silent gap this size.
run python tests/test_comm_base_attach.py
run python tests/test_logging_level.py
run python -m pytest -q tests/test_report_aggregation.py
run /bin/bash -c "python -m pip install --quiet 'pytest>=8,<9' && python -m pytest -q tests/test_wandb_identity.py"
run /bin/bash -c "python -m pip install --quiet 'pytest>=8,<9' && python -m pytest -q tests/test_rollout_resource_ownership.py"
run python tests/test_nccl_addressing.py
run python tests/test_nccl_buffer_registry.py
run python tests/test_nccl_comm_cache.py
run python -m pytest -q tests/test_transfer_readiness.py
run python -m pytest -q tests/test_p2r_copyback_lifetime.py
run python -m pytest -q tests/test_p2r_temporary_queue.py
run python -m pytest -q tests/test_p2r_cached_uid.py
run python -m pytest -q tests/test_transport_deadline.py
run python -m pytest -q tests/test_nccl_group_containment.py
run python -m pytest -q tests/test_shared_stream_canary_contract.py
run python -m pytest -q tests/test_transport_terminal_contract.py
run python -m pytest -q tests/test_nccl_operation_contract.py
run python tests/test_nccl_data_packer_mixin.py
run python tests/test_nccl_payload_pairing.py
run python -m pytest -q tests/test_nccl_rendezvous.py
run python tests/test_nccl_payload_producer.py
run python -m pytest -q tests/test_payload_layout.py tests/test_payload_context.py
run python tests/test_nccl_streams.py
run python tests/test_nccl_transport.py
run python tests/test_pack_canonical_stride.py
run python -m pytest -q tests/test_payload_normalization.py tests/test_p2p_batching.py
run torchrun --standalone --nproc-per-node=2 tests/payload_normalization_canary.py
run python tests/test_payload_rotation.py
run python tests/test_payload_transport.py
run python tests/test_profiler_ucxx.py
run python tests/test_ucxx_data_packer_mixin.py
run python tests/test_ucxx_fetch_engine.py
run python -m pytest -q tests/test_ucxx_operation_ownership.py
run python -m pytest -q tests/test_ucxx_producer_ownership.py
run python -m pytest -q tests/test_ucxx_context_drain.py
run python -m pytest -q tests/test_ucxx_endpoint_retirement.py
run python -m pytest -q tests/test_ucxx_context_native.py
run python -m pytest -q tests/test_ucxx_lifetime_regressions.py
run python -m pytest -q tests/test_ucxx_copy_cuda.py
run python tests/test_ucxx_payload_producer.py
run python tests/test_ucxx_transport.py
run python tests/test_launcher_shutdown.py
# Same predicate as above, for the multi-node sbatch template.
run python tests/test_slurm_multinode_exit.py
# Guards the wait/teardown helper the GPU suites below rely on to stay bounded.
run python tests/test_subprocess_helpers.py
run python -m pytest -q tests/test_policy_overfit_fixture.py
run python tests/test_process_flow.py
# Composed-transport seam and the UCXX end-to-end guard.  A test file
# does nothing until it is named here -- run_test.sh is the only thing
# build_and_test runs.
run python tests/test_transport_strategy.py
run python tests/test_prefetch_mixin.py
run python tests/test_trajectory.py
run python tests/test_rollout_prefetch_loop_integration.py
run python -m pytest -q tests/test_generation_prefetch_cancellation.py
run python -m pytest -q tests/test_generation_preparation_identity.py
run python tests/test_ucxx_e2e.py
run python tests/test_custom_class.py
run python tests/test_math_verify.py
run python tests/test_policy_overfit.py
run python tests/test_data_packer.py
run python tests/test_dataset_signature.py
run python tests/test_put_rollouts.py
run python tests/test_trajectory_iteration.py
run python tests/test_gym_example.py
# Pytest-style CPU suites; install pytest in case the image lacks it.
run python -m pytest -q tests/test_objective_weighting.py tests/test_vla_objective_weighting.py tests/test_objective_cohort.py
run /bin/bash -c "python -m pip install --quiet pytest && python -m pytest -q tests/test_completion_admission_modes.py tests/test_completion_reporting.py tests/test_controller_completion_admission.py tests/test_reward_callbacks.py tests/test_application_callbacks.py"
run /bin/bash -c "python -m pip install --quiet pytest && python -m pytest -q tests/test_completion_admission.py tests/test_discarded_rollout_accounting.py tests/test_zero_staleness_refill_deadlock.py tests/test_weight_sync.py tests/test_checkpoint.py tests/test_ranked_rollout_end_and_wst_fence.py tests/test_rollout_mesh_guard.py tests/test_rollout_mesh_retirement.py tests/test_weight_sync_rebuild_safety.py tests/test_r2r_unseeded_source.py tests/test_terminal_checkpoint_trainer_hooks.py tests/test_terminal_drain_protocol.py tests/test_training_complete_checkpoint.py tests/test_p2r_grouping.py tests/test_tensor_packing.py"
run python -m pytest -q tests/test_dispatch_fetch_bounds.py
run python -m pytest -q tests/test_strict_refill_batch_versions.py
run python -m pytest -q tests/test_prompt_dispatch_liveness.py
run python -m pytest -q tests/test_execution_plan.py tests/test_execution_corpus.py tests/test_execution_storage.py tests/test_execution_objectives.py tests/test_execution_models.py tests/test_execution_native_sft.py tests/test_execution_distributed.py tests/test_execution_generation_resume.py
run python -m pytest -q tests/test_execution_application_trainer.py tests/test_execution_packing.py tests/test_execution_sequences.py tests/test_execution_record_content.py
run python -m pytest -q tests/test_rank_dispatch_refill.py
run torchrun --standalone --nproc-per-node=2 tests/rank_dispatch_canary.py --backend gloo
run python -m pytest -q tests/test_dispatch_failure_reporting.py
run python -m pytest -q tests/test_dispatch_publication.py
run python -m pytest -q tests/test_dispatch_accounting.py
run python -m pytest -q tests/test_dispatch_lifecycle.py
run python -m pytest -q tests/test_dispatch_exhaustion.py
run python -m pytest -q tests/test_dispatch_regressions.py
run python -m pytest -q tests/test_validation_round.py
run python -m pytest -q tests/test_validation_drain.py
run python -m pytest -q tests/test_ordered_receipt.py
run python -m pytest -q tests/test_producer_reservations.py
for reservation_case in healthy departure lost-fetch lost-report strict-refill; do
    run torchrun --standalone --nproc-per-node=2 tests/producer_reservation_canary.py \
        --case "$reservation_case" --device cpu \
        --expected-package-root "$(python -c 'from pathlib import Path; import cosmos_rl; print(Path(cosmos_rl.__file__).resolve().parent)' | tail -1)"
done
run python -m pytest -q tests/test_rollout_report_receipts.py
run python -m pytest -q tests/test_training_fetch_receipts.py
run python -m pytest -q tests/test_colocated_final_step_refill.py
run python -m pytest -q tests/test_colocated_exhaustion.py
run python -m pytest -q tests/test_colocated_discard_settlement.py tests/test_colocated_on_policy_queue.py tests/test_colocated_resume_version.py
run python -m pytest -q tests/test_colocated_policy_version.py
run torchrun --standalone --nproc-per-node=2 tests/colocated_policy_version_canary.py --cpu
run python -m pytest -q tests/test_colocated_batch_capacity.py
run python -m pytest -q tests/test_validation_delivery_contract.py
run python -m pytest -q tests/test_validation_http_receipts.py
run python -m pytest -q tests/test_trt_validation_delivery.py
run python -m unittest -v tests.contracts.test_trainer_metrics_contract
run python -m unittest -v tests.contracts.test_config_routing_contract
run python -m unittest -v tests.contracts.test_model_registry_contract
run python -m unittest -v tests.contracts.test_rl_worker_trainer_surface_contract
run python -m unittest -v tests.utils.test_network_util
run python tests/test_sequence_packing.py
run python tests/test_integration.py --stream
run python tests/test_hf_models.py
run /bin/bash -c "torchrun --nproc_per_node=2 tests/test_hf_models_tp.py"
run python tests/test_activation_offload.py
run python tests/test_policy_variant.py
run python tests/test_deepep.py
# Six model-loading/training cases share this entry.
SUITE_TIMEOUT=30m run python tests/test_colocated.py
run python tests/test_teacher_model.py
run python -m pytest -q tests/test_teacher_channel.py
run python -m pytest -q tests/test_teacher_update.py
run /bin/bash -c "torchrun --nproc_per_node=4 tests/test_qwen3_vl_moe.py"
run python tests/test_vllm_rollout_async.py
run python tests/test_custom_args.py
run python tests/test_colocated_separated.py
run python tests/test_load_balanced_dataset.py
run python -m pytest -q tests/test_resume_data_index.py
run /bin/bash -c "torchrun --nproc_per_node=8 tests/test_data_loader.py"
# run python tests/test_diffusion_rl_e2e.py
# run /bin/bash -c "torchrun --nproc_per_node=8 tests/test_cosmos3_trajectory_equivalence.py"
# run /bin/bash -c "torchrun --nproc_per_node=8 tests/test_dpo_direct.py --tp_size 8"
# run python tests/test_wfm_dpo.py
# run python tests/test_wfm_nft.py
# run python tests/test_refactor_contracts.py

if (( ${#SKIPPED[@]} > 0 )); then
    echo
    echo "================ SUMMARY: ${#SKIPPED[@]} suite(s) SKIPPED (ran nothing) ================"
    printf '  - %s\n' "${SKIPPED[@]}"
fi

if (( ${#FAILED[@]} > 0 )); then
    echo
    echo "================ SUMMARY: ${#FAILED[@]} test(s) failed ================"
    printf '  - %s\n' "${FAILED[@]}"
    exit 1
fi

echo
echo "================ SUMMARY: all tests passed ================"
