#!/usr/bin/env python3
"""Focused tests for public-stage-conditioned policy adapters."""
import os
import tempfile
import json
import copy
import hashlib
import inspect

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("DIAMOND_CHAIN", "1")
os.environ.setdefault("BLAZE_BACKEND", "cpu")

import ppo_chain_cu as trainer
import train_stage22_outcomes as outcome_trainer
from ppo_chain_cu import (BASE_NSCAL, CAM_H, CAM_W, CX, CY, EP_DEC,
                          HEADS, HEAD_OFFSETS,
                          CAMERA_SCALES, CAMERA_SCALE_HEAD,
                          CAMERA_SCALE_FINE_ACTION,
                          CAMERA_SCALE_COARSE_ACTION,
                          CAMERA_SCALE_COARSE_LOGIT,
                          HOTBAR_GUARD_MIN_SAMPLES, HOTBAR_GUARD_PATIENCE,
                          HOTBAR_NOOP_RECOVERY_PROB,
                          INVENTORY_FEATURE_DIM,
                          INVENTORY_LEGACY_FEATURE_DIM,
                          INVENTORY_DAMAGE_FEATURE_DIM,
                          NCH, NSCAL, N_STAGES,
                          INVENTORY_SOURCE_NOOP_RECOVERY_PROB,
                          DIAMOND11_CONTACT_MAX_LOGIT_GAIN,
                          TABLE_CLOSE_LR_MULT,
                          TABLE_CLOSE_EXPLORATION_COEF,
                          TABLE_CLOSE_EXPLORATION_ENTROPY_FLOOR,
                          TABLE_CLOSE_EXPLORATION_HEADS,
                          FURNACE_CLOSE_EXPLORATION_COEF,
                          FURNACE_CLOSE_EXPLORATION_ENTROPY_FLOOR,
                          FURNACE_CLOSE_EXPLORATION_HEADS,
                          SEARCH_PROGRESS_EXPLORATION_COEF,
                          SEARCH_PROGRESS_EXPLORATION_ENTROPY_FLOOR,
                          DIAMOND_BAND_NOJUMP_PROB_FLOOR,
                          DIAMOND_BAND_NOJUMP_RECOVERY_PROB,
                          DIAMOND11_TURN_RECOVERY_PROB,
                          DIAMOND11_STRIP_TURN_RECOVERY_PROB,
                          DIAMOND_BAND_MOTION_HEAD_ACTIONS,
                          DIAMOND_VISIBLE_CENTER_HEADS,
                          EQUIPMENT_REACQUIRE_HEADS,
                          EQUIPMENT_REACQUIRE_RECOVERY_PROB,
                          STAGE30_PICK_RETENTION_PROB_FLOOR,
                          STAGE30_PICK_RETENTION_RECOVERY_PROB,
                          STAGE30_PICK_MAX_DAMAGE,
                          STAGE30_RESTART_PICK_MAX_DAMAGE,
                          diamond_frontier_inventory_metadata,
                          DIAMOND_CLOSED_PROOF_VERSION,
                          diamond_closed_bundle_paths,
                          diamond_closed_capture_mask,
                          DIAMOND_MATERIAL_PROOF_VERSION,
                          diamond_material_bundle_paths,
                          diamond_material_policy_path,
                          diamond_material_transition_capture_mask,
                          file_sha256, sampled_action_row_sha256,
                          load_iron_transition_resume_evidence,
                          validate_diamond_closed_frontier_metadata,
                          validate_diamond_material_frontier_metadata,
                          TABLE_DISENGAGE_HEAD,
                          TABLE_DISENGAGE_RECOVERY_PROB,
                          RECRAFT_TABLE_DISENGAGE_GAIN,
                          RECRAFT_TABLE_CONTINUITY_PROB_FLOOR,
                          FURNACE_FUEL_HEAD,
                          FURNACE_FUEL_NOOP_RECOVERY_PROB,
                          FURNACE_CLOSE_CONTINUITY_STAGE,
                          FURNACE_CLOSE_CONTINUITY_HEAD_ACTIONS,
                          FURNACE_CLOSE_CONTINUITY_INITIAL_GAIN,
                          FURNACE_EXIT_HEAD_PHASE,
                          FURNACE_EXIT_FOOT_PHASE,
                          FURNACE_EXIT_ADVANCE_PHASE,
                          FURNACE_EXIT_TURN_PHASE,
                          RECRAFT_TABLE_TURN_PHASE,
                          RECRAFT_TABLE_TURN_LEFT_PHASE,
                          RECRAFT_TABLE_DISMANTLE_PHASE,
                          RECRAFT_TABLE_BREAK_PHASE,
                          RECRAFT_TABLE_PLACED_PHASE,
                          RECRAFT_TABLE_RECOVERY_HEAD_PHASE,
                          RECRAFT_TABLE_RECOVERY_FOOT_PHASE,
                          RECRAFT_TABLE_RECOVERY_ADVANCE_PHASE,
                          RECRAFT_TABLE_CLOSE_PHASE,
                          FURNACE_PILLAR_SELECT_PHASE,
                          FURNACE_PILLAR_PLACE_PHASE,
                          FURNACE_PILLAR_REACQUIRE_SUCCESS_PHASE,
                          FURNACE_PILLAR_REACQUIRE_RETRY_PHASE,
                          FURNACE_PILLAR_SETTLE_PHASE,
                          FURNACE_PILLAR_JUMP_PHASE,
                          FURNACE_PILLAR_POST_SETTLE_PHASE,
                          FURNACE_PILLAR_OVERHEAD_PHASE,
                          FURNACE_PILLAR_ORIENT_PHASE,
                          FURNACE_PILLAR_READY_PHASE,
                          FURNACE_PILLAR_SELECT_DECISIONS,
                          FURNACE_PILLAR_JUMP_DECISIONS,
                          FURNACE_PILLAR_PITCH,
                          FURNACE_PILLAR_OVERHEAD_PITCH,
                          FURNACE_PILLAR_PLACE_DECISIONS,
                          FURNACE_PILLAR_ORIENT_DECISIONS,
                          FURNACE_PILLAR_MIN_COBBLE,
                          FURNACE_PILLAR_GAIN,
                          FURNACE_PILLAR_SLOT_GAIN,
                          FURNACE_SUPPORT_SNEAK_GAIN,
                          FURNACE_SUPPORT_ATTACK_NOOP_GAIN,
                          FURNACE_SUPPORT_PITCH_GAIN,
                          FURNACE_RETURN_PITCH,
                          FURNACE_PILLAR_HEADS,
                          RECRAFT_TABLE_BREAK_DECISIONS,
                          RECRAFT_TABLE_PICKUP_GRACE_DECISIONS,
                          FURNACE_EXIT_ADVANCE_DECISIONS,
                          FURNACE_EXIT_ADVANCE_DISTANCE,
                          FURNACE_EXIT_TURN_YAW_DEGREES,
                          RECRAFT_TABLE_HEADING_TOLERANCE,
                          RECRAFT_TABLE_TURN_DECISIONS,
                          RECRAFT_TABLE_HEAD_PITCH,
                          RECRAFT_TABLE_FOOT_PITCH,
                          MINING_CONTACT_HEAD_ACTIONS,
                          MINING_CONTACT_PROB_FLOOR,
                          MINING_CONTACT_RECOVERY_PROB, NPLANES,
                          COAL_DESCENT_HEAD_ACTIONS,
                          COAL_DESCENT_INITIAL_GAIN,
                          COAL_VISIBLE_CENTER_HEADS,
                          COAL_VISIBLE_CENTER_INITIAL_GAIN,
                          COAL_VISIBLE_CENTER_PROB_FLOOR,
                          COAL_VISIBLE_CENTER_RECOVERY_PROB,
                          IRON_VISIBLE_CENTER_HEADS,
                          IRON_VISIBLE_CENTER_INITIAL_GAIN,
                          IRON_VISIBLE_CENTER_PROB_FLOOR,
                          IRON_VISIBLE_CENTER_RECOVERY_PROB,
                          COAL_VISIBLE_APPROACH_HEAD,
                          COAL_VISIBLE_APPROACH_ACTION,
                          COAL_VISIBLE_APPROACH_INITIAL_GAIN,
                          COAL_VISIBLE_APPROACH_PROB_FLOOR,
                          COAL_VISIBLE_APPROACH_RECOVERY_PROB,
                          NOCRAFT_PROB_FLOOR, NOCRAFT_RECOVERY_PROB,
                          OPTION_PRIOR_COOLDOWN_CHUNKS,
                          OPTION_PRIOR_MAX_LOGIT_STEP,
                          OPTION_PRIOR_MINING_PATIENCE,
                          PUBLIC_CONTAINER_INDEX,
                          PUBLIC_COAL_INDEX,
                          PUBLIC_IRONORE_INDEX,
                          PUBLIC_CONDITION_DIM,
                          PUBLIC_SEARCH_PROGRESS_DIM,
                          STAIRCASE_FOOT_PITCH,
                          STAIRCASE_ADVANCE_DECISIONS,
                          STAIRCASE_ADVANCE_DISTANCE,
                          STAIRCASE_PICKUP_GRACE_DECISIONS,
                          STRIP_SEGMENT_BLOCKS,
                          DIAMOND_ENTRY_SEGMENT_BLOCKS,
                          DIAMOND_ENTRY_INITIAL_TURNS,
                          STAGE30_STRIP_FOOT_PITCH,
                          STRIP_TURN_DECISIONS,
                          STRIP_TURN_YAW_DEGREES,
                          STRIP_TURN_RIGHT_YAW_DEGREES,
                          STRIP_STEP_UP_STALL_DECISIONS,
                          STRIP_STEP_UP_DECISIONS,
                          STRIP_STEP_UP_MAX_DEPTH,
                          STRIP_DESCENT_STALL_DECISIONS,
                          STRIP_DESCENT_DECISIONS,
                          STRIP_DESCENT_TARGET_Y,
                          PUBLIC_ATTACK_REACH_DEPTH,
                          STONE_PICK_COAL_DECISIONS, STONE_PICK_COAL_TICKS,
                          DIAMOND_PICK_DIAMOND_DECISIONS,
                          WORKSTATION_FEATURE_DIM,
                          WORKSTATION_LEGACY_FEATURE_DIM,
                          WORKSTATION_ORIENTATION_FEATURE_DIM,
                          WORKSTATION_YAW_FEATURE_DIM,
                          WORKSTATION_STATE_DIM,
                          WORKSTATION_ANCHOR_STATE_DIM,
                          WORKSTATION_BREADCRUMB_CAPACITY,
                          WORKSTATION_BREADCRUMB_STEP_DISTANCE,
                          WORKSTATION_BREADCRUMB_MAX_CAPTURE_GAP,
                          FRONTIER_BUNDLE_VERSION,
                          frontier_policy_path,
                          IRON_MATERIAL_STAGE, IRON_MATERIAL_PROOF_VERSION,
                          iron_material_bundle_paths,
                          iron_material_policy_path,
                          iron_material_capture_mask,
                          legal_iron_adjacent_transition_mask,
                          legal_iron_adjacent_transition_indices,
                          legal_iron_search_transition_mask,
                          iron_material_level_after_stage_capture,
                          select_iron_material_rehearsal_metadata,
                          route_iron_material_rehearsal_slots,
                          route_strict_stage22_balanced_slots,
                          validate_unique_cold_iron_rehearsal_records,
                          deterministic_iron_heldout_anchor_records,
                          heldout_frontier_capture_mask,
                          heldout_iron_completion_transition_mask,
                          public_furnace_breadcrumb_capture_eligible,
                          IRON_LOW_BAND_STAGE, IRON_LOW_BAND_HEAD_ACTIONS,
                          IRON5_DIVERSITY_TURN_DEGREES,
                          IRON5_DIVERSITY_TURN_GAIN,
                          FURNACE_RETURN_STAGE, DIAMOND_TABLE_RETURN_STAGE,
                          WORKSTATION_RETURN_STAGES,
                          FURNACE_CLOSE_FRONTIER_DEC,
                          IRON_MATERIAL_FRONTIER_DEC,
                          FURNACE_RETURN_FRONTIER_DEC,
                          FURNACE_RETURN_STABLE_DECISIONS,
                          FURNACE_RETURN_LANDED_STABLE_DECISIONS,
                          FURNACE_RETURN_HEAD_ACTIONS,
                          FURNACE_RETURN_INITIAL_GAIN,
                          RAW_NEUTRAL_HEAD_ACTIONS,
                          RAW_NEUTRAL_INITIAL_GAIN,
                          SNEAK_HEAD,
                          FURNACE_DIG_CONTINUITY_GAIN,
                          FURNACE_DIG_PHASE_OFFSET,
                          DIAMOND_ENTRY_HEADING_READY_PHASE_OFFSET,
                          FURNACE_PUBLIC_BREAK_MIN_DIG,
                          FURNACE_PUBLIC_BREAK_DEPTH_DELTA,
                          FURNACE_RETURN_PROB_FLOOR,
                          FURNACE_RETURN_RECOVERY_PROB,
                          apply_workstation_return_probability_prior,
                          accumulate_furnace_return_sample_matches,
                          furnace_return_height_bundle_paths,
                          furnace_return_height_capture_mask,
                          furnace_return_horizontal_bundle_paths,
                          furnace_return_horizontal_capture_mask,
                          advance_furnace_return_pose_stability,
                          furnace_return_phase_bundle_paths,
                          furnace_return_recraft_bundle_paths,
                          advance_furnace_recraft_capture_pending,
                          furnace_return_recraft_capture_mask,
                          RECRAFT_COMPLETE_GRACE_DECISIONS,
                          furnace_return_progress_code,
                          furnace_return_phase_capture_mask,
                          public_furnace_support_sneak_condition,
                          DIAMOND_ENTRY_STAGE,
                          STAGE30_FRONTIER_DEC,
                          STAGE30_CONTACT_GRACE_DEC,
                          DIAMOND_ENTRY_SEARCH_INCREMENT,
                          DIAMOND_ENTRY_STALL_DECISIONS,
                          DIAMOND_ENTRY_STALL_TURN_CAP,
                          DIAMOND_ENTRY_DIVERSITY_PHASE,
                          DIAMOND_ENTRY_DIVERSITY_PROB_FLOOR,
                          DIAMOND_ENTRY_DIVERSITY_RECOVERY_PROB,
                          DIAMOND_ENTRY_CARDINAL_INITIAL_GAIN,
                          DIAMOND_ENTRY_CARDINAL_HEADS,
                          STAGE30_HEAD_OPEN_STALL_DECISIONS,
                          STAGE30_HEAD_OPEN_PROGRESS_DISTANCE,
                          STAGE30_DESCENT_GAIN,
                          STAGE30_DESCENT_HEADS,
                          STAGE30_DESCENT_HEAD_PITCH,
                          STAGE30_DESCENT_FOOT_PITCH,
                          STAGE30_VERTICAL_REACH,
                          DIAMOND_ENTRY_RESERVOIR_EXTRA_SLOTS,
                          diamond_entry_depth_bundle_paths,
                          diamond_entry_depth_capture_mask,
                          diamond_entry_search_bundle_paths,
                          diamond_entry_search_capture_mask,
                          diamond_entry_contact_capture_mask,
                          diamond_entry_contact_bundle_paths,
                          diamond_entry_lineage_capture_mask,
                          diamond_entry_capture_recycle_mask,
                          validate_diamond_entry_reservoir_metadata,
                          load_diamond_entry_reservoir_metadata,
                          select_diamond_entry_restart_metadata,
                          route_diamond_entry_reservoir_slots,
                          curriculum_truncation_mask,
                          advance_public_option_age,
                          route_public_option_restarts,
                          route_training_same_option_restarts,
                          cold_spawn_progress_stage,
                          cold_stage23_entry_mask,
                          update_cold_stage23_equipment_audit,
                          diamond_episode_terminal_mask,
                          milestone_frontier_capture_cut,
                          frozen_policy_hash_check_due,
                          retain_policy_rollout_buffers,
                          cold_retention_recovery_due,
                          DIAMOND_MATERIAL_STAGE,
                          DIAMOND_DAMAGE_STALL_DECISIONS,
                          diamond_material_bundle_paths,
                          diamond_material_capture_mask,
                          diamond_height_bundle_paths,
                          diamond_height_capture_mask,
                          diamond_search_bundle_paths,
                          diamond_search_capture_mask,
                          diamond_search_transition_capture_mask,
                          diamond_search_public_bins,
                          diamond_search_variant_id,
                          diamond_search_proven_bundle_paths,
                          validate_diamond_search_frontier_metadata,
                          select_diamond_search_reservoir_metadata,
                          option_frontier_rehearsal_recycle_mask,
                          height_frontier_rehearsal_recycle_mask,
                          ChainPolicy, PublicWorkstationMemory,
                          PublicStaircaseMemory,
                          StageCurriculum,
                          apply_equipment_probability_prior,
                          apply_equipment_reacquire_probability_prior,
                          apply_stage30_pick_retention_probability_prior,
                          apply_mining_contact_probability_prior,
                          apply_coal_center_probability_prior,
                          apply_iron_center_probability_prior,
                          apply_coal_approach_probability_prior,
                          apply_iron_low_band_pitch_probability_prior,
                          apply_iron_low_band_motion_probability_prior,
                          apply_furnace_return_probability_prior,
                          apply_diamond_band_nojump_probability_prior,
                          apply_diamond_band_pitch_probability_prior,
                          apply_diamond_band_motion_probability_prior,
                          apply_diamond11_turn_probability_prior,
                          apply_diamond_entry_diversity_probability_prior,
                          apply_diamond_strip_turn_probability_prior,
                          apply_diamond11_strip_turn_probability_prior,
                          apply_diamond_visible_center_probability_prior,
                          apply_table_disengage_probability_prior,
                          apply_furnace_fuel_noop_probability_prior,
                          accumulate_table_disengage_probability,
                          accumulate_mining_contact_probabilities,
                          accumulate_coal_center_probabilities,
                          accumulate_iron_center_probabilities,
                          accumulate_iron_low_band_probabilities,
                          accumulate_furnace_return_probabilities,
                          accumulate_stage30_pick_retention_probabilities,
                          apply_option_probability_prior, acts_to_rows,
                          decode_sampled_action,
                          craft_required_logit_delta, craft_action_logit_delta,
                          craft_guard_target_actions, load_policy_state,
                          load_frontier_bundle_metadata, frontier_bundle_paths,
                          public_required_tool_held,
                          public_policy_option_stage, build_scal,
                          public_emergency_table_attack_noop_condition,
                          public_emergency_table_visible_open_condition,
                          public_emergency_table_placement_targets,
                          public_stage24_portable_table_retention_condition,
                          EMERGENCY_TABLE_PLACEMENT_HEADS,
                          EMERGENCY_TABLE_PLACEMENT_GAIN,
                          PORTABLE_TABLE_RETENTION_GAIN,
                          public_mining_contact_condition,
                          public_equipment_reacquire_targets,
                          public_furnace_pillar_action_targets,
                          public_furnace_support_attack_noop_condition,
                          public_furnace_support_pitch_targets,
                          public_stage30_pick_retention_targets,
                          restore_public_slot_history,
                          public_diamond_band_search_condition,
                          public_coal_descent_condition,
                          public_coal_descent_pitch_targets,
                          public_coal_center_targets,
                          public_iron_center_targets,
                          public_coal_approach_condition,
                          public_iron_low_band_search_condition,
                          public_iron_low_band_pitch_targets,
                          public_iron5_diversity_turn,
                          public_furnace_return_excavation_condition,
                          public_furnace_return_pitch_targets,
                          public_furnace_return_action_targets,
                          public_furnace_breadcrumb_axis_targets,
                          public_table_return_axis_targets,
                          public_furnace_horizontal_return_condition,
                          public_furnace_horizontal_axis_targets,
                          public_furnace_horizontal_action_targets,
                          public_furnace_near_open_targets,
                          accumulate_table_return_axis_statistics,
                          apply_table_return_axis_probability_prior,
                          TABLE_RETURN_AXIS_GAIN,
                          TABLE_RETURN_NOARC_GAIN,
                          FURNACE_HORIZONTAL_AXIS_GAIN,
                          FURNACE_HORIZONTAL_ACTION_GAIN,
                          FURNACE_NEAR_OPEN_GAIN,
                          FURNACE_NEAR_OPEN_HEADS,
                          diamond_table_return_capture_mask,
                          diamond_table_return_bundle_paths,
                          public_diamond_stage30_search_condition,
                          public_stage30_descent_action_targets,
                          public_diamond_search_pitch_targets,
                          public_diamond_search_jump_targets,
                          public_diamond11_staircase_contact,
                          public_diamond11_staircase_camera_targets,
                          public_diamond11_staircase_heading_hold,
                          public_diamond11_partial_stall_condition,
                          public_diamond11_staircase_advance,
                          public_diamond11_strip_turn,
                          public_diamond_entry_diversity_turn,
                          public_diamond_entry_strip_advance,
                          public_diamond_entry_cardinal_targets,
                          public_diamond11_step_up,
                          public_diamond11_band_descent,
                          public_diamond11_strip_turn_targets,
                          public_diamond11_motion_telemetry_mask,
                          public_diamond_center_targets,
                          public_table_disengage_forward_targets,
                          public_diamond11_table_close_features,
                          learned_table_close_exploration_loss,
                          learned_furnace_close_exploration_loss,
                          furnace_close_exploration_coefficient,
                          learned_search_progress_exploration_loss,
                          public_recraft_table_disengage_condition,
                          public_recraft_heading_restore_condition,
                          public_furnace_fuel_noop_condition,
                          public_furnace_close_continuity_condition,
                          public_furnace_close_continuity_targets,
                          public_furnace_dig_continuity_condition,
                          resolve_warm_checkpoint_path,
                          write_action_trace_atomic,
                          required_mining_target_plane_by_stage,
                          required_mining_tool_by_stage,
                          diagnostic_option_rows, prime_policy_inputs,
                          frontier_bundle_paths,
                          furnace_closed_frontier_transition_mask,
                          furnace_open_frontier_transition_mask,
                          load_frontier_bundle_metadata,
                          policy_frontier_capture_mask,
                          snapshot_furnace_continuation_metadata,
                          validate_cold_furnace_open_variant_metadata,
                          validate_cold_furnace_open_variant_set,
                          select_cold_furnace_open_variant_metadata,
                          COLD_FURNACE_OPEN_PROOF_VERSION,
                          policy_optimizer_groups,
                          reward_actions_from_host_rows)
from reward_diamond import (DiamondReward, DiamondRewardSpec,
                            advance_curriculum_stage_numpy,
                            curriculum_stage_at_observation_numpy,
                            diamond_units_numpy, IX_COBBLE, IX_COAL,
                            IX_IRONORE, IX_HELD,
                            IX_CONTAINER, IX_DIAMOND, IX_DPICK, IX_INGOT,
                            IX_IPICK, IX_WPICK, IX_SPICK, IX_DIG, IX_TABLE,
                            IX_STICK)


WORKSTATION_BEGIN = BASE_NSCAL + INVENTORY_FEATURE_DIM
WORKSTATION_END = WORKSTATION_BEGIN + WORKSTATION_FEATURE_DIM


def exact_test_furnace_snapshot_metadata():
    """Synthetic sidecar-only v3 record for loader bookkeeping tests."""
    empty = {"item": 0, "count": 0, "meta": 0}
    inactive = {
        "active": False, "position": [0, 0, 0],
        "input": empty.copy(), "fuel": empty.copy(),
        "output": empty.copy(), "burn_time": 0,
        "current_burn_time": 0, "cook_time": 0, "total_cook": 0,
    }
    active = copy.deepcopy(inactive)
    active.update({
        "active": True, "position": [0, 52, 0],
        "fuel": {"item": 263, "count": 1, "meta": 0},
    })
    state = {
        "snapshot_version": 3, "furnace_state_version": 1,
        "active_furnace": -1,
        "furnaces": [active] + [copy.deepcopy(inactive) for _ in range(15)],
    }
    result = snapshot_furnace_continuation_metadata(state)
    result["serialized_furnace_state"] = state
    return result


def exact_test_cold_furnace_open_variant(action_value=0,
                                          world_hash="a" * 64,
                                          lineage="cold-lineage-a"):
    empty = {"item": 0, "count": 0, "meta": 0}
    inactive = {
        "active": False, "position": [0, 0, 0],
        "input": empty.copy(), "fuel": empty.copy(),
        "output": empty.copy(), "burn_time": 0,
        "current_burn_time": 0, "cook_time": 0, "total_cook": 0,
    }
    active = copy.deepcopy(inactive)
    active.update({
        "active": True, "position": [4, 42, 9],
        "fuel": {"item": 263, "count": 1, "meta": 0},
    })
    furnace_state = {
        "snapshot_version": 3, "furnace_state_version": 1,
        "active_furnace": 0,
        "furnaces": [active] + [copy.deepcopy(inactive) for _ in range(15)],
    }
    pre = np.zeros(23, dtype=np.int32)
    post = pre.copy()
    post[IX_CONTAINER] = 2
    inventory = np.zeros((36, 3), dtype=np.int32)
    row = np.zeros(15, dtype=np.float64)
    row[0] = action_value
    payload = {
        "cold_furnace_open_proof_version":
            COLD_FURNACE_OPEN_PROOF_VERSION,
        "snapshot_version": 3,
        "seed": 2,
        "declared_t0_seed": 2,
        "declared_t0_snapshot_sha256": "d" * 64,
        "source": "sampled_policy_rollout",
        "cold_spawn_lineage": True,
        "capture_only_no_updates": True,
        "adjacent_furnace_open_proof": True,
        "admission_basis": "live_public_nonfurnace_to_furnace",
        "depends_on_stage22_label": False,
        "pre_status23": pre.tolist(),
        "status23": post.tolist(),
        "pre_container": 0,
        "post_container": 2,
        "public_inventory_layout": inventory.tolist(),
        "sampled_action_authoritative": True,
        "sampled_action_row_15": row.tolist(),
        "sampled_action_row_sha256": sampled_action_row_sha256(row),
        "sampled_lineage_id": lineage,
        "sampling_policy_sha256": "c" * 64,
        "policy_parameter_sha256": "p" * 64,
        "loaded_policy_parameter_sha256": "p" * 64,
        "snapshot_sha256": world_hash,
        "world_snapshot_sha256": world_hash,
        "serialized_furnace_state": furnace_state,
        "cpu_metal_reset_parity": True,
        "cpu_metal_reset_parity_snapshot_sha256": world_hash,
    }
    payload.update(snapshot_furnace_continuation_metadata(
        furnace_state, inventory, 0))
    return payload


def test_cold_furnace_open_admission_is_adjacent_exact_and_fail_closed():
    prior = np.zeros((6, 23), dtype=np.int32)
    current = prior.copy()
    prior[:, IX_CONTAINER] = [0, 2, 1, 2, 0, 0]
    current[:, IX_CONTAINER] = [2, 2, 2, 0, 1, 0]
    assert furnace_open_frontier_transition_mask(
        prior, current).tolist() == [True, False, True, False, False, False]

    valid = exact_test_cold_furnace_open_variant()
    assert validate_cold_furnace_open_variant_metadata(valid, 2)
    from_table = copy.deepcopy(valid)
    from_table["pre_status23"][IX_CONTAINER] = 1
    from_table["pre_container"] = 1
    assert validate_cold_furnace_open_variant_metadata(from_table, 2)
    # The live candidate may be checked before, but never admitted without,
    # the separate CPU/Metal reset certificate.
    unverified = copy.deepcopy(valid)
    unverified.pop("cpu_metal_reset_parity")
    assert validate_cold_furnace_open_variant_metadata(
        unverified, 2, require_cpu_metal_parity=False)
    try:
        validate_cold_furnace_open_variant_metadata(unverified, 2)
        raise AssertionError("missing parity certificate was admitted")
    except RuntimeError:
        pass

    corruptions = (
        ("snapshot_version", 2),
        ("cold_spawn_lineage", False),
        ("capture_only_no_updates", False),
        ("source", "frontier_rehearsal"),
        ("sampled_action_authoritative", False),
        ("depends_on_stage22_label", True),
        ("pre_container", 2),
        ("post_container", 0),
        ("world_snapshot_sha256", "b" * 64),
        ("policy_parameter_sha256", "q" * 64),
        ("cpu_metal_reset_parity", False),
    )
    for key, value in corruptions:
        candidate = copy.deepcopy(valid)
        candidate[key] = value
        try:
            validate_cold_furnace_open_variant_metadata(candidate, 2)
            raise AssertionError(f"corrupt candidate field admitted: {key}")
        except RuntimeError:
            pass
    stale = copy.deepcopy(valid)
    stale["pre_status23"][IX_CONTAINER] = 2
    try:
        validate_cold_furnace_open_variant_metadata(stale, 2)
        raise AssertionError("historical/generic stage-21 state was admitted")
    except RuntimeError:
        pass
    empty = copy.deepcopy(valid)
    empty["serialized_furnace_state"]["furnaces"][0]["fuel"] = {
        "item": 0, "count": 0, "meta": 0}
    try:
        validate_cold_furnace_open_variant_metadata(empty, 2)
        raise AssertionError("empty furnace payload was admitted")
    except RuntimeError:
        pass

    variants = [
        exact_test_cold_furnace_open_variant(0, "a" * 64, "lineage-a"),
        exact_test_cold_furnace_open_variant(1, "b" * 64, "lineage-b"),
    ]
    assert validate_cold_furnace_open_variant_set(variants, 2)
    for field in ("world_snapshot_sha256", "sampled_lineage_id",
                  "sampled_action_row_sha256"):
        duplicate = copy.deepcopy(variants)
        duplicate[1][field] = duplicate[0][field]
        if field == "world_snapshot_sha256":
            duplicate[1]["snapshot_sha256"] = duplicate[0][field]
            duplicate[1]["cpu_metal_reset_parity_snapshot_sha256"] = \
                duplicate[0][field]
        try:
            validate_cold_furnace_open_variant_set(duplicate, 2)
            raise AssertionError(f"duplicate {field} was admitted")
        except RuntimeError:
            pass


def test_capture_only_action_trace_is_exact_and_does_not_mutate_rows():
    rows = np.arange(45, dtype=np.float64).reshape(3, 15)
    authoritative = rows.copy()
    with tempfile.TemporaryDirectory() as root:
        path = os.path.join(root, "cold.actions.npy")
        write_action_trace_atomic(path, rows)
        restored = np.load(path, allow_pickle=False)
    assert restored.dtype == np.dtype("<f8")
    assert np.array_equal(restored, authoritative)
    assert np.array_equal(rows, authoritative)


def test_capture_only_resets_always_route_to_true_t0_without_action_change():
    seeds = np.asarray([0, 0, 0, 0], dtype=np.int64)
    stages = np.asarray([0, 21, 23, 35], dtype=np.int64)
    rows = np.arange(60, dtype=np.float64).reshape(4, 15)
    seeds_before = seeds.copy()
    stages_before = stages.copy()
    rows_before = rows.copy()

    cold_seeds, cold_stages = trainer.route_capture_only_cold_starts(
        seeds, stages, True)
    assert np.array_equal(cold_seeds, seeds_before)
    assert cold_stages.tolist() == [0, 0, 0, 0]
    assert np.array_equal(seeds, seeds_before)
    assert np.array_equal(stages, stages_before)
    assert np.array_equal(rows, rows_before)

    ordinary_seeds, ordinary_stages = trainer.route_capture_only_cold_starts(
        seeds, stages, False)
    assert np.array_equal(ordinary_seeds, seeds_before)
    assert np.array_equal(ordinary_stages, stages_before)
    assert np.array_equal(rows, rows_before)


def test_frontier_reset_restores_public_elapsed_time_while_t0_stays_zero():
    cold_meta = {"sampled_lineage_decision": 2752}
    slot_elapsed = np.asarray([
        0, trainer.public_elapsed_decision_from_metadata(cold_meta)
    ], dtype=np.int32)
    slots = np.asarray([1, 0], dtype=np.int64)
    slots_before = slots.copy()
    elapsed_before = slot_elapsed.copy()
    restored = trainer.restore_public_elapsed_decisions(
        slots, slot_elapsed)
    assert restored.tolist() == [2752, 0]
    assert np.allclose(restored / EP_DEC, [2752 / EP_DEC, 0.0])
    assert np.array_equal(slots, slots_before)
    assert np.array_equal(slot_elapsed, elapsed_before)
    assert trainer.public_elapsed_decision_from_metadata({}) == 0
    for invalid in (-1, EP_DEC + 1):
        try:
            trainer.public_elapsed_decision_from_metadata({
                "sampled_lineage_decision": invalid})
            raise AssertionError("invalid public elapsed decision admitted")
        except RuntimeError:
            pass


def test_frontier_reset_restores_exact_public_frame_stack_proof():
    captured = np.zeros((NCH, CAM_H, CAM_W), dtype=np.uint8)
    captured[:-trainer.NPLANES] = 3
    captured[-trainer.NPLANES:] = 9
    payload = {}
    sampled_rows = np.arange(45, dtype=np.float64).reshape(3, 15)
    sampled_rows_before = sampled_rows.copy()

    with tempfile.TemporaryDirectory() as root:
        snapshot = os.path.join(root, "seed2_stage23.bsnp")
        trainer.persist_public_observation_stack(
            snapshot, payload, captured)
        meta_path = snapshot[:-5] + ".json"
        restored_file = trainer.validated_public_observation_stack(
            payload, meta_path)
        assert np.array_equal(restored_file, captured)

        slot_stacks = np.zeros(
            (3, NCH, CAM_H, CAM_W), dtype=np.uint8)
        slot_stacks[1] = restored_file
        slot_valid = np.asarray([False, True, False])
        lane_slots = np.asarray([0, 1, 2], dtype=np.int64)
        policy_stack = torch.full(
            (3, NCH, CAM_H, CAM_W), 7, dtype=torch.uint8)
        before = policy_stack.clone()
        count = trainer.restore_public_observation_stacks(
            policy_stack, lane_slots, slot_stacks, slot_valid)
        assert count == 1
        assert torch.equal(policy_stack[0], before[0])
        assert torch.equal(policy_stack[2], before[2])
        assert torch.equal(policy_stack[1], torch.from_numpy(captured))
        assert not torch.equal(
            policy_stack[1, :-trainer.NPLANES],
            policy_stack[1, -trainer.NPLANES:].repeat(
                trainer.STACK - 1, 1, 1))

        old = trainer.validated_public_observation_stack({}, meta_path)
        assert old is None
        invalid = dict(payload)
        invalid["public_observation_stack_sha256"] = "0" * 64
        try:
            trainer.validated_public_observation_stack(invalid, meta_path)
            raise AssertionError("tampered public stack proof admitted")
        except RuntimeError:
            pass

    assert np.array_equal(sampled_rows, sampled_rows_before)


def test_cold_furnace_open_reservoir_loader_requires_independent_proofs():
    with tempfile.TemporaryDirectory() as root:
        for variant in range(2):
            stem = os.path.join(
                root, f"seed2_stage21_cold_variant{variant:02d}")
            snap_path = stem + ".bsnp"
            policy_path = stem + ".policy.pt"
            with open(snap_path, "wb") as stream:
                stream.write(f"world-{variant}".encode())
            with open(policy_path, "wb") as stream:
                stream.write(f"policy-{variant}".encode())
            world_hash = file_sha256(snap_path)
            metadata = exact_test_cold_furnace_open_variant(
                variant, world_hash, f"lineage-{variant}")
            metadata["sampling_policy_sha256"] = file_sha256(policy_path)
            metadata["cpu_metal_reset_parity_snapshot_sha256"] = world_hash
            with open(stem + ".json", "w") as stream:
                json.dump(metadata, stream)
        records = select_cold_furnace_open_variant_metadata(root, [2], 2)
        assert len(records) == 2
        assert [os.path.basename(record[1]) for record in records] == [
            "seed2_stage21_cold_variant00.bsnp",
            "seed2_stage21_cold_variant01.bsnp"]

        invalid_path = os.path.join(
            root, "seed2_stage21_cold_variant01.json")
        with open(invalid_path) as stream:
            invalid = json.load(stream)
        invalid["depends_on_stage22_label"] = True
        with open(invalid_path, "w") as stream:
            json.dump(invalid, stream)
        try:
            select_cold_furnace_open_variant_metadata(root, [2], 2)
            raise AssertionError("stage-label-derived reservoir was admitted")
        except RuntimeError:
            pass


def test_option_adapter_uses_public_stage_feature():
    net = ChainPolicy()
    for parameter in net.parameters():
        parameter.data.zero_()
    planes = torch.zeros(2, NCH, CAM_H, CAM_W)
    scalars = torch.zeros(2, NSCAL)
    scalars[1, 0] = 2.0 / (N_STAGES - 1)
    net.option_biases[2].data[HEAD_OFFSETS[6] + 3] = 5.0
    logits, _ = net(planes, scalars)
    expected = torch.zeros(HEADS[6])
    expected[3] = 5.0
    assert torch.equal(logits[6][1] - logits[6][0], expected)


def test_trainer_status_progression_indices_match_public_abi23():
    import ppo_chain_cu as trainer
    assert (trainer.IX_FURN, trainer.IX_IRONORE, trainer.IX_INGOT,
            trainer.IX_IPICK, trainer.IX_DIAMOND, trainer.IX_DPICK,
            trainer.IX_DSHOVEL, trainer.IX_DAXE, trainer.IX_DHOE,
            trainer.IX_DSWORD) == tuple(range(13, 23))


def assert_legacy_checkpoint_migrates_exactly(checkpoint):
    legacy = torch.load(checkpoint, weights_only=True, map_location="cpu")
    net = ChainPolicy()
    migration = load_policy_state(net, checkpoint, "cpu")
    assert "shared actor -> option-isolated actor" in migration
    planes = torch.rand(3, NCH, CAM_H, CAM_W)
    scalars = torch.rand(3, NSCAL)
    scalars[:, 0] = torch.tensor([0, 15, 41]) / 41
    # New public safety priors intentionally change only their certified
    # conditions. Keep the legacy exactness lane outside the correct-held
    # coal contract so this gate continues to measure migration itself.
    scalars[1, -PUBLIC_CONDITION_DIM] = 0.0
    with torch.no_grad():
        hidden = net.fc(torch.cat([net.conv(planes), scalars], dim=1))
        legacy_action_dim = min(
            legacy["policy_logits.weight"].shape[0], sum(HEADS))
        base = F.linear(
            hidden, legacy["policy_logits.weight"][:legacy_action_dim],
            legacy["policy_logits.bias"][:legacy_action_dim])
        old_bias = legacy.get("option_bias.weight",
                              torch.zeros(N_STAGES, base.shape[1]))
        options = torch.tensor([0, 15, 41])
        old_packed = base + old_bias[options, :legacy_action_dim]
        packed = torch.zeros(old_packed.shape[0], sum(HEADS))
        packed[:, :old_packed.shape[1]] = old_packed
        if old_packed.shape[1] <= HEAD_OFFSETS[CAMERA_SCALE_HEAD]:
            packed[:, HEAD_OFFSETS[CAMERA_SCALE_HEAD]
                   + CAMERA_SCALE_COARSE_ACTION] = \
                CAMERA_SCALE_COARSE_LOGIT
        for head, action in RAW_NEUTRAL_HEAD_ACTIONS:
            packed[:, HEAD_OFFSETS[head] + action] += \
                RAW_NEUTRAL_INITIAL_GAIN
        expected = list(torch.split(packed, HEADS, dim=1))
        expected_value = F.linear(hidden, legacy["value.weight"],
                                  legacy["value.bias"]).squeeze(1)
        actual, actual_value = net(planes, scalars)
    for before, after in zip(expected, actual):
        torch.testing.assert_close(before, after, rtol=0, atol=5e-6)
    torch.testing.assert_close(expected_value, actual_value, rtol=0, atol=5e-6)


def test_legacy_checkpoint_migration_is_logit_exact():
    # Build the exact state ABI emitted by hier63/hier65: shared packed actor
    # plus per-option bias rows, before isolated output weights/value trunk.
    source = ChainPolicy()
    legacy = {
        key: value.detach().clone()
        for key, value in source.state_dict().items()
        if not key.startswith("option_down.")
        and not key.startswith("option_up.")
        and not key.startswith("option_biases.")
        and not key.startswith("value_fc.")
    }
    legacy["option_bias.weight"] = torch.stack(
        [bias.detach().clone() for bias in source.option_biases])
    # Recreate the pre-memory scalar ABI, including both actor and value
    # trunks. The loader must zero-pad it without changing zero-memory output.
    legacy["fc.0.weight"] = legacy["fc.0.weight"][
        :, :-(WORKSTATION_FEATURE_DIM + PUBLIC_CONDITION_DIM)]
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(legacy, tmp.name)
        assert_legacy_checkpoint_migrates_exactly(tmp.name)

    hier63 = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "out",
        "diamond_net_hier63_metal_nav_targets_long_acq_s18.pt")
    if os.path.exists(hier63):
        assert_legacy_checkpoint_migrates_exactly(hier63)


def test_optimizer_step_is_actor_logit_isolated_across_options():
    torch.manual_seed(7)
    net = ChainPolicy()
    optimizer = torch.optim.Adam(
        [parameter for parameter in net.parameters()
         if parameter.requires_grad], lr=1e-3)
    planes = torch.rand(2, NCH, CAM_H, CAM_W)
    scalars = torch.rand(2, NSCAL)
    scalars[:, 0] = torch.tensor([1, 15]) / (N_STAGES - 1)

    def step_for(row, option):
        optimizer.zero_grad()
        logits, value = net(planes[row:row + 1], scalars[row:row + 1])
        loss = sum(head.square().mean() for head in logits) \
            + value.square().mean()
        loss.backward()
        net.isolate_option_gradients([option])
        optimizer.step()

    # Establish nonzero Adam moments for option 15 first. A later option-1
    # update must neither decay those moments into its parameters nor move its
    # fixed-observation actor logits through the critic path.
    step_for(1, 15)
    with torch.no_grad():
        before, _ = net(planes[1:2], scalars[1:2])
        before = [head.clone() for head in before]
    step_for(0, 1)
    with torch.no_grad():
        after, _ = net(planes[1:2], scalars[1:2])
    for old, new in zip(before, after):
        assert torch.equal(old, new)


def test_actor_freeze_boundary_preserves_early_adapter_and_adam_state():
    torch.manual_seed(8)
    net = ChainPolicy()
    optimizer = torch.optim.Adam(net.option_actor_parameters(), lr=1e-3)
    planes = torch.rand(2, NCH, CAM_H, CAM_W)
    scalars = torch.rand(2, NSCAL)
    scalars[:, 0] = torch.tensor([14, 15]) / (N_STAGES - 1)

    def step(rows, options, freeze_before):
        optimizer.zero_grad()
        logits, _ = net(planes[rows], scalars[rows])
        loss = sum(head.square().mean() for head in logits)
        loss.backward()
        net.isolate_option_gradients(options, freeze_before=freeze_before)
        optimizer.step()

    # Establish real Adam moments on the accepted early option.
    step(slice(0, 1), [14], -1)
    early = [net.option_down[14], net.option_up[14],
             net.option_memory[14], net.option_inventory[14],
             net.option_biases[14]]
    late = [net.option_down[15], net.option_up[15],
            net.option_memory[15], net.option_inventory[15],
            net.option_biases[15]]
    early_before = [parameter.detach().clone() for parameter in early]
    moments_before = [
        {name: value.detach().clone() if torch.is_tensor(value) else value
         for name, value in optimizer.state[parameter].items()}
        for parameter in early]
    late_before = [parameter.detach().clone() for parameter in late]

    step(slice(0, 2), [14, 15], 15)
    for before, parameter, moments in zip(
            early_before, early, moments_before):
        assert torch.equal(before, parameter)
        for name, value in moments.items():
            actual = optimizer.state[parameter][name]
            if torch.is_tensor(value):
                assert torch.equal(value, actual)
            else:
                assert value == actual
    assert any(not torch.equal(before, parameter)
               for before, parameter in zip(late_before, late))


def test_actor_train_only_option_preserves_all_other_actor_bytes_and_moments():
    torch.manual_seed(8223)
    net = ChainPolicy()
    optimizer = torch.optim.Adam(net.option_actor_parameters(), lr=1e-3)
    planes = torch.rand(3, NCH, CAM_H, CAM_W)
    scalars = torch.rand(3, NSCAL)
    scalars[:, 0] = torch.tensor([21, 22, 23]) / (N_STAGES - 1)

    # Give options 21 and 23 real moments. A mixed true-t0/option-22 batch
    # must leave both their tensors and inactive Adam state byte-exact.
    for row, option in ((0, 21), (2, 23)):
        optimizer.zero_grad()
        logits, _ = net(planes[row:row + 1], scalars[row:row + 1])
        sum(head.square().mean() for head in logits).backward()
        net.isolate_option_gradients([option])
        optimizer.step()
    before_params = {
        name: parameter.detach().clone()
        for name, parameter in net.named_parameters()
        if name.startswith(("option_down.", "option_up.",
                            "option_memory.", "option_inventory.",
                            "option_search_progress.",
                            "option_table_close.", "option_biases."))
    }
    before_moments = {
        id(parameter): {
            key: value.detach().clone() if torch.is_tensor(value) else value
            for key, value in optimizer.state.get(parameter, {}).items()
        }
        for parameter in net.option_actor_parameters()
    }
    optimizer.zero_grad()
    logits, _ = net(planes, scalars)
    sum(head.square().mean() for head in logits).backward()
    net.isolate_option_gradients([21, 22, 23], train_only_option=22)
    assert net.option_biases[21].grad is None
    assert net.option_biases[22].grad is not None
    assert net.option_biases[23].grad is None
    optimizer.step()

    changed22 = False
    for name, parameter in net.named_parameters():
        if name not in before_params:
            continue
        if name.split(".")[1] == "22":
            changed22 |= not torch.equal(before_params[name], parameter)
        else:
            assert torch.equal(before_params[name], parameter), name
    assert changed22
    for option in (21, 23):
        for parameter in (net.option_down[option], net.option_up[option],
                          net.option_memory[option],
                          net.option_inventory[option],
                          net.option_search_progress[option],
                          net.option_table_close[option],
                          net.option_biases[option]):
            for key, expected in before_moments[id(parameter)].items():
                actual = optimizer.state[parameter][key]
                if torch.is_tensor(expected):
                    assert torch.equal(expected, actual)
                else:
                    assert expected == actual


def test_zero_migration_adapter_updates_on_first_step():
    torch.manual_seed(11)
    net = ChainPolicy()
    option = 9
    assert torch.count_nonzero(net.option_down[option]) > 0
    assert torch.count_nonzero(net.option_up[option]) == 0
    optimizer = torch.optim.Adam(net.option_actor_parameters(), lr=1e-3)
    planes = torch.rand(1, NCH, CAM_H, CAM_W)
    scalars = torch.rand(1, NSCAL)
    scalars[:, 0] = option / (N_STAGES - 1)
    before = net.option_up[option].detach().clone()

    optimizer.zero_grad()
    logits, _ = net(planes, scalars)
    logits[0][0, 0].backward()
    net.isolate_option_gradients([option])
    assert net.option_up[option].grad is not None
    assert torch.count_nonzero(net.option_up[option].grad) > 0
    optimizer.step()
    assert not torch.equal(before, net.option_up[option])
    for other in (0, 8, 10, N_STAGES - 1):
        assert torch.count_nonzero(net.option_up[other]) == 0


def test_public_workstation_vector_uses_only_container_transitions():
    memory = PublicWorkstationMemory(1)
    status = np.zeros((1, 23), dtype=np.int32)
    pose = np.asarray([[10.0, 20.0, 30.0, 0.0, 0.0]], dtype=np.float32)
    memory.observe(status, pose)
    assert not memory.valid.any()

    status[0, 11] = 1
    memory.observe(status, pose)
    assert memory.valid[0, 0]
    assert np.array_equal(memory.anchor_pose[0, 0], pose[0, :3])
    assert memory.anchor_yaw[0, 0] == pose[0, 3]
    opened_anchor = memory.anchor_pose.copy()

    # Remaining in an open GUI while pose changes cannot move the anchor.
    pose[0, :3] = [15.0, 21.0, 35.0]
    memory.observe(status, pose)
    assert np.array_equal(memory.anchor_pose, opened_anchor)

    status[0, 11] = 0
    memory.observe(status, pose)
    status[0, 11] = 1
    memory.observe(status, pose)
    assert np.array_equal(memory.anchor_pose[0, 0], pose[0, :3])

    # At yaw zero, an anchor toward +z is agent-forward and +x is right.
    current = pose.copy()
    current[0, :3] = [11.0, 20.0, 31.0]
    features = memory.features(current)
    homing = memory.homing_state(current)
    assert features[0, 0] == 1.0
    assert features[0, 1] > 0.0
    assert features[0, 2] > 0.0
    # At yaw zero the public opening direction is +z, so moving toward -z
    # from the opening pose is backward.  This is an agent-owned orientation
    # record, not a workstation/block coordinate.
    assert features[0, 10] > 0.0
    assert homing[0, 6] > 0.0
    forward = current.copy()
    forward[0, 2] = 39.0
    assert memory.features(forward)[0, 10] < 0.0
    assert memory.homing_state(forward)[0, 6] < 0.0
    turned = current.copy()
    turned[0, 3] = 90.0
    assert memory.features(turned)[0, 12] == 0.5
    # Policy features are bounded, while reward distance remains informative
    # beyond the old 32-block vertical plateau.
    far = current.copy()
    far[0, 1] = -30.0
    far_features = memory.features(far)
    homing = memory.homing_state(far)
    assert far_features[0, 3] == 1.0
    assert homing[0, 0] == 1.0
    assert homing[0, 2] > 32.0


def test_public_workstation_memory_capture_reset_parity():
    source = PublicWorkstationMemory(1)
    status = np.zeros((1, 23), dtype=np.int32)
    opened_pose = np.asarray([[3.0, 63.0, -4.0, 90.0, 0.0]],
                             dtype=np.float32)
    status[0, 11] = 1
    source.observe(status, opened_pose)
    status[0, 11] = 0
    current_pose = np.asarray([[12.0, 18.0, 20.0, -45.0, 0.0]],
                              dtype=np.float32)
    source.observe(status, current_pose)
    captured = source.export()
    expected = source.features(current_pose)
    expected_homing = source.homing_state(current_pose)

    restored = PublicWorkstationMemory(1)
    restored.reset([0], captured, status[:, 11])
    restored.observe(status, current_pose, [0])
    assert np.array_equal(restored.export(), captured)
    assert np.allclose(restored.features(current_pose), expected)
    assert np.allclose(restored.homing_state(current_pose), expected_homing)


def test_public_furnace_breadcrumb_capture_reset_migration_and_policy_parity():
    """Stage 24 reverses only the agent's own serialized public pose trail."""
    status = np.zeros((1, 23), dtype=np.int32)
    status[0, IX_TABLE] = 1
    status[0, IX_IRONORE] = 6
    status[0, IX_SPICK] = 1
    status[0, IX_HELD] = 274
    memory = PublicWorkstationMemory(1)
    opened = np.asarray([[0.0, 64.0, 0.0, 0.0, 0.0]], np.float32)
    status[0, IX_CONTAINER] = 2
    memory.observe(status, opened, option_stage=np.asarray([21]))
    assert memory.breadcrumb_count.tolist() == [1]

    status[0, IX_CONTAINER] = 0
    public_descent = (
        np.asarray([[0.0, 62.0, 0.0, 0.0, 0.0]], np.float32),
        np.asarray([[2.0, 60.0, 0.0, 0.0, 0.0]], np.float32),
        np.asarray([[4.0, 58.0, 1.0, 0.0, 0.0]], np.float32),
        np.asarray([[6.0, 56.0, 2.0, 0.0, 0.0]], np.float32),
    )
    for pose in public_descent:
        memory.observe(status, pose, option_stage=np.asarray([23]))
    assert memory.breadcrumb_count.tolist() == [5]
    assert memory.breadcrumb_count[0] < WORKSTATION_BREADCRUMB_CAPACITY
    assert np.array_equal(memory.breadcrumb_pose[0, 0], opened[0, :3])
    assert np.array_equal(memory.breadcrumb_pose[0, 4],
                          public_descent[-1][0, :3])

    captured = memory.export()
    assert captured.shape == (1, WORKSTATION_STATE_DIM)
    assert public_furnace_breadcrumb_capture_eligible(captured[0])
    trainer = PublicWorkstationMemory(1)
    evaluator = PublicWorkstationMemory(1)
    for replica in (trainer, evaluator):
        replica.reset(np.asarray([0]), captured, status[:, IX_CONTAINER])
        replica.observe(status, public_descent[-1],
                        option_stage=np.asarray([24]))
    # The current/end point pops immediately, exposing the preceding public
    # pose as the first reverse waypoint in both trainer and evaluator.
    assert trainer.breadcrumb_cursor.tolist() == [3]
    assert np.array_equal(trainer.export(), evaluator.export())
    trainer_features = trainer.features(public_descent[-1], np.asarray([24]))
    evaluator_features = evaluator.features(
        public_descent[-1], np.asarray([24]))
    assert np.array_equal(trainer_features, evaluator_features)
    assert trainer_features[0, 5] == 1.0
    assert trainer_features[0, 6] < 0.0  # prior waypoint is behind
    assert trainer_features[0, 8] > 0.0  # and publicly above
    assert np.array_equal(
        trainer.homing_state(public_descent[-1], np.asarray([24])),
        evaluator.homing_state(public_descent[-1], np.asarray([24])))

    # Visiting each public waypoint pops exactly one reverse target until the
    # confirmed furnace-open player pose. Repeats cannot skip or replay it.
    for cursor in (3, 2, 1, 0):
        waypoint = trainer.breadcrumb_pose[0, cursor].copy()
        pose = np.zeros((1, 5), dtype=np.float32)
        pose[0, :3] = waypoint
        trainer.observe(status, pose, option_stage=np.asarray([24]))
        assert trainer.breadcrumb_cursor[0] == max(0, cursor - 1)
        before = trainer.breadcrumb_cursor.copy()
        trainer.observe(status, pose, option_stage=np.asarray([24]))
        assert np.array_equal(trainer.breadcrumb_cursor, before)

    # A support climb may pass a descent waypoint vertically without
    # revisiting its exact x/z cell. Trainer and evaluator must both discard
    # only those now-lower public poses and retain the next higher waypoint.
    # The same pose cannot alter preceding/later options or a waypoint that
    # has not actually been passed.
    for replica in (trainer, evaluator):
        replica.reset(np.asarray([0]), captured, status[:, IX_CONTAINER])
    climbed = np.asarray([[9.0, 59.0, 9.0, 0.0, 0.0]], np.float32)
    for replica in (trainer, evaluator):
        replica.observe(status, climbed, option_stage=np.asarray([24]))
    assert trainer.breadcrumb_cursor.tolist() == [2]
    assert np.array_equal(trainer.export(), evaluator.export())
    not_passed = np.asarray([[9.0, 56.4, 9.0, 0.0, 0.0]], np.float32)
    trainer.reset(np.asarray([0]), captured, status[:, IX_CONTAINER])
    trainer.observe(status, not_passed, option_stage=np.asarray([24]))
    assert trainer.breadcrumb_cursor.tolist() == [4]
    for inactive_stage in (20, 25, 32):
        inactive = PublicWorkstationMemory(1)
        inactive.reset(np.asarray([0]), captured, status[:, IX_CONTAINER])
        before = inactive.export().copy()
        inactive.observe(
            status, climbed, option_stage=np.asarray([inactive_stage]))
        assert np.array_equal(inactive.export(), before)

    # Old anchor-only sidecars migrate losslessly but cannot activate the new
    # route: stage 24 requires a valid public breadcrumb. Other stages retain
    # the exact legacy anchor features, including stage 32's table controller.
    anchor_only = captured[:, :WORKSTATION_ANCHOR_STATE_DIM]
    migrated = PublicWorkstationMemory(1)
    migrated.reset(np.asarray([0]), anchor_only, status[:, IX_CONTAINER])
    assert migrated.breadcrumb_count.tolist() == [0]
    assert not public_furnace_breadcrumb_capture_eligible(
        migrated.export()[0])
    old_features = migrated.features(public_descent[-1])
    assert np.array_equal(
        migrated.features(public_descent[-1], np.asarray([23])),
        old_features)
    assert np.array_equal(
        migrated.features(public_descent[-1], np.asarray([32])),
        old_features)
    no_trail = migrated.features(public_descent[-1], np.asarray([24]))
    assert no_trail[0, 5] == 0.0

    # An anchor plus a low-band endpoint is not a route and cannot recreate
    # the intervening geometry.  Likewise a three-point trail with one gap
    # beyond the public decision-spacing bound remains ineligible.
    endpoints = captured.copy()
    endpoints[0, WORKSTATION_ANCHOR_STATE_DIM] = 2
    endpoints[0, WORKSTATION_ANCHOR_STATE_DIM + 1] = 1
    assert not public_furnace_breadcrumb_capture_eligible(endpoints[0])
    discontinuous = captured.copy()
    discontinuous[0, WORKSTATION_ANCHOR_STATE_DIM] = 3
    discontinuous[0, WORKSTATION_ANCHOR_STATE_DIM + 1] = 2
    point2 = WORKSTATION_ANCHOR_STATE_DIM + 2 + 2 * 3
    discontinuous[0, point2] = \
        WORKSTATION_BREADCRUMB_MAX_CAPTURE_GAP + 1.0
    assert not public_furnace_breadcrumb_capture_eligible(discontinuous[0])

    # The shared conditioned forward sees the restored reverse waypoint and
    # changes only future finite logits. The sampled 15-column row is never an
    # input to memory or policy routing and remains bit-exact.
    stages = torch.tensor([24], dtype=torch.int64)
    scalars = build_scal(
        torch.zeros(1, 6), torch.from_numpy(status),
        torch.from_numpy(public_descent[-1]), torch.zeros(1), stages,
        workstation_features=trainer_features)
    options = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    assert public_furnace_return_excavation_condition(
        scalars, options).tolist() == [True]
    workstation = BASE_NSCAL + INVENTORY_FEATURE_DIM
    # Give the current public reverse waypoint an unambiguous rightward
    # bearing. The bounded controller must turn before it resumes sampled
    # clearance, using only the serialized egocentric waypoint vector.
    scalars[:, workstation + 6] = 0.25
    scalars[:, workstation + 7] = 0.25
    breadcrumb_target, breadcrumb_watched = \
        public_furnace_breadcrumb_axis_targets(scalars, options)
    assert breadcrumb_watched.tolist() == [True]
    assert breadcrumb_target.tolist() == [0]
    breadcrumb_actions = public_furnace_return_action_targets(
        scalars, options)
    assert breadcrumb_actions[0, 1:4].tolist() == [1, 0, 0]
    # A public waypoint already within the two-block horizontal reach band is
    # directionless for vertical excavation. Even with a noisy rightward
    # bearing, it must route neutral yaw and resume the sampled attack head.
    near_scalars = scalars.clone()
    near_scalars[:, workstation + 9] = 1.0 / 64.0
    near_target, near_watched = public_furnace_breadcrumb_axis_targets(
        near_scalars, options)
    assert near_watched.tolist() == [True]
    assert near_target.tolist() == [1]
    near_actions = public_furnace_return_action_targets(
        near_scalars, options)
    assert near_actions[0, 1:4].tolist() == [1, 0, 0]
    near_aligned_scalars = near_scalars.clone()
    near_aligned_scalars[:, -2] = FURNACE_RETURN_PITCH / 90.0
    near_aligned_actions = public_furnace_return_action_targets(
        near_aligned_scalars, options)
    assert near_aligned_actions[0, 1:4].tolist() == [1, 0, 1]
    no_trail_scalars = build_scal(
        torch.zeros(1, 6), torch.from_numpy(status),
        torch.from_numpy(public_descent[-1]), torch.zeros(1), stages,
        workstation_features=no_trail)
    no_trail_options = torch.round(
        no_trail_scalars[:, 0] * (N_STAGES - 1)).long()
    assert not public_furnace_return_excavation_condition(
        no_trail_scalars, no_trail_options).any()
    net = ChainPolicy()
    planes = torch.zeros(1, NCH, CAM_H, CAM_W)
    sampled = torch.tensor([[2, 0, 2, 1, 1, 1, 13, 1, 9, 2, 27, 8, 1]])
    sampled_row = acts_to_rows(sampled, torch.device("cpu")).clone()
    with torch.no_grad():
        axis_prior = net.furnace_horizontal_axis_prior.detach().clone()
        net.furnace_horizontal_axis_prior.zero_()
        baseline, _ = net(planes, scalars)
        net.furnace_horizontal_axis_prior.copy_(axis_prior)
        logits, _ = net(planes, scalars)
    for head_logits in logits:
        assert torch.isfinite(head_logits).all()
        assert torch.all(torch.softmax(head_logits, dim=1) > 0)
    assert torch.isclose(
        logits[0][0, 0] - baseline[0][0, 0],
        torch.tensor(FURNACE_HORIZONTAL_AXIS_GAIN), atol=2e-6, rtol=0.0)
    for head in range(1, len(HEADS)):
        assert torch.equal(logits[head], baseline[head])

    # No valid route, the preceding option, and the later stage-32 option are
    # bit-exact when this stage-24 prior is enabled. This is option-local
    # future-logit conditioning, not a cross-option controller.
    inactive = no_trail_scalars.repeat(3, 1)
    inactive[1, 0] = 23.0 / (N_STAGES - 1)
    inactive[2, 0] = 32.0 / (N_STAGES - 1)
    inactive_options = torch.round(
        inactive[:, 0] * (N_STAGES - 1)).long()
    assert not public_furnace_breadcrumb_axis_targets(
        inactive, inactive_options)[1].any()
    with torch.no_grad():
        net.furnace_horizontal_axis_prior.zero_()
        inactive_baseline, _ = net(planes.repeat(3, 1, 1, 1), inactive)
        net.furnace_horizontal_axis_prior.copy_(axis_prior)
        inactive_routed, _ = net(planes.repeat(3, 1, 1, 1), inactive)
    for expected_head, actual_head in zip(
            inactive_baseline, inactive_routed):
        assert torch.equal(expected_head, actual_head)
    assert torch.equal(sampled_row,
                       acts_to_rows(sampled, torch.device("cpu")))


def test_active_option_memory_adapter_learns_without_cross_option_change():
    torch.manual_seed(19)
    net = ChainPolicy()
    optimizer = torch.optim.Adam(net.option_actor_parameters(), lr=1e-2)
    planes = torch.rand(2, NCH, CAM_H, CAM_W)
    scalars = torch.zeros(2, NSCAL)
    scalars[:, 0] = torch.tensor([18, 17]) / (N_STAGES - 1)
    scalars[0, WORKSTATION_BEGIN:WORKSTATION_END] = torch.tensor(
        [1.0, 0.4, -0.2, 0.3, 0.5, 0, 0, 0, 0, 0, 0.2, 0, 0, 0])
    with torch.no_grad():
        other_before = [head.clone() for head in net(
            planes[1:2], scalars[1:2])[0]]
        active_before = [head.clone() for head in net(
            planes[0:1], scalars[0:1])[0]]
    optimizer.zero_grad()
    logits, _ = net(planes[0:1], scalars[0:1])
    (-logits[2][0, 2]).backward()
    net.isolate_option_gradients([18])
    assert torch.count_nonzero(net.option_memory[18].grad) > 0
    optimizer.step()
    with torch.no_grad():
        active_after = net(planes[0:1], scalars[0:1])[0]
        other_after = net(planes[1:2], scalars[1:2])[0]
    assert any(not torch.equal(a, b)
               for a, b in zip(active_before, active_after))
    for before, after in zip(other_before, other_after):
        assert torch.equal(before, after)


def test_inventory_adapter_first_step_and_cross_option_invariance():
    """Public slot layout trains immediately without moving another option."""
    torch.manual_seed(23)
    net = ChainPolicy()
    optimizer = torch.optim.Adam(net.option_actor_parameters(), lr=1e-2)
    planes = torch.rand(2, NCH, CAM_H, CAM_W)
    scalars = torch.zeros(2, NSCAL)
    scalars[:, 0] = torch.tensor([20, 19]) / (N_STAGES - 1)
    # Backpack slot 9 contains furnace 61; hotbar slot 0 contains cobble 4.
    features = scalars[0, BASE_NSCAL:
                       BASE_NSCAL + INVENTORY_FEATURE_DIM]
    features[9 * 2] = 61.0 / 1024.0
    features[9 * 2 + 1] = 1.0 / 64.0
    features[0] = 4.0 / 1024.0
    features[1] = 8.0 / 64.0
    features[INVENTORY_LEGACY_FEATURE_DIM + 9] = 127.0 / 4096.0
    with torch.no_grad():
        active_before = [head.clone() for head in net(
            planes[0:1], scalars[0:1])[0]]
        other_before = [head.clone() for head in net(
            planes[1:2], scalars[1:2])[0]]
    optimizer.zero_grad()
    logits, _ = net(planes[0:1], scalars[0:1])
    (-logits[10][0, 1]).backward()  # sampled source category 1 -> slot 9
    net.isolate_option_gradients([20])
    grad = net.option_inventory[20].grad
    assert grad is not None and torch.count_nonzero(grad) > 0
    assert torch.count_nonzero(
        grad[:, INVENTORY_LEGACY_FEATURE_DIM + 9]) > 0
    before_weight = net.option_inventory[20].detach().clone()
    optimizer.step()
    assert not torch.equal(before_weight, net.option_inventory[20])
    with torch.no_grad():
        active_after = net(planes[0:1], scalars[0:1])[0]
        other_after = net(planes[1:2], scalars[1:2])[0]
    assert any(not torch.equal(a, b)
               for a, b in zip(active_before, active_after))
    for before, after in zip(other_before, other_after):
        assert torch.equal(before, after)


def test_inventory_damage_migration_is_exact_and_trainable():
    """ABI-v5 adapters migrate exactly and damage trains on step one."""
    torch.manual_seed(231)
    source = ChainPolicy()
    state = {key: value.detach().clone()
             for key, value in source.state_dict().items()}
    for key in ("fc.0.weight", "value_fc.0.weight"):
        weight = state[key]
        scalar_offset = weight.shape[1] - NSCAL
        damage_begin = (scalar_offset + BASE_NSCAL
                        + INVENTORY_LEGACY_FEATURE_DIM)
        state[key] = torch.cat((
            weight[:, :damage_begin],
            weight[:, damage_begin + INVENTORY_DAMAGE_FEATURE_DIM:]), dim=1)
    for option in range(N_STAGES):
        key = f"option_inventory.{option}"
        state[key] = state[key][:, :INVENTORY_LEGACY_FEATURE_DIM]

    planes = torch.rand(2, NCH, CAM_H, CAM_W)
    scalars = torch.rand(2, NSCAL)
    scalars[:, 0] = torch.tensor([30, 29]) / (N_STAGES - 1)
    damage_begin = BASE_NSCAL + INVENTORY_LEGACY_FEATURE_DIM
    scalars[:, damage_begin:damage_begin + INVENTORY_DAMAGE_FEATURE_DIM] = 0
    with torch.no_grad():
        expected = source(planes, scalars)
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(state, tmp.name)
        loaded = ChainPolicy()
        migration = load_policy_state(loaded, tmp.name, "cpu")
    assert "public inventory durability input" in migration
    assert "public inventory durability adapter" in migration
    with torch.no_grad():
        actual = loaded(planes, scalars)
    for before, after in zip(expected[0], actual[0]):
        assert torch.equal(before, after)
    assert torch.equal(expected[1], actual[1])

    active = scalars[:1].clone()
    active[0, damage_begin] = 248.0 / 4096.0
    other = scalars[1:2].clone()
    with torch.no_grad():
        other_before = [head.clone() for head in loaded(planes[1:2], other)[0]]
    optimizer = torch.optim.Adam(loaded.option_actor_parameters(), lr=1e-2)
    optimizer.zero_grad()
    logits, _ = loaded(planes[:1], active)
    (-logits[4][0, 1]).backward()
    loaded.isolate_option_gradients([30])
    grad = loaded.option_inventory[30].grad
    assert grad is not None
    assert torch.count_nonzero(grad[:, INVENTORY_LEGACY_FEATURE_DIM]) > 0
    before = loaded.option_inventory[30].detach().clone()
    optimizer.step()
    assert not torch.equal(before, loaded.option_inventory[30])
    with torch.no_grad():
        other_after = loaded(planes[1:2], other)[0]
    for before_head, after_head in zip(other_before, other_after):
        assert torch.equal(before_head, after_head)


def test_inventory_and_action_head_migration_is_exact():
    """Old logits are exact; new slot/scale heads are finite and trainable."""
    source = ChainPolicy()
    state = {key: value.detach().clone()
             for key, value in source.state_dict().items()
             if not key.startswith("option_inventory.")}
    old_outputs = sum(HEADS[:10])
    for key in ("policy_logits.weight", "policy_logits.bias"):
        state[key] = state[key][:old_outputs]
    for option in range(N_STAGES):
        for name in ("option_up", "option_memory"):
            key = f"{name}.{option}"
            state[key] = state[key][:old_outputs]
        key = f"option_biases.{option}"
        state[key] = state[key][:old_outputs]
    for key in ("fc.0.weight", "value_fc.0.weight"):
        weight = state[key]
        scalar_offset = weight.shape[1] - NSCAL
        inventory_begin = scalar_offset + BASE_NSCAL
        state[key] = torch.cat((
            weight[:, :inventory_begin],
            weight[:, inventory_begin + INVENTORY_FEATURE_DIM:-PUBLIC_CONDITION_DIM]),
            dim=1)
    planes = torch.rand(2, NCH, CAM_H, CAM_W)
    scalars = torch.rand(2, NSCAL)
    scalars[:, 0] = torch.tensor([0, 20]) / (N_STAGES - 1)
    scalars[:, BASE_NSCAL:BASE_NSCAL + INVENTORY_FEATURE_DIM] = 0
    scalars[:, -PUBLIC_CONDITION_DIM:] = 0
    # Legacy checkpoint has no public held/pitch/staircase-condition inputs.
    with torch.no_grad():
        expected = source(planes, scalars)
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(state, tmp.name)
        loaded = ChainPolicy()
        migration = load_policy_state(loaded, tmp.name, "cpu")
    assert "public inventory layout input" in migration
    assert "sampled inventory/camera-scale action heads" in migration
    with torch.no_grad():
        actual = loaded(planes, scalars)
    for index in range(10):
        torch.testing.assert_close(
            expected[0][index], actual[0][index], rtol=0, atol=5e-6)
    assert torch.count_nonzero(actual[0][10]) == 0
    assert torch.count_nonzero(actual[0][11]) == 0
    assert torch.equal(
        actual[0][12],
        torch.tensor([[0.0, 0.0, CAMERA_SCALE_COARSE_LOGIT]]).expand(2, -1))
    for head, action in RAW_NEUTRAL_HEAD_ACTIONS:
        expected_neutral = torch.zeros_like(actual[0][head])
        expected_neutral[:, action] = RAW_NEUTRAL_INITIAL_GAIN
        assert torch.equal(actual[0][head], expected_neutral)
    torch.testing.assert_close(expected[1], actual[1], rtol=0, atol=5e-6)


def test_public_homing_reward_reaches_option18_ppo_gradient():
    """A raw public-distance improvement can train the memory actor path."""
    net = ChainPolicy()
    planes = torch.zeros(1, NCH, CAM_H, CAM_W)
    scalars = torch.zeros(1, NSCAL)
    scalars[:, 0] = 18.0 / (N_STAGES - 1)
    scalars[0, WORKSTATION_BEGIN:WORKSTATION_END] = torch.tensor(
        [1.0, 0.0, 0.0, 1.0, 0.0, 0, 0, 0, 0, 0, 0.2, 0, 0, 0])

    spec = DiamondRewardSpec(
        time_cost=0.0, w_tool_select=0.0, hold_tool=0.0,
        visible_attack=0.0, visible_center=0.0, visible_approach=0.0,
        digprog_coef=0.0, descend_coef=0.0, diamond_depth_coef=0.0,
        wrong_craft_penalty=0.0, wrong_tool_select_penalty=0.0,
        wrong_attack_penalty=0.0, homing_progress_coef=1.0,
        homing_progress_clamp=8.0)
    reward = DiamondReward(1, torch.device("cpu"), spec)
    baseline_homing = torch.tensor([[1.0, 0.0, 40.0, 0, 0, 0, 0, 0]])
    reward.reset(torch.tensor([0]),
                 workstation_homing_state=baseline_homing)
    status = torch.zeros((1, 23), dtype=torch.int32)
    cam = torch.zeros((1, CAM_H, CAM_W), dtype=torch.int16)
    depth = torch.full((1, CAM_H, CAM_W), 255, dtype=torch.uint8)
    acts = torch.zeros((1, 12), dtype=torch.int64)
    pose = torch.zeros((1, 5))
    env_scal = torch.zeros((1, 6))
    done = torch.zeros(1, dtype=torch.int32)
    stage = torch.tensor([18], dtype=torch.int64)
    closer_homing = baseline_homing.clone()
    closer_homing[0, 2] = 39.0
    baseline = reward.step(
        status, cam, depth, acts, pose, env_scal, done, stage,
        scalars[:, WORKSTATION_BEGIN:WORKSTATION_END], baseline_homing)
    assert float(baseline[0]) == 0.0
    advantage = reward.step(
        status, cam, depth, acts, pose, env_scal, done, stage,
        scalars[:, WORKSTATION_BEGIN:WORKSTATION_END], closer_homing)
    assert float(advantage[0]) == 1.0

    logits, _ = net(planes, scalars)
    logp = F.log_softmax(logits[2], dim=1)[0, 2]
    (-advantage.detach()[0] * logp).backward()
    net.isolate_option_gradients([18])
    assert net.option_memory[18].grad is not None
    assert torch.count_nonzero(net.option_memory[18].grad) > 0


def test_legacy_zero_memory_logits_are_exact():
    source = ChainPolicy()
    state = source.state_dict()
    legacy = {key: value.detach().clone() for key, value in state.items()
              if not key.startswith("option_memory.")}
    legacy["fc.0.weight"] = legacy["fc.0.weight"][:, :
        -(WORKSTATION_FEATURE_DIM + PUBLIC_CONDITION_DIM)]
    legacy["value_fc.0.weight"] = legacy["value_fc.0.weight"][:, :
        -(WORKSTATION_FEATURE_DIM + PUBLIC_CONDITION_DIM)]
    planes = torch.rand(2, NCH, CAM_H, CAM_W)
    scalars = torch.rand(2, NSCAL)
    scalars[:, 0] = torch.tensor([0, 18]) / (N_STAGES - 1)
    scalars[:, WORKSTATION_BEGIN:WORKSTATION_END] = 0
    scalars[:, -PUBLIC_CONDITION_DIM:] = 0
    with torch.no_grad():
        expected = source(planes, scalars)
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(legacy, tmp.name)
        loaded = ChainPolicy()
        migration = load_policy_state(loaded, tmp.name, "cpu")
    assert "public workstation memory input" in migration
    with torch.no_grad():
        actual = loaded(planes, scalars)
    for before, after in zip(expected[0], actual[0]):
        assert torch.equal(before, after)
    assert torch.equal(expected[1], actual[1])


def test_combined_workstation_and_public_condition_migration_is_exact():
    """The stage-24 positive-control ABI zero-migrates public columns."""
    torch.manual_seed(43)
    source = ChainPolicy()
    state = {key: value.detach().clone()
             for key, value in source.state_dict().items()}
    old_outputs = sum(HEADS[:10])
    state["policy_logits.weight"] = \
        state["policy_logits.weight"][:old_outputs]
    state["policy_logits.bias"] = \
        state["policy_logits.bias"][:old_outputs]
    for option in range(N_STAGES):
        for name in ("option_up", "option_inventory"):
            key = f"{name}.{option}"
            state[key] = state[key][:old_outputs]
        key = f"option_memory.{option}"
        state[key] = state[key][
            :old_outputs, :-WORKSTATION_YAW_FEATURE_DIM]
        key = f"option_biases.{option}"
        state[key] = state[key][:old_outputs]
    for key in ("fc.0.weight", "value_fc.0.weight"):
        weight = state[key]
        scalar_offset = weight.shape[1] - NSCAL
        yaw_begin = (scalar_offset + WORKSTATION_END
                     - WORKSTATION_YAW_FEATURE_DIM)
        # Preserve the legacy required-tool-held column while removing the
        # two workstation-yaw inputs before it and current-yaw/pitch/phase
        # after it.
        state[key] = torch.cat((
            weight[:, :yaw_begin],
            weight[:, yaw_begin + WORKSTATION_YAW_FEATURE_DIM:
                   -PUBLIC_CONDITION_DIM + 1]), dim=1)

    planes = torch.rand(3, NCH, CAM_H, CAM_W)
    scalars = torch.rand(3, NSCAL)
    scalars[:, 0] = torch.tensor([0, 24, 30]) / (N_STAGES - 1)
    scalars[:, WORKSTATION_END - WORKSTATION_YAW_FEATURE_DIM:
            WORKSTATION_END] = 0
    scalars[:, -PUBLIC_CONDITION_DIM + 1:] = 0
    with torch.no_grad():
        expected = source(planes, scalars)
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(state, tmp.name)
        loaded = ChainPolicy()
        migration = load_policy_state(loaded, tmp.name, "cpu")
    assert "public workstation opening-yaw delta" in migration
    assert "public partial-search progress input" in migration
    assert "public current-yaw condition" in migration
    assert "public camera pitch condition" in migration
    assert "public staircase phase condition" in migration
    assert "sampled inventory/camera-scale action heads" in migration
    with torch.no_grad():
        actual = loaded(planes, scalars)
    for index in range(10):
        torch.testing.assert_close(
            expected[0][index], actual[0][index], rtol=0, atol=5e-6)
    torch.testing.assert_close(expected[1], actual[1], rtol=0, atol=5e-6)


def test_cold_progress_and_repeated_retention_recovery_are_public_only():
    starts = np.array([0, 23, 0, 40, 0], dtype=np.int64)
    public = np.array([5, 41, 17, 41, 9], dtype=np.int64)
    assert cold_spawn_progress_stage(starts, public) == 17
    assert cold_spawn_progress_stage(
        np.array([23, 40]), np.array([41, 41])) == -1

    got = cold_stage23_entry_mask(
        np.array([0, 0, 0, 23, 0, 0]),
        np.array([23, 23, 22, 23, 23, 23]),
        np.array([1, 3, 1, 1, 0, 1]),
        np.array([False, False, False, False, False, True]))
    # Both first lanes are eligible. The public natural-iron inventory fact
    # is authoritative even if the derived option stage publishes one step
    # later; the active-lineage set makes repeats one-shot.
    assert got.tolist() == [True, True, False, False, False, False]
    # A derived stage22->23 transition can be true while the real environment
    # episode remains live. It does not participate in terminal/reset logic.
    milestone_transition = np.array([True])
    live_status = np.zeros((1, 23), dtype=np.int64)
    live_status[0, 14] = 3
    assert milestone_transition[0]
    assert cold_stage23_entry_mask(
        np.array([0]), np.array([23]), live_status[:, 14],
        np.array([False]))[0]
    assert not cold_stage23_entry_mask(
        np.array([0]), np.array([22]), live_status[:, 14],
        np.array([False]))[0]
    assert not diamond_episode_terminal_mask(
        np.array([False]), live_status)[0]
    assert diamond_episode_terminal_mask(
        np.array([True]), live_status)[0]
    full_tools = live_status.copy()
    full_tools[:, 18:23] = 1
    assert diamond_episode_terminal_mask(
        np.array([False]), full_tools)[0]
    assert milestone_frontier_capture_cut(True, 23)
    assert not milestone_frontier_capture_cut(True, 0)
    assert not milestone_frontier_capture_cut(False, 23)

    assert not cold_retention_recovery_due(0, 10, 200, 100)
    assert not cold_retention_recovery_due(17, 10, 109, 100)
    assert cold_retention_recovery_due(17, 10, 110, 100)
    assert not cold_retention_recovery_due(
        17, 10, 110, 100, actor_freeze_before=19)
    assert cold_retention_recovery_due(
        19, 10, 110, 100, actor_freeze_before=19)
    # After a bounded recovery resets the match chunk, the same learned
    # maximum can trigger again only after another full patience window.
    assert not cold_retention_recovery_due(17, 110, 209, 100)
    assert cold_retention_recovery_due(17, 110, 210, 100)


def test_cold_stage23_equipment_audit_is_public_passive_and_exact():
    record = {}
    status = np.zeros(23, dtype=np.int32)
    inventory = np.zeros((36, 3), dtype=np.int32)
    status[10] = 274
    status[14] = 1
    inventory[2] = (274, 1, 75)
    status_before = status.copy()
    inventory_before = inventory.copy()

    update_cold_stage23_equipment_audit(
        record, status, inventory, 20, 1000)
    assert np.array_equal(status, status_before)
    assert np.array_equal(inventory, inventory_before)
    assert record["correct_held_decisions"] == 1
    assert record["item274_max_observed_damage"] == 75

    # A temporary sampled selection away from the pick records that the item
    # remains publicly available, then a later held-pick observation is one
    # exact recovery. The helper receives no action row and cannot change it.
    status[10] = 270
    update_cold_stage23_equipment_audit(
        record, status, inventory, 21, 1004)
    assert record["first_wrong_held"]["item274_present"]
    assert record["first_wrong_held"]["item274_slots"] == [
        {"slot": 2, "count": 1, "damage": 75}]
    status[10] = 274
    update_cold_stage23_equipment_audit(
        record, status, inventory, 22, 1008)
    assert record["wrong_held_recoveries"] == 1
    assert record["equipment_max_wrong_held_run"] == 1

    # A genuine public break/loss is distinct from wrong-held-with-item and
    # is timestamped exactly once even if the lane remains without the pick.
    inventory[2] = 0
    status[10] = 0
    status[14] = 3
    update_cold_stage23_equipment_audit(
        record, status, inventory, 23, 1012)
    update_cold_stage23_equipment_audit(
        record, status, inventory, 24, 1016)
    assert record["first_item274_absent"]["elapsed_decision"] == 23
    assert record["first_item274_absent"]["current_iron"] == 3
    assert record["wrong_held_with_item_decisions"] == 1
    assert record["wrong_held_without_item_decisions"] == 2
    assert record["item274_absent_decisions"] == 2


def test_frozen_policy_hash_schedule_is_bounded_and_fail_closed():
    assert not frozen_policy_hash_check_due(1, 64)
    assert not frozen_policy_hash_check_due(63, 64)
    assert frozen_policy_hash_check_due(64, 64)
    assert frozen_policy_hash_check_due(65, 64, stopping=True)
    for chunk, interval in ((0, 64), (1, 0), (-1, 64)):
        try:
            frozen_policy_hash_check_due(chunk, interval)
            raise AssertionError("invalid hash schedule must fail closed")
        except ValueError:
            pass
    assert retain_policy_rollout_buffers(False, False)
    assert retain_policy_rollout_buffers(False, True)
    assert retain_policy_rollout_buffers(True, True)
    assert not retain_policy_rollout_buffers(True, False)


def test_host_reward_action_round_trip():
    actions = torch.stack([
        torch.tensor([head % size for head, size in enumerate(HEADS)]),
        torch.tensor([(head + 1) % size
                      for head, size in enumerate(HEADS)]),
    ])
    rows = acts_to_rows(actions, torch.device("cpu")).numpy().copy()
    recovered = reward_actions_from_host_rows(rows)
    for head in (4, 6, 7, 8, 10, 11):
        assert torch.equal(recovered[:, head], actions[:, head])


def test_craft_recovery_delta_restores_uniform_probability():
    for observed in (1e-6, 0.001, 0.02):
        delta = craft_required_logit_delta(observed, HEADS[6])
        recovered = torch.sigmoid(
            torch.logit(torch.tensor(observed)) + torch.tensor(delta))
        assert torch.allclose(
            recovered, torch.tensor(1.0 / HEADS[6]), atol=1e-6)

    observed = 0.002
    delta = craft_action_logit_delta(observed, 0.25)
    recovered = torch.sigmoid(
        torch.logit(torch.tensor(observed)) + torch.tensor(delta))
    assert torch.allclose(recovered, torch.tensor(0.25), atol=1e-6)


def test_craft_guard_covers_no_craft_without_overriding_optional_recipe():
    targets = craft_guard_target_actions(
        20, {17: 6}, {6: (1,), 17: (6,)})
    assert targets[15] == 0       # coal search requires learned no-craft
    assert targets[17] == 6       # torch option keeps its required recipe
    assert targets[6] == -1       # optional plank conversion remains legal


def test_no_craft_recovery_supports_a_complete_coal_break_sequence():
    # Stone pick speed 4, coal hardness 3 and the vanilla /30 harvest divisor
    # require ceil(22.5)=23 grounded ticks, or six repeat-4 decisions.
    assert STONE_PICK_COAL_TICKS == 23
    assert STONE_PICK_COAL_DECISIONS == 6
    assert 0.25 ** STONE_PICK_COAL_DECISIONS < 0.001
    # The trigger is already a non-negligible on-policy chance and recovery
    # makes a full uninterrupted sequence more likely than not. Neither value
    # constrains samples; it only sets an option-local logit repair threshold.
    assert NOCRAFT_PROB_FLOOR ** STONE_PICK_COAL_DECISIONS > 0.10
    assert NOCRAFT_RECOVERY_PROB ** STONE_PICK_COAL_DECISIONS > 0.50


def test_hotbar_noop_guard_follows_public_held_tool_requirements():
    assert HOTBAR_GUARD_MIN_SAMPLES == 1
    assert HOTBAR_GUARD_PATIENCE == 1
    tools = required_mining_tool_by_stage(N_STAGES)
    assert [tools[s] for s in (9, 10, 11)] == [270, 270, 270]
    assert [tools[s] for s in (15, 16, 22, 23, 24)] == [274] * 5
    assert [tools[s] for s in (30, 31, 32)] == [257, 257, 257]
    assert [tools[s] for s in (34, 35)] == [278, 278]
    for stage in (8, 12, 14, 17, 18, 20, 29, 33, 36):
        assert tools[stage] == -1
    observed = 0.004
    delta = craft_action_logit_delta(observed, 0.90)
    recovered = torch.sigmoid(
        torch.logit(torch.tensor(observed)) + torch.tensor(delta))
    assert torch.allclose(recovered, torch.tensor(0.90), atol=1e-6)


def test_joint_equipment_noop_recovery_supports_mining_sequence():
    # The three policy heads are sampled independently. Destination is
    # immaterial when source action 0 selects no inventory swap, so the exact
    # public-condition retention marginal includes no-craft, direct-hotbar
    # no-op, and inventory-source no-op. Six repeat-4 decisions are required
    # for a stone-pick coal break.
    joint = (NOCRAFT_RECOVERY_PROB * HOTBAR_NOOP_RECOVERY_PROB
             * INVENTORY_SOURCE_NOOP_RECOVERY_PROB)
    assert abs(joint - 0.9995 ** 3) < 1e-12
    # One six-decision break is overwhelmingly likely. Conditional on that
    # first legal iron, retaining the tool across the five additional breaks
    # needed by the iron6 frontier remains a realistic sampled trajectory.
    one_break = joint ** STONE_PICK_COAL_DECISIONS
    five_additional = joint ** (5 * STONE_PICK_COAL_DECISIONS)
    assert one_break > 0.90
    assert five_additional > 0.60
    assert one_break * five_additional > 0.50

    # Both repairs use probability-only option-local bias updates. Applying
    # the same odds calculation to a uniform 28-way source head reaches the
    # configured marginal without selecting or masking a sampled action.
    observed_source_noop = 1.0 / 28.0
    delta = craft_action_logit_delta(
        observed_source_noop, INVENTORY_SOURCE_NOOP_RECOVERY_PROB)
    recovered = torch.sigmoid(
        torch.logit(torch.tensor(observed_source_noop))
        + torch.tensor(delta))
    assert torch.allclose(
        recovered, torch.tensor(INVENTORY_SOURCE_NOOP_RECOVERY_PROB),
        atol=1e-6)


def test_closed_loop_prior_repairs_recollapse_and_is_strictly_local():
    net = ChainPolicy()
    optimizer = torch.optim.Adam(list(net.option_biases), lr=1e-3)
    for option, parameter in enumerate(net.option_biases):
        state = optimizer.state[parameter]
        state["step"] = torch.tensor(float(option + 1))
        state["exp_avg"] = torch.full_like(parameter, option + 0.25)
        state["exp_avg_sq"] = torch.full_like(parameter, option + 0.5)

    stage, head, action = 22, 10, 0
    column = HEAD_OFFSETS[head] + action
    before_params = [parameter.detach().clone()
                     for parameter in net.option_biases]
    before_states = [{key: value.clone() for key, value in
                      optimizer.state[parameter].items()}
                     for parameter in net.option_biases]

    first, first_requested = apply_option_probability_prior(
        net, optimizer, stage, head, action, 0.01, 0.90)
    # Simulate PPO collapsing the measured probability again. The prior is
    # persistent, so the next closed-loop observation repairs it again rather
    # than exhausting a lifetime reset counter.
    second, second_requested = apply_option_probability_prior(
        net, optimizer, stage, head, action, 0.01, 0.90)
    assert first == second == OPTION_PRIOR_MAX_LOGIT_STEP
    assert first_requested > first and second_requested > second
    assert torch.isclose(
        net.option_biases[stage][column],
        before_params[stage][column] + 2 * OPTION_PRIOR_MAX_LOGIT_STEP)

    changed = net.option_biases[stage].detach() - before_params[stage]
    assert int(torch.count_nonzero(changed)) == 1
    assert float(changed[column]) == 2 * OPTION_PRIOR_MAX_LOGIT_STEP
    for option, parameter in enumerate(net.option_biases):
        state = optimizer.state[parameter]
        if option != stage:
            assert torch.equal(parameter, before_params[option])
            for key in ("step", "exp_avg", "exp_avg_sq"):
                assert torch.equal(state[key], before_states[option][key])
    active_state = optimizer.state[net.option_biases[stage]]
    active_mask = torch.ones_like(active_state["exp_avg"], dtype=torch.bool)
    active_mask[column] = False
    assert float(active_state["exp_avg"][column]) == 0.0
    assert float(active_state["exp_avg_sq"][column]) == 0.0
    assert torch.equal(active_state["exp_avg"][active_mask],
                       before_states[stage]["exp_avg"][active_mask])
    assert torch.equal(active_state["exp_avg_sq"][active_mask],
                       before_states[stage]["exp_avg_sq"][active_mask])
    assert torch.equal(active_state["step"], before_states[stage]["step"])
    assert OPTION_PRIOR_COOLDOWN_CHUNKS == 1
    assert OPTION_PRIOR_MINING_PATIENCE == 1


def test_closed_loop_prior_never_edits_or_masks_sampled_actions():
    net = ChainPolicy()
    optimizer = torch.optim.Adam(list(net.option_biases), lr=1e-3)
    sampled = torch.tensor([[2, 1, 0, 1, 1, 0, 6, 1, 4, 1, 17, 8]],
                           dtype=torch.int64)
    row_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    apply_option_probability_prior(
        net, optimizer, 22, 10, 0, 0.01, 0.90)
    row_after = acts_to_rows(sampled, torch.device("cpu"))
    assert torch.equal(row_after, row_before)

    planes = torch.zeros(1, NCH, CAM_H, CAM_W)
    scalars = torch.zeros(1, NSCAL)
    scalars[0, 0] = 22.0 / (N_STAGES - 1)
    logits, _ = net(planes, scalars)
    # A policy prior changes odds, never support: every categorical action is
    # still sampleable and the sampled tensor remains authoritative.
    for head_logits in logits:
        assert torch.all(torch.softmax(head_logits, dim=1) > 0)


def test_equipment_prior_is_wrong_held_invariant_and_repairs_recollapse():
    torch.manual_seed(43)
    net = ChainPolicy()
    optimizer = torch.optim.Adam(net.option_actor_parameters(), lr=1e-3)
    # Materialize distinct Adam moments. The equipment prior is a persistent
    # policy buffer, so neither active nor inactive optimizer state may move.
    planes = torch.rand(2, NCH, CAM_H, CAM_W)
    scalars = torch.rand(2, NSCAL)
    stage = 22
    scalars[:, 0] = stage / (N_STAGES - 1)
    scalars[0, -PUBLIC_CONDITION_DIM] = 0.0  # wrong held tool
    scalars[1, -PUBLIC_CONDITION_DIM] = 1.0  # required stone pick held
    optimizer.zero_grad()
    logits, _ = net(planes, scalars)
    sum(head.sum() for head in logits).backward()
    net.isolate_option_gradients([stage])
    optimizer.step()
    before_params = [parameter.detach().clone()
                     for parameter in net.option_actor_parameters()]
    before_states = {
        id(parameter): {key: value.clone() for key, value in
                        optimizer.state.get(parameter, {}).items()}
        for parameter in net.option_actor_parameters()
    }
    with torch.no_grad():
        before_logits, _ = net(planes, scalars)
        wrong_hotbar_before = torch.softmax(before_logits[8][0], dim=0)
        wrong_source_before = torch.softmax(before_logits[10][0], dim=0)
        correct_hotbar_before = before_logits[8][1].clone()
        correct_source_before = before_logits[10][1].clone()
        correct_hotbar_prob_before = torch.softmax(
            correct_hotbar_before, dim=0)[0]
        correct_source_prob_before = torch.softmax(
            correct_source_before, dim=0)[0]

    h1, hreq1 = apply_equipment_probability_prior(
        net, stage, 8, 0.01, HOTBAR_NOOP_RECOVERY_PROB)
    h2, hreq2 = apply_equipment_probability_prior(
        net, stage, 8, 0.01, HOTBAR_NOOP_RECOVERY_PROB)
    s1, sreq1 = apply_equipment_probability_prior(
        net, stage, 10, 0.01, INVENTORY_SOURCE_NOOP_RECOVERY_PROB)
    s2, sreq2 = apply_equipment_probability_prior(
        net, stage, 10, 0.01, INVENTORY_SOURCE_NOOP_RECOVERY_PROB)
    assert h1 == h2 == s1 == s2 == OPTION_PRIOR_MAX_LOGIT_STEP
    assert min(hreq1, hreq2, sreq1, sreq2) > OPTION_PRIOR_MAX_LOGIT_STEP

    with torch.no_grad():
        after_logits, _ = net(planes, scalars)
    # Wrong-held selection and swap distributions are exactly untouched.
    assert torch.equal(torch.softmax(after_logits[8][0], dim=0),
                       wrong_hotbar_before)
    assert torch.equal(torch.softmax(after_logits[10][0], dim=0),
                       wrong_source_before)
    # A high correct-held stability prior changes probability, never support.
    # Every hotbar selection and inventory-source swap remains sampleable.
    assert torch.all(torch.softmax(after_logits[8][1], dim=0) > 0)
    assert torch.all(torch.softmax(after_logits[10][1], dim=0) > 0)
    # Correct-held persistent parameters receive both bounded repairs. The
    # final option-22 symmetric parameterization can move every displayed
    # logit in that head, but it preserves support and increases the intended
    # learned stability marginal after repeated re-collapse repair.
    expected = 2 * OPTION_PRIOR_MAX_LOGIT_STEP
    assert torch.isclose(net.equipment_noop_prior[stage, 0],
                         torch.tensor(expected))
    assert torch.isclose(net.equipment_noop_prior[stage, 1],
                         torch.tensor(expected))
    assert torch.softmax(after_logits[8][1], dim=0)[0] > \
        correct_hotbar_prob_before
    assert torch.softmax(after_logits[10][1], dim=0)[0] > \
        correct_source_prob_before
    for before, parameter in zip(before_params,
                                 net.option_actor_parameters()):
        assert torch.equal(before, parameter)
        for key, value in optimizer.state.get(parameter, {}).items():
            assert torch.equal(value, before_states[id(parameter)][key])

    sampled = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 17, 5]],
                           dtype=torch.int64)
    assert torch.equal(acts_to_rows(sampled, torch.device("cpu")),
                       acts_to_rows(sampled.clone(), torch.device("cpu")))


def test_public_slot_reacquisition_is_bounded_sampled_and_invariant():
    torch.manual_seed(113)
    net = ChainPolicy()
    planes = torch.rand(7, NCH, CAM_H, CAM_W)
    scalars = torch.rand(7, NSCAL)
    scalars[:, 0] = 30 / (N_STAGES - 1)
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[:, -PUBLIC_CONDITION_DIM] = 0.0
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[:, -2] = 0.0
    scalars[:, -1] = 0.0
    inventory_begin = BASE_NSCAL
    scalars[:, inventory_begin:inventory_begin + INVENTORY_FEATURE_DIM].zero_()

    def put(lane, slot, item):
        scalars[lane, inventory_begin + slot * 2] = item / 1024.0
        scalars[lane, inventory_begin + slot * 2 + 1] = 1.0 / 64.0

    put(0, 4, 257)                 # public iron pick already in hotbar
    put(0, 35, 257)                # policy-crafted spare pick
    put(1, 12, 257)                # public iron pick in main inventory
    put(1, 13, 257)
    put(2, 4, 274)                 # wrong public item
    put(2, 12, 278)                # another wrong public item
    # lane 3 has the legal material budget but no public iron pick
    put(4, 4, 257)
    scalars[4, 0] = 31 / (N_STAGES - 1)  # wrong option
    put(5, 4, 257)
    put(5, 35, 257)
    scalars[5, -PUBLIC_CONDITION_DIM] = 1.0  # already correctly held
    for slot in range(9):
        put(6, slot, 4)             # no empty destination
    put(6, 12, 257)
    put(6, 13, 257)

    stage = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    targets, watched = public_equipment_reacquire_targets(scalars, stage)
    assert targets.tolist() == [
        [5, 0, -1], [1, 4, 0], [-1, -1, -1], [-1, -1, -1],
        [-1, -1, -1], [-1, -1, -1], [1, 4, 0]]
    assert torch.equal(watched, targets >= 0)

    optimizer = torch.optim.Adam(net.option_actor_parameters(), lr=1e-3)
    optimizer.zero_grad()
    materialized, _ = net(planes, scalars)
    sum(head.sum() for head in materialized).backward()
    net.isolate_option_gradients([30])
    optimizer.step()
    params_before = [parameter.detach().clone()
                     for parameter in net.option_actor_parameters()]
    states_before = {
        id(parameter): {key: value.clone() for key, value in
                        optimizer.state.get(parameter, {}).items()}
        for parameter in net.option_actor_parameters()
    }
    with torch.no_grad():
        before, _ = net(planes, scalars)
    for head in EQUIPMENT_REACQUIRE_HEADS:
        first, requested1 = apply_equipment_reacquire_probability_prior(
            net, 30, head, 0.001, EQUIPMENT_REACQUIRE_RECOVERY_PROB)
        second, requested2 = apply_equipment_reacquire_probability_prior(
            net, 30, head, 0.001, EQUIPMENT_REACQUIRE_RECOVERY_PROB)
        assert first == second == OPTION_PRIOR_MAX_LOGIT_STEP
        assert requested1 > first and requested2 > second
    with torch.no_grad():
        after, _ = net(planes, scalars)

    expected_delta = 2 * OPTION_PRIOR_MAX_LOGIT_STEP
    expected_actions = {0: {8: 5, 10: 0},
                        1: {8: 1, 10: 4, 11: 0},
                        6: {8: 1, 10: 4, 11: 0}}
    for head in range(len(HEADS)):
        # Wrong item, empty layout, wrong stage, and already-correct held item
        # are bit-exact across every policy head.
        assert torch.equal(after[head][2:6], before[head][2:6])
        for lane in (0, 1, 6):
            wanted = expected_actions[lane].get(head)
            for action in range(HEADS[head]):
                change = after[head][lane, action] - before[head][lane, action]
                if action == wanted:
                    assert torch.isclose(change, torch.tensor(expected_delta))
                else:
                    assert float(change) == 0.0
        assert torch.all(torch.softmax(after[head], dim=1) > 0)

    for old, parameter in zip(params_before, net.option_actor_parameters()):
        assert torch.equal(old, parameter)
        for key, value in optimizer.state.get(parameter, {}).items():
            assert torch.equal(value, states_before[id(parameter)][key])

    sampled = torch.tensor([[2, 0, 2, 1, 1, 0, 0, 0, 5, 0, 4, 0]])
    row_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    apply_equipment_reacquire_probability_prior(
        net, 30, 10, 0.001, EQUIPMENT_REACQUIRE_RECOVERY_PROB)
    assert torch.equal(row_before,
                       acts_to_rows(sampled, torch.device("cpu")))

    # The real evaluator, deterministic replay, and video path all load this
    # same ChainPolicy state and therefore share the identical routed logic.
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        loaded = ChainPolicy()
        assert load_policy_state(loaded, tmp.name, "cpu") == []
    with torch.no_grad():
        expected, _ = net(planes, scalars)
        actual, _ = loaded(planes, scalars)
    for expected_head, actual_head in zip(expected, actual):
        assert torch.equal(expected_head, actual_head)

    # At the end of the horizontal route, restore the yaw from the same
    # confirmed public furnace-open transition and sample interact only after
    # alignment. No slot identity, block coordinate, or action overwrite is
    # involved. Wrong stage/material/memory and a still-far pose stay exact.
    near_planes = torch.zeros(7, NCH, CAM_H, CAM_W)
    near_scalars = torch.zeros(7, NSCAL)
    near_scalars[:, 0] = FURNACE_RETURN_STAGE / (N_STAGES - 1)
    near_scalars[:, 6 + IX_TABLE] = 1.0 / 15.0
    near_scalars[:, PUBLIC_IRONORE_INDEX] = 6.0 / 15.0
    near_scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    near_scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    workstation = BASE_NSCAL + INVENTORY_FEATURE_DIM
    near_scalars[:, workstation + 5] = 1.0
    near_scalars[:, workstation + 9] = 1.0 / 64.0
    yaw_delta_column = (workstation + WORKSTATION_LEGACY_FEATURE_DIM
                        + WORKSTATION_ORIENTATION_FEATURE_DIM + 1)
    near_scalars[:3, yaw_delta_column] = torch.tensor([0.25, 0.0, -0.25])
    near_scalars[3, 0] = 23.0 / (N_STAGES - 1)
    near_scalars[4, PUBLIC_IRONORE_INDEX] = 5.0 / 15.0
    near_scalars[5, workstation + 5] = 0.0
    near_scalars[6, workstation + 9] = 3.0 / 64.0
    near_option = torch.round(
        near_scalars[:, 0] * (N_STAGES - 1)).long()
    near_targets, near_watched = public_furnace_near_open_targets(
        near_scalars, near_option)
    assert near_watched.tolist() == [True, True, True, False, False,
                                     False, False]
    assert near_targets[:3, 0].tolist() == [0, 1, 2]
    assert near_targets[:3, 6].tolist() == [0, 1, 0]

    near_net = ChainPolicy()
    with torch.no_grad():
        near_prior = near_net.furnace_near_open_prior.detach().clone()
        near_net.furnace_near_open_prior.zero_()
        near_base, _ = near_net(near_planes, near_scalars)
        near_net.furnace_near_open_prior.copy_(near_prior)
        near_routed, _ = near_net(near_planes, near_scalars)
    for head in range(len(HEADS)):
        probabilities = torch.softmax(near_routed[head], dim=1)
        assert torch.isfinite(probabilities).all()
        assert torch.all(probabilities > 0)
        for row in range(3, 7):
            assert torch.equal(near_routed[head][row], near_base[head][row])
        for row in range(3):
            for action in range(HEADS[head]):
                expected_delta = 0.0
                if head in FURNACE_NEAR_OPEN_HEADS:
                    column = FURNACE_NEAR_OPEN_HEADS.index(head)
                    if action == int(near_targets[row, column]):
                        expected_delta = FURNACE_NEAR_OPEN_GAIN
                assert torch.isclose(
                    near_routed[head][row, action]
                    - near_base[head][row, action],
                    torch.tensor(expected_delta), atol=2e-6, rtol=0.0)
    sampled = torch.zeros((3, len(HEADS)), dtype=torch.int64)
    sampled[:, 6] = 1
    sampled_rows = acts_to_rows(sampled, torch.device("cpu")).clone()
    public_furnace_near_open_targets(near_scalars, near_option)
    assert torch.equal(
        sampled_rows, acts_to_rows(sampled, torch.device("cpu")))

    near_legacy = copy.deepcopy(near_net.state_dict())
    del near_legacy["furnace_near_open_prior"]
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(near_legacy, tmp.name)
        migrated_net = ChainPolicy()
        migrated = load_policy_state(migrated_net, tmp.name, "cpu")
    assert "public stage24 near-furnace reopen prior" in migrated
    assert torch.all(migrated_net.furnace_near_open_prior[24]
                     == FURNACE_NEAR_OPEN_GAIN)


def test_coal_options_reacquire_stone_pick_from_public_slot_only():
    torch.manual_seed(119)
    net = ChainPolicy()
    planes = torch.rand(6, NCH, CAM_H, CAM_W)
    scalars = torch.rand(6, NSCAL)
    stages = torch.tensor([15, 16, 15, 14, 16, 15])
    scalars[:, 0] = stages.float() / (N_STAGES - 1)
    scalars[:, -PUBLIC_CONDITION_DIM] = 0.0
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    begin = BASE_NSCAL
    scalars[:, begin:begin + INVENTORY_FEATURE_DIM].zero_()

    def put(lane, slot, item):
        scalars[lane, begin + slot * 2] = item / 1024.0
        scalars[lane, begin + slot * 2 + 1] = 1.0 / 64.0

    put(0, 6, 274)       # stone pick already in public hotbar
    put(1, 12, 274)      # stone pick in public main inventory
    put(2, 6, 270)       # wrong public item
    put(3, 6, 274)       # right item, wrong option
    put(4, 6, 274)
    scalars[4, -PUBLIC_CONDITION_DIM] = 1.0  # already correctly held
    put(5, 6, 274)
    scalars[5, PUBLIC_CONTAINER_INDEX] = 1.0  # illegal mining GUI state

    targets, watched = public_equipment_reacquire_targets(scalars, stages)
    assert targets.tolist() == [
        [7, 0, -1], [1, 4, 0], [-1, -1, -1],
        [-1, -1, -1], [-1, -1, -1], [-1, -1, -1]]
    assert torch.equal(watched, targets >= 0)

    with torch.no_grad():
        before, _ = net(planes, scalars)
    before_params = [parameter.detach().clone()
                     for parameter in net.parameters()]
    sampled = torch.tensor([
        [2, 1, 2, 0, 1, 0, 0, 0, 5, 0, 4, 0, 2],
        [0, 2, 1, 1, 0, 1, 3, 1, 7, 1, 12, 6, 0]])
    rows_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    for stage in (15, 16):
        for head in EQUIPMENT_REACQUIRE_HEADS:
            delta, requested = apply_equipment_reacquire_probability_prior(
                net, stage, head, 0.001,
                EQUIPMENT_REACQUIRE_RECOVERY_PROB)
            assert delta == OPTION_PRIOR_MAX_LOGIT_STEP
            assert requested > delta
    with torch.no_grad():
        after, _ = net(planes, scalars)

    expected = {0: {8: 7, 10: 0}, 1: {8: 1, 10: 4, 11: 0}}
    for head in range(len(HEADS)):
        assert torch.equal(after[head][2:], before[head][2:])
        for lane in (0, 1):
            wanted = expected[lane].get(head)
            if lane == 0 and wanted is not None:
                # Option 22 applies the final action-symmetric bounded-logit
                # parameterization after this routed persistent gain. Assert
                # its categorical effect, not a pre-transform additive delta.
                assert torch.softmax(after[head][lane], dim=0)[wanted] > \
                    torch.softmax(before[head][lane], dim=0)[wanted]
                assert torch.all(torch.softmax(
                    after[head][lane], dim=0) > 0)
                continue
            for action in range(HEADS[head]):
                change = after[head][lane, action] - before[head][lane, action]
                if action == wanted:
                    assert torch.isclose(
                        change, torch.tensor(OPTION_PRIOR_MAX_LOGIT_STEP))
                else:
                    assert float(change) == 0.0
            assert torch.all(torch.softmax(after[head][lane], dim=0) > 0)
    assert torch.equal(rows_before,
                       acts_to_rows(sampled, torch.device("cpu")))
    for old, parameter in zip(before_params, net.parameters()):
        assert torch.equal(old, parameter)

    # Train/eval/replay/video all share the serialized ChainPolicy forward.
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        loaded = ChainPolicy()
        assert load_policy_state(loaded, tmp.name, "cpu") == []
    with torch.no_grad():
        replay, _ = loaded(planes, scalars)
    for expected_head, replay_head in zip(after, replay):
        assert torch.equal(expected_head, replay_head)


def test_iron_options_reacquire_stone_pick_from_public_slot_only():
    """Measured stage-22/23/24 wrong-held gaps use only public slots."""
    torch.manual_seed(121)
    net = ChainPolicy()
    planes = torch.rand(7, NCH, CAM_H, CAM_W)
    scalars = torch.rand(7, NSCAL)
    stages = torch.tensor([22, 24, 22, 21, 23, 22, 30])
    scalars[:, 0] = stages.float() / (N_STAGES - 1)
    scalars[:, -PUBLIC_CONDITION_DIM] = 0.0
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    begin = BASE_NSCAL
    scalars[:, begin:begin + INVENTORY_FEATURE_DIM].zero_()

    def put(lane, slot, item, count=1):
        scalars[lane, begin + slot * 2] = item / 1024.0
        scalars[lane, begin + slot * 2 + 1] = count / 64.0

    put(0, 6, 274)       # stone pick already in public hotbar
    put(1, 12, 274)      # stone pick in public main inventory
    put(2, 6, 270)       # wrong public item
    put(3, 6, 274)       # right item, wrong option
    put(4, 6, 274)
    scalars[4, -PUBLIC_CONDITION_DIM] = 1.0  # already correctly held
    put(5, 6, 274)
    scalars[5, PUBLIC_CONTAINER_INDEX] = 1.0  # GUI-open mining is illegal
    put(6, 6, 274)       # stage 30 requires an iron pick, not stone
    put(6, 12, 265, 3)

    targets, watched = public_equipment_reacquire_targets(scalars, stages)
    assert targets.tolist() == [
        [7, 0, -1], [1, 4, 0], [-1, -1, -1],
        [-1, -1, -1], [-1, -1, -1], [-1, -1, -1],
        [-1, -1, -1]]
    assert torch.equal(watched, targets >= 0)

    with torch.no_grad():
        before, _ = net(planes, scalars)
    params_before = [parameter.detach().clone()
                     for parameter in net.parameters()]
    sampled = torch.tensor([
        [2, 1, 2, 0, 1, 0, 0, 0, 5, 0, 4, 0, 2],
        [0, 2, 1, 1, 0, 1, 3, 1, 7, 1, 12, 6, 0]])
    rows_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    for stage in (22, 23, 24):
        for head in EQUIPMENT_REACQUIRE_HEADS:
            delta, requested = apply_equipment_reacquire_probability_prior(
                net, stage, head, 0.001,
                EQUIPMENT_REACQUIRE_RECOVERY_PROB)
            assert delta == OPTION_PRIOR_MAX_LOGIT_STEP
            assert requested > delta
    with torch.no_grad():
        after, _ = net(planes, scalars)

    expected = {0: {8: 7, 10: 0}, 1: {8: 1, 10: 4, 11: 0}}
    for head in range(len(HEADS)):
        # Wrong item, wrong option, already-held, GUI-open, and tool-absent
        # rows remain bit-exact across every head.
        assert torch.equal(after[head][2:], before[head][2:])
        for lane in (0, 1):
            wanted = expected[lane].get(head)
            if lane == 0 and wanted is not None:
                # The option-22 symmetric support parameterization follows
                # the routed persistent gain in the shared forward pass.
                assert torch.softmax(after[head][lane], dim=0)[wanted] > \
                    torch.softmax(before[head][lane], dim=0)[wanted]
                assert torch.all(torch.softmax(
                    after[head][lane], dim=0) > 0)
                continue
            for action in range(HEADS[head]):
                change = after[head][lane, action] - before[head][lane, action]
                if action == wanted:
                    assert torch.isclose(
                        change, torch.tensor(OPTION_PRIOR_MAX_LOGIT_STEP))
                else:
                    assert float(change) == 0.0
            assert torch.all(torch.softmax(after[head][lane], dim=0) > 0)
    assert torch.equal(rows_before,
                       acts_to_rows(sampled, torch.device("cpu")))
    for old, parameter in zip(params_before, net.parameters()):
        assert torch.equal(old, parameter)

    # Evaluator, replay, and video deserialize this identical routed forward.
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        loaded = ChainPolicy()
        assert load_policy_state(loaded, tmp.name, "cpu") == []
    with torch.no_grad():
        replay, _ = loaded(planes, scalars)
    for expected_head, replay_head in zip(after, replay):
        assert torch.equal(expected_head, replay_head)


def test_stage24_public_wood_pick_fallback_is_sampled_and_strict():
    status = torch.zeros(5, 23, dtype=torch.int32)
    stages = torch.tensor([24, 24, 24, 24, 23])
    status[0, IX_SPICK], status[0, IX_WPICK], status[0, IX_HELD] = 1, 1, 274
    status[1, IX_SPICK], status[1, IX_WPICK], status[1, IX_HELD] = 0, 1, 270
    status[2, IX_SPICK], status[2, IX_WPICK], status[2, IX_HELD] = 1, 1, 270
    status[3, IX_SPICK], status[3, IX_WPICK], status[3, IX_HELD] = 0, 0, 270
    status[4, IX_SPICK], status[4, IX_WPICK], status[4, IX_HELD] = 0, 1, 270
    held = public_required_tool_held(status, stages).squeeze(1)
    assert held.tolist() == [1.0, 1.0, 0.0, 0.0, 0.0]

    scalars = torch.zeros(5, NSCAL)
    scalars[:, 0] = stages.float() / (N_STAGES - 1)
    scalars[:, -PUBLIC_CONDITION_DIM] = held
    begin = BASE_NSCAL

    def put(lane, slot, item):
        scalars[lane, begin + slot * 2] = item / 1024.0
        scalars[lane, begin + slot * 2 + 1] = 1.0 / 64.0

    put(0, 6, 274)       # already correctly held, no reacquire
    put(1, 12, 270)      # already correctly held fallback, no reacquire
    put(2, 6, 270)
    put(2, 12, 274)      # stone still exists and remains preferred
    put(3, 12, 270)      # public wood pick can be reacquired after loss
    put(4, 6, 270)       # wrong option cannot use the stage-24 fallback
    targets, watched = public_equipment_reacquire_targets(scalars, stages)
    assert targets.tolist() == [
        [-1, -1, -1], [-1, -1, -1], [1, 4, 0],
        [1, 4, 0], [-1, -1, -1]]
    assert torch.equal(watched, targets >= 0)

    torch.manual_seed(241)
    net = ChainPolicy()
    planes = torch.rand(5, NCH, CAM_H, CAM_W)
    with torch.no_grad():
        before, _ = net(planes, scalars)
    sampled = torch.tensor([
        [2, 1, 2, 0, 1, 0, 0, 0, 5, 0, 4, 0, 2],
        [0, 2, 1, 1, 0, 1, 3, 1, 7, 1, 12, 6, 0]])
    rows_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    for head in EQUIPMENT_REACQUIRE_HEADS:
        apply_equipment_reacquire_probability_prior(
            net, 24, head, 0.001, EQUIPMENT_REACQUIRE_RECOVERY_PROB)
    with torch.no_grad():
        after, _ = net(planes, scalars)
    # Correct-held stone/wood and wrong-option rows remain exact; only the
    # publicly routed future source/destination/select logits can change.
    for head in range(len(HEADS)):
        assert torch.equal(after[head][0:2], before[head][0:2])
        assert torch.equal(after[head][4], before[head][4])
        assert torch.all(torch.softmax(after[head], dim=1) > 0)
    assert torch.equal(rows_before,
                       acts_to_rows(sampled, torch.device("cpu")))

    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        replay = ChainPolicy()
        assert load_policy_state(replay, tmp.name, "cpu") == []
    with torch.no_grad():
        replay_logits, _ = replay(planes, scalars)
    for expected, actual in zip(after, replay_logits):
        assert torch.equal(expected, actual)


def test_new_diamond_pick_uses_public_slot_reacquisition_only():
    torch.manual_seed(123)
    net = ChainPolicy()
    planes = torch.rand(4, NCH, CAM_H, CAM_W)
    scalars = torch.rand(4, NSCAL)
    scalars[:, 0] = 34 / (N_STAGES - 1)
    scalars[:, -PUBLIC_CONDITION_DIM] = 0.0
    begin = BASE_NSCAL
    scalars[:, begin:begin + INVENTORY_FEATURE_DIM].zero_()

    def put(lane, slot, item):
        scalars[lane, begin + slot * 2] = item / 1024.0
        scalars[lane, begin + slot * 2 + 1] = 1.0 / 64.0

    put(0, 7, 278)       # crafted diamond pick already in public hotbar
    put(1, 20, 278)      # crafted diamond pick in public main inventory
    put(2, 20, 257)      # wrong public item
    put(3, 20, 278)
    scalars[3, 0] = 33 / (N_STAGES - 1)  # wrong option
    stages = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    targets, watched = public_equipment_reacquire_targets(scalars, stages)
    assert targets.tolist() == [
        [8, 0, -1], [1, 12, 0], [-1, -1, -1], [-1, -1, -1]]
    assert torch.equal(watched, targets >= 0)

    with torch.no_grad():
        before, _ = net(planes, scalars)
    params_before = [parameter.detach().clone()
                     for parameter in net.parameters()]
    for head in EQUIPMENT_REACQUIRE_HEADS:
        first, requested1 = apply_equipment_reacquire_probability_prior(
            net, 34, head, 0.001, EQUIPMENT_REACQUIRE_RECOVERY_PROB)
        second, requested2 = apply_equipment_reacquire_probability_prior(
            net, 34, head, 0.001, EQUIPMENT_REACQUIRE_RECOVERY_PROB)
        assert first == second == OPTION_PRIOR_MAX_LOGIT_STEP
        assert requested1 > first and requested2 > second
    with torch.no_grad():
        after, _ = net(planes, scalars)

    expected_delta = 2 * OPTION_PRIOR_MAX_LOGIT_STEP
    expected_actions = {0: {8: 8, 10: 0},
                        1: {8: 1, 10: 12, 11: 0}}
    for head in range(len(HEADS)):
        assert torch.equal(after[head][2:], before[head][2:])
        for lane in (0, 1):
            wanted = expected_actions[lane].get(head)
            for action in range(HEADS[head]):
                change = after[head][lane, action] - before[head][lane, action]
                if action == wanted:
                    assert torch.isclose(change, torch.tensor(expected_delta))
                else:
                    assert float(change) == 0.0
            assert torch.all(torch.softmax(after[head][lane], dim=0) > 0)
    for old, parameter in zip(params_before, net.parameters()):
        assert torch.equal(old, parameter)


def test_unconditional_equipment_checkpoint_migrates_to_public_condition():
    source = ChainPolicy()
    stage = 22
    hotbar_column = HEAD_OFFSETS[8]
    source_column = HEAD_OFFSETS[10]
    source.option_biases[stage].data[hotbar_column] = 7.0
    source.option_biases[stage].data[source_column] = 9.0
    state = {key: value.detach().clone()
             for key, value in source.state_dict().items()
             if key != "equipment_noop_prior"}
    planes = torch.rand(2, NCH, CAM_H, CAM_W)
    scalars = torch.rand(2, NSCAL)
    scalars[:, 0] = stage / (N_STAGES - 1)
    scalars[:, -PUBLIC_CONDITION_DIM] = torch.tensor([0.0, 1.0])
    with torch.no_grad():
        old_logits, _ = source(planes, scalars)
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(state, tmp.name)
        loaded = ChainPolicy()
        migration = load_policy_state(loaded, tmp.name, "cpu")
    assert "unconditional equipment bias -> public condition" in migration
    assert float(loaded.option_biases[stage][hotbar_column]) == 0.0
    assert float(loaded.option_biases[stage][source_column]) == 0.0
    assert loaded.equipment_noop_prior[stage].tolist() == [7.0, 9.0]
    with torch.no_grad():
        new_logits, _ = loaded(planes, scalars)
    # Correct-held behavior is checkpoint-exact.
    for head in range(len(HEADS)):
        torch.testing.assert_close(old_logits[head][1], new_logits[head][1],
                                   rtol=0, atol=5e-6)
    # Wrong-held loses the stale unconditional no-op odds. The shared final
    # option-22 support map is nonlinear, so assert the migrated categorical
    # contract rather than the pre-transform additive offset.
    assert torch.softmax(old_logits[8][0], dim=0)[0] > \
        torch.softmax(new_logits[8][0], dim=0)[0]
    assert torch.softmax(old_logits[10][0], dim=0)[0] > \
        torch.softmax(new_logits[10][0], dim=0)[0]
    assert torch.all(torch.softmax(new_logits[8][0], dim=0) > 0)
    assert torch.all(torch.softmax(new_logits[10][0], dim=0) > 0)
    for head in set(range(len(HEADS))) - {8, 10}:
        assert torch.equal(old_logits[head][0], new_logits[head][0])


def test_public_contact_prior_is_conditioned_bounded_and_sample_only():
    torch.manual_seed(104)
    net = ChainPolicy()
    stage = 22
    planes = torch.rand(5, NCH, CAM_H, CAM_W)
    # Clear every current-frame semantic center, then expose iron only for the
    # correct and wrong-tool lanes. Lane 1 sees diamond, not required iron.
    planes[:, -NPLANES:, CY, CX] = 0
    planes[0, -NPLANES + 9, CY, CX] = 1
    planes[1, -NPLANES + 10, CY, CX] = 1
    planes[2, -NPLANES + 9, CY, CX] = 1
    planes[3, -NPLANES + 9, CY, CX] = 1
    planes[4, -NPLANES + 9, CY, CX] = 1
    planes[:, -NPLANES + 7, CY, CX] = 10.0 / 255.0
    # Quantized depth 20 spans [5.0, 5.25) and is not safely reachable.
    planes[4, -NPLANES + 7, CY, CX] = 20.0 / 255.0
    scalars = torch.rand(5, NSCAL)
    scalars[:, 0] = stage / (N_STAGES - 1)
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[:, -PUBLIC_CONDITION_DIM] = torch.tensor(
        [1., 1., 0., 1., 1.])
    # Lane 3 is a non-mining option even though its image and held bit match.
    scalars[3, 0] = 18 / (N_STAGES - 1)
    stages = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    assert public_mining_contact_condition(
        planes, scalars, stages).tolist() == \
        [True, False, False, False, False]
    with torch.no_grad():
        before, _ = net(planes, scalars)

    expected_delta = 2 * OPTION_PRIOR_MAX_LOGIT_STEP
    for head, action in MINING_CONTACT_HEAD_ACTIONS:
        first, requested1 = apply_mining_contact_probability_prior(
            net, stage, head, action, 0.001,
            MINING_CONTACT_RECOVERY_PROB)
        second, requested2 = apply_mining_contact_probability_prior(
            net, stage, head, action, 0.001,
            MINING_CONTACT_RECOVERY_PROB)
        assert first == second == OPTION_PRIOR_MAX_LOGIT_STEP
        assert requested1 > first and requested2 > second
    with torch.no_grad():
        after, _ = net(planes, scalars)

    owned = {head: action for head, action in MINING_CONTACT_HEAD_ACTIONS}
    for head in range(len(HEADS)):
        # Wrong target/tool/option and out-of-reach target are exact.
        assert torch.equal(after[head][1:], before[head][1:])
        for action in range(HEADS[head]):
            change = after[head][0, action] - before[head][0, action]
            if owned.get(head) == action:
                assert torch.isclose(change, torch.tensor(expected_delta))
            else:
                assert float(change) == 0.0
        assert torch.all(torch.softmax(after[head], dim=1) > 0)

    sampled = torch.tensor([[2, 0, 2, 1, 0, 1, 13, 1, 9, 2, 27, 8]])
    rows = acts_to_rows(sampled, torch.device("cpu")).clone()
    apply_mining_contact_probability_prior(
        net, stage, 4, 1, 0.001, MINING_CONTACT_RECOVERY_PROB)
    assert torch.equal(rows, acts_to_rows(sampled, torch.device("cpu")))

    target_planes = required_mining_target_plane_by_stage(N_STAGES)
    assert [target_planes[x] for x in (9, 10, 11)] == [3, 3, 3]
    assert [target_planes[x] for x in (15, 16)] == [2, 2]
    assert [target_planes[x] for x in (22, 23)] == [9, 9]
    assert [target_planes[x] for x in (30, 31, 35)] == [10, 10, 10]
    assert target_planes[18] == -1


def test_public_contact_joint_probability_makes_six_decisions_realistic():
    assert MINING_CONTACT_PROB_FLOOR < MINING_CONTACT_RECOVERY_PROB < 1.0
    joint = (MINING_CONTACT_RECOVERY_PROB
             ** len(MINING_CONTACT_HEAD_ACTIONS)
             * NOCRAFT_RECOVERY_PROB * HOTBAR_NOOP_RECOVERY_PROB
             * INVENTORY_SOURCE_NOOP_RECOVERY_PROB)
    six = joint ** STONE_PICK_COAL_DECISIONS
    assert six > 0.70
    # Native stage-35 telemetry measured 35/1000 dig progress per sampled
    # decision. The same finite-support public contact/equipment contract must
    # make its 29-decision break realistic, not merely the short coal case.
    assert DIAMOND_PICK_DIAMOND_DECISIONS == 29
    diamond_break = joint ** DIAMOND_PICK_DIAMOND_DECISIONS
    assert diamond_break > 0.80


def test_diamond11_contact_floor_is_immediate_public_and_sample_only():
    """A fresh semantic-diamond contact need not wait seven guard chunks."""
    torch.manual_seed(105)
    net = ChainPolicy()
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.zero_()
    planes = torch.zeros(4, NCH, CAM_H, CAM_W)
    planes[:, -NPLANES + 7, CY, CX] = 10.0 / 255.0
    planes[0, -NPLANES + 10, CY, CX] = 1.0
    planes[1, -NPLANES + 9, CY, CX] = 1.0   # wrong semantic class
    planes[2, -NPLANES + 10, CY, CX] = 1.0
    planes[3, -NPLANES + 10, CY, CX] = 1.0
    scalars = torch.zeros(4, NSCAL)
    scalars[:, 0] = DIAMOND_MATERIAL_STAGE / (N_STAGES - 1)
    scalars[:, BASE_NSCAL - 2] = 9.0 / 64.0
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[2, -PUBLIC_CONDITION_DIM] = 0.0   # required pick not held
    scalars[3, 0] = 34 / (N_STAGES - 1)      # wrong public option
    original_gain = trainer.DIAMOND11_CONTACT_MAX_LOGIT_GAIN
    trainer.DIAMOND11_CONTACT_MAX_LOGIT_GAIN = 0.0
    try:
        with torch.no_grad():
            before, _ = net(planes, scalars)
    finally:
        trainer.DIAMOND11_CONTACT_MAX_LOGIT_GAIN = original_gain
    with torch.no_grad():
        logits, _ = net(planes, scalars)
    for head, action in MINING_CONTACT_HEAD_ACTIONS:
        probs = torch.softmax(logits[head], dim=1)
        assert float(probs[0, action]) >= MINING_CONTACT_RECOVERY_PROB - 2e-6
        assert torch.all(probs[0] > 0)
        # Wrong target, wrong-held, and wrong-stage rows are bit-exact.
        assert torch.equal(logits[head][1:], before[head][1:])
        changed = logits[head][0] - before[head][0]
        assert int(torch.count_nonzero(changed)) == 1
        assert float(changed[action]) > 0.0
    assert DIAMOND11_CONTACT_MAX_LOGIT_GAIN == 64.0

    sampled = torch.tensor([[2, 2, 0, 1, 0, 1, 13, 1, 9,
                             1, 27, 8, 2, 2, 1, 1]])
    sampled_row = acts_to_rows(sampled, torch.device("cpu")).clone()
    with torch.no_grad():
        net(planes[:1], scalars[:1])
    assert torch.equal(sampled_row,
                       acts_to_rows(sampled, torch.device("cpu")))

    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        replay = ChainPolicy()
        assert load_policy_state(replay, tmp.name, "cpu") == []
    with torch.no_grad():
        replay_logits, _ = replay(planes, scalars)
    for expected, actual in zip(logits, replay_logits):
        assert torch.equal(expected, actual)


def test_diamond11_open_table_closure_is_learned_public_and_sample_only():
    torch.manual_seed(106)
    net = ChainPolicy()
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.zero_()
    planes = torch.zeros(6, NCH, CAM_H, CAM_W)
    scalars = torch.zeros(6, NSCAL)
    scalars[:, 0] = DIAMOND_MATERIAL_STAGE / (N_STAGES - 1)
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[:, PUBLIC_CONTAINER_INDEX] = 1.0
    scalars[:, WORKSTATION_BEGIN] = 1.0
    scalars[0, WORKSTATION_BEGIN + 1] = 0.25
    scalars[1, WORKSTATION_BEGIN + 1] = -0.25
    scalars[1, WORKSTATION_BEGIN + WORKSTATION_LEGACY_FEATURE_DIM] = 0.25
    scalars[2, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[3, WORKSTATION_BEGIN] = 0.0
    scalars[4, 0] = 34 / (N_STAGES - 1)
    scalars[5, -PUBLIC_CONDITION_DIM] = 0.0
    stages = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    features, watched = public_diamond11_table_close_features(
        scalars, stages)
    assert features.shape == (6, WORKSTATION_FEATURE_DIM + 1)
    assert torch.equal(features[:, 0], torch.ones(6))
    assert watched.tolist() == [True, True, False, False, False, False]

    # Zero migration is exact even on the active public contract. No stage
    # rule has selected an action distribution before PPO learns it.
    with torch.no_grad():
        before, _ = net(planes, scalars)
    zero_adapter = net.option_table_close[
        DIAMOND_MATERIAL_STAGE].detach().clone()
    assert torch.count_nonzero(zero_adapter) == 0

    # These are sampled actions from two successful synthetic PPO rows, not
    # inference targets. Positive advantage must produce a first-step gradient
    # and then learn opposite movement from the two public memory vectors.
    successful = {
        0: torch.tensor([1, 1]),  # yaw neutral
        2: torch.tensor([0, 2]),  # opposite movement for opposite geometry
        3: torch.tensor([0, 0]),
        4: torch.tensor([0, 0]),
        5: torch.tensor([0, 0]),
        7: torch.tensor([0, 0]),
    }
    optimizer = torch.optim.Adam(list(net.option_table_close), lr=0.05)
    logits, _ = net(planes, scalars)
    loss = sum(F.cross_entropy(logits[head][:2], actions)
               for head, actions in successful.items())
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    active = net.option_table_close[DIAMOND_MATERIAL_STAGE]
    inactive = net.option_table_close[DIAMOND_MATERIAL_STAGE - 1]
    assert active.grad is not None and float(active.grad.norm()) > 0.0
    inactive_before = inactive.detach().clone()
    net.isolate_option_gradients([DIAMOND_MATERIAL_STAGE], freeze_before=0)
    assert inactive.grad is None
    optimizer.step()
    first_step = active.detach().clone()
    assert not torch.equal(first_step, zero_adapter)
    assert torch.equal(inactive, inactive_before)

    # Continue the same on-policy credit assignment long enough to prove the
    # learned parameters, rather than a decoder rule, drive the probabilities.
    for _ in range(31):
        logits, _ = net(planes, scalars)
        loss = sum(F.cross_entropy(logits[head][:2], actions)
                   for head, actions in successful.items())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        net.isolate_option_gradients(
            [DIAMOND_MATERIAL_STAGE], freeze_before=0)
        optimizer.step()
    for head in range(len(HEADS)):
        assert torch.all(torch.softmax(logits[head], dim=1) > 0)
    with torch.no_grad():
        after, _ = net(planes, scalars)
    for head, actions in successful.items():
        before_prob = torch.softmax(before[head][:2], dim=1).gather(
            1, actions[:, None])
        after_prob = torch.softmax(after[head][:2], dim=1).gather(
            1, actions[:, None])
        assert torch.all(after_prob > before_prob)
    # Closed, invalid-memory, non-stage-35, and wrong-held rows remain exact.
    for head in range(len(HEADS)):
        assert torch.equal(after[head][2:], before[head][2:])

    sampled = torch.tensor([[2, 0, 2, 1, 1, 1, 13, 1, 9,
                             1, 27, 8, 2, 2, 1, 1]])
    sampled_row = acts_to_rows(sampled, torch.device("cpu")).clone()
    with torch.no_grad():
        net(planes[:1], scalars[:1])
    assert torch.equal(sampled_row,
                       acts_to_rows(sampled, torch.device("cpu")))

    # Checkpoint round-trip preserves the learned policy. A checkpoint from
    # before this adapter migrates to exact zero and therefore exact logits.
    with tempfile.NamedTemporaryFile(suffix=".pt") as trained_tmp, \
            tempfile.NamedTemporaryFile(suffix=".pt") as legacy_tmp:
        torch.save(net.state_dict(), trained_tmp.name)
        replay = ChainPolicy()
        assert load_policy_state(replay, trained_tmp.name, "cpu") == []
        legacy = net.state_dict()
        for key in list(legacy):
            if key.startswith("option_table_close."):
                legacy.pop(key)
        torch.save(legacy, legacy_tmp.name)
        migrated = ChainPolicy()
        notes = load_policy_state(migrated, legacy_tmp.name, "cpu")
        assert "trainable public table-close adapter" in notes
        assert all(torch.count_nonzero(parameter) == 0
                   for parameter in migrated.option_table_close)
    with torch.no_grad():
        replay_logits, _ = replay(planes, scalars)
    for expected, actual in zip(after, replay_logits):
        assert torch.equal(expected, actual)


def test_open_gui_disables_only_mining_priors_before_learned_table_adapter():
    torch.manual_seed(107)
    net = ChainPolicy()
    planes = torch.zeros(5, NCH, CAM_H, CAM_W)
    planes[:, -NPLANES + 3, CY, CX] = 1.0
    planes[:, -NPLANES + 6, CY, CX] = 1.0
    planes[:, -NPLANES + 7, CY, CX] = 4.0 / 255.0
    planes[0, -NPLANES + 10, CY, CX + 5] = 1.0
    scalars = torch.zeros(5, NSCAL)
    scalars[:, 0] = DIAMOND_MATERIAL_STAGE / (N_STAGES - 1)
    scalars[:, BASE_NSCAL - 2] = 8.0 / 64.0
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[:, WORKSTATION_BEGIN] = 1.0
    scalars[:, -1] = torch.tensor([0.0, 1.5, 2.0, 2.5, 3.0])
    stages = torch.full((5,), DIAMOND_MATERIAL_STAGE, dtype=torch.int64)
    with torch.no_grad():
        for name in (
                "mining_contact_prior", "diamond_band_nojump_prior",
                "diamond_band_pitch_prior", "diamond_band_motion_prior",
                "diamond11_turn_prior", "diamond11_strip_turn_prior",
                "diamond_entry_diversity_prior",
                "diamond_entry_cardinal_prior",
                "diamond_visible_center_prior"):
            getattr(net, name)[DIAMOND_MATERIAL_STAGE].fill_(3.0)

    # With the GUI closed, the new container predicate is algebraically true,
    # so the full legacy mining forward remains bit-exact.
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    with torch.no_grad():
        closed, _ = net(planes, scalars)
    original = trainer.public_diamond_stage30_search_condition

    def legacy_closed_search(p, s, option):
        public_y = s[:, BASE_NSCAL - 2] * 64.0
        visible = p[:, -NPLANES + 10].flatten(1).gt(0.5).any(1)
        enabled = ((option == trainer.DIAMOND_ENTRY_STAGE)
                   | (option == DIAMOND_MATERIAL_STAGE))
        return (enabled & s[:, -PUBLIC_CONDITION_DIM].gt(0.5)
                & public_y.ge(2.0) & public_y.le(12.0) & ~visible)

    trainer.public_diamond_stage30_search_condition = legacy_closed_search
    try:
        with torch.no_grad():
            legacy_closed, _ = net(planes, scalars)
    finally:
        trainer.public_diamond_stage30_search_condition = original
    for expected, actual in zip(legacy_closed, closed):
        assert torch.equal(expected, actual)

    # The open-GUI forward may use learned table features, but all existing
    # fixed mining priors are semantically absent. Zeroing those buffers must
    # therefore be bit-exact, while zeroing the learned adapter must differ.
    scalars[:, PUBLIC_CONTAINER_INDEX] = 1.0
    assert not public_diamond_band_search_condition(
        planes, scalars, stages).any()
    assert not trainer.public_diamond_stage30_search_condition(
        planes, scalars, stages).any()
    assert not public_diamond11_strip_turn(scalars, stages).any()
    assert not public_diamond11_step_up(scalars, stages).any()
    assert not public_diamond11_band_descent(scalars, stages).any()
    _, center_watched = public_diamond_center_targets(
        planes, scalars, stages)
    assert not center_watched.any()
    with torch.no_grad():
        net.option_table_close[DIAMOND_MATERIAL_STAGE].normal_(0.0, 0.05)
    no_mining = copy.deepcopy(net)
    with torch.no_grad():
        for name in (
                "mining_contact_prior", "diamond_band_nojump_prior",
                "diamond_band_pitch_prior", "diamond_band_motion_prior",
                "diamond11_turn_prior", "diamond11_strip_turn_prior",
                "diamond_entry_diversity_prior",
                "diamond_entry_cardinal_prior",
                "diamond_visible_center_prior"):
            getattr(no_mining, name)[DIAMOND_MATERIAL_STAGE].zero_()
        learned, _ = net(planes, scalars)
        learned_without_mining, _ = no_mining(planes, scalars)
    for expected, actual in zip(learned, learned_without_mining):
        assert torch.equal(expected, actual)

    zero_adapter = copy.deepcopy(no_mining)
    with torch.no_grad():
        zero_adapter.option_table_close[DIAMOND_MATERIAL_STAGE].zero_()
        base, _ = zero_adapter(planes, scalars)
    assert any(not torch.equal(a, b) for a, b in zip(learned, base))
    for head_logits in learned:
        assert torch.all(torch.softmax(head_logits, dim=1) > 0)
    sampled = torch.tensor([[2, 0, 2, 1, 1, 1, 13, 1, 9,
                             1, 27, 8, 2, 2, 1, 1]])
    sampled_row = acts_to_rows(sampled, torch.device("cpu")).clone()
    with torch.no_grad():
        net(planes[:1], scalars[:1])
    assert torch.equal(sampled_row,
                       acts_to_rows(sampled, torch.device("cpu")))


def test_table_close_lr_multiplier_owns_only_trainable_adapter_parameters():
    net = ChainPolicy()
    base_lr = 3e-4
    groups = policy_optimizer_groups(net, base_lr)
    by_name = {group["name"]: group for group in groups}
    assert set(by_name) == {
        "shared", "option_features", "table_close_adapter", "option_biases"}
    close_ids = {id(parameter) for parameter in net.option_table_close}
    routed_ids = {id(parameter) for parameter
                  in by_name["table_close_adapter"]["params"]}
    assert routed_ids == close_ids
    assert by_name["table_close_adapter"]["lr_mult"] == \
        TABLE_CLOSE_LR_MULT == 1.0
    assert by_name["table_close_adapter"]["lr"] == \
        base_lr * TABLE_CLOSE_LR_MULT
    for name, group in by_name.items():
        if name == "table_close_adapter":
            continue
        assert not (close_ids & {id(parameter) for parameter
                                in group["params"]})
        expected_mult = trainer.OPTION_LR_MULT \
            if name == "option_biases" else 1.0
        assert group["lr_mult"] == expected_mult

    original = trainer.TABLE_CLOSE_LR_MULT
    try:
        trainer.TABLE_CLOSE_LR_MULT = 4.0
        overridden = {group["name"]: group
                      for group in policy_optimizer_groups(net, base_lr)}
    finally:
        trainer.TABLE_CLOSE_LR_MULT = original
    assert overridden["table_close_adapter"]["lr"] == base_lr * 4.0
    assert overridden["table_close_adapter"]["lr_mult"] == 4.0
    for name, group in overridden.items():
        if name != "table_close_adapter":
            assert group["lr"] == by_name[name]["lr"]
            assert group["lr_mult"] == by_name[name]["lr_mult"]


def test_table_close_exploration_is_symmetric_ratio_safe_and_inference_free():
    torch.manual_seed(109)
    net = ChainPolicy()
    planes = torch.zeros(2, NCH, CAM_H, CAM_W)
    scalars = torch.zeros(2, NSCAL)
    scalars[:, 0] = DIAMOND_MATERIAL_STAGE / (N_STAGES - 1)
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[:, PUBLIC_CONTAINER_INDEX] = 1.0
    scalars[:, WORKSTATION_BEGIN] = 1.0
    scalars[1, WORKSTATION_BEGIN + 1] = 0.25
    with torch.no_grad():
        for head in TABLE_CLOSE_EXPLORATION_HEADS:
            begin, end = HEAD_OFFSETS[head], HEAD_OFFSETS[head + 1]
            net.option_biases[DIAMOND_MATERIAL_STAGE][begin:end] = \
                torch.linspace(-12.0, 12.0, end - begin)

    # Calibration is not in ChainPolicy.forward. Rollout sampling, stored old
    # log-probabilities, PPO recomputation, entropy, KL, evaluator, and replay
    # therefore all see the same checkpoint-logit distribution.
    with torch.no_grad():
        behavior, _ = net(planes, scalars)
        distributions = [torch.distributions.Categorical(logits=logit)
                         for logit in behavior]
        sampled = torch.stack([dist.sample() for dist in distributions], 1)
        old_logp = sum(dist.log_prob(sampled[:, head])
                       for head, dist in enumerate(distributions))
        old_entropy = sum(dist.entropy() for dist in distributions)
        sampled_rows = acts_to_rows(sampled, torch.device("cpu")).clone()
    calibration, watched = learned_table_close_exploration_loss(
        net, behavior, scalars)
    assert watched.item() == 2
    assert torch.isfinite(calibration) and float(calibration) > 0.0
    with torch.no_grad():
        replay, _ = net(planes, scalars)
        replay_dist = [torch.distributions.Categorical(logits=logit)
                       for logit in replay]
        replay_logp = sum(dist.log_prob(sampled[:, head])
                          for head, dist in enumerate(replay_dist))
        replay_entropy = sum(dist.entropy() for dist in replay_dist)
    for expected, actual in zip(behavior, replay):
        assert torch.equal(expected, actual)
        assert torch.all(torch.softmax(actual, 1) > 0)
    assert torch.equal(old_logp, replay_logp)
    assert torch.equal(old_entropy, replay_entropy)
    ratio = torch.exp(replay_logp - old_logp)
    assert torch.equal(ratio, torch.ones_like(ratio))
    assert torch.equal(sampled_rows,
                       acts_to_rows(sampled, torch.device("cpu")))

    # Uniform-source cross entropy is invariant to relabeling actions. Its
    # adapter gradient relabels by the same permutation and names no target.
    synthetic = [torch.zeros(2, width) for width in HEADS]
    permuted = [value.clone() for value in synthetic]
    for head in TABLE_CLOSE_EXPLORATION_HEADS:
        values = torch.linspace(-20.0, 20.0, HEADS[head])
        synthetic[head][:] = values
        permuted[head][:] = values.flip(0)
    net.zero_grad(set_to_none=True)
    loss_a, _ = learned_table_close_exploration_loss(
        net, synthetic, scalars)
    loss_a.backward()
    grad_a = net.option_table_close[
        DIAMOND_MATERIAL_STAGE].grad.detach().clone()
    assert all(parameter.grad is None
               for name, parameter in net.named_parameters()
               if not name.startswith(
                   f"option_table_close.{DIAMOND_MATERIAL_STAGE}"))
    net.zero_grad(set_to_none=True)
    loss_b, _ = learned_table_close_exploration_loss(
        net, permuted, scalars)
    loss_b.backward()
    grad_b = net.option_table_close[
        DIAMOND_MATERIAL_STAGE].grad.detach().clone()
    assert torch.allclose(loss_a, loss_b, atol=0.0, rtol=0.0)
    for head in range(len(HEADS)):
        begin, end = HEAD_OFFSETS[head], HEAD_OFFSETS[head + 1]
        if head in TABLE_CLOSE_EXPLORATION_HEADS:
            assert torch.allclose(grad_a[begin:end].flip(0),
                                  grad_b[begin:end], atol=1e-6, rtol=1e-6)
            assert float(grad_a[begin:end].norm()) > 0.0
        else:
            assert torch.count_nonzero(grad_a[begin:end]) == 0
            assert torch.count_nonzero(grad_b[begin:end]) == 0
    assert TABLE_CLOSE_EXPLORATION_COEF == 0.002
    assert TABLE_CLOSE_EXPLORATION_ENTROPY_FLOOR == 0.25
    net.zero_grad(set_to_none=True)
    uniform_loss, _ = learned_table_close_exploration_loss(
        net, [torch.zeros(2, width) for width in HEADS], scalars)
    uniform_loss.backward()
    assert float(uniform_loss) == 0.0
    assert torch.count_nonzero(net.option_table_close[
        DIAMOND_MATERIAL_STAGE].grad) == 0


def test_furnace_close_exploration_is_permutation_symmetric_and_learned():
    torch.manual_seed(210)
    net = ChainPolicy()
    planes = torch.zeros(4, NCH, CAM_H, CAM_W)
    scalars = torch.zeros(4, NSCAL)
    scalars[:, 0] = 21 / (N_STAGES - 1)
    scalars[:, PUBLIC_CONTAINER_INDEX] = 1.0  # public furnace GUI == 2
    scalars[2, 0] = 20 / (N_STAGES - 1)      # wrong stage
    scalars[3, PUBLIC_CONTAINER_INDEX] = 0.5  # table GUI, not furnace
    with torch.no_grad():
        for head in FURNACE_CLOSE_EXPLORATION_HEADS:
            begin, end = HEAD_OFFSETS[head], HEAD_OFFSETS[head + 1]
            net.option_biases[21][begin:end] = torch.linspace(
                -10.0, 10.0, end - begin)

    # Computing the auxiliary loss does not calibrate rollout logits. The
    # sampled row, old log probability, entropy, and every nonzero-support
    # categorical probability remain exactly the ordinary policy forward.
    with torch.no_grad():
        behavior, _ = net(planes, scalars)
        dists = [torch.distributions.Categorical(logits=value)
                 for value in behavior]
        sampled = torch.stack([dist.sample() for dist in dists], dim=1)
        old_logp = sum(dist.log_prob(sampled[:, head])
                       for head, dist in enumerate(dists))
        old_entropy = sum(dist.entropy() for dist in dists)
        sampled_rows = acts_to_rows(sampled, torch.device("cpu")).clone()
    loss, watched = learned_furnace_close_exploration_loss(
        net, behavior, scalars)
    assert watched.item() == 2
    assert torch.isfinite(loss) and float(loss) > 0.0
    with torch.no_grad():
        unchanged, _ = net(planes, scalars)
        unchanged_dists = [torch.distributions.Categorical(logits=value)
                           for value in unchanged]
        new_logp = sum(dist.log_prob(sampled[:, head])
                       for head, dist in enumerate(unchanged_dists))
        new_entropy = sum(dist.entropy() for dist in unchanged_dists)
    for expected, actual in zip(behavior, unchanged):
        assert torch.equal(expected, actual)
        assert torch.all(torch.softmax(actual, dim=1) > 0)
    assert torch.equal(old_logp, new_logp)
    assert torch.equal(old_entropy, new_entropy)
    assert torch.equal(sampled_rows,
                       acts_to_rows(sampled, torch.device("cpu")))

    # Uniform-source cross entropy is permutation symmetric within every
    # selected head. No category is named as a target, and gradients touch
    # only the learned stage-21 option bias.
    synthetic = [torch.zeros(4, width) for width in HEADS]
    permuted = [value.clone() for value in synthetic]
    for head in FURNACE_CLOSE_EXPLORATION_HEADS:
        values = torch.linspace(-18.0, 18.0, HEADS[head])
        synthetic[head][:] = values
        permuted[head][:] = values.flip(0)
    net.zero_grad(set_to_none=True)
    loss_a, count_a = learned_furnace_close_exploration_loss(
        net, synthetic, scalars)
    loss_a.backward()
    grad_a = net.option_biases[21].grad.detach().clone()
    assert count_a.item() == 2
    assert all(parameter.grad is None
               for name, parameter in net.named_parameters()
               if name != "option_biases.21")
    net.zero_grad(set_to_none=True)
    loss_b, count_b = learned_furnace_close_exploration_loss(
        net, permuted, scalars)
    loss_b.backward()
    grad_b = net.option_biases[21].grad.detach().clone()
    assert count_b.item() == 2
    assert torch.allclose(loss_a, loss_b, atol=0.0, rtol=0.0)
    for head in range(len(HEADS)):
        begin, end = HEAD_OFFSETS[head], HEAD_OFFSETS[head + 1]
        if head in FURNACE_CLOSE_EXPLORATION_HEADS:
            assert torch.allclose(grad_a[begin:end].flip(0),
                                  grad_b[begin:end], atol=1e-6, rtol=1e-6)
            assert float(grad_a[begin:end].norm()) > 0.0
        else:
            assert torch.count_nonzero(grad_a[begin:end]) == 0
            assert torch.count_nonzero(grad_b[begin:end]) == 0

    # A learned optimizer step changes stage 21 only. Off-contract stage 20
    # stays bit-exact, and the learned result survives checkpoint round-trip.
    active_scalars = scalars[[0]].clone()
    inactive_scalars = active_scalars.clone()
    inactive_scalars[:, 0] = 20 / (N_STAGES - 1)
    with torch.no_grad():
        active_before, _ = net(planes[:1], active_scalars)
        inactive_before, _ = net(planes[:1], inactive_scalars)
    net.zero_grad(set_to_none=True)
    learned_loss, _ = learned_furnace_close_exploration_loss(
        net, [value[:1] for value in active_before], active_scalars)
    learned_loss.backward()
    torch.optim.SGD([net.option_biases[21]], lr=0.01).step()
    with torch.no_grad():
        active_after, _ = net(planes[:1], active_scalars)
        inactive_after, _ = net(planes[:1], inactive_scalars)
    assert any(not torch.equal(a, b)
               for a, b in zip(active_before, active_after))
    assert all(torch.equal(a, b)
               for a, b in zip(inactive_before, inactive_after))
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        restored = ChainPolicy()
        assert load_policy_state(restored, tmp.name, "cpu") == []
    with torch.no_grad():
        restored_after, _ = restored(planes[:1], active_scalars)
    assert all(torch.equal(a, b)
               for a, b in zip(active_after, restored_after))

    # A zero configured coefficient is exactly invariant under an optimizer
    # step: it cannot modify even the active option parameter.
    zero_net = ChainPolicy()
    zero_net.load_state_dict(net.state_dict())
    zero_before = zero_net.option_biases[21].detach().clone()
    zero_logits, _ = zero_net(planes[:1], active_scalars)
    zero_loss, _ = learned_furnace_close_exploration_loss(
        zero_net, zero_logits, active_scalars)
    (zero_loss * 0.0).backward()
    torch.optim.SGD([zero_net.option_biases[21]], lr=1.0).step()
    assert torch.equal(zero_before, zero_net.option_biases[21])
    assert FURNACE_CLOSE_EXPLORATION_COEF == 0.01
    assert FURNACE_CLOSE_EXPLORATION_ENTROPY_FLOOR == 0.60
    # Annealing is a deterministic aggregate-training-tick schedule. It is
    # action symmetric and has no evaluator/replay forward call site.
    assert furnace_close_exploration_coefficient(0.5, 0, 4_000_000) == 0.5
    assert furnace_close_exploration_coefficient(
        0.5, 2_000_000, 4_000_000) == 0.25
    assert furnace_close_exploration_coefficient(
        0.5, 4_000_000, 4_000_000) == 0.0
    assert furnace_close_exploration_coefficient(
        0.5, 9_000_000, 4_000_000) == 0.0
    assert furnace_close_exploration_coefficient(
        0.5, 9_000_000, 0) == 0.5


def test_diamond_band_nojump_prior_is_public_local_repeatable_and_sample_only():
    torch.manual_seed(110)
    net = ChainPolicy()
    planes = torch.rand(7, NCH, CAM_H, CAM_W)
    # No current-frame semantic diamond except lane 4.
    planes[:, -NPLANES + 10].zero_()
    planes[4, -NPLANES + 10, 12, 12] = 1
    scalars = torch.rand(7, NSCAL)
    scalars[:, 0] = 30 / (N_STAGES - 1)
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[:, BASE_NSCAL - 2] = 8.0 / 64.0
    scalars[:, -1] = 0.0  # public head-clear phase, not routed advance
    scalars[:, -PUBLIC_CONDITION_DIM] = torch.tensor(
        [1., 0., 0., 1., 1., 1., 1.])
    # Public pitch selects the correcting pitch action: up from a steep
    # downward view, neutral near horizontal, down after upward overshoot.
    scalars[:, -2] = torch.tensor([80., 80., 80., 80., 80., 0., -80.]) / 90.
    # Public inventory layouts: lane 0 contains an iron pick, lane 1 contains
    # the wrong item, lane 2 is empty. The held predicate is authoritative,
    # so wrong-item and empty-slot lanes remain exact.
    inv_start = BASE_NSCAL
    scalars[:, inv_start:inv_start + INVENTORY_FEATURE_DIM].zero_()
    scalars[0, inv_start] = 257.0 / 1024.0
    scalars[0, inv_start + 1] = 1.0 / 64.0
    scalars[1, inv_start] = 274.0 / 1024.0
    scalars[1, inv_start + 1] = 1.0 / 64.0
    scalars[3, 0] = 31 / (N_STAGES - 1)  # wrong stage

    condition = public_diamond_band_search_condition(
        planes, scalars,
        torch.round(scalars[:, 0] * (N_STAGES - 1)).long())
    assert condition.tolist() == [True, False, False, False, False, True, True]
    with torch.no_grad():
        before, _ = net(planes, scalars)
    first, requested1 = apply_diamond_band_nojump_probability_prior(
        net, 30, 0.001, DIAMOND_BAND_NOJUMP_RECOVERY_PROB)
    second, requested2 = apply_diamond_band_nojump_probability_prior(
        net, 30, 0.001, DIAMOND_BAND_NOJUMP_RECOVERY_PROB)
    assert first == second == OPTION_PRIOR_MAX_LOGIT_STEP
    assert requested1 > first and requested2 > second
    for pitch_action in range(3):
        pfirst, prequested1 = apply_diamond_band_pitch_probability_prior(
            net, 30, pitch_action, 0.001,
            DIAMOND_BAND_NOJUMP_RECOVERY_PROB)
        psecond, prequested2 = apply_diamond_band_pitch_probability_prior(
            net, 30, pitch_action, 0.001,
            DIAMOND_BAND_NOJUMP_RECOVERY_PROB)
        assert pfirst == psecond == OPTION_PRIOR_MAX_LOGIT_STEP
        assert prequested1 > pfirst and prequested2 > psecond
    assert DIAMOND_BAND_NOJUMP_PROB_FLOOR \
        < DIAMOND_BAND_NOJUMP_RECOVERY_PROB < 1.0
    with torch.no_grad():
        after, _ = net(planes, scalars)

    expected_delta = 2 * OPTION_PRIOR_MAX_LOGIT_STEP
    for head in range(len(HEADS)):
        # Wrong item, empty inventory, wrong stage, and visible diamond are
        # bit-exact across every head.
        assert torch.equal(after[head][1:5], before[head][1:5])
        for lane in (0, 5, 6):
            pitch_target = {0: 0, 5: 1, 6: 2}[lane]
            for action in range(HEADS[head]):
                change = after[head][lane, action] - before[head][lane, action]
                changed = ((head == 3 and action == 0)
                           or (head == 1 and action == pitch_target))
                if changed:
                    assert torch.isclose(change, torch.tensor(expected_delta))
                else:
                    assert float(change) == 0.0
        assert torch.all(torch.softmax(after[head], dim=1) > 0)

    # No actor parameter or Adam moment exists for the buffer correction, and
    # an already sampled ABI row remains authoritative and bit-exact.
    params_before = [p.detach().clone() for p in net.parameters()]
    sampled = torch.tensor([[2, 0, 2, 1, 0, 1, 13, 1, 9, 2, 27, 8]])
    rows = acts_to_rows(sampled, torch.device("cpu")).clone()
    apply_diamond_band_nojump_probability_prior(
        net, 30, 0.001, DIAMOND_BAND_NOJUMP_RECOVERY_PROB)
    assert torch.equal(rows, acts_to_rows(sampled, torch.device("cpu")))
    for before_param, after_param in zip(params_before, net.parameters()):
        assert torch.equal(before_param, after_param)

    # Evaluator, replay, and video load the same ChainPolicy forward state.
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        loaded = ChainPolicy()
        assert load_policy_state(loaded, tmp.name, "cpu") == []
    with torch.no_grad():
        expected, _ = net(planes, scalars)
        actual, _ = loaded(planes, scalars)
    for expected_head, actual_head in zip(expected, actual):
        assert torch.equal(expected_head, actual_head)


def test_coal_descent_prior_is_public_bounded_shared_and_sample_only():
    torch.manual_seed(223)
    net = ChainPolicy()
    planes = torch.rand(8, NCH, CAM_H, CAM_W)
    planes[:, -NPLANES + 2].zero_()
    planes[3, -NPLANES + 2, 10, 10] = 1.0
    scalars = torch.rand(8, NSCAL)
    scalars[:, 0] = 15 / (N_STAGES - 1)
    scalars[:, BASE_NSCAL - 2] = 60.0 / 64.0
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[:, -2] = torch.tensor(
        [0., 0., 0., 0., 0., 0., 50., 80.]) / 90.0
    scalars[1, 0] = 14 / (N_STAGES - 1)  # wrong stage
    scalars[2, -PUBLIC_CONDITION_DIM] = 0.0  # wrong/not-held tool
    scalars[4, BASE_NSCAL - 2] = 20.0 / 64.0  # already below threshold
    scalars[5, PUBLIC_CONTAINER_INDEX] = 1.0  # GUI open
    option = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    condition = public_coal_descent_condition(
        planes, scalars, option)
    assert condition.tolist() == [True, False, False, False, False, False,
                                  True, True]
    assert public_coal_descent_pitch_targets(scalars).tolist() == \
        [2, 2, 2, 2, 2, 2, 1, 0]

    gains = net.coal_descent_prior.detach().clone()
    with torch.no_grad():
        net.coal_descent_prior.zero_()
        before, _ = net(planes, scalars)
        net.coal_descent_prior.copy_(gains)
        after, _ = net(planes, scalars)
    for head in range(len(HEADS)):
        assert torch.equal(after[head][1:6], before[head][1:6])
        for lane, pitch_target in ((0, 2), (6, 1), (7, 0)):
            for action in range(HEADS[head]):
                changed = any(
                    routed_head == head
                    and action == (pitch_target if head == 1 else target)
                    for routed_head, target in COAL_DESCENT_HEAD_ACTIONS)
                delta = after[head][lane, action] - before[head][lane, action]
                assert torch.isclose(
                    delta, torch.tensor(COAL_DESCENT_INITIAL_GAIN)
                    if changed else torch.tensor(0.0))
        assert torch.all(torch.softmax(after[head], dim=1) > 0)

    sampled = torch.tensor([[2, 0, 2, 1, 0, 1, 13, 1, 9, 2, 27, 8, 1]])
    sampled_row = acts_to_rows(sampled, torch.device("cpu")).clone()
    with torch.no_grad():
        net(planes[:1], scalars[:1])
    assert torch.equal(sampled_row,
                       acts_to_rows(sampled, torch.device("cpu")))

    # Evaluator/replay/video instantiate this same policy and checkpoint
    # buffer, so conditioned logits must round-trip exactly.
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        loaded = ChainPolicy()
        assert load_policy_state(loaded, tmp.name, "cpu") == []
    with torch.no_grad():
        actual, _ = loaded(planes, scalars)
    for expected_head, actual_head in zip(after, actual):
        assert torch.equal(expected_head, actual_head)


def test_coal_visible_center_prior_is_public_routed_and_sample_only():
    torch.manual_seed(227)
    net = ChainPolicy()
    planes = torch.rand(8, NCH, CAM_H, CAM_W)
    planes[:, -NPLANES + 2].zero_()
    # left, right, above, below, centered, wrong stage, wrong-held, absent.
    points = ((CY, 8), (CY, 54), (4, CX), (31, CX),
              (CY, CX), (CY, 8), (CY, 54))
    for lane, (y, x) in enumerate(points):
        planes[lane, -NPLANES + 2, y, x] = 1.0
    scalars = torch.rand(8, NSCAL)
    scalars[:, 0] = 16 / (N_STAGES - 1)
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[5, 0] = 17 / (N_STAGES - 1)
    scalars[6, -PUBLIC_CONDITION_DIM] = 0.0
    stages = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    targets, watched = public_coal_center_targets(
        planes, scalars, stages)
    assert watched.tolist() == [True, True, True, True,
                                False, False, False, False]
    assert targets[:4].tolist() == [
        [0, 1, CAMERA_SCALE_FINE_ACTION],
        [2, 1, CAMERA_SCALE_FINE_ACTION],
        [1, 0, CAMERA_SCALE_FINE_ACTION],
        [1, 2, CAMERA_SCALE_FINE_ACTION],
    ]

    gains = net.coal_visible_center_prior.detach().clone()
    with torch.no_grad():
        net.coal_visible_center_prior.zero_()
        before, _ = net(planes, scalars)
        net.coal_visible_center_prior.copy_(gains)
        after, _ = net(planes, scalars)
    for head in range(len(HEADS)):
        # Centered, wrong-stage, wrong-held, and absent rows are bit-exact.
        assert torch.equal(after[head][4:], before[head][4:])
        for lane in range(4):
            for action in range(HEADS[head]):
                changed = False
                if head in COAL_VISIBLE_CENTER_HEADS:
                    column = COAL_VISIBLE_CENTER_HEADS.index(head)
                    changed = action == targets[lane, column]
                delta = after[head][lane, action] - before[head][lane, action]
                assert torch.isclose(
                    delta, torch.tensor(COAL_VISIBLE_CENTER_INITIAL_GAIN)
                    if changed else torch.tensor(0.0))
            assert torch.all(torch.softmax(after[head][lane], dim=0) > 0)

    sampled = torch.tensor([[2, 0, 2, 1, 0, 1, 13, 1, 9, 2, 27, 8, 2]])
    row_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    with torch.no_grad():
        net(planes[:1], scalars[:1])
    assert torch.equal(row_before,
                       acts_to_rows(sampled, torch.device("cpu")))

    # Trainer, evaluator, replay, and video share the checkpointed forward.
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        loaded = ChainPolicy()
        assert load_policy_state(loaded, tmp.name, "cpu") == []
    with torch.no_grad():
        actual, _ = loaded(planes, scalars)
    for expected_head, actual_head in zip(after, actual):
        assert torch.equal(expected_head, actual_head)


def test_coal_center_closed_loop_repair_and_telemetry_are_mask_exact():
    torch.manual_seed(228)
    net = ChainPolicy()
    planes = torch.zeros(8, NCH, CAM_H, CAM_W)
    points = ((CY, 8), (CY, 54), (4, CX), (31, CX),
              (CY, CX), (CY, 8), (CY, 54))
    for lane, (y, x) in enumerate(points):
        planes[lane, -NPLANES + 2, y, x] = 1.0
    scalars = torch.rand(8, NSCAL)
    scalars[:, 0] = 16 / (N_STAGES - 1)
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[5, 0] = 17 / (N_STAGES - 1)
    scalars[6, -PUBLIC_CONDITION_DIM] = 0.0
    stages = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    targets, watched = public_coal_center_targets(planes, scalars, stages)
    assert watched.tolist() == [True, True, True, True,
                                False, False, False, False]

    with torch.no_grad():
        net.coal_visible_center_prior.zero_()
        base, _ = net(planes, scalars)
    params_before = {
        name: value.detach().clone()
        for name, value in net.named_parameters()
    }

    # Deferred-sync telemetry uses the same public watched mask for every
    # numerator and denominator, including after lane eligibility changes.
    probability_sum = torch.zeros(
        len(COAL_VISIBLE_CENTER_HEADS), N_STAGES)
    count_sum = torch.zeros_like(probability_sum)
    accumulate_coal_center_probabilities(
        probability_sum, count_sum, base, planes, scalars, stages)
    assert torch.equal(count_sum[:, 16], torch.full((3,), 4.0))
    assert torch.all(probability_sum[:, 16] >= 0.0)
    assert torch.all(probability_sum[:, 16] <= count_sum[:, 16])
    planes_changed = planes.clone()
    planes_changed[3, -NPLANES + 2].zero_()
    with torch.no_grad():
        changed_logits, _ = net(planes_changed, scalars)
    accumulate_coal_center_probabilities(
        probability_sum, count_sum, changed_logits, planes_changed,
        scalars, stages)
    assert torch.equal(count_sum[:, 16], torch.full((3,), 7.0))
    reported = probability_sum[:, 16] / count_sum[:, 16]
    assert torch.all((reported >= 0.0) & (reported <= 1.0))

    # Each head is corrected in bounded increments and can be repaired again
    # after a later option-local re-collapse.
    for head_index, head in enumerate(COAL_VISIBLE_CENTER_HEADS):
        target = int(targets[0, head_index])
        for _ in range(8):
            with torch.no_grad():
                logits, _ = net(planes, scalars)
                observed = float(torch.softmax(logits[head][0], dim=0)[
                    target])
            if observed >= COAL_VISIBLE_CENTER_PROB_FLOOR:
                break
            delta, requested = apply_coal_center_probability_prior(
                net, 16, head, observed,
                COAL_VISIBLE_CENTER_RECOVERY_PROB)
            assert 0.0 < delta <= OPTION_PRIOR_MAX_LOGIT_STEP
            assert requested >= delta
        with torch.no_grad():
            repaired, _ = net(planes, scalars)
        assert float(torch.softmax(repaired[head][0], dim=0)[target]) >= \
            COAL_VISIBLE_CENTER_PROB_FLOOR

    with torch.no_grad():
        repaired, _ = net(planes, scalars)
    for head in range(len(HEADS)):
        assert torch.equal(repaired[head][4:], base[head][4:])
        assert torch.all(torch.softmax(repaired[head], dim=1) > 0)
    for name, value in net.named_parameters():
        assert torch.equal(value, params_before[name])

    with torch.no_grad():
        net.coal_visible_center_prior[16].zero_()
    for head_index, head in enumerate(COAL_VISIBLE_CENTER_HEADS):
        target = int(targets[0, head_index])
        for _ in range(8):
            with torch.no_grad():
                logits, _ = net(planes, scalars)
                observed = float(torch.softmax(logits[head][0], dim=0)[
                    target])
            if observed >= COAL_VISIBLE_CENTER_PROB_FLOOR:
                break
            apply_coal_center_probability_prior(
                net, 16, head, observed,
                COAL_VISIBLE_CENTER_RECOVERY_PROB)
        with torch.no_grad():
            rerun, _ = net(planes, scalars)
        assert float(torch.softmax(rerun[head][0], dim=0)[target]) >= \
            COAL_VISIBLE_CENTER_PROB_FLOOR

    sampled = torch.tensor([[2, 0, 2, 1, 0, 1, 13, 1, 9, 2, 27, 8, 1]])
    sampled_row = acts_to_rows(sampled, torch.device("cpu")).clone()
    with torch.no_grad():
        net(planes[:1], scalars[:1])
    assert torch.equal(sampled_row,
                       acts_to_rows(sampled, torch.device("cpu")))

    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        loaded = ChainPolicy()
        assert load_policy_state(loaded, tmp.name, "cpu") == []
    with torch.no_grad():
        expected, _ = net(planes, scalars)
        actual, _ = loaded(planes, scalars)
    for expected_head, actual_head in zip(expected, actual):
        assert torch.equal(expected_head, actual_head)


def test_iron_visible_center_is_public_bounded_repeatable_and_shared():
    torch.manual_seed(229)
    net = ChainPolicy()
    planes = torch.zeros(9, NCH, CAM_H, CAM_W)
    # left, right, above, below, centered, wrong stage, wrong-held, absent,
    # and GUI-open. Only the first four public rows need camera routing.
    points = {0: (CY, 8), 1: (CY, 54), 2: (4, CX), 3: (31, CX),
              4: (CY, CX), 5: (CY, 8), 6: (CY, 54), 8: (CY, 8)}
    for lane, (y, x) in points.items():
        planes[lane, -NPLANES + 9, y, x] = 1.0
    scalars = torch.rand(9, NSCAL)
    scalars[:, 0] = 23 / (N_STAGES - 1)
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[5, 0] = 21 / (N_STAGES - 1)
    scalars[6, -PUBLIC_CONDITION_DIM] = 0.0
    scalars[8, PUBLIC_CONTAINER_INDEX] = 1.0
    stages = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    targets, watched = public_iron_center_targets(planes, scalars, stages)
    assert watched.tolist() == [True, True, True, True, False, False,
                                False, False, False]
    assert targets[:4].tolist() == [
        [0, 1, CAMERA_SCALE_FINE_ACTION],
        [2, 1, CAMERA_SCALE_FINE_ACTION],
        [1, 0, CAMERA_SCALE_FINE_ACTION],
        [1, 2, CAMERA_SCALE_FINE_ACTION],
    ]

    with torch.no_grad():
        gains = net.iron_visible_center_prior.detach().clone()
        net.iron_visible_center_prior.zero_()
        base, _ = net(planes, scalars)
        net.iron_visible_center_prior.copy_(gains)
        routed, _ = net(planes, scalars)
    for head in range(len(HEADS)):
        assert torch.equal(routed[head][4:], base[head][4:])
        for lane in range(4):
            for action in range(HEADS[head]):
                changed = (head in IRON_VISIBLE_CENTER_HEADS
                           and action == targets[
                               lane, IRON_VISIBLE_CENTER_HEADS.index(head)])
                expected = (IRON_VISIBLE_CENTER_INITIAL_GAIN
                            if changed else 0.0)
                assert torch.isclose(
                    routed[head][lane, action] - base[head][lane, action],
                    torch.tensor(expected))
            assert torch.all(torch.softmax(routed[head][lane], dim=0) > 0)

    # Deferred-sync telemetry accumulates probabilities and denominators
    # under the identical lane mask, including after eligibility changes.
    sums = torch.zeros(len(IRON_VISIBLE_CENTER_HEADS), N_STAGES)
    counts = torch.zeros_like(sums)
    accumulate_iron_center_probabilities(
        sums, counts, routed, planes, scalars, stages)
    assert torch.equal(counts[:, 23], torch.full((3,), 4.0))
    assert torch.all((sums[:, 23] >= 0) & (sums[:, 23] <= counts[:, 23]))
    changed_planes = planes.clone()
    changed_planes[3, -NPLANES + 9].zero_()
    with torch.no_grad():
        changed_logits, _ = net(changed_planes, scalars)
    accumulate_iron_center_probabilities(
        sums, counts, changed_logits, changed_planes, scalars, stages)
    assert torch.equal(counts[:, 23], torch.full((3,), 7.0))
    means = sums[:, 23] / counts[:, 23]
    assert torch.all((means >= 0) & (means <= 1))

    params_before = {name: value.detach().clone()
                     for name, value in net.named_parameters()}
    with torch.no_grad():
        net.iron_visible_center_prior[23].zero_()
    for _collapse in range(2):
        for head_index, head in enumerate(IRON_VISIBLE_CENTER_HEADS):
            target = int(targets[0, head_index])
            for _ in range(8):
                with torch.no_grad():
                    logits, _ = net(planes, scalars)
                    observed = float(torch.softmax(logits[head][0], dim=0)[
                        target])
                if observed >= IRON_VISIBLE_CENTER_PROB_FLOOR:
                    break
                delta, requested = apply_iron_center_probability_prior(
                    net, 23, head, observed,
                    IRON_VISIBLE_CENTER_RECOVERY_PROB)
                assert 0 < delta <= OPTION_PRIOR_MAX_LOGIT_STEP
                assert requested >= delta
            with torch.no_grad():
                repaired, _ = net(planes, scalars)
            assert float(torch.softmax(repaired[head][0], dim=0)[target]) \
                >= IRON_VISIBLE_CENTER_PROB_FLOOR
        if _collapse == 0:
            with torch.no_grad():
                net.iron_visible_center_prior[23].zero_()
    for name, value in net.named_parameters():
        assert torch.equal(value, params_before[name])

    sampled = torch.tensor([[2, 0, 2, 1, 0, 1, 13, 1, 9, 2, 27, 8, 1]])
    sampled_row = acts_to_rows(sampled, torch.device("cpu")).clone()
    with torch.no_grad():
        expected, _ = net(planes, scalars)
    assert torch.equal(sampled_row,
                       acts_to_rows(sampled, torch.device("cpu")))
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        loaded = ChainPolicy()
        assert load_policy_state(loaded, tmp.name, "cpu") == []
    with torch.no_grad():
        actual, _ = loaded(planes, scalars)
    for expected_head, actual_head in zip(expected, actual):
        assert torch.equal(expected_head, actual_head)


def test_coal_visible_approach_is_depth_gated_and_sample_only():
    torch.manual_seed(229)
    net = ChainPolicy()
    planes = torch.zeros(7, NCH, CAM_H, CAM_W)
    planes[:, -NPLANES + 2, CY, CX] = 1.0
    planes[:, -NPLANES + 7, CY, CX] = 64.0 / 255.0
    scalars = torch.rand(7, NSCAL)
    scalars[:, 0] = 16 / (N_STAGES - 1)
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[1, 0] = 17 / (N_STAGES - 1)  # wrong stage
    scalars[2, -PUBLIC_CONDITION_DIM] = 0.0  # pick not held
    planes[3, -NPLANES + 2, CY, CX] = 0.0  # wrong/absent material
    planes[4, -NPLANES + 7, CY, CX] = 10.0 / 255.0  # already in reach
    planes[5, -NPLANES + 7, CY, CX] = 1.0  # no finite target depth
    scalars[6, PUBLIC_CONTAINER_INDEX] = 1.0  # GUI open
    stages = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    assert public_coal_approach_condition(
        planes, scalars, stages).tolist() == [
            True, False, False, False, False, False, False]

    gains = net.coal_visible_approach_prior.detach().clone()
    with torch.no_grad():
        net.coal_visible_approach_prior.zero_()
        before, _ = net(planes, scalars)
        net.coal_visible_approach_prior.copy_(gains)
        after, _ = net(planes, scalars)
    for head in range(len(HEADS)):
        assert torch.equal(after[head][1:], before[head][1:])
        for action in range(HEADS[head]):
            changed = (head == COAL_VISIBLE_APPROACH_HEAD
                       and action == COAL_VISIBLE_APPROACH_ACTION)
            delta = after[head][0, action] - before[head][0, action]
            assert torch.isclose(
                delta, torch.tensor(COAL_VISIBLE_APPROACH_INITIAL_GAIN)
                if changed else torch.tensor(0.0))
        assert torch.all(torch.softmax(after[head], dim=1) > 0)

    sampled = torch.tensor([[2, 0, 0, 1, 1, 0, 0, 0, 4, 0, 0, 0, 1]])
    row_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    with torch.no_grad():
        net(planes[:1], scalars[:1])
    assert torch.equal(row_before,
                       acts_to_rows(sampled, torch.device("cpu")))
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        loaded = ChainPolicy()
        assert load_policy_state(loaded, tmp.name, "cpu") == []
    with torch.no_grad():
        actual, _ = loaded(planes, scalars)
    for expected_head, actual_head in zip(after, actual):
        assert torch.equal(expected_head, actual_head)


def test_coal_approach_closed_loop_repair_is_routed_bounded_and_repeatable():
    torch.manual_seed(230)
    net = ChainPolicy()
    planes = torch.zeros(6, NCH, CAM_H, CAM_W)
    planes[:, -NPLANES + 2, CY, CX] = 1.0
    planes[:, -NPLANES + 7, CY, CX] = 25.0 / 255.0
    scalars = torch.rand(6, NSCAL)
    scalars[:, 0] = 16 / (N_STAGES - 1)
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[1, 0] = 17 / (N_STAGES - 1)       # wrong stage
    scalars[2, -PUBLIC_CONDITION_DIM] = 0.0   # wrong/not-held tool
    planes[3, -NPLANES + 2, CY, CX] = 0.0    # wrong material
    planes[4, -NPLANES + 7, CY, CX] = \
        PUBLIC_ATTACK_REACH_DEPTH / 255.0  # in reach
    scalars[5, PUBLIC_CONTAINER_INDEX] = 1.0  # GUI open

    unrelated_before = {
        name: value.detach().clone()
        for name, value in net.named_parameters()
    }
    with torch.no_grad():
        net.coal_visible_approach_prior.zero_()
        base, _ = net(planes, scalars)
    prior_before = net.coal_visible_approach_prior.detach().clone()

    # Repeated bounded corrections must repair a fresh or repeated collapse.
    for _ in range(8):
        with torch.no_grad():
            logits, _ = net(planes, scalars)
            observed = float(torch.softmax(
                logits[COAL_VISIBLE_APPROACH_HEAD][0], dim=0)[
                    COAL_VISIBLE_APPROACH_ACTION])
        if observed >= COAL_VISIBLE_APPROACH_PROB_FLOOR:
            break
        delta, requested = apply_coal_approach_probability_prior(
            net, 16, observed, COAL_VISIBLE_APPROACH_RECOVERY_PROB)
        assert 0.0 < delta <= OPTION_PRIOR_MAX_LOGIT_STEP
        assert requested >= delta
    with torch.no_grad():
        repaired, _ = net(planes, scalars)
    repaired_prob = float(torch.softmax(
        repaired[COAL_VISIBLE_APPROACH_HEAD][0], dim=0)[
            COAL_VISIBLE_APPROACH_ACTION])
    assert repaired_prob >= COAL_VISIBLE_APPROACH_PROB_FLOOR
    assert net.coal_visible_approach_prior[16] > prior_before[16]
    for head in range(len(HEADS)):
        assert torch.equal(repaired[head][1:], base[head][1:])
        assert torch.all(torch.softmax(repaired[head], dim=1) > 0)
    for name, value in net.named_parameters():
        assert torch.equal(value, unrelated_before[name])

    # Simulate a later re-collapse by clearing only the routed buffer, then
    # prove the same closed-loop correction repairs it again.
    with torch.no_grad():
        net.coal_visible_approach_prior[16].zero_()
        collapsed, _ = net(planes, scalars)
    collapsed_prob = float(torch.softmax(
        collapsed[COAL_VISIBLE_APPROACH_HEAD][0], dim=0)[
            COAL_VISIBLE_APPROACH_ACTION])
    assert collapsed_prob < repaired_prob
    for _ in range(8):
        with torch.no_grad():
            logits, _ = net(planes, scalars)
            observed = float(torch.softmax(
                logits[COAL_VISIBLE_APPROACH_HEAD][0], dim=0)[
                    COAL_VISIBLE_APPROACH_ACTION])
        if observed >= COAL_VISIBLE_APPROACH_PROB_FLOOR:
            break
        apply_coal_approach_probability_prior(
            net, 16, observed, COAL_VISIBLE_APPROACH_RECOVERY_PROB)
    with torch.no_grad():
        rerun, _ = net(planes, scalars)
    assert float(torch.softmax(
        rerun[COAL_VISIBLE_APPROACH_HEAD][0], dim=0)[
            COAL_VISIBLE_APPROACH_ACTION]) >= \
        COAL_VISIBLE_APPROACH_PROB_FLOOR

    sampled = torch.tensor([[2, 0, 0, 1, 1, 0, 0, 0, 4, 0, 0, 0, 1]])
    row_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    with torch.no_grad():
        net(planes[:1], scalars[:1])
    assert torch.equal(row_before,
                       acts_to_rows(sampled, torch.device("cpu")))

    # Evaluator, replay, and video instantiate the same conditioned forward.
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        loaded = ChainPolicy()
        assert load_policy_state(loaded, tmp.name, "cpu") == []
    with torch.no_grad():
        loaded_logits, _ = loaded(planes, scalars)
    for expected_head, actual_head in zip(rerun, loaded_logits):
        assert torch.equal(expected_head, actual_head)


def test_stage30_pick_retention_is_public_complete_and_shared():
    """The stage-wide guard covers held and recoverable wrong-held rows."""
    torch.manual_seed(127)
    net = ChainPolicy()
    planes = torch.rand(8, NCH, CAM_H, CAM_W)
    scalars = torch.zeros(8, NSCAL)
    scalars[:, 0] = 30 / (N_STAGES - 1)
    begin = BASE_NSCAL

    def put(lane, slot, item, count=1):
        scalars[lane, begin + slot * 2] = item / 1024.0
        scalars[lane, begin + slot * 2 + 1] = count / 64.0

    put(0, 2, 257)
    put(0, 3, 257)                 # second policy-crafted iron pick
    scalars[0, -PUBLIC_CONDITION_DIM] = 1.0  # correct held
    put(1, 4, 257)                 # wrong held, pick in hotbar
    put(1, 3, 257)
    put(2, 12, 257)                # wrong held, picks in main inventory
    put(2, 13, 257)
    put(3, 2, 257)
    put(3, 3, 257)
    scalars[3, 0] = 29 / (N_STAGES - 1)     # wrong stage
    # lane 4 has no public iron pick
    put(5, 2, 257)
    # lane 5 has only one pick, so the shared public option must still be 29
    put(6, 2, 257)
    put(6, 3, 257)
    put(6, 5, 264)                 # current diamond means stage 30 is stale
    put(7, 2, 257)
    put(7, 3, 257)
    scalars[7, PUBLIC_CONTAINER_INDEX] = 1.0  # GUI-open reset is ineligible

    stages = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    targets, watched, context = public_stage30_pick_retention_targets(
        scalars, stages)
    assert targets.tolist() == [
        [0, 0, -1], [4, 0, -1], [1, 4, 0], [-1, -1, -1],
        [-1, -1, -1], [-1, -1, -1], [-1, -1, -1], [-1, -1, -1]]
    assert context.tolist() == [0, 1, 1, -1, -1, -1, -1, -1]
    assert torch.equal(watched, targets >= 0)
    # The predicate is independent of target pixels and sampled actions.
    targets_again, watched_again, context_again = \
        public_stage30_pick_retention_targets(scalars.clone(), stages)
    assert torch.equal(targets_again, targets)
    assert torch.equal(watched_again, watched)
    assert torch.equal(context_again, context)

    with torch.no_grad():
        before, _ = net(planes, scalars)
    params_before = [parameter.detach().clone() for parameter in net.parameters()]
    for context_index, heads in ((0, (8, 10)),
                                 (1, EQUIPMENT_REACQUIRE_HEADS)):
        for head in heads:
            first, requested1 = apply_stage30_pick_retention_probability_prior(
                net, context_index, head, 0.001)
            second, requested2 = apply_stage30_pick_retention_probability_prior(
                net, context_index, head, 0.001)
            assert first == second == OPTION_PRIOR_MAX_LOGIT_STEP
            assert requested1 > first and requested2 > second
    with torch.no_grad():
        after, _ = net(planes, scalars)

    expected_delta = 2 * OPTION_PRIOR_MAX_LOGIT_STEP
    expected_actions = {
        0: {8: 0, 10: 0},
        1: {8: 4, 10: 0},
        2: {8: 1, 10: 4, 11: 0},
    }
    for head in range(len(HEADS)):
        # Wrong stage, absent tool, missing spare, stale material, and
        # GUI-open rows remain bit-exact across every head.
        assert torch.equal(after[head][3:], before[head][3:])
        for lane in range(3):
            wanted = expected_actions[lane].get(head)
            for action in range(HEADS[head]):
                change = after[head][lane, action] - before[head][lane, action]
                if action == wanted:
                    assert torch.isclose(change, torch.tensor(expected_delta))
                else:
                    assert float(change) == 0.0
        assert torch.all(torch.softmax(after[head], dim=1) > 0)
    # Persistent buffers, not actor parameters or Adam state, own the repair.
    for old, parameter in zip(params_before, net.parameters()):
        assert torch.equal(old, parameter)

    sampled = torch.tensor([[2, 0, 2, 1, 1, 0, 0, 0, 5, 0, 4, 0]])
    sampled_row = acts_to_rows(sampled, torch.device("cpu")).clone()
    apply_stage30_pick_retention_probability_prior(net, 1, 8, 0.001)
    assert torch.equal(sampled_row,
                       acts_to_rows(sampled, torch.device("cpu")))

    # Mirror the bounded public-reset preflight: use the actual conditioned
    # probability, apply at most eight finite-logit corrections per branch,
    # and rerun the shared policy forward. A later PPO re-collapse can invoke
    # the identical loop again because there is no lifetime reset counter.
    for context_index, heads in ((0, (8, 10)),
                                 (1, EQUIPMENT_REACQUIRE_HEADS)):
        for prior_column, head in enumerate(EQUIPMENT_REACQUIRE_HEADS):
            if head not in heads:
                continue
            for _ in range(8):
                with torch.no_grad():
                    contract_logits, _ = net(planes, scalars)
                mask = watched[:, prior_column] & (context == context_index)
                observed = float(torch.softmax(
                    contract_logits[head], dim=1)[mask].gather(
                        1, targets[mask, prior_column].unsqueeze(1)).mean())
                if observed >= STAGE30_PICK_RETENTION_PROB_FLOOR:
                    break
                apply_stage30_pick_retention_probability_prior(
                    net, context_index, head, observed)
            assert observed >= STAGE30_PICK_RETENTION_PROB_FLOOR
    with torch.no_grad():
        contract_logits, _ = net(planes, scalars)

    # Deferred-sync telemetry uses the identical route mask for numerator and
    # denominator, including lane changes and the destination-only main-slot
    # case, and therefore cannot report a probability outside [0, 1].
    sums = torch.zeros(2, len(EQUIPMENT_REACQUIRE_HEADS))
    counts = torch.zeros_like(sums)
    accumulate_stage30_pick_retention_probabilities(
        sums, counts, contract_logits, scalars, stages)
    assert counts.tolist() == [[1, 1, 0], [2, 2, 1]]
    means = sums[counts > 0] / counts[counts > 0]
    assert torch.all((means >= 0) & (means <= 1))
    assert float(means.min()) >= STAGE30_PICK_RETENTION_PROB_FLOOR
    assert STAGE30_PICK_RETENTION_RECOVERY_PROB == 0.9995

    # Reset has no trainer-only sentinel: removing the public layout disables
    # the check, and restoring the same public observation restores the same
    # route exactly.
    reset_scalars = scalars[:1].clone()
    reset_scalars[:, begin:begin + INVENTORY_FEATURE_DIM].zero_()
    reset_targets, reset_watched, reset_context = \
        public_stage30_pick_retention_targets(reset_scalars, stages[:1])
    assert reset_targets.tolist() == [[-1, -1, -1]]
    assert not bool(reset_watched.any())
    assert reset_context.tolist() == [-1]
    restored_targets, restored_watched, restored_context = \
        public_stage30_pick_retention_targets(scalars[:1], stages[:1])
    assert torch.equal(restored_targets, targets[:1])
    assert torch.equal(restored_watched, watched[:1])
    assert torch.equal(restored_context, context[:1])

    # Trainer, real evaluator, deterministic replay, and video all execute
    # ChainPolicy.forward; checkpoint round-trip keeps conditioned logits exact.
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        loaded = ChainPolicy()
        assert load_policy_state(loaded, tmp.name, "cpu") == []
    with torch.no_grad():
        shared, _ = loaded(planes, scalars)
    # The sampled-row check and bounded preflight add further persistent
    # corrections, so compare the current network, not stale logits.
    with torch.no_grad():
        current, _ = net(planes, scalars)
    for current_head, shared_head in zip(current, shared):
        assert torch.equal(current_head, shared_head)


def test_iron_low_band_bridge_is_public_bounded_shared_and_sample_only():
    torch.manual_seed(149)
    net = ChainPolicy()
    n = 7
    planes = torch.zeros(n, NCH, CAM_H, CAM_W)
    scalars = torch.zeros(n, NSCAL)
    stages = torch.tensor([23, 23, 23, 22, 23, 23, 23])
    scalars[:, 0] = stages.float() / (N_STAGES - 1)
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[:, BASE_NSCAL - 2] = 4.0 / 64.0
    scalars[:, -2] = torch.tensor([30., 0., -30., 0., 0., 0., 0.]) / 90.0
    # Wrong held, visible iron, above-band, GUI-open, and wrong-stage rows.
    scalars[1, -PUBLIC_CONDITION_DIM] = 0.0
    planes[2, -NPLANES + 9, CY, CX] = 1.0
    scalars[4, BASE_NSCAL - 2] = 20.0 / 64.0
    scalars[5, PUBLIC_CONTAINER_INDEX] = 1.0

    watched = public_iron_low_band_search_condition(
        planes, scalars, stages)
    assert watched.tolist() == [True, False, False, False,
                                False, False, True]
    pitch_targets = public_iron_low_band_pitch_targets(scalars)
    assert pitch_targets[:3].tolist() == [0, 1, 2]

    with torch.no_grad():
        before, _ = net(planes, scalars)
    params_before = [p.detach().clone() for p in net.parameters()]
    sampled = torch.tensor([
        [2, 1, 2, 0, 1, 0, 0, 0, 5, 0, 4, 0, 2],
        [0, 2, 1, 1, 0, 1, 3, 1, 7, 1, 12, 6, 0]])
    rows_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    for _ in range(2):
        for action in (0, 1, 2):
            delta, requested = apply_iron_low_band_pitch_probability_prior(
                net, action, 0.001)
            assert delta == OPTION_PRIOR_MAX_LOGIT_STEP
            assert requested > delta
        for head, action in IRON_LOW_BAND_HEAD_ACTIONS:
            delta, requested = apply_iron_low_band_motion_probability_prior(
                net, head, action, 0.001)
            assert delta == OPTION_PRIOR_MAX_LOGIT_STEP
            assert requested > delta
    with torch.no_grad():
        after, _ = net(planes, scalars)

    # Only eligible rows and routed head/action cells change. Every
    # alternative remains finite-support and all policy parameters are exact.
    expected_delta = 2 * OPTION_PRIOR_MAX_LOGIT_STEP
    routed = dict(IRON_LOW_BAND_HEAD_ACTIONS)
    for head in range(len(HEADS)):
        assert torch.equal(after[head][1:6], before[head][1:6])
        for lane in (0, 6):
            wanted = pitch_targets[lane].item() if head == 1 \
                else routed.get(head)
            for action in range(HEADS[head]):
                change = after[head][lane, action] - before[head][lane, action]
                if action == wanted:
                    assert torch.isclose(change, torch.tensor(expected_delta))
                else:
                    assert float(change) == 0.0
            assert torch.all(torch.softmax(after[head][lane], dim=0) > 0)
    for old, parameter in zip(params_before, net.parameters()):
        assert torch.equal(old, parameter)
    assert torch.equal(rows_before,
                       acts_to_rows(sampled, torch.device("cpu")))

    # Deferred-sync telemetry uses the identical eligibility mask for every
    # numerator and denominator and therefore remains bounded under lane
    # changes.
    pitch_sum = torch.zeros(3)
    pitch_count = torch.zeros(3)
    motion_sum = torch.zeros(len(IRON_LOW_BAND_HEAD_ACTIONS))
    motion_count = torch.zeros(len(IRON_LOW_BAND_HEAD_ACTIONS))
    accumulate_iron_low_band_probabilities(
        pitch_sum, pitch_count, motion_sum, motion_count,
        after, planes, scalars, stages)
    assert int(pitch_count.sum()) == int(watched.sum())
    assert torch.all(motion_count == watched.sum())
    pitch_means = pitch_sum[pitch_count > 0] / pitch_count[pitch_count > 0]
    motion_means = motion_sum / motion_count
    assert torch.all((pitch_means >= 0) & (pitch_means <= 1))
    assert torch.all((motion_means >= 0) & (motion_means <= 1))

    # Trainer, evaluator, replay, and video all deserialize this same forward.
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        loaded = ChainPolicy()
        assert load_policy_state(loaded, tmp.name, "cpu") == []
    with torch.no_grad():
        replay, _ = loaded(planes, scalars)
    for expected, actual in zip(after, replay):
        assert torch.equal(expected, actual)


def test_iron5_diversity_turn_is_public_bounded_migrated_and_sample_only():
    assert IRON5_DIVERSITY_TURN_DEGREES == 15.0
    assert np.isfinite(IRON5_DIVERSITY_TURN_GAIN)

    # The turn anchor and completion come only from public reset/current yaw.
    status = np.zeros((1, 23), dtype=np.int32)
    status[0, IX_COBBLE] = 65
    status[0, IX_SPICK] = 1
    status[0, IX_HELD] = 274
    status[0, IX_IRONORE] = 5
    cam = np.ones((1, CAM_H, CAM_W), dtype=np.int16)
    depth = np.full((1, CAM_H, CAM_W), 4, dtype=np.uint8)
    pose = np.asarray([[0.0, 5.0, 0.0, 60.0, 0.0]], np.float32)
    stage = np.asarray([IRON_LOW_BAND_STAGE], dtype=np.int32)
    memory = PublicStaircaseMemory(1)
    memory.reset(np.asarray([0]), np.asarray([0], dtype=np.uint8),
                 status, cam, depth, pose, stage)
    assert memory.features()[0, 0] == 0.0
    saved_phase = memory.export()
    saved_yaw = memory.export_yaw_anchor()
    restored = PublicStaircaseMemory(1)
    restored.reset(np.asarray([0]), saved_phase, status, cam, depth, pose,
                   stage, turn_yaw_anchor=saved_yaw)
    assert np.array_equal(restored.features(), memory.features())
    turned_pose = pose.copy()
    turned_pose[0, 3] += IRON5_DIVERSITY_TURN_DEGREES
    restored.observe(status, cam, depth, turned_pose, stage)
    assert restored.features()[0, 0] == 1.0

    # Eligibility uses only public stage/material/tool/container/Y/camera and
    # the serialized public yaw delta. Wrong material/stage/tool, visible ore,
    # and completed yaw are exact invariants.
    n = 6
    planes = torch.zeros(n, NCH, CAM_H, CAM_W)
    scalars = torch.zeros(n, NSCAL)
    stages = torch.tensor([23, 23, 22, 23, 23, 23])
    scalars[:, 0] = stages.float() / (N_STAGES - 1)
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[:, BASE_NSCAL - 2] = 5.0 / 64.0
    scalars[:, PUBLIC_IRONORE_INDEX] = 5.0 / 15.0
    scalars[:, 6 + IX_COBBLE] = 65.0 / 15.0
    scalars[1, PUBLIC_IRONORE_INDEX] = 4.0 / 15.0
    scalars[3, -PUBLIC_CONDITION_DIM] = 0.0
    planes[4, -NPLANES + 9, CY, CX] = 1.0
    scalars[5, -1] = 1.0
    targets, watched = public_iron5_diversity_turn(
        planes, scalars, stages)
    assert watched.tolist() == [True, False, False, False, False, False]
    assert targets[0].item() == 2  # odd public cobble alternates right

    torch.manual_seed(418)
    net = ChainPolicy()
    with torch.no_grad():
        gain = net.iron5_diversity_turn_prior.detach().clone()
        net.iron5_diversity_turn_prior.zero_()
        base, _ = net(planes, scalars)
        net.iron5_diversity_turn_prior.copy_(gain)
        routed, _ = net(planes, scalars)
    for head in range(len(HEADS)):
        if head != 0:
            assert torch.equal(routed[head], base[head])
            continue
        assert torch.equal(routed[head][1:], base[head][1:])
        delta = routed[head][0] - base[head][0]
        for action in range(HEADS[head]):
            expected = IRON5_DIVERSITY_TURN_GAIN \
                if action == targets[0].item() else 0.0
            assert float(delta[action]) == expected
        assert torch.all(torch.softmax(routed[head][0], dim=0) > 0)

    sampled = torch.tensor([[2, 1, 2, 0, 1, 0, 0, 0,
                             5, 0, 4, 0, 2]])
    sampled_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    assert torch.equal(sampled_before,
                       acts_to_rows(sampled, torch.device("cpu")))

    # Missing-buffer migration installs the same public finite-logit prior.
    legacy = net.state_dict()
    legacy.pop("iron5_diversity_turn_prior")
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(legacy, tmp.name)
        loaded = ChainPolicy()
        migrated = load_policy_state(loaded, tmp.name, "cpu")
    assert "public bounded ore-5 yaw diversity prior" in migrated
    assert torch.equal(loaded.iron5_diversity_turn_prior,
                       net.iron5_diversity_turn_prior)
    with torch.no_grad():
        replay, _ = loaded(planes, scalars)
    for expected, actual in zip(routed, replay):
        assert torch.equal(expected, actual)


def test_furnace_return_excavation_is_public_bounded_and_sample_only():
    torch.manual_seed(230)
    net = ChainPolicy()
    planes = torch.rand(7, NCH, CAM_H, CAM_W)
    scalars = torch.rand(7, NSCAL)
    scalars[:, 0] = FURNACE_RETURN_STAGE / (N_STAGES - 1)
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    held_onehot = 6 + 9 + 10 + 1 + 6
    scalars[:, held_onehot] = 1.0
    workstation = BASE_NSCAL + INVENTORY_FEATURE_DIM
    scalars[:, workstation + 5] = 1.0
    scalars[:, workstation + 8] = 0.5
    scalars[1, 0] = 23 / (N_STAGES - 1)  # wrong stage
    scalars[2, held_onehot] = 0.0
    scalars[2, -PUBLIC_CONDITION_DIM] = 0.0  # wrong held
    scalars[3, PUBLIC_CONTAINER_INDEX] = 1.0  # GUI open
    scalars[4, workstation + 5] = 0.0  # no public furnace memory
    scalars[5, workstation + 8] = -0.5  # furnace below
    scalars[6, workstation + 8] = 0.005  # within quarter-block deadband
    stages = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    watched = public_furnace_return_excavation_condition(scalars, stages)
    assert watched.tolist() == [True, False, False, False,
                                False, False, False]
    phase_scalars = scalars[:1].repeat(3, 1)
    phase_scalars[:, -1] = torch.tensor([0.0, 0.5, 1.0])
    phase_scalars[:, -2] = torch.tensor([-30.0, 5.0, 0.0]) / 90.0
    assert public_furnace_return_action_targets(phase_scalars).tolist() == [
        [1, 1, 0, 1, 0, 0],
        [1, 1, 0, 1, 0, 0],
        [1, 2, 1, 0, 0, 0],
    ]
    # Only a misaligned stage-24 clearance ray is held at the sampled
    # no-attack target. Aligned stage 24 and the identical stage-32 public
    # observation preserve the original attack target exactly.
    turning_scalars = phase_scalars[:1].repeat(3, 1)
    turning_scalars[:, -2] = torch.tensor([78.5, -30.0, 78.5]) / 90.0
    turning_scalars[:, workstation + 1] = 1.0
    turning_scalars[:, workstation + 2] = 0.0
    turning_scalars[:, workstation + 6] = 1.0
    turning_scalars[:, workstation + 7] = 0.0
    turning_scalars[:, workstation + 9] = 1.0 / 64.0
    turning_stages = torch.tensor([
        FURNACE_RETURN_STAGE, FURNACE_RETURN_STAGE,
        DIAMOND_TABLE_RETURN_STAGE])
    turning_targets = public_furnace_return_action_targets(
        turning_scalars, turning_stages)
    assert turning_targets[:, 3].tolist() == [0, 1, 1]

    with torch.no_grad():
        gains = net.furnace_return_excavation_prior.detach().clone()
        net.furnace_return_excavation_prior.zero_()
        base, _ = net(planes, scalars)
        net.furnace_return_excavation_prior.copy_(gains)
        routed, _ = net(planes, scalars)
    for head in range(len(HEADS)):
        assert torch.equal(routed[head][1:], base[head][1:])
        active_targets = public_furnace_return_action_targets(
            scalars, stages)[0]
        for action in range(HEADS[head]):
            changed = any(
                owned_head == head and int(active_targets[index]) == action
                for index, (owned_head, _owned_action) in enumerate(
                    FURNACE_RETURN_HEAD_ACTIONS))
            expected = FURNACE_RETURN_INITIAL_GAIN if changed else 0.0
            assert torch.isclose(
                routed[head][0, action] - base[head][0, action],
                torch.tensor(expected))
        assert torch.all(torch.softmax(routed[head], dim=1) > 0)

    sums = torch.zeros(len(FURNACE_RETURN_HEAD_ACTIONS))
    counts = torch.zeros_like(sums)
    accumulate_furnace_return_probabilities(
        sums, counts, routed, scalars, stages)
    assert torch.equal(counts, torch.ones_like(counts))
    scalars_changed = scalars.clone()
    scalars_changed[0, workstation + 8] = 0.0
    with torch.no_grad():
        changed_logits, _ = net(planes, scalars_changed)
    accumulate_furnace_return_probabilities(
        sums, counts, changed_logits, scalars_changed, stages)
    assert torch.equal(counts, torch.ones_like(counts))
    assert torch.all((sums / counts >= 0) & (sums / counts <= 1))

    params_before = {name: value.detach().clone()
                     for name, value in net.named_parameters()}
    with torch.no_grad():
        net.furnace_return_excavation_prior.zero_()
    for _collapse in range(2):
        for index, (head, action) in enumerate(FURNACE_RETURN_HEAD_ACTIONS):
            sampled_action = int(public_furnace_return_action_targets(
                scalars, stages)[0, index])
            for _ in range(8):
                with torch.no_grad():
                    logits, _ = net(planes, scalars)
                    observed = float(torch.softmax(logits[head][0], dim=0)[
                        sampled_action])
                if observed >= FURNACE_RETURN_PROB_FLOOR:
                    break
                delta, requested = apply_furnace_return_probability_prior(
                    net, head, action, observed,
                    FURNACE_RETURN_RECOVERY_PROB)
                assert 0 < delta <= OPTION_PRIOR_MAX_LOGIT_STEP
                assert requested >= delta
            with torch.no_grad():
                repaired, _ = net(planes, scalars)
            assert float(torch.softmax(repaired[head][0], dim=0)[
                sampled_action]) \
                >= FURNACE_RETURN_PROB_FLOOR
        if _collapse == 0:
            with torch.no_grad():
                net.furnace_return_excavation_prior.zero_()
    for name, value in net.named_parameters():
        assert torch.equal(value, params_before[name])

    sampled = torch.tensor([[2, 0, 2, 1, 0, 1, 13, 1, 9, 2, 27, 8, 1]])
    row = acts_to_rows(sampled, torch.device("cpu")).clone()
    with torch.no_grad():
        expected, _ = net(planes, scalars)
    assert torch.equal(row, acts_to_rows(sampled, torch.device("cpu")))
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        loaded = ChainPolicy()
        assert load_policy_state(loaded, tmp.name, "cpu") == []
    with torch.no_grad():
        actual, _ = loaded(planes, scalars)
    for expected_head, actual_head in zip(expected, actual):
        assert torch.equal(expected_head, actual_head)


def test_stage32_table_return_is_fully_sampled_public_policy_behavior():
    """Stage 32 changes finite logits/history, never the sampled ABI row."""
    torch.manual_seed(232)
    net = ChainPolicy()
    planes = torch.rand(6, NCH, CAM_H, CAM_W)
    scalars = torch.rand(6, NSCAL)
    scalars[:, 0] = DIAMOND_TABLE_RETURN_STAGE / (N_STAGES - 1)
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    workstation = BASE_NSCAL + INVENTORY_FEATURE_DIM
    scalars[:, workstation] = 1.0       # public remembered table valid
    scalars[:, workstation + 1] = 0.5   # public table ahead
    scalars[:, workstation + 2] = 0.5   # and to the right
    scalars[:, workstation + 3] = 0.75  # public table is above
    scalars[1, 0] = 31 / (N_STAGES - 1)  # wrong option
    scalars[2, -PUBLIC_CONDITION_DIM] = 0.0  # required pick not held
    scalars[3, PUBLIC_CONTAINER_INDEX] = 1.0  # GUI open
    scalars[4, workstation] = 0.0       # no public table memory
    scalars[5, workstation + 3] = -0.2  # table is below
    stages = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    watched = public_furnace_return_excavation_condition(scalars, stages)
    assert watched.tolist() == [True, False, False, False, False, False]
    axis_targets, axis_watched = public_table_return_axis_targets(
        scalars, stages)
    assert axis_targets[0].item() == 0
    assert axis_watched.tolist() == [True, False, False, False, False, False]

    with torch.no_grad():
        gains = net.table_return_excavation_prior.detach().clone()
        axis_gains = net.table_return_axis_prior.detach().clone()
        noarc_gains = net.table_return_noarc_prior.detach().clone()
        net.table_return_excavation_prior.zero_()
        net.table_return_axis_prior.zero_()
        net.table_return_noarc_prior.zero_()
        base, _ = net(planes, scalars)
        net.table_return_excavation_prior.copy_(gains)
        net.table_return_axis_prior.copy_(axis_gains)
        net.table_return_noarc_prior.copy_(noarc_gains)
        routed, _ = net(planes, scalars)
    targets = public_furnace_return_action_targets(scalars, stages)[0]
    assert targets[1].item() == 1   # neutral forward during public turn
    assert targets[2].item() == 0   # no jump during public turn
    assert targets[3].item() == 0   # no attack during public turn
    owned = {head: (index, int(targets[index]))
             for index, (head, _action) in enumerate(
                 FURNACE_RETURN_HEAD_ACTIONS)}
    axis_owned = {0: int(axis_targets[0]), 2: 1, 3: 0, 4: 0,
                  CAMERA_SCALE_HEAD: CAMERA_SCALE_COARSE_ACTION}
    for head, logits in enumerate(routed):
        # Every alternative in every categorical head has finite nonzero
        # support. The public controller is a finite additive prior, not a
        # mask or deterministic executor.
        probabilities = torch.softmax(logits, dim=1)
        assert torch.isfinite(probabilities).all()
        assert torch.all(probabilities > 0)
        assert torch.all(probabilities < 1)
        assert torch.equal(routed[head][1:], base[head][1:])
        for action in range(HEADS[head]):
            expected = 0.0
            if head in owned and owned[head][1] == action:
                expected += FURNACE_RETURN_INITIAL_GAIN
            if head == 0 and action == axis_owned[head]:
                expected += TABLE_RETURN_AXIS_GAIN
            elif head in axis_owned and action == axis_owned[head]:
                expected += TABLE_RETURN_NOARC_GAIN
            assert torch.isclose(
                routed[head][0, action] - base[head][0, action],
                torch.tensor(expected))

    # All sixteen categorical heads are sampled. Their decode produces the
    # complete 15-column environment ABI, including strafe/sneak/sprint and
    # explicit inventory source/destination. No controller function accepts
    # an action row, so a later observation/history update cannot alter it.
    distributions = [torch.distributions.Categorical(logits=head)
                     for head in routed]
    sampled = torch.stack([dist.sample() for dist in distributions], dim=1)
    assert sampled.shape == (6, len(HEADS))
    sampled_rows = acts_to_rows(sampled, torch.device("cpu")).clone()
    assert sampled_rows.shape == (6, 15)
    assert torch.isfinite(sampled_rows).all()
    assert torch.equal(reward_actions_from_host_rows(sampled_rows)[:, 13:],
                       sampled[:, 13:])

    axis_probability_sum = torch.zeros(())
    axis_count = torch.zeros(())
    axis_sample_match_sum = torch.zeros(())
    axis_sampled = sampled.clone()
    axis_sampled[0, 0] = axis_targets[0]
    accumulate_table_return_axis_statistics(
        axis_probability_sum, axis_count, axis_sample_match_sum,
        routed, axis_sampled, scalars, stages)
    assert axis_count == 1
    assert 0 <= axis_probability_sum <= axis_count
    assert axis_sample_match_sum == 1

    axis_before = net.table_return_axis_prior.detach().clone()
    furnace_prior_before = \
        net.furnace_return_excavation_prior.detach().clone()
    table_prior_before = net.table_return_excavation_prior.detach().clone()
    noarc_before = net.table_return_noarc_prior.detach().clone()
    parameter_before = {
        name: value.detach().clone() for name, value in net.named_parameters()}
    for _collapse in range(2):
        with torch.no_grad():
            net.table_return_axis_prior[DIAMOND_TABLE_RETURN_STAGE] = -12.0
        for _ in range(8):
            with torch.no_grad():
                collapsed, _ = net(planes[:1], scalars[:1])
            observed = float(torch.softmax(
                collapsed[0][0], dim=0)[int(axis_targets[0])])
            if observed >= FURNACE_RETURN_PROB_FLOOR:
                break
            delta, requested = apply_table_return_axis_probability_prior(
                net, observed, FURNACE_RETURN_RECOVERY_PROB)
            assert 0 < delta <= OPTION_PRIOR_MAX_LOGIT_STEP
            assert requested >= delta
        with torch.no_grad():
            repaired_axis, _ = net(planes[:1], scalars[:1])
        assert float(torch.softmax(
            repaired_axis[0][0], dim=0)[int(axis_targets[0])]) \
            >= FURNACE_RETURN_PROB_FLOOR
        assert torch.equal(net.furnace_return_excavation_prior,
                           furnace_prior_before)
        assert torch.equal(net.table_return_excavation_prior,
                           table_prior_before)
        assert torch.equal(net.table_return_noarc_prior, noarc_before)
        axis_unchanged = torch.ones_like(
            net.table_return_axis_prior, dtype=torch.bool)
        axis_unchanged[DIAMOND_TABLE_RETURN_STAGE] = False
        assert torch.equal(net.table_return_axis_prior[axis_unchanged],
                           axis_before[axis_unchanged])
    for name, value in net.named_parameters():
        assert torch.equal(value, parameter_before[name])
    assert torch.equal(sampled_rows,
                       acts_to_rows(sampled, torch.device("cpu")))

    status = np.zeros((1, 23), dtype=np.int32)
    status[0, IX_COBBLE] = 200
    status[0, IX_TABLE] = 1
    status[0, IX_IPICK] = 2
    status[0, IX_DIAMOND] = 3
    status[0, IX_HELD] = 257
    cam = np.zeros((1, CAM_H, CAM_W), dtype=np.int16)
    depth = np.zeros((1, CAM_H, CAM_W), dtype=np.uint8)
    cam[0, CY, CX] = 1
    depth[0, CY, CX] = 4
    pose = np.zeros((1, 5), dtype=np.float32)
    pose[0, 1] = 11.0
    pose[0, 4] = -30.0
    stage = np.asarray([DIAMOND_TABLE_RETURN_STAGE], dtype=np.int32)
    memory = PublicStaircaseMemory(1)
    memory.reset(np.asarray([0]), np.asarray([0]), status, cam, depth,
                 pose, stage)
    assert memory.export().tolist() == [0]
    assert not memory.observe(status, cam, depth, pose, stage).any()
    status[0, IX_DIG] = 3
    assert not memory.observe(status, cam, depth, pose, stage).any()
    status[0, IX_DIG] = 0
    status[0, IX_COBBLE] += 1
    depth[0, CY, CX] = 8
    assert memory.observe(status, cam, depth, pose, stage).tolist() == [True]
    assert memory.export().tolist() == [1]
    status[0, IX_DIG] = 3
    depth[0, CY, CX] = 4
    assert not memory.observe(status, cam, depth, pose, stage).any()
    status[0, IX_DIG] = 0
    status[0, IX_COBBLE] += 1
    depth[0, CY, CX] = 8
    assert memory.observe(status, cam, depth, pose, stage).tolist() == [True]
    assert memory.export().tolist() == [2]
    pose[0, 0] += STAIRCASE_ADVANCE_DISTANCE
    assert not memory.observe(status, cam, depth, pose, stage).any()
    assert memory.export().tolist() == [2]
    pose[0, 1] += 0.5
    assert memory.observe(status, cam, depth, pose, stage).tolist() == [True]
    assert memory.export().tolist() == [0]
    assert torch.equal(sampled_rows,
                       acts_to_rows(sampled, torch.device("cpu")))

    # Two picks gate stage-30 entry and restart anchors, but they are not a
    # permanent online navigation requirement. This reproduces the hier378
    # transition where the first pick broke after three diamonds: public
    # history must remain at stage 32 and the same shared memory controller
    # must still certify a dig completion with one usable held iron pick.
    one_pick_status = status.copy()
    one_pick_status[0, IX_IPICK] = 1
    historical_best = one_pick_status.copy()
    historical_best[0, IX_IPICK] = 2
    assert advance_curriculum_stage_numpy(
        np.asarray([32]), historical_best, np.asarray([3]),
        one_pick_status).tolist() == [32]
    one_pick_depth = depth.copy()
    one_pick_depth[0, CY, CX] = 4
    one_pick_memory = PublicStaircaseMemory(1)
    one_pick_memory.reset(
        np.asarray([0]), np.asarray([0]), one_pick_status, cam,
        one_pick_depth,
        pose, stage)
    assert not one_pick_memory.observe(
        one_pick_status, cam, one_pick_depth, pose, stage).any()
    one_pick_status[0, IX_DIG] = FURNACE_PUBLIC_BREAK_MIN_DIG
    assert not one_pick_memory.observe(
        one_pick_status, cam, one_pick_depth, pose, stage).any()
    one_pick_status[0, IX_DIG] = 0
    one_pick_depth[0, CY, CX] = 8
    assert one_pick_memory.observe(
        one_pick_status, cam, one_pick_depth, pose, stage).tolist() == [True]
    assert one_pick_memory.export().tolist() == [1]
    assert torch.equal(sampled_rows,
                       acts_to_rows(sampled, torch.device("cpu")))

    # The conditioned forward used by trainer, Blaze evaluator, real-magma
    # evaluator, replay generation, and video generation consumes the public
    # one-pick layout without disabling the stage-32 navigation prior. It
    # changes future finite logits only.
    one_pick_scalars = scalars[:1].clone()
    one_pick_scalars[:, BASE_NSCAL:BASE_NSCAL + INVENTORY_FEATURE_DIM] = 0
    one_pick_scalars[0, BASE_NSCAL] = 257 / 1024.0
    one_pick_scalars[0, BASE_NSCAL + 1] = 1 / 64.0
    one_stage = torch.as_tensor([DIAMOND_TABLE_RETURN_STAGE])
    assert public_furnace_return_excavation_condition(
        one_pick_scalars, one_stage).tolist() == [True]
    sampled_one = sampled[:1].clone()
    sampled_one_row = acts_to_rows(
        sampled_one, torch.device("cpu")).clone()
    one_pick_logits, _ = net(planes[:1], one_pick_scalars)
    for logits in one_pick_logits:
        probabilities = torch.softmax(logits, dim=1)
        assert torch.isfinite(probabilities).all()
        assert torch.all(probabilities > 0)
        assert torch.all(probabilities < 1)
    assert torch.equal(
        sampled_one_row, acts_to_rows(sampled_one, torch.device("cpu")))

    # Deferred-sync telemetry and the closed-loop repair retain the public
    # option identity. A stage-32 collapse must update only the stage-32
    # table-return buffer, never the stage-24 furnace-return buffer or any
    # unrelated head/row. Repeated collapses remain bounded and sampling is
    # still authoritative.
    separated_sums = torch.zeros(
        len(WORKSTATION_RETURN_STAGES), len(FURNACE_RETURN_HEAD_ACTIONS))
    separated_counts = torch.zeros_like(separated_sums)
    accumulate_furnace_return_probabilities(
        separated_sums, separated_counts, one_pick_logits,
        one_pick_scalars, one_stage)
    assert torch.equal(separated_counts[0],
                       torch.zeros_like(separated_counts[0]))
    assert torch.equal(separated_counts[1],
                       torch.ones_like(separated_counts[1]))
    assert torch.all((separated_sums[1] / separated_counts[1] >= 0)
                     & (separated_sums[1] / separated_counts[1] <= 1))
    sampled_targets = public_furnace_return_action_targets(
        one_pick_scalars, one_stage)
    sampled_for_match = torch.zeros((1, len(HEADS)), dtype=torch.int64)
    for index, (head, _action) in enumerate(FURNACE_RETURN_HEAD_ACTIONS):
        sampled_for_match[:, head] = sampled_targets[:, index]
    sampled_match_sum = torch.zeros_like(separated_sums)
    sampled_match_count = torch.zeros_like(separated_sums)
    accumulate_furnace_return_sample_matches(
        sampled_match_sum, sampled_match_count, sampled_for_match,
        one_pick_scalars, one_stage)
    assert torch.equal(sampled_match_count, separated_counts)
    assert torch.equal(sampled_match_sum[1], sampled_match_count[1])
    mismatched = sampled_for_match.clone()
    first_head = FURNACE_RETURN_HEAD_ACTIONS[0][0]
    mismatched[:, first_head] = (
        mismatched[:, first_head] + 1) % HEADS[first_head]
    mismatch_sum = torch.zeros_like(separated_sums)
    mismatch_count = torch.zeros_like(separated_sums)
    accumulate_furnace_return_sample_matches(
        mismatch_sum, mismatch_count, mismatched,
        one_pick_scalars, one_stage)
    assert mismatch_sum[1, 0] == 0
    assert torch.equal(mismatch_sum[1, 1:], mismatch_count[1, 1:])
    furnace_before = net.furnace_return_excavation_prior.detach().clone()
    table_before = net.table_return_excavation_prior.detach().clone()
    parameters_before = {
        name: value.detach().clone() for name, value in net.named_parameters()}
    repair_head, repair_action = FURNACE_RETURN_HEAD_ACTIONS[0]
    target_action = int(public_furnace_return_action_targets(
        one_pick_scalars, one_stage)[0, 0])
    for _collapse in range(2):
        with torch.no_grad():
            net.table_return_excavation_prior[
                DIAMOND_TABLE_RETURN_STAGE, 0] = -8.0
            collapsed_logits, _ = net(planes[:1], one_pick_scalars)
        observed = float(torch.softmax(
            collapsed_logits[repair_head][0], dim=0)[target_action])
        delta, requested = apply_workstation_return_probability_prior(
            net, DIAMOND_TABLE_RETURN_STAGE, repair_head, repair_action,
            observed, FURNACE_RETURN_RECOVERY_PROB)
        assert 0 < delta <= OPTION_PRIOR_MAX_LOGIT_STEP
        assert requested >= delta
        assert torch.equal(net.furnace_return_excavation_prior,
                           furnace_before)
        unchanged = torch.ones_like(
            net.table_return_excavation_prior, dtype=torch.bool)
        unchanged[DIAMOND_TABLE_RETURN_STAGE, 0] = False
        assert torch.equal(
            net.table_return_excavation_prior[unchanged],
            table_before[unchanged])
    for name, value in net.named_parameters():
        assert torch.equal(value, parameters_before[name])
    assert torch.equal(
        sampled_one_row, acts_to_rows(sampled_one, torch.device("cpu")))

    # A lower diagonal block can finish outside pickup reach. Stage 32 uses
    # the same public proof as stage 24: high dig progress must reset and the
    # center ray must become farther/open. No cobble increment, first frame,
    # repeated frame, wrong option, or wrong-held state can manufacture it.
    public_break = PublicStaircaseMemory(3)
    public_status = np.repeat(status, 3, axis=0)
    public_status[:, IX_COBBLE] = 300
    public_status[:, IX_DIG] = 0
    public_status[2, IX_HELD] = 274
    public_cam = np.repeat(cam, 3, axis=0)
    public_depth = np.full((3, CAM_H, CAM_W), 4, dtype=np.uint8)
    public_pose = np.repeat(pose, 3, axis=0)
    public_pose[:, 0] = 0.0
    public_stage = np.asarray(
        [DIAMOND_TABLE_RETURN_STAGE, 31, DIAMOND_TABLE_RETURN_STAGE],
        dtype=np.int32)
    public_break.reset(np.arange(3), np.zeros(3, dtype=np.uint8),
                       public_status, public_cam, public_depth, public_pose,
                       public_stage)
    assert public_break.export().tolist() == [0, 0, 0]
    assert not public_break.observe(
        public_status, public_cam, public_depth, public_pose,
        public_stage).any()
    public_status[:, IX_DIG] = FURNACE_PUBLIC_BREAK_MIN_DIG
    assert not public_break.observe(
        public_status, public_cam, public_depth, public_pose,
        public_stage).any()
    public_status[:, IX_DIG] = 0
    public_depth[:, CY, CX] = 8
    transitioned = public_break.observe(
        public_status, public_cam, public_depth, public_pose, public_stage)
    assert transitioned.tolist() == [True, False, False]
    assert public_break.export().tolist() == [1, 0, 0]
    assert not public_break.observe(
        public_status, public_cam, public_depth, public_pose,
        public_stage).any()
    assert np.all(public_status[:, IX_COBBLE] == 300)
    assert torch.equal(sampled_rows,
                       acts_to_rows(sampled, torch.device("cpu")))

    # Public depth is distance*4: encoded 19 is reachable, 20 is not.  The
    # stage-32 phase memory must arm on positive dig at the former threshold
    # without consulting an action row or world block coordinate.
    reach_memory = PublicStaircaseMemory(2)
    reach_status = np.repeat(public_status[:1], 2, axis=0)
    reach_status[:, IX_HELD] = 257
    reach_status[:, IX_IPICK] = 2
    reach_status[:, IX_DIAMOND] = 3
    reach_status[:, IX_DIG] = 0
    reach_cam = np.repeat(public_cam[:1], 2, axis=0)
    reach_depth = np.repeat(public_depth[:1], 2, axis=0)
    reach_depth[:, CY, CX] = np.asarray([19, 20], dtype=np.uint8)
    reach_pose = np.repeat(public_pose[:1], 2, axis=0)
    reach_stage = np.full(2, DIAMOND_TABLE_RETURN_STAGE, dtype=np.int32)
    reach_memory.reset(np.arange(2), np.zeros(2, dtype=np.uint8),
                       reach_status, reach_cam, reach_depth, reach_pose,
                       reach_stage)
    reach_status[:, IX_DIG] = 1
    assert not reach_memory.observe(
        reach_status, reach_cam, reach_depth, reach_pose, reach_stage).any()
    assert reach_memory.armed.tolist() == [True, False]
    assert torch.equal(sampled_rows,
                       acts_to_rows(sampled, torch.device("cpu")))

    # The newly represented raw fields have a strong but finite neutral
    # migration prior. Alternatives remain supported and are true samples.
    with torch.no_grad():
        for prior_column, (head, neutral) in enumerate(
                RAW_NEUTRAL_HEAD_ACTIONS):
            assert torch.equal(
                net.raw_neutral_action_prior[:, prior_column],
                torch.full((N_STAGES,), RAW_NEUTRAL_INITIAL_GAIN))
            probabilities = torch.softmax(routed[head][0], dim=0)
            assert 0 < float(probabilities[neutral]) < 1
            assert torch.all(probabilities > 0)

    # The progressive reservoir accepts only strict public Y/phase highs with
    # retained current materials, a held useful iron pick, and table-above
    # memory. Replaying the same progress code or exhausting the public
    # durability budget cannot replace the durable slot.
    reservoir_status = np.repeat(status, 7, axis=0)
    reservoir_stage = np.full(
        7, DIAMOND_TABLE_RETURN_STAGE, dtype=np.int32)
    reservoir_y = np.full(7, 20.2, dtype=np.float32)
    reservoir_phase = np.asarray([0, 1, 1, 1, 1, 1, 1], dtype=np.uint8)
    reservoir_stable = np.asarray([3, 0, 0, 0, 0, 0, 0], dtype=np.uint8)
    reservoir_captured = np.asarray([59, 60, 61, 60, 60, 60, 60])
    reservoir_features = np.zeros(
        (7, WORKSTATION_FEATURE_DIM), dtype=np.float32)
    reservoir_features[:, 3] = 0.5
    reservoir_homing = np.zeros((7, 8), dtype=np.float32)
    reservoir_homing[:, 0] = 1.0
    reservoir_homing[:, 2] = 10.0
    reservoir_inventory = np.zeros((7, 36, 3), dtype=np.int32)
    reservoir_inventory[:, 0] = np.asarray([257, 1, 100])
    reservoir_inventory[:, 1] = np.asarray([257, 1, 100])
    reservoir_status[3, IX_HELD] = 274
    reservoir_status[4, IX_DIAMOND] = 2
    reservoir_inventory[5, 0, 2] = 230
    reservoir_inventory[5, 1, 2] = 230
    reservoir_features[6, 3] = -0.5
    eligible = diamond_table_return_capture_mask(
        reservoir_status, reservoir_stage, reservoir_y, reservoir_phase,
        reservoir_stable, reservoir_captured, reservoir_features,
        reservoir_homing, reservoir_inventory)
    assert eligible.tolist() == [True, True, False, False,
                                 False, False, False]
    one_pick_restart = reservoir_status[:1].copy()
    one_pick_restart[0, IX_IPICK] = 1
    one_pick_inventory = reservoir_inventory[:1].copy()
    one_pick_inventory[0, 1] = 0
    assert not diamond_table_return_capture_mask(
        one_pick_restart, reservoir_stage[:1], reservoir_y[:1],
        reservoir_phase[:1], reservoir_stable[:1],
        reservoir_captured[:1], reservoir_features[:1],
        reservoir_homing[:1], one_pick_inventory).any()
    no_portable_table = reservoir_status[:1].copy()
    no_portable_table[0, IX_TABLE] = 0
    assert not diamond_table_return_capture_mask(
        no_portable_table, reservoir_stage[:1], reservoir_y[:1],
        reservoir_phase[:1], reservoir_stable[:1],
        reservoir_captured[:1], reservoir_features[:1],
        reservoir_homing[:1], reservoir_inventory[:1]).any()
    # The reset observation cannot replay the current integer-height code.
    assert not diamond_table_return_capture_mask(
        reservoir_status[:1], reservoir_stage[:1], reservoir_y[:1],
        reservoir_phase[:1], np.asarray([0], dtype=np.uint8),
        np.asarray([60]), reservoir_features[:1],
        reservoir_homing[:1], reservoir_inventory[:1],
        np.asarray([False])).any()
    # A strict new public integer-height high is durable even if the policy's
    # next sampled dig starts before three stationary observations accrue.
    assert diamond_table_return_capture_mask(
        reservoir_status[:1], reservoir_stage[:1], reservoir_y[:1],
        reservoir_phase[:1], np.asarray([0], dtype=np.uint8),
        reservoir_captured[:1], reservoir_features[:1],
        reservoir_homing[:1], reservoir_inventory[:1],
        np.asarray([False])).tolist() == [True]
    assert diamond_table_return_capture_mask(
        reservoir_status[:1], reservoir_stage[:1], reservoir_y[:1],
        reservoir_phase[:1], np.asarray([0], dtype=np.uint8),
        reservoir_captured[:1], reservoir_features[:1],
        reservoir_homing[:1], reservoir_inventory[:1],
        np.asarray([True])).tolist() == [True]
    reservoir_status[0, IX_DIG] = 1
    assert not diamond_table_return_capture_mask(
        reservoir_status[:1], reservoir_stage[:1], reservoir_y[:1],
        reservoir_phase[:1], reservoir_stable[:1],
        reservoir_captured[:1], reservoir_features[:1],
        reservoir_homing[:1], reservoir_inventory[:1]).any()
    snap_path, meta_path = diamond_table_return_bundle_paths(
        "/tmp/public-stage32", 2, 20, 1)
    assert snap_path.endswith("seed2_stage32_height20_phase1.bsnp")
    assert meta_path.endswith("seed2_stage32_height20_phase1.json")


def test_stage24_furnace_horizontal_route_is_public_local_and_sample_only():
    """The Y=58 route uses only the remembered public furnace vector."""
    torch.manual_seed(242)
    net = ChainPolicy()
    n = 9
    planes = torch.zeros(n, NCH, CAM_H, CAM_W)
    scalars = torch.zeros(n, NSCAL)
    stages = torch.tensor([24, 24, 23, 24, 24, 24, 24, 24, 32])
    scalars[:, 0] = stages.float() / (N_STAGES - 1)
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[:, 6 + IX_TABLE] = 1.0 / 15.0
    scalars[:, PUBLIC_IRONORE_INDEX] = 6.0 / 15.0
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[:, -1] = 1.0  # public staircase phase two
    scalars[:, -2] = 0.0  # level public pitch
    workstation = BASE_NSCAL + INVENTORY_FEATURE_DIM
    scalars[:, workstation + 5] = 1.0   # remembered furnace valid
    scalars[:, workstation + 6] = 0.5   # furnace is ahead
    scalars[:, workstation + 9] = 0.5   # and far enough horizontally
    scalars[0, workstation + 7] = 0.5   # first lane must turn right
    scalars[2, 0] = 23.0 / (N_STAGES - 1)  # wrong option
    scalars[3, 6 + IX_TABLE] = 0.0          # retained table lost
    scalars[4, PUBLIC_IRONORE_INDEX] = 5.0 / 15.0  # current ore lost
    scalars[5, -PUBLIC_CONDITION_DIM] = 0.0  # required pick not held
    scalars[6, workstation + 8] = 0.2       # furnace remains above
    # A waypoint still a fraction of a block above is not horizontal travel,
    # even when its x/z offset is large. The old 1.6-block threshold caused
    # the sampled policy to walk down from a certified support ascent.
    scalars[7, workstation + 8] = 0.5 / 32.0
    scalars[7, workstation + 9] = 0.5
    # A real stage-32 table-ascent row proves the new option-local route does
    # not perturb the later controller.
    scalars[8, workstation + 5] = 0.0
    scalars[8, workstation] = 1.0
    scalars[8, workstation + 1] = 0.5
    scalars[8, workstation + 2] = 0.5
    scalars[8, workstation + 3] = 0.5
    planes[:2, -NPLANES + 6, CY, CX] = 1.0
    planes[:2, -NPLANES + 7, CY, CX] = 4.0 / 255.0
    option = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()

    watched = public_furnace_horizontal_return_condition(scalars, option)
    assert watched.tolist() == [True, True, False, False, False,
                                False, False, False, False]
    axis_targets, axis_watched = public_furnace_horizontal_axis_targets(
        scalars, option)
    assert axis_watched.tolist() == watched.tolist()
    assert axis_targets[:2].tolist() == [0, 1]
    action_targets, action_watched = \
        public_furnace_horizontal_action_targets(planes, scalars, option)
    assert action_watched.tolist() == watched.tolist()
    assert action_targets[0].tolist() == [1, 1, 0, 0, 0, 0]
    assert action_targets[1].tolist() == [1, 2, 0, 1, 0, 0]
    breadcrumb_targets, breadcrumb_watched = \
        public_furnace_breadcrumb_axis_targets(scalars, option)
    assert breadcrumb_watched.tolist() == [False, False, False, False,
                                           False, False, True, True, False]

    with torch.no_grad():
        axis_prior = net.furnace_horizontal_axis_prior.detach().clone()
        action_prior = net.furnace_horizontal_action_prior.detach().clone()
        net.furnace_horizontal_axis_prior.zero_()
        net.furnace_horizontal_action_prior.zero_()
        baseline, _ = net(planes, scalars)
        net.furnace_horizontal_axis_prior.copy_(axis_prior)
        net.furnace_horizontal_action_prior.copy_(action_prior)
        routed, _ = net(planes, scalars)
    target_by_head = {
        head: (index, int(action_targets[0, index]))
        for index, (head, _action) in enumerate(FURNACE_RETURN_HEAD_ACTIONS)}
    for head in range(len(HEADS)):
        probabilities = torch.softmax(routed[head], dim=1)
        assert torch.isfinite(probabilities).all()
        assert torch.all(probabilities > 0)
        # Rows 6/7 are deliberately in the existing breadcrumb-axis path,
        # which shares the axis-prior buffer under test. They are not in the
        # horizontal-action path asserted below.
        for row in (2, 3, 4, 5, 8):
            assert torch.equal(routed[head][row], baseline[head][row])
        for action in range(HEADS[head]):
            expected = 0.0
            if head == 0 and action == int(axis_targets[0]):
                expected += FURNACE_HORIZONTAL_AXIS_GAIN
            if head in target_by_head and action == target_by_head[head][1]:
                expected += FURNACE_HORIZONTAL_ACTION_GAIN
            if (head == CAMERA_SCALE_HEAD
                    and action == CAMERA_SCALE_FINE_ACTION):
                expected += FURNACE_HORIZONTAL_ACTION_GAIN
            assert torch.isclose(
                routed[head][0, action] - baseline[head][0, action],
                torch.tensor(expected), atol=2e-6, rtol=0.0)

    sampled = torch.tensor([[2, 0, 2, 1, 1, 1, 13, 1, 9, 2, 27, 8, 1]])
    sampled_row = acts_to_rows(sampled, torch.device("cpu")).clone()
    public_furnace_horizontal_action_targets(planes, scalars, option)
    assert torch.equal(sampled_row,
                       acts_to_rows(sampled, torch.device("cpu")))

    # Checkpoint migration adds only the two option-local buffers. With no
    # public furnace memory, the legacy zero-memory logits remain exact.
    legacy_state = copy.deepcopy(net.state_dict())
    del legacy_state["furnace_horizontal_axis_prior"]
    del legacy_state["furnace_horizontal_action_prior"]
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(legacy_state, tmp.name)
        loaded = ChainPolicy()
        migrated = load_policy_state(loaded, tmp.name, "cpu")
    assert "public stage24 furnace-horizontal yaw prior" in migrated
    assert "public stage24 furnace-horizontal action prior" in migrated
    assert loaded.furnace_horizontal_axis_prior[24] == \
        FURNACE_HORIZONTAL_AXIS_GAIN
    assert torch.all(loaded.furnace_horizontal_action_prior[24]
                     == FURNACE_HORIZONTAL_ACTION_GAIN)
    zero_memory = scalars[2:3].clone()
    zero_memory[:, workstation:workstation + WORKSTATION_FEATURE_DIM] = 0.0
    reference = ChainPolicy()
    reference.load_state_dict(legacy_state, strict=False)
    with torch.no_grad():
        expected, _ = reference(planes[2:3], zero_memory)
        actual, _ = loaded(planes[2:3], zero_memory)
    for expected_head, actual_head in zip(expected, actual):
        assert torch.equal(expected_head, actual_head)


def test_diamond_band_motion_prior_is_public_head_local_and_sample_only():
    torch.manual_seed(114)
    net = ChainPolicy()
    planes = torch.rand(5, NCH, CAM_H, CAM_W)
    planes[:, -NPLANES + 10].zero_()
    planes[4, -NPLANES + 10, CY, CX] = 1
    scalars = torch.rand(5, NSCAL)
    scalars[:, 0] = 30 / (N_STAGES - 1)
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[:, BASE_NSCAL - 2] = 8.0 / 64.0
    scalars[:, -4] = 0.0
    scalars[:, -3] = 1.0  # public cardinal yaw, ordinary tunnel routing
    scalars[:, -1] = 0.0
    scalars[:, -PUBLIC_CONDITION_DIM] = torch.tensor([1., 0., 0., 1., 1.])
    scalars[:, BASE_NSCAL:BASE_NSCAL + INVENTORY_FEATURE_DIM].zero_()
    # Wrong public item and empty public layout are both inactive because the
    # status-derived correct-held predicate is authoritative.
    scalars[1, BASE_NSCAL] = 274.0 / 1024.0
    scalars[1, BASE_NSCAL + 1] = 1.0 / 64.0
    scalars[3, 0] = 31 / (N_STAGES - 1)
    with torch.no_grad():
        before, _ = net(planes, scalars)
    params_before = [parameter.detach().clone() for parameter in net.parameters()]
    for head, action in DIAMOND_BAND_MOTION_HEAD_ACTIONS:
        first, requested1 = apply_diamond_band_motion_probability_prior(
            net, 30, head, action, 0.001,
            DIAMOND_BAND_NOJUMP_RECOVERY_PROB)
        second, requested2 = apply_diamond_band_motion_probability_prior(
            net, 30, head, action, 0.001,
            DIAMOND_BAND_NOJUMP_RECOVERY_PROB)
        assert first == second == OPTION_PRIOR_MAX_LOGIT_STEP
        assert requested1 > first and requested2 > second
    with torch.no_grad():
        after, _ = net(planes, scalars)
    expected_delta = 2 * OPTION_PRIOR_MAX_LOGIT_STEP
    owned = dict(DIAMOND_BAND_MOTION_HEAD_ACTIONS)
    for head in range(len(HEADS)):
        assert torch.equal(after[head][1:], before[head][1:])
        for action in range(HEADS[head]):
            change = after[head][0, action] - before[head][0, action]
            if owned.get(head) == action:
                assert torch.isclose(change, torch.tensor(expected_delta))
            else:
                assert float(change) == 0.0
        assert torch.all(torch.softmax(after[head], dim=1) > 0)
    for old, parameter in zip(params_before, net.parameters()):
        assert torch.equal(old, parameter)

    sampled = torch.tensor([[1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 5]])
    row_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    apply_diamond_band_motion_probability_prior(
        net, 30, 2, 2, 0.001, DIAMOND_BAND_NOJUMP_RECOVERY_PROB)
    assert torch.equal(row_before,
                       acts_to_rows(sampled, torch.device("cpu")))

    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        loaded = ChainPolicy()
        assert load_policy_state(loaded, tmp.name, "cpu") == []
    with torch.no_grad():
        expected, _ = net(planes, scalars)
        actual, _ = loaded(planes, scalars)
    for expected_head, actual_head in zip(expected, actual):
        assert torch.equal(expected_head, actual_head)


def test_diamond_stage30_search_prior_covers_descent_with_public_pitch():
    torch.manual_seed(120)
    net = ChainPolicy()
    planes = torch.rand(7, NCH, CAM_H, CAM_W)
    planes[:, -NPLANES + 10].zero_()
    planes[5, -NPLANES + 10, CY, CX] = 1
    scalars = torch.rand(7, NSCAL)
    scalars[:, 0] = 30 / (N_STAGES - 1)
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[:, BASE_NSCAL - 2] = torch.tensor(
        [20., 20., 8., 1., 20., 20., 20.]) / 64.
    scalars[:, -4] = 0.0
    scalars[:, -3] = 1.0
    scalars[:, -2] = torch.tensor([0., 70., 0., 0., 0., 0., 0.]) / 90.
    scalars[:, -PUBLIC_CONDITION_DIM] = torch.tensor(
        [1., 1., 1., 1., 0., 1., 1.])
    scalars[:, -1] = 0.0
    scalars[6, 0] = 31 / (N_STAGES - 1)

    stages = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    search = public_diamond_stage30_search_condition(
        planes, scalars, stages)
    assert search.tolist() == [True, True, True, False, False, False, False]
    band = public_diamond_band_search_condition(planes, scalars, stages)
    assert band.tolist() == [False, False, True, False, False, False, False]

    with torch.no_grad():
        before, _ = net(planes, scalars)
    for pitch_action in range(3):
        apply_diamond_band_pitch_probability_prior(
            net, 30, pitch_action, 0.001,
            DIAMOND_BAND_NOJUMP_RECOVERY_PROB)
    apply_diamond_band_nojump_probability_prior(
        net, 30, 0.001, DIAMOND_BAND_NOJUMP_RECOVERY_PROB)
    for head, action in DIAMOND_BAND_MOTION_HEAD_ACTIONS:
        apply_diamond_band_motion_probability_prior(
            net, 30, head, action, 0.001,
            DIAMOND_BAND_NOJUMP_RECOVERY_PROB)
    with torch.no_grad():
        after, _ = net(planes, scalars)

    # During descent the public pitch target is down until 60 degrees, then
    # neutral. Inside the diamond band the original near-horizontal target
    # remains active. The remaining public conditions are bit-exact.
    expected_pitch = {0: 2, 1: 1, 2: 1}
    owned_motion = dict(DIAMOND_BAND_MOTION_HEAD_ACTIONS)
    for lane in range(7):
        for head in range(len(HEADS)):
            for action in range(HEADS[head]):
                changed = ((lane in expected_pitch
                            and head == 1
                            and action == expected_pitch[lane])
                           or (lane in expected_pitch
                               and head == 3 and action == 0)
                           or (lane in expected_pitch
                               and owned_motion.get(head) == action))
                delta = after[head][lane, action] - before[head][lane, action]
                if changed:
                    assert delta > 0
                else:
                    assert float(delta) == 0.0
            assert torch.all(torch.softmax(after[head][lane], dim=0) > 0)

    # In the ordinary Y<=12 search band, public pitch must stay within the
    # fine-action tolerance of level. The previous +/-20 degree dead zone
    # sent a 15-block corridor four to five blocks into the floor. Route only
    # future logits; the already sampled environment row remains unchanged.
    level = scalars[:4].clone()
    level[:, BASE_NSCAL - 2] = 12.0 / 64.0
    level[:, -2] = torch.tensor([16.0, 0.0, 30.0, -16.0]) / 90.0
    level[:, -1] = torch.tensor([0.0, 0.5, 0.5, 1.0])
    level_stage = torch.full((4,), DIAMOND_ENTRY_STAGE, dtype=torch.int64)
    assert public_diamond_search_pitch_targets(
        planes[:4], level, level_stage).tolist() == [0, 2, 1, 2]
    sampled = torch.tensor([[1, 2, 2, 0, 1, 0, 0, 0, 0, 0, 0, 0]])
    sampled_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    public_diamond_search_pitch_targets(planes[:1], level[:1],
                                        level_stage[:1])
    assert torch.equal(sampled_before,
                       acts_to_rows(sampled, torch.device("cpu")))


def test_stage30_high_descent_is_public_phased_shared_and_sample_only():
    status = np.zeros((1, 23), dtype=np.int32)
    status[0, IX_COBBLE] = 20
    status[0, IX_IPICK] = 2
    status[0, IX_HELD] = 257
    stage = np.asarray([DIAMOND_ENTRY_STAGE], dtype=np.int32)
    cam = np.ones((1, CAM_H, CAM_W), dtype=np.int16)
    depth = np.full((1, CAM_H, CAM_W), 4, dtype=np.uint8)
    pose = np.zeros((1, 5), dtype=np.float32)
    pose[0, 1] = 50.0

    # Every legacy high-band multi-ray/turn phase restarts at the single
    # public underfoot-floor break cycle.
    memory = PublicStaircaseMemory(1)
    memory.reset(np.asarray([0]), np.asarray([7], dtype=np.uint8), status,
                 cam, depth, pose, stage)
    assert memory.export().tolist() == [0]
    for saved in (0, 1, 2):
        restored = PublicStaircaseMemory(1)
        restored.reset(np.asarray([0]), np.asarray([saved], dtype=np.uint8),
                       status, cam, depth, pose, stage)
        assert restored.export().tolist() == [0]

    # Each ray requires public positive dig followed by reset and a newly
    # farther public center ray. A delayed pickup or mere progress reset at
    # the same depth cannot advance the phase.
    digging = status.copy()
    digging[0, IX_DIG] = FURNACE_PUBLIC_BREAK_MIN_DIG
    assert not memory.observe(digging, cam, depth, pose, stage).any()
    first_break = status.copy()
    first_break[0, IX_COBBLE] += 1
    assert not memory.observe(first_break, cam, depth, pose, stage).any()
    assert memory.export().tolist() == [0]
    assert not memory.observe(digging, cam, depth, pose, stage).any()
    far_depth = depth.copy()
    far_depth[0, CY, CX] += FURNACE_PUBLIC_BREAK_DEPTH_DELTA
    assert memory.observe(first_break, cam, far_depth, pose, stage).tolist() \
        == [True]
    assert memory.export().tolist() == [0]
    assert not memory.observe(first_break, cam, far_depth, pose, stage).any()
    digging = first_break.copy()
    digging[0, IX_DIG] = FURNACE_PUBLIC_BREAK_MIN_DIG
    assert not memory.observe(digging, cam, depth, pose, stage).any()
    second_break = first_break.copy()
    second_break[0, IX_COBBLE] += 1
    assert memory.observe(second_break, cam, far_depth, pose, stage).tolist() \
        == [True]
    assert memory.export().tolist() == [0]

    # Crossing into the ordinary diamond band also clears a stale legacy
    # phase without a reward-bearing transition or trainer-only lane signal.
    memory.phase[0] = 1
    band_pose = pose.copy()
    band_pose[0, 1] = 12.0
    memory.observe(second_break, cam, depth, band_pose, stage)
    assert memory.export().tolist() == [0]

    n = 10
    status_t = torch.from_numpy(np.repeat(status, n, axis=0))
    history = torch.full((n,), DIAMOND_ENTRY_STAGE, dtype=torch.int64)
    history[5] = DIAMOND_ENTRY_STAGE - 1
    status_t[6, IX_HELD] = 0
    status_t[8, IX_CONTAINER] = 1
    poses = torch.zeros(n, 5)
    poses[:, 1] = 50.0
    poses[:, 4] = torch.tensor([
        STAGE30_DESCENT_HEAD_PITCH,
        STAGE30_DESCENT_FOOT_PITCH,
        15.0, 70.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    poses[7, 1] = 12.0
    phases = torch.tensor([0.0, 0.5, 1.0, 0.0, 0.0,
                           0.0, 0.0, 0.0, 0.0, 0.0])
    inventory = torch.zeros(n, 36, 2, dtype=torch.int16)
    inventory[:, 0, 0] = 257
    inventory[:, 0, 1] = 1
    inventory[:, 1, 0] = 257
    inventory[:, 1, 1] = 1
    scalars = build_scal(
        torch.zeros(n, 6), status_t, poses, torch.zeros(n), history,
        inventory=inventory, staircase_phase=phases)
    planes = torch.zeros(n, NCH, CAM_H, CAM_W)
    planes[:4, -NPLANES + 6, CY, CX] = 1
    planes[:3, -NPLANES + 7, CY, CX] = 4.0 / 255.0
    planes[0, -NPLANES + 7, CY, CX] = STAGE30_VERTICAL_REACH / 255.0
    planes[3, -NPLANES + 7, CY, CX] = 12.0 / 255.0
    planes[9, -NPLANES + 10, CY, CX] = 1
    option = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    targets, watched = public_stage30_descent_action_targets(
        planes, scalars, option)
    assert watched.tolist() == [True, True, True, True, True,
                                False, False, False, False, False]
    assert targets[0].tolist() == [1, 1, 1, 0, 1, 0, 0], targets[0].tolist()
    assert targets[1].tolist() == [1, 1, 1, 0, 1, 0, 0]
    assert targets[2].tolist() == [1, 2, 1, 0, 1, 0, 0]
    assert targets[3].tolist() == [1, 2, 1, 0, 0, 0, 0]
    assert targets[4].tolist() == [1, 2, 1, 0, 0, 0, 0]

    # Trainer, evaluator, and replay all decode the same build_scal feature.
    replicas = [PublicStaircaseMemory(1), PublicStaircaseMemory(1)]
    for replica in replicas:
        replica.reset(np.asarray([0]), np.asarray([1], dtype=np.uint8),
                      status, cam, depth, pose, stage)
    assert np.array_equal(replicas[0].features(), replicas[1].features())
    assert replicas[0].features()[0, 0] == 0.0

    torch.manual_seed(122)
    net = ChainPolicy()
    # Reproduce the measured hier319 failure mode: repeated closed-loop
    # repair had accumulated very large ordinary option-30 pitch/motion and
    # contact priors. The phased route must isolate those conflicting paths,
    # not try to outgrow an unbounded historical logit.
    with torch.no_grad():
        net.diamond_band_motion_prior[DIAMOND_ENTRY_STAGE].fill_(500.0)
        net.diamond_band_pitch_prior[DIAMOND_ENTRY_STAGE].fill_(500.0)
        net.mining_contact_prior[DIAMOND_ENTRY_STAGE].fill_(500.0)
    sampled = torch.tensor([[2, 2, 0, 1, 1, 1, 0, 1, 4, 2, 0, 0, 2]])
    sampled_row = acts_to_rows(sampled, torch.device("cpu")).clone()
    import ppo_chain_cu as trainer_module
    old_gain = trainer_module.STAGE30_DESCENT_GAIN
    trainer_module.STAGE30_DESCENT_GAIN = 0.0
    with torch.no_grad():
        without, _ = net(planes, scalars)
    trainer_module.STAGE30_DESCENT_GAIN = old_gain
    with torch.no_grad():
        with_descent, _ = net(planes, scalars)
    for row in range(n):
        for head in range(len(HEADS)):
            delta = with_descent[head][row] - without[head][row]
            if watched[row] and head in STAGE30_DESCENT_HEADS:
                column = STAGE30_DESCENT_HEADS.index(head)
                expected = torch.zeros_like(delta)
                expected[targets[row, column]] = STAGE30_DESCENT_GAIN
                assert torch.allclose(delta, expected)
            else:
                assert torch.equal(delta, torch.zeros_like(delta))
            if watched[row]:
                assert torch.all(torch.softmax(
                    with_descent[head][row], dim=0) > 0)
    for row in range(5):
        for column, head in enumerate(STAGE30_DESCENT_HEADS):
            probability = torch.softmax(
                with_descent[head][row], dim=0)[targets[row, column]]
            assert probability > 0.999
    assert torch.equal(sampled_row,
                       acts_to_rows(sampled, torch.device("cpu")))


def test_low_diamond_band_pitch_bridge_is_public_head_local_and_sample_only():
    torch.manual_seed(121)
    net = ChainPolicy()
    planes = torch.rand(6, NCH, CAM_H, CAM_W)
    planes[:, -NPLANES + 10].zero_()
    planes[:, -NPLANES + 6].zero_()
    planes[:, -NPLANES + 7].zero_()
    planes[:, -NPLANES + 6, CY - 4, CX] = 1.0
    planes[:, -NPLANES + 7, CY - 4, CX] = 4.0 / 255.0
    planes[:, -NPLANES + 3, CY, CX] = 1.0
    planes[:, -NPLANES + 6, CY, CX] = 1.0
    planes[:, -NPLANES + 7, CY, CX] = 5.0 / 255.0
    planes[1, -NPLANES + 6, CY - 4, CX] = 0.0
    planes[1, -NPLANES + 7, CY - 4, CX] = 0.0
    planes[1, -NPLANES + 6, CY + 4, CX] = 1.0
    planes[1, -NPLANES + 7, CY + 4, CX] = 4.0 / 255.0
    planes[2, -NPLANES + 7, CY - 4, CX] = 10.0 / 255.0
    planes[4, -NPLANES + 10, CY, CX] = 1.0
    scalars = torch.rand(6, NSCAL)
    progress_begin = -PUBLIC_CONDITION_DIM + 1
    scalars[:, progress_begin:
            progress_begin + PUBLIC_SEARCH_PROGRESS_DIM] = 0.0
    scalars[:, 0] = 35 / (N_STAGES - 1)
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[:, BASE_NSCAL - 2] = torch.tensor(
        [4., 4., 8., 4., 4., 4.]) / 64.0
    scalars[:, -2] = torch.tensor(
        [-30., 5., 19., 19., 19., 19.]) / 90.0
    scalars[:, -PUBLIC_CONDITION_DIM] = torch.tensor(
        [1., 1., 1., 1., 1., 0.])
    scalars[:, -1] = torch.tensor([0., .5, 1., 0., 0., 0.])
    scalars[3, 0] = 34 / (N_STAGES - 1)
    high = scalars[:1].clone()
    high[:, BASE_NSCAL - 2] = 13.0 / 64.0
    high[:, -2] = 19.0 / 90.0
    stage = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    assert public_diamond11_staircase_contact(
        planes, scalars, stage).tolist() == [False, True, False, False,
                                             False, False]
    assert public_diamond11_staircase_heading_hold(
        planes, scalars, stage).tolist() == [False, True, False, False,
                                             False, False]
    # The same otherwise-held heading is released once public durability
    # history proves a partial segment has stalled.  This is observation
    # routing only: it enables the learned option adapter and does not choose
    # yaw, a direction, or an environment action.
    partial_stall = scalars[1:2].clone()
    partial_stall[:, progress_begin] = 0.5
    partial_stall[:, progress_begin + 1] = 1.0
    partial_stage = stage[1:2]
    assert public_diamond11_partial_stall_condition(
        partial_stall, partial_stage).tolist() == [True]
    assert not public_diamond11_staircase_heading_hold(
        planes[1:2], partial_stall, partial_stage).any()
    early_stall = partial_stall.clone()
    early_stall[:, progress_begin + 1] = 0.49
    assert not public_diamond11_partial_stall_condition(
        early_stall, partial_stage).any()
    assert public_diamond11_staircase_heading_hold(
        planes[1:2], early_stall, partial_stage).any()
    assert public_diamond11_staircase_advance(
        planes, scalars, stage).tolist() == [False, False, False, False,
                                             False, False]
    with torch.no_grad():
        before, _ = net(planes, scalars)
        high_before, _ = net(planes[:1], high)
    for action in range(3):
        delta, requested = apply_diamond_band_pitch_probability_prior(
            net, 35, action, 0.001,
            DIAMOND_BAND_NOJUMP_RECOVERY_PROB)
        assert delta == OPTION_PRIOR_MAX_LOGIT_STEP
        assert requested > delta
    jump_delta, jump_requested = apply_diamond_band_nojump_probability_prior(
        net, 35, 0.001, DIAMOND_BAND_NOJUMP_RECOVERY_PROB)
    assert jump_delta == OPTION_PRIOR_MAX_LOGIT_STEP
    assert jump_requested > jump_delta
    for _ in range(2):
        yaw_delta, yaw_requested = \
            apply_diamond_band_motion_probability_prior(
                net, 35, 0, 1, 0.001,
                DIAMOND_BAND_NOJUMP_RECOVERY_PROB)
        assert yaw_delta == OPTION_PRIOR_MAX_LOGIT_STEP
        assert yaw_requested > yaw_delta
    with torch.no_grad():
        after, _ = net(planes, scalars)
        high_after, _ = net(planes[:1], high)

    # Stage-35 public Y through 12 follows the grounded strip route: hold a
    # public centered stone heading through a distant corridor and near
    # contact, seek level pitch, and sample no-jump. A non-stone solid releases
    # yaw hold; attack still requires near-depth contact.
    # Wrong stage, visible diamond, and wrong-held rows are bit-exact across
    # every head. The same bounded route is used by jump.
    camera_target, camera_watched = \
        public_diamond11_staircase_camera_targets(planes, scalars, stage)
    assert camera_watched.tolist() == [False, True, False, False,
                                       False, False]
    assert camera_target[:2].tolist() == [0, 2]
    blocked = planes[:1].clone()
    blocked[:, -NPLANES + 3, CY, CX] = 0.0
    assert not public_diamond11_staircase_contact(
        blocked, scalars[:1], stage[:1]).any()
    assert not public_diamond11_staircase_heading_hold(
        blocked, scalars[:1], stage[:1]).any()
    distant = planes[1:2].clone()
    # The protocol is distance*4: depth 12 is legally reachable (three
    # blocks), while a value above 20 is beyond the five-block attack reach.
    reachable_three_blocks = planes[:1].clone()
    reachable_three_blocks[:, -NPLANES + 7, CY, CX] = 12.0 / 255.0
    assert public_diamond11_staircase_contact(
        reachable_three_blocks, scalars[1:2], stage[1:2]).any()
    distant[:, -NPLANES + 7, CY, CX] = \
        (PUBLIC_ATTACK_REACH_DEPTH + 4.0) / 255.0
    assert not public_diamond11_staircase_contact(
        distant, scalars[1:2], stage[1:2]).any()
    assert public_diamond11_staircase_heading_hold(
        distant, scalars[1:2], stage[1:2]).any()
    turn_scalars = scalars[1:2].clone()
    turn_scalars[:, -1] = 1.5
    assert public_diamond11_strip_turn(
        turn_scalars, stage[:1]).tolist() == [True]
    assert not public_diamond11_staircase_contact(
        distant, turn_scalars, stage[:1]).any()
    assert not public_diamond11_staircase_heading_hold(
        distant, turn_scalars, stage[:1]).any()
    expected_pitch = {0: 2, 1: 0, 2: 0}
    for lane in range(6):
        for head in range(len(HEADS)):
            for action in range(HEADS[head]):
                change = after[head][lane, action] - before[head][lane, action]
                expected = 0.0
                if (lane in expected_pitch and head == 1
                        and action == expected_pitch[lane]):
                    expected += OPTION_PRIOR_MAX_LOGIT_STEP
                if lane in expected_pitch and head == 3 and action == 0:
                    expected += OPTION_PRIOR_MAX_LOGIT_STEP
                if lane == 1 and head == 0 and action == 1:
                    expected += 2 * OPTION_PRIOR_MAX_LOGIT_STEP
                assert torch.isclose(change, torch.tensor(expected))
            assert torch.all(torch.softmax(after[head][lane], dim=0) > 0)
    neutral_probability = float(torch.softmax(after[0][1], dim=0)[1])
    assert neutral_probability ** 6 > 0.90

    # Route the same finite learned attack prior to attack while digging and
    # to no-attack during public advance. Every action keeps nonzero support.
    route = ChainPolicy()
    route_scalars = scalars[:2].clone()
    route_scalars[:, -1] = torch.tensor([0.0, 1.0])
    attack_column = DIAMOND_BAND_MOTION_HEAD_ACTIONS.index((4, 1))
    with torch.no_grad():
        route_base, _ = route(planes[:2], route_scalars)
        route.diamond_band_motion_prior[35, attack_column] = 3.0
        route_after, _ = route(planes[:2], route_scalars)
    assert torch.isclose(route_after[4][0, 0] - route_base[4][0, 0],
                         torch.tensor(3.0))
    assert float(route_after[4][0, 1] - route_base[4][0, 1]) == 0.0
    assert torch.isclose(route_after[4][1, 1] - route_base[4][1, 1],
                         torch.tensor(3.0))
    assert float(route_after[4][1, 0] - route_base[4][1, 0]) == 0.0
    assert torch.all(torch.softmax(route_after[4], dim=1) > 0)

    # During the bounded public turn phase the same learned motion prior moves
    # probability from forward to no-move. It never edits an already sampled
    # row, and every forward action retains finite support.
    turn_route = ChainPolicy()
    forward_column = DIAMOND_BAND_MOTION_HEAD_ACTIONS.index((2, 2))
    with torch.no_grad():
        turn_base, _ = turn_route(planes[:1], turn_scalars)
        turn_route.diamond_band_motion_prior[35, forward_column] = 3.0
        turn_after, _ = turn_route(planes[:1], turn_scalars)
    assert torch.isclose(turn_after[2][0, 1] - turn_base[2][0, 1],
                         torch.tensor(3.0))
    assert float(turn_after[2][0, 2] - turn_base[2][0, 2]) == 0.0
    assert torch.all(torch.softmax(turn_after[2][0], dim=0) > 0)

    blocked_route = ChainPolicy()
    with torch.no_grad():
        blocked_base, _ = blocked_route(blocked, scalars[:1])
        blocked_route.diamond_band_motion_prior[35, attack_column] = 3.0
        blocked_after, _ = blocked_route(blocked, scalars[:1])
    assert torch.isclose(
        blocked_after[4][0, 0] - blocked_base[4][0, 0],
        torch.tensor(3.0))
    assert float(blocked_after[4][0, 1] - blocked_base[4][0, 1]) == 0.0
    assert torch.all(torch.softmax(blocked_after[4], dim=1) > 0)

    # The staircase yaw correction is inactive above the public band; the
    # existing symmetric stage-35 exploration logits remain bit-exact there.
    assert torch.equal(high_before[0], high_after[0])

    sampled = torch.tensor([[2, 2, 2, 1, 1, 1, 12, 1, 9, 1, 27, 8]])
    row = acts_to_rows(sampled, torch.device("cpu")).clone()
    apply_diamond_band_pitch_probability_prior(
        net, 35, 0, 0.001, DIAMOND_BAND_NOJUMP_RECOVERY_PROB)
    assert torch.equal(row, acts_to_rows(sampled, torch.device("cpu")))

    # Camera targets cannot drag the route into bedrock or beyond the upper
    # clearance band. Public pitch alone forces the view back into the bounded
    # alternation interval, with every sampled pitch action still supported.
    pitch_guard = scalars[:2].clone()
    pitch_guard[:, -2] = torch.tensor([20., -50.]) / 90.0
    pitch_guard_stage = torch.round(
        pitch_guard[:, 0] * (N_STAGES - 1)).long()
    assert public_diamond_search_pitch_targets(
        planes[:2], pitch_guard, pitch_guard_stage).tolist() == [0, 2]
    assert public_diamond11_staircase_contact(
        planes[:2], pitch_guard, pitch_guard_stage).tolist() == [False, False]
    down_guard = scalars[:1].clone()
    down_guard[:, -2] = 50.0 / 90.0
    assert public_diamond_search_pitch_targets(
        planes[:1], down_guard, stage[:1]).tolist() == [0]

    # Once above the bounded band the existing public descent route resumes.
    high_stage = torch.round(high[:, 0] * (N_STAGES - 1)).long()
    assert public_diamond_search_pitch_targets(
        planes[:1], high, high_stage).tolist() == [2]
    assert public_diamond_search_jump_targets(high).tolist() == [0]
    assert not public_diamond11_staircase_heading_hold(
        planes[:1], high, high_stage).any()


def test_stage24_public_clearance_phase_requires_real_breaks_and_roundtrips():
    status = np.zeros((1, 23), dtype=np.int32)
    status[0, 3] = 70
    status[0, 10] = 274
    status[0, 11] = 0
    status[0, 14] = 6
    cam = np.zeros((1, CAM_H, CAM_W), dtype=np.int16)
    depth = np.zeros((1, CAM_H, CAM_W), dtype=np.uint8)
    cam[0, CY, CX] = 1
    depth[0, CY, CX] = 4
    pose = np.zeros((1, 5), dtype=np.float32)
    pose[0, 4] = -30.0
    stage = np.asarray([FURNACE_RETURN_STAGE], dtype=np.int32)
    memory = PublicStaircaseMemory(1)
    memory.reset(np.asarray([0]), np.asarray([0]), status, cam, depth,
                 pose, stage)
    assert memory.export().tolist() == [0]
    assert not memory.observe(status, cam, depth, pose, stage).any()

    # A block and its pickup may complete within one repeated policy
    # decision, leaving public dig at 0 on both observations. A strict new
    # current-cobblestone high still certifies stage-24 clearance, but never
    # on reset, for another option/tool, or after a drop/return replay.
    same_decision_status = np.repeat(status, 3, axis=0)
    same_decision_cam = np.repeat(cam, 3, axis=0)
    same_decision_depth = np.repeat(depth, 3, axis=0)
    same_decision_pose = np.repeat(pose, 3, axis=0)
    same_decision_stage = np.asarray([24, 23, 24], dtype=np.int32)
    same_decision_status[2, IX_HELD] = 0
    trainer = PublicStaircaseMemory(3)
    evaluator = PublicStaircaseMemory(3)
    for replica in (trainer, evaluator):
        replica.reset(np.arange(3), np.zeros(3, dtype=np.uint8),
                      same_decision_status, same_decision_cam,
                      same_decision_depth, same_decision_pose,
                      same_decision_stage)
        assert replica.export().tolist() == [0, 0, 0]
    same_decision_status[:, IX_COBBLE] += 1
    results = [replica.observe(
        same_decision_status, same_decision_cam, same_decision_depth,
        same_decision_pose, same_decision_stage)
        for replica in (trainer, evaluator)]
    assert results[0].tolist() == [True, False, False]
    assert np.array_equal(results[0], results[1])
    assert trainer.export().tolist() == [1, 0, 0]
    same_decision_status[0, IX_COBBLE] -= 1
    assert not trainer.observe(
        same_decision_status, same_decision_cam, same_decision_depth,
        same_decision_pose, same_decision_stage).any()
    same_decision_status[0, IX_COBBLE] += 1
    assert not trainer.observe(
        same_decision_status, same_decision_cam, same_decision_depth,
        same_decision_pose, same_decision_stage).any()

    # A sampled replacement-pick selection happens after the break is
    # publicly observed. Preserve phase but forbid progress during that
    # wrong-held decision when a legal pick remains in current inventory.
    selecting_status = status.copy()
    selecting_status[0, IX_HELD] = 0
    selecting_status[0, IX_SPICK] = 0
    selecting_status[0, IX_WPICK] = 1
    selecting = PublicStaircaseMemory(1)
    selecting.reset(np.asarray([0]), np.asarray([1], dtype=np.uint8),
                    selecting_status, cam, depth, pose, stage)
    assert selecting.export().tolist() == [1]
    selecting_status[0, IX_COBBLE] += 1
    assert not selecting.observe(
        selecting_status, cam, depth, pose, stage).any()
    assert selecting.export().tolist() == [1]
    selecting_status[0, IX_HELD] = 270
    selecting_status[0, IX_COBBLE] += 1
    assert selecting.observe(
        selecting_status, cam, depth, pose, stage).tolist() == [True]
    assert selecting.export().tolist() == [2]
    no_pick_status = selecting_status.copy()
    no_pick_status[0, IX_HELD] = 0
    no_pick_status[0, IX_WPICK] = 0
    no_pick = PublicStaircaseMemory(1)
    no_pick.reset(np.asarray([0]), np.asarray([1], dtype=np.uint8),
                  no_pick_status, cam, depth, pose, stage)
    no_pick.observe(no_pick_status, cam, depth, pose, stage)
    assert no_pick.export().tolist() == [0]

    # A reachable block may drop beyond pickup range, while the public held
    # tool meta still increments exactly once. That strict damage increment
    # certifies one stage-24 break without consulting the action or world.
    # Reset, unchanged/replayed damage, wrong stage, and wrong held item do
    # not transition. Trainer/evaluator consume the identical inventory ABI.
    tool_status = np.repeat(status, 3, axis=0)
    tool_status[:, IX_WPICK] = 1
    tool_status[:, IX_SPICK] = 0
    tool_status[:, IX_HELD] = 270
    tool_stage = np.asarray([24, 23, 24], dtype=np.int32)
    tool_status[2, IX_HELD] = 0
    tool_inventory = np.zeros((3, 36, 3), dtype=np.int32)
    tool_inventory[:, 0] = [270, 1, 21]
    tool_replicas = [PublicStaircaseMemory(3), PublicStaircaseMemory(3)]
    for replica in tool_replicas:
        replica.reset(
            np.arange(3), np.ones(3, dtype=np.uint8), tool_status,
            np.repeat(cam, 3, axis=0), np.repeat(depth, 3, axis=0),
            np.repeat(pose, 3, axis=0), tool_stage,
            inventory=tool_inventory)
        assert replica.export().tolist() == [1, 0, 1]
    tool_inventory[:, 0, 2] = 22
    tool_results = [replica.observe(
        tool_status, np.repeat(cam, 3, axis=0),
        np.repeat(depth, 3, axis=0), np.repeat(pose, 3, axis=0),
        tool_stage, inventory=tool_inventory)
        for replica in tool_replicas]
    assert tool_results[0].tolist() == [True, False, False]
    assert np.array_equal(tool_results[0], tool_results[1])
    assert tool_replicas[0].export().tolist() == [2, 0, 1]
    assert not tool_replicas[0].observe(
        tool_status, np.repeat(cam, 3, axis=0),
        np.repeat(depth, 3, axis=0), np.repeat(pose, 3, axis=0),
        tool_stage, inventory=tool_inventory).any()

    # A visible dig followed by reset plus a strict public cobble increment
    # certifies head clearance. Repeated/drop-return observations cannot pay.
    status[0, 12] = 3
    assert not memory.observe(status, cam, depth, pose, stage).any()
    status[0, 12] = 0
    status[0, 3] = 71
    assert memory.observe(status, cam, depth, pose, stage).tolist() == [True]
    assert memory.export().tolist() == [1]
    saved_phase = memory.export()
    restored = PublicStaircaseMemory(1)
    restored.reset(np.asarray([0]), saved_phase, status, cam, depth,
                   pose, stage)
    assert restored.export().tolist() == [1]
    assert not restored.observe(status, cam, depth, pose, stage).any()
    status[0, 3] = 70
    assert not restored.observe(status, cam, depth, pose, stage).any()
    status[0, 3] = 71
    assert not restored.observe(status, cam, depth, pose, stage).any()

    # A distant stage-24 block drops cobble outside pickup range. Near-complete
    # public dig reset plus a newly farther public center ray certifies that
    # one break so phase 2 can advance toward the drop. Low progress, an
    # unchanged/quantized ray, wrong stage, and wrong held tool cannot do so.
    n = 5
    distant_status = np.repeat(status, n, axis=0)
    distant_status[:, IX_COBBLE] = 80
    distant_status[:, IX_DIG] = 0
    distant_status[:, IX_HELD] = 274
    distant_cam = np.ones((n, CAM_H, CAM_W), dtype=np.int16)
    distant_depth = np.full((n, CAM_H, CAM_W), 4, dtype=np.uint8)
    distant_pose = np.repeat(pose, n, axis=0)
    distant_pose[:, 4] = STAIRCASE_FOOT_PITCH
    distant_stage = np.asarray([24, 24, 24, 23, 24], dtype=np.int32)
    distant_status[4, IX_HELD] = 270
    replicas = [PublicStaircaseMemory(n), PublicStaircaseMemory(n)]
    for replica in replicas:
        replica.reset(np.arange(n), np.ones(n, dtype=np.uint8),
                      distant_status, distant_cam, distant_depth,
                      distant_pose, distant_stage)
    assert replicas[0].export().tolist() == [1, 1, 1, 0, 0]
    distant_status[:, IX_DIG] = [FURNACE_PUBLIC_BREAK_MIN_DIG,
                                 FURNACE_PUBLIC_BREAK_MIN_DIG - 1,
                                 FURNACE_PUBLIC_BREAK_MIN_DIG,
                                 FURNACE_PUBLIC_BREAK_MIN_DIG,
                                 FURNACE_PUBLIC_BREAK_MIN_DIG]
    for replica in replicas:
        assert not replica.observe(
            distant_status, distant_cam, distant_depth,
            distant_pose, distant_stage).any()
    distant_status[:, IX_DIG] = 0
    distant_depth[0, CY, CX] = int(
        4 + FURNACE_PUBLIC_BREAK_DEPTH_DELTA)
    distant_depth[1, CY, CX] = int(
        4 + FURNACE_PUBLIC_BREAK_DEPTH_DELTA)
    distant_depth[2, CY, CX] = int(
        3 + FURNACE_PUBLIC_BREAK_DEPTH_DELTA)
    results = [replica.observe(
        distant_status, distant_cam, distant_depth,
        distant_pose, distant_stage) for replica in replicas]
    assert results[0].tolist() == [True, False, False, False, False]
    assert np.array_equal(results[0], results[1])
    assert replicas[0].export().tolist() == [2, 1, 1, 0, 0]
    assert np.array_equal(replicas[0].features(), replicas[1].features())
    # Repeated depth and current-cobble drop/return observations cannot replay
    # the one phase transition.
    assert not replicas[0].observe(
        distant_status, distant_cam, distant_depth,
        distant_pose, distant_stage).any()
    distant_status[:, IX_COBBLE] = 79
    assert not replicas[0].observe(
        distant_status, distant_cam, distant_depth,
        distant_pose, distant_stage).any()
    distant_status[:, IX_COBBLE] = 80
    assert not replicas[0].observe(
        distant_status, distant_cam, distant_depth,
        distant_pose, distant_stage).any()

    # The foot ray needs a second genuine current-material high. Stage 24
    # then retains sampled forward+jump until both public forward displacement
    # and a half-block rise prove that the new stair was landed. Horizontal
    # motion or a jump apex alone cannot reopen head clearance.
    pose[0, 4] = 5.0
    # The no-portable-table branch retains the ordinary advance contract.
    # The dedicated pillar test below covers the measured stage-24 support
    # handoff when the complete current material contract is present.
    status[0, IX_TABLE] = 0
    status[0, 12] = 2
    assert not restored.observe(status, cam, depth, pose, stage).any()
    status[0, 12] = 0
    status[0, 3] = 72
    assert restored.observe(status, cam, depth, pose, stage).tolist() == [True]
    assert restored.export().tolist() == [2]
    pose[0, 0] += 0.8
    assert not restored.observe(status, cam, depth, pose, stage).any()
    assert restored.export().tolist() == [2]
    pose[0, 1] += 0.5
    assert restored.observe(status, cam, depth, pose, stage).tolist() == [True]
    assert restored.export().tolist() == [FURNACE_PILLAR_SETTLE_PHASE]
    for _ in range(FURNACE_RETURN_LANDED_STABLE_DECISIONS - 1):
        assert not restored.observe(status, cam, depth, pose, stage).any()
        assert restored.export().tolist() == [FURNACE_PILLAR_SETTLE_PHASE]
    assert restored.observe(status, cam, depth, pose, stage).tolist() == [True]
    assert restored.export().tolist() == [0]
    status[0, IX_TABLE] = 1

    # The later stage-32 table return keeps its established public-rise
    # transition and is bit-exact with no horizontal displacement.
    stage32_status = status.copy()
    stage32_status[0, IX_IPICK] = 1
    stage32_status[0, IX_DIAMOND] = 3
    stage32_status[0, IX_HELD] = 257
    stage32_pose = np.zeros_like(pose)
    stage32 = np.asarray([DIAMOND_TABLE_RETURN_STAGE], dtype=np.int32)
    stage32_memory = PublicStaircaseMemory(1)
    stage32_memory.reset(
        np.asarray([0]), np.asarray([2], dtype=np.uint8),
        stage32_status, cam, depth, stage32_pose, stage32)
    stage32_pose[0, 1] += 0.5
    assert stage32_memory.observe(
        stage32_status, cam, depth, stage32_pose, stage32).tolist() == [True]
    assert stage32_memory.export().tolist() == [0]


def test_stage24_public_pillar_fallback_is_sampled_narrow_and_conserved():
    """A failed public ascent may sample one support block, never place it."""
    status = np.zeros((1, 23), dtype=np.int32)
    status[0, IX_COBBLE] = 64
    status[0, IX_TABLE] = 1
    status[0, IX_SPICK] = 1
    status[0, IX_IRONORE] = 6
    status[0, IX_HELD] = 274
    cam = np.ones((1, CAM_H, CAM_W), dtype=np.int16)
    depth = np.full((1, CAM_H, CAM_W), 4, dtype=np.uint8)
    pose = np.zeros((1, 5), dtype=np.float32)
    pose[0, 1] = 5.0
    stage = np.asarray([FURNACE_RETURN_STAGE], dtype=np.int32)
    memory = PublicStaircaseMemory(1)
    memory.reset(np.asarray([0]), np.asarray([2], dtype=np.uint8),
                 status, cam, depth, pose, stage)

    def certify_public_overhead(clearance, at_pose):
        overhead_pose = at_pose.copy()
        overhead_pose[0, 4] = FURNACE_PILLAR_OVERHEAD_PITCH
        status[0, IX_DIG] = FURNACE_PUBLIC_BREAK_MIN_DIG
        assert not clearance.observe(
            status, cam, depth, overhead_pose, stage).any()
        status[0, IX_DIG] = 0
        depth[0, CY, CX] = int(
            4 + FURNACE_PUBLIC_BREAK_DEPTH_DELTA)
        assert clearance.observe(
            status, cam, depth, overhead_pose, stage).any()
        assert clearance.export().tolist() == [FURNACE_PILLAR_SELECT_PHASE]
        depth[0, CY, CX] = 4
        return overhead_pose

    # With the complete current ore/table/cobblestone contract, a genuine
    # public foot-ray completion enters support clearing before the next
    # unsupported forward/jump. The already sampled breaking decision is not
    # consulted or changed, and removing the table keeps the legacy phase-2
    # route bit-exact.
    direct = PublicStaircaseMemory(1)
    direct.reset(np.asarray([0]), np.asarray([1], dtype=np.uint8),
                 status, cam, depth, pose, stage)
    status[0, IX_DIG] = FURNACE_PUBLIC_BREAK_MIN_DIG
    assert not direct.observe(status, cam, depth, pose, stage).any()
    status[0, IX_DIG] = 0
    status[0, IX_COBBLE] = 65
    assert direct.observe(status, cam, depth, pose, stage).tolist() == [True]
    assert direct.export().tolist() == [FURNACE_PILLAR_OVERHEAD_PHASE]
    without_table = PublicStaircaseMemory(1)
    status[0, IX_COBBLE] = 64
    status[0, IX_TABLE] = 0
    without_table.reset(np.asarray([0]), np.asarray([1], dtype=np.uint8),
                        status, cam, depth, pose, stage)
    status[0, IX_DIG] = FURNACE_PUBLIC_BREAK_MIN_DIG
    without_table.observe(status, cam, depth, pose, stage)
    status[0, IX_DIG] = 0
    status[0, IX_COBBLE] = 65
    assert without_table.observe(
        status, cam, depth, pose, stage).tolist() == [True]
    assert without_table.export().tolist() == [2]
    status[0, IX_COBBLE] = 64
    status[0, IX_TABLE] = 1
    # A jump apex is held in a public settle phase. Sustained height would
    # resume phase 0; an observed fall, rather than trainer timing or hidden
    # collision state, opens the support fallback immediately.
    falling = PublicStaircaseMemory(1)
    falling.reset(np.asarray([0]), np.asarray([2], dtype=np.uint8),
                  status, cam, depth, pose, stage)
    fall_pose = pose.copy()
    fall_pose[0, 0] += STAIRCASE_ADVANCE_DISTANCE
    fall_pose[0, 1] += 0.5
    assert falling.observe(
        status, cam, depth, fall_pose, stage).tolist() == [True]
    assert falling.export().tolist() == [FURNACE_PILLAR_SETTLE_PHASE]
    settle_scalars = build_scal(
        torch.zeros(1, 6), torch.from_numpy(status),
        torch.from_numpy(fall_pose), torch.zeros(1), torch.from_numpy(stage),
        inventory=torch.tensor(
            [[[274, 1, 130], [4, 64, 0], *([[0, 0, 0]] * 28),
              [58, 1, 0], *([[0, 0, 0]] * 5)]], dtype=torch.int16),
        staircase_phase=falling.features())
    settle_option = torch.round(
        settle_scalars[:, 0] * (N_STAGES - 1)).long()
    settle_targets, settle_watched = public_furnace_pillar_action_targets(
        settle_scalars, settle_option)
    assert settle_watched[0].tolist() == \
        [True] * 7 + [False] * 3 + [True, True]
    assert settle_targets[0].tolist() == [1, 1, 1, 0, 0, 0, 0,
                                          -1, -1, -1, 2, 1]
    assert falling.observe(status, cam, depth, pose, stage).tolist() == [True]
    assert falling.export().tolist() == [FURNACE_PILLAR_OVERHEAD_PHASE]
    certify_public_overhead(falling, pose)
    # A complete no-rise/no-displacement advance is the only entry. The first
    # reset observation cannot count toward the bounded timeout.
    for _ in range(STAIRCASE_ADVANCE_DECISIONS - 1):
        assert not memory.observe(status, cam, depth, pose, stage).any()
        assert memory.export().tolist() == [2]
    assert memory.observe(status, cam, depth, pose, stage).any()
    assert memory.export().tolist() == [FURNACE_PILLAR_OVERHEAD_PHASE]
    pose = certify_public_overhead(memory, pose)

    inventory = torch.zeros(1, 36, 3, dtype=torch.int16)
    inventory[0, 0] = torch.tensor([274, 1, 130])
    inventory[0, 1] = torch.tensor([4, 64, 0])
    inventory[0, 30] = torch.tensor([58, 1, 0])
    overhead_scalars = build_scal(
        torch.zeros(1, 6), torch.from_numpy(status),
        torch.from_numpy(pose), torch.zeros(1), torch.from_numpy(stage),
        inventory=inventory,
        staircase_phase=np.asarray(
            [[FURNACE_PILLAR_OVERHEAD_PHASE / 2.0]], dtype=np.float32))
    overhead_option = torch.round(
        overhead_scalars[:, 0] * (N_STAGES - 1)).long()
    overhead_targets, overhead_watched = \
        public_furnace_pillar_action_targets(
            overhead_scalars, overhead_option)
    assert overhead_watched[0].tolist() == [True] * 9 + [False, True, True]
    assert overhead_targets[0].tolist() == [1, 1, 1, 0, 1, 0, 0,
                                            0, 0, -1, 2, 1]
    scalars = build_scal(
        torch.zeros(1, 6), torch.from_numpy(status),
        torch.from_numpy(pose), torch.zeros(1), torch.from_numpy(stage),
        inventory=inventory, staircase_phase=memory.features())
    option = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    targets, watched = public_furnace_pillar_action_targets(scalars, option)
    assert watched[0].tolist() == [True] * 9 + [False, True, True]
    assert targets[0].tolist() == [1, 2, 1, 0, 0, 0, 0, 2, 0, -1, 2, 1]
    # The existing required-pick selector is silent only during select/place;
    # two explicit public reacquire phases restore it afterward.
    _old_targets, old_watched = public_equipment_reacquire_targets(
        scalars, option)
    assert not old_watched.any()

    # Backpack cobblestone routes ordinary sampled source/destination heads.
    main_inventory = inventory.clone()
    main_inventory[0, 1].zero_()
    main_inventory[0, 10] = torch.tensor([4, 64, 0])
    main_scalars = build_scal(
        torch.zeros(1, 6), torch.from_numpy(status),
        torch.from_numpy(pose), torch.zeros(1), torch.from_numpy(stage),
        inventory=main_inventory, staircase_phase=memory.features())
    main_targets, main_watched = public_furnace_pillar_action_targets(
        main_scalars, option)
    assert main_watched.all()
    assert main_targets[0, 7:].tolist() == [2, 2, 1, 2, 1]

    # Only the exact public contract is eligible. Wrong stage, ore budget,
    # retained table, cobblestone reserve, or GUI state is bit-exact.
    variants = np.repeat(status, 5, axis=0)
    variants[0, IX_IRONORE] = 5
    variants[1, IX_TABLE] = 0
    variants[2, IX_COBBLE] = FURNACE_PILLAR_MIN_COBBLE - 1
    variants[3, IX_CONTAINER] = 1
    variant_stage = torch.tensor([24, 24, 24, 24, 23])
    variant_inventory = inventory.repeat(5, 1, 1)
    variant_inventory[2, 1, 1] = FURNACE_PILLAR_MIN_COBBLE - 1
    variant_scalars = build_scal(
        torch.zeros(5, 6), torch.from_numpy(variants),
        torch.from_numpy(np.repeat(pose, 5, axis=0)), torch.zeros(5),
        variant_stage, inventory=variant_inventory,
        staircase_phase=np.full((5, 1),
                                FURNACE_PILLAR_SELECT_PHASE / 2.0,
                                dtype=np.float32))
    variant_option = torch.round(
        variant_scalars[:, 0] * (N_STAGES - 1)).long()
    _variant_targets, variant_watched = \
        public_furnace_pillar_action_targets(
            variant_scalars, variant_option)
    assert not variant_watched.any()

    # Selecting cobblestone is certified only by the next public held-item
    # observation. A bounded orientation phase first restores the public
    # downward pitch after overhead clearance. The four-tick jump decision
    # samples use as well, because deferring it to the next observation was
    # measured to place only after the apex. Orientation prevents the former
    # upward-pitch side placement, and the environment still executes only
    # the ordinary sampled jump/use row.
    status[0, IX_HELD] = 4
    assert memory.observe(status, cam, depth, pose, stage).any()
    assert memory.export().tolist() == [FURNACE_PILLAR_ORIENT_PHASE]
    orient_scalars = build_scal(
        torch.zeros(1, 6), torch.from_numpy(status),
        torch.from_numpy(pose), torch.zeros(1), torch.from_numpy(stage),
        inventory=inventory, staircase_phase=memory.features())
    orient_option = torch.round(
        orient_scalars[:, 0] * (N_STAGES - 1)).long()
    orient_targets, orient_watched = public_furnace_pillar_action_targets(
        orient_scalars, orient_option)
    assert orient_watched[0].tolist() == [True] * 9 + [False, True, True]
    assert orient_targets[0].tolist() == [1, 2, 1, 0, 0, 0, 0, 0, 0,
                                           -1, 2, 1]
    pose[0, 4] = FURNACE_PILLAR_PITCH
    assert memory.observe(status, cam, depth, pose, stage).any()
    assert memory.export().tolist() == [FURNACE_PILLAR_JUMP_PHASE]
    jump_scalars = build_scal(
        torch.zeros(1, 6), torch.from_numpy(status),
        torch.from_numpy(pose), torch.zeros(1), torch.from_numpy(stage),
        inventory=inventory, staircase_phase=memory.features())
    jump_option = torch.round(
        jump_scalars[:, 0] * (N_STAGES - 1)).long()
    jump_targets, jump_watched = public_furnace_pillar_action_targets(
        jump_scalars, jump_option)
    assert jump_watched[0].tolist() == [True] * 9 + [False, True, True]
    assert jump_targets[0].tolist() == [
        1, 1, 1, 1, 0, 1, 0, 0, 0, -1, 2, 1]
    pose[0, 1] += 0.5
    assert memory.observe(status, cam, depth, pose, stage).any()
    assert memory.export().tolist() == [FURNACE_PILLAR_PLACE_PHASE]
    place_scalars = build_scal(
        torch.zeros(1, 6), torch.from_numpy(status),
        torch.from_numpy(pose), torch.zeros(1), torch.from_numpy(stage),
        inventory=inventory, staircase_phase=memory.features())
    place_option = torch.round(
        place_scalars[:, 0] * (N_STAGES - 1)).long()
    place_targets, place_watched = public_furnace_pillar_action_targets(
        place_scalars, place_option)
    assert place_watched[0].tolist() == [True] * 9 + [False, True, True]
    assert place_targets[0].tolist() == [
        1, 1, 1, 1, 0, 1, 0, 0, 0, -1, 2, 1]

    # If the sampled jump/use row already produced a public cobblestone
    # decrement, skip the second placement decision and enter the bounded
    # landing check. This consumes exactly one block and reads no action.
    jump_spent = PublicStaircaseMemory(1)
    jump_status = status.copy()
    jump_status[0, IX_COBBLE] = 64
    jump_pose = pose.copy()
    jump_spent.reset(
        np.asarray([0]),
        np.asarray([FURNACE_PILLAR_JUMP_PHASE], dtype=np.uint8),
        jump_status, cam, depth, jump_pose, stage)
    # Pillar phases intentionally restart at lower clearance after a durable
    # reset, so enter the sampled jump phase through public state for this
    # focused in-flight transition.
    jump_spent.phase[0] = FURNACE_PILLAR_JUMP_PHASE
    jump_spent.initialized[0] = True
    jump_spent.prev_stage[0] = FURNACE_RETURN_STAGE
    jump_spent.advance_y[0] = jump_pose[0, 1]
    jump_spent.prev_cobble[0] = 64
    jump_status[0, IX_COBBLE] = 63
    jump_pose[0, 1] += 0.5
    assert jump_spent.observe(
        jump_status, cam, depth, jump_pose, stage).tolist() == [True]
    assert jump_spent.export().tolist() == [
        FURNACE_PILLAR_POST_SETTLE_PHASE]

    torch.manual_seed(2424)
    net = ChainPolicy()
    planes = torch.zeros(1, NCH, CAM_H, CAM_W)
    sampled = torch.tensor(
        [[2, 0, 2, 0, 1, 0, 3, 1, 4, 0, 7, 5, 2, 0, 1, 1]])
    sampled_row = acts_to_rows(sampled, torch.device("cpu")).clone()
    # Even a repeatedly repaired mining no-op prior is intentionally silent
    # during material selection. This is the measured hier425 failure: the
    # legal hotbar target existed but an accumulated no-op prior made its
    # probability numerically zero. The source no-swap target remains jointly
    # realistic and every alternative retains finite support.
    saved_noop = net.equipment_noop_prior[FURNACE_RETURN_STAGE].clone()
    net.equipment_noop_prior[FURNACE_RETURN_STAGE].fill_(80.0)
    with torch.no_grad():
        suppressed_logits, _ = net(planes, scalars)
    net.equipment_noop_prior[FURNACE_RETURN_STAGE].zero_()
    with torch.no_grad():
        zero_noop_logits, _ = net(planes, scalars)
    for suppressed, expected in zip(suppressed_logits, zero_noop_logits):
        assert torch.equal(suppressed, expected)
    select_hotbar = int(targets[0, 7])
    select_source = int(targets[0, 8])
    select_joint = (
        torch.softmax(suppressed_logits[8][0], dim=0)[select_hotbar]
        * torch.softmax(suppressed_logits[10][0], dim=0)[select_source])
    assert float(select_joint) > 0.99
    for head_logits in suppressed_logits:
        assert torch.all(torch.softmax(head_logits[0], dim=0) > 0)
    # Outside select/place the same public correct-held prior is unchanged.
    status[0, IX_HELD] = 274
    ordinary_scalars = build_scal(
        torch.zeros(1, 6), torch.from_numpy(status),
        torch.from_numpy(pose), torch.zeros(1), torch.from_numpy(stage),
        inventory=inventory, staircase_phase=np.zeros((1, 1), np.float32))
    net.equipment_noop_prior[FURNACE_RETURN_STAGE].fill_(80.0)
    with torch.no_grad():
        ordinary_with, _ = net(planes, ordinary_scalars)
    net.equipment_noop_prior[FURNACE_RETURN_STAGE].zero_()
    with torch.no_grad():
        ordinary_without, _ = net(planes, ordinary_scalars)
    for head in range(len(HEADS)):
        delta = ordinary_with[head][0] - ordinary_without[head][0]
        expected = torch.zeros_like(delta)
        if head in (8, 10):
            expected[0] = 80.0
        assert torch.allclose(delta, expected, atol=5e-6, rtol=0.0)
    net.equipment_noop_prior[FURNACE_RETURN_STAGE].copy_(saved_noop)
    status[0, IX_HELD] = 4
    import ppo_chain_cu as trainer_module
    old_gain = trainer_module.FURNACE_PILLAR_GAIN
    old_slot_gain = trainer_module.FURNACE_PILLAR_SLOT_GAIN
    trainer_module.FURNACE_PILLAR_GAIN = 0.0
    trainer_module.FURNACE_PILLAR_SLOT_GAIN = 0.0
    with torch.no_grad():
        baseline_logits, _ = net(planes, place_scalars)
    trainer_module.FURNACE_PILLAR_GAIN = old_gain
    trainer_module.FURNACE_PILLAR_SLOT_GAIN = old_slot_gain
    with torch.no_grad():
        pillar_logits, _ = net(planes, place_scalars)
    for head in range(len(HEADS)):
        delta = pillar_logits[head][0] - baseline_logits[head][0]
        expected = torch.zeros_like(delta)
        if head in FURNACE_PILLAR_HEADS:
            column = FURNACE_PILLAR_HEADS.index(head)
            target = int(place_targets[0, column])
            if target >= 0:
                expected[target] = (FURNACE_PILLAR_SLOT_GAIN
                                    if head in EQUIPMENT_REACQUIRE_HEADS
                                    else FURNACE_PILLAR_GAIN)
        assert torch.allclose(delta, expected, atol=5e-6, rtol=0.0)
        assert torch.all(torch.softmax(pillar_logits[head][0], dim=0) > 0)
    assert torch.equal(sampled_row,
                       acts_to_rows(sampled, torch.device("cpu")))

    # One genuine current-cobblestone decrement while publicly airborne opens
    # a no-motion landing check. The block spend alone and replay cannot
    # reacquire the pick or certify the new height.
    status[0, IX_COBBLE] = 63
    assert memory.observe(status, cam, depth, pose, stage).any()
    assert memory.export().tolist() == [FURNACE_PILLAR_POST_SETTLE_PHASE]
    for _ in range(FURNACE_RETURN_LANDED_STABLE_DECISIONS - 1):
        assert not memory.observe(status, cam, depth, pose, stage).any()
        assert memory.export().tolist() == [
            FURNACE_PILLAR_POST_SETTLE_PHASE]
    assert memory.observe(status, cam, depth, pose, stage).any()
    assert memory.export().tolist() == [
        FURNACE_PILLAR_REACQUIRE_SUCCESS_PHASE]
    reacquire_scalars = build_scal(
        torch.zeros(1, 6), torch.from_numpy(status),
        torch.from_numpy(pose), torch.zeros(1), torch.from_numpy(stage),
        inventory=inventory, staircase_phase=memory.features())
    reacquire_option = torch.round(
        reacquire_scalars[:, 0] * (N_STAGES - 1)).long()
    reacquire_navigation, reacquire_navigation_watched = \
        public_furnace_pillar_action_targets(
            reacquire_scalars, reacquire_option)
    assert reacquire_navigation_watched[0].tolist() == \
        [True] * 7 + [False] * 3 + [True, True]
    assert reacquire_navigation[0].tolist() == [
        1, 1, 1, 0, 0, 0, 0, -1, -1, -1, 2, 1]
    reacquire_equipment, reacquire_equipment_watched = \
        public_equipment_reacquire_targets(
            reacquire_scalars, reacquire_option)
    assert reacquire_equipment[0].tolist() == [1, 0, -1]
    assert reacquire_equipment_watched[0].tolist() == [True, True, False]
    status[0, IX_HELD] = 274
    assert memory.observe(status, cam, depth, pose, stage).any()
    assert memory.export().tolist() == [FURNACE_PILLAR_OVERHEAD_PHASE]

    # READY exists only in durable agent-owned history. Reset consumes it
    # into overhead clearance before policy action 1; an unrelated public
    # option cannot activate it.
    ready = PublicStaircaseMemory(2)
    ready_status = np.repeat(status, 2, axis=0)
    ready_cam = np.repeat(cam, 2, axis=0)
    ready_depth = np.repeat(depth, 2, axis=0)
    ready_pose = np.repeat(pose, 2, axis=0)
    ready_stage = np.asarray([FURNACE_RETURN_STAGE, 23], dtype=np.int64)
    ready.reset(
        np.asarray([0, 1]),
        np.asarray([FURNACE_PILLAR_READY_PHASE,
                    FURNACE_PILLAR_READY_PHASE], dtype=np.uint8),
        ready_status, ready_cam, ready_depth, ready_pose, ready_stage)
    assert ready.export().tolist() == [FURNACE_PILLAR_OVERHEAD_PHASE, 0]

    # A proof-backed READY record is evidence about the completed support,
    # not permission to keep placing after the serialized reverse waypoint
    # is level. Trainer/evaluator replicas consume the same public signed
    # waypoint feature and release stage 24 into horizontal phase 0. Missing
    # features retain the legacy path above for focused compatibility only.
    level_features = np.zeros(
        (2, WORKSTATION_FEATURE_DIM), dtype=np.float32)
    level_features[:, 5] = 1.0
    level_features[:, 8] = 0.0
    replicas = [PublicStaircaseMemory(2), PublicStaircaseMemory(2)]
    for replica in replicas:
        replica.reset(
            np.asarray([0, 1]),
            np.asarray([FURNACE_PILLAR_READY_PHASE,
                        FURNACE_PILLAR_READY_PHASE], dtype=np.uint8),
            ready_status, ready_cam, ready_depth, ready_pose, ready_stage,
            workstation_features=level_features)
        assert replica.export().tolist() == [0, 0]
    assert replicas[0].export().tobytes() == replicas[1].export().tobytes()

    above_features = level_features.copy()
    above_features[0, 8] = 1.0 / 32.0
    above = PublicStaircaseMemory(2)
    above.reset(
        np.asarray([0, 1]),
        np.asarray([FURNACE_PILLAR_READY_PHASE,
                    FURNACE_PILLAR_READY_PHASE], dtype=np.uint8),
        ready_status, ready_cam, ready_depth, ready_pose, ready_stage,
        workstation_features=above_features)
    assert above.export().tolist() == [FURNACE_PILLAR_OVERHEAD_PHASE, 0]

    # The uninterrupted path makes the same decision after the sampled pick
    # is observed held. A level waypoint exits support; an above waypoint
    # starts another cycle. Neither branch reads or edits an action row.
    live = PublicStaircaseMemory(2)
    live_stage = np.full(2, FURNACE_RETURN_STAGE, dtype=np.int64)
    live_features = level_features.copy()
    live_features[1, 8] = 1.0 / 32.0
    live.reset(np.asarray([0, 1]), np.zeros(2, dtype=np.uint8),
               ready_status, ready_cam, ready_depth, ready_pose, live_stage)
    live.phase[:] = FURNACE_PILLAR_REACQUIRE_SUCCESS_PHASE
    live.initialized[:] = True
    live.prev_stage[:] = live_stage
    live.observe(ready_status, ready_cam, ready_depth, ready_pose, live_stage,
                 workstation_features=live_features)
    assert live.export().tolist() == [0, FURNACE_PILLAR_OVERHEAD_PHASE]

    # An in-flight pillar phase is not a durable restart state. Resetting it
    # returns to lower clearance, and phase capture rejects it.
    restored = PublicStaircaseMemory(1)
    restored.reset(
        np.asarray([0]),
        np.asarray([FURNACE_PILLAR_PLACE_PHASE], dtype=np.uint8),
        status, cam, depth, pose, stage)
    assert restored.export().tolist() == [1]
    capture_homing = np.zeros((1, 4), dtype=np.float32)
    capture_homing[:, 3] = 1.0
    capture = furnace_return_phase_capture_mask(
        status, stage, pose[:, 1],
        np.asarray([FURNACE_PILLAR_PLACE_PHASE], dtype=np.uint8),
        np.asarray([FURNACE_RETURN_LANDED_STABLE_DECISIONS],
                   dtype=np.uint8),
        np.asarray([0], dtype=np.int32), capture_homing)
    assert not capture.any()

    # A placement timeout returns through the public pick-selection path.
    timeout = PublicStaircaseMemory(1)
    timeout.reset(np.asarray([0]), np.asarray([2], dtype=np.uint8),
                  status, cam, depth, pose, stage)
    status[0, IX_HELD] = 274
    status[0, IX_COBBLE] = 64
    for _ in range(STAIRCASE_ADVANCE_DECISIONS):
        timeout.observe(status, cam, depth, pose, stage)
    assert timeout.export().tolist() == [FURNACE_PILLAR_OVERHEAD_PHASE]
    pose = certify_public_overhead(timeout, pose)
    status[0, IX_HELD] = 4
    timeout.observe(status, cam, depth, pose, stage)
    assert timeout.export().tolist() == [FURNACE_PILLAR_ORIENT_PHASE]
    timeout_pose = pose.copy()
    timeout_pose[0, 4] = FURNACE_PILLAR_PITCH
    timeout.observe(status, cam, depth, timeout_pose, stage)
    assert timeout.export().tolist() == [FURNACE_PILLAR_JUMP_PHASE]
    timeout_pose[0, 1] += 0.5
    timeout.observe(status, cam, depth, timeout_pose, stage)
    assert timeout.export().tolist() == [FURNACE_PILLAR_PLACE_PHASE]
    for _ in range(FURNACE_PILLAR_PLACE_DECISIONS):
        timeout.observe(status, cam, depth, timeout_pose, stage)
    assert timeout.export().tolist() == [
        FURNACE_PILLAR_REACQUIRE_RETRY_PHASE]
    status[0, IX_HELD] = 274
    timeout.observe(status, cam, depth, pose, stage)
    assert timeout.export().tolist() == [1]

    # Orientation is a bounded public-pose wait. If sampled pitch actions do
    # not reach the downward target, it returns to ordinary pick reacquisition
    # without placing or consuming material.
    orient_timeout = PublicStaircaseMemory(1)
    status[0, IX_HELD] = 274
    orient_timeout.reset(np.asarray([0]), np.asarray([2], dtype=np.uint8),
                         status, cam, depth, pose, stage)
    for _ in range(STAIRCASE_ADVANCE_DECISIONS):
        orient_timeout.observe(status, cam, depth, pose, stage)
    assert orient_timeout.export().tolist() == [FURNACE_PILLAR_OVERHEAD_PHASE]
    wrong_pitch = certify_public_overhead(orient_timeout, pose)
    status[0, IX_HELD] = 4
    orient_timeout.observe(status, cam, depth, wrong_pitch, stage)
    assert orient_timeout.export().tolist() == [FURNACE_PILLAR_ORIENT_PHASE]
    for _ in range(FURNACE_PILLAR_ORIENT_DECISIONS):
        orient_timeout.observe(status, cam, depth, wrong_pitch, stage)
    assert orient_timeout.export().tolist() == [
        FURNACE_PILLAR_REACQUIRE_RETRY_PHASE]

    # The measured strict-Y7 failure slid laterally from its one-block ledge
    # before the support cycle completed.  Edge retention is therefore one
    # finite future-logit prior on the already sampled sneak head.  Its
    # predicate is exact: stage 24, a closed GUI, the current six-ore/table/
    # cobblestone/pick contract, valid public furnace-above memory, and only
    # phase 0/1 or a public pillar phase.
    support_status = np.repeat(status, 9, axis=0)
    support_status[:, IX_HELD] = 274
    support_status[:, IX_COBBLE] = 64
    support_status[:, IX_TABLE] = 1
    support_status[:, IX_SPICK] = 1
    support_status[:, IX_IRONORE] = 6
    support_inventory = inventory.repeat(9, 1, 1)
    support_workstation = torch.zeros(9, WORKSTATION_FEATURE_DIM)
    support_workstation[:, 5] = 1.0
    support_workstation[:, 8] = 0.5
    # The measured high-frontier route is horizontally active with only a
    # shallow positive vertical remainder. It still needs sampled edge
    # retention until the public waypoint is reached.
    support_workstation[8, 8] = 0.01
    support_stage = torch.full((9,), FURNACE_RETURN_STAGE)
    support_phase = np.asarray([
        0, 0, 0, 0, 0, 0, 0, 2,
        FURNACE_PILLAR_PLACE_PHASE], dtype=np.float32)[:, None] / 2.0
    support_status[2, IX_IRONORE] = 5
    support_status[3, IX_TABLE] = 0
    support_status[4, IX_COBBLE] = FURNACE_PILLAR_MIN_COBBLE - 2
    support_inventory[4, 1, 1] = FURNACE_PILLAR_MIN_COBBLE - 2
    support_status[5, IX_CONTAINER] = 1
    support_inventory[6, 0].zero_()
    support_status[6, IX_SPICK] = 0
    support_workstation[7, 5] = 0.0
    support_workstation[7, 8] = 0.0
    support_stage[1] = FURNACE_RETURN_STAGE - 1
    support_scalars = build_scal(
        torch.zeros(9, 6), torch.from_numpy(support_status),
        torch.from_numpy(np.repeat(pose, 9, axis=0)), torch.zeros(9),
        support_stage, workstation_features=support_workstation,
        inventory=support_inventory, staircase_phase=support_phase)
    support_option = torch.round(
        support_scalars[:, 0] * (N_STAGES - 1)).long()
    support_watched = public_furnace_support_sneak_condition(
        support_scalars, support_option)
    assert support_watched.tolist() == [True, False, False, False, False,
                                        False, False, False, True]
    sampled_support = torch.tensor(
        [[2, 0, 2, 0, 1, 0, 3, 1, 4, 0, 7, 5, 2, 0, 0, 1]])
    sampled_support_row = acts_to_rows(
        sampled_support, torch.device("cpu")).clone()
    saved_support_gain = net.furnace_support_sneak_prior.clone()
    net.furnace_support_sneak_prior.zero_()
    with torch.no_grad():
        support_without, _ = net(
            planes.repeat(9, 1, 1, 1), support_scalars)
    net.furnace_support_sneak_prior.copy_(saved_support_gain)
    with torch.no_grad():
        support_with, _ = net(
            planes.repeat(9, 1, 1, 1), support_scalars)
    for head in range(len(HEADS)):
        for lane in range(9):
            delta = support_with[head][lane] - support_without[head][lane]
            expected = torch.zeros_like(delta)
            if lane in (0, 8) and head == SNEAK_HEAD:
                expected[1] = FURNACE_SUPPORT_SNEAK_GAIN
            assert torch.allclose(delta, expected, atol=2e-6, rtol=0.0)
            assert torch.all(torch.softmax(
                support_with[head][lane], dim=0) > 0)
    sneak_probabilities = torch.softmax(
        support_with[SNEAK_HEAD][0], dim=0)
    sneak_probability = sneak_probabilities[1]
    assert float(sneak_probabilities[0]) > 0.0
    assert float(sneak_probability) ** 512 > 0.99
    # A bounded adverse option-local shift models the measured hier437
    # re-collapse. The support prior still gives a realistic full-frontier
    # retention sequence without making sneak-off impossible.
    collapsed = ChainPolicy()
    collapsed.option_biases[FURNACE_RETURN_STAGE].data[
        HEAD_OFFSETS[SNEAK_HEAD]] += 16.0
    with torch.no_grad():
        collapsed_logits, _ = collapsed(
            planes, support_scalars[:1])
    collapsed_probability = torch.softmax(
        collapsed_logits[SNEAK_HEAD][0], dim=0)
    assert float(collapsed_probability[0]) > 0.0
    assert float(collapsed_probability[1]) ** 512 > 0.99
    assert torch.equal(
        sampled_support_row,
        acts_to_rows(sampled_support, torch.device("cpu")))

    support_attack_watched = \
        public_furnace_support_attack_noop_condition(
            support_scalars, support_option)
    assert support_attack_watched.tolist() == [True, False, False, False,
                                                False, False, False, False,
                                                False]
    saved_attack_noop_gain = \
        net.furnace_support_attack_noop_prior.clone()
    net.furnace_support_attack_noop_prior.zero_()
    with torch.no_grad():
        attack_noop_without, _ = net(
            planes.repeat(9, 1, 1, 1), support_scalars)
    net.furnace_support_attack_noop_prior.copy_(saved_attack_noop_gain)
    with torch.no_grad():
        attack_noop_with, _ = net(
            planes.repeat(9, 1, 1, 1), support_scalars)
    for head in range(len(HEADS)):
        for lane in range(9):
            delta = (attack_noop_with[head][lane]
                     - attack_noop_without[head][lane])
            expected = torch.zeros_like(delta)
            if lane == 0 and head == 4:
                expected[0] = FURNACE_SUPPORT_ATTACK_NOOP_GAIN
            assert torch.allclose(delta, expected, atol=2e-6, rtol=0.0)
            probabilities = torch.softmax(
                attack_noop_with[head][lane], dim=0)
            assert torch.all(probabilities > 0)
    assert torch.equal(
        sampled_support_row,
        acts_to_rows(sampled_support, torch.device("cpu")))

    support_pitch_scalars = support_scalars.clone()
    support_pitch_scalars[0, -2] = 79.0 / 90.0
    support_pitch_targets, support_pitch_watched = \
        public_furnace_support_pitch_targets(
            support_pitch_scalars, support_option)
    assert support_pitch_watched.tolist() == [True, False, False, False,
                                               False, False, False, False,
                                               False]
    assert support_pitch_targets[0] == 0
    aligned_pitch_scalars = support_pitch_scalars.clone()
    aligned_pitch_scalars[0, -2] = FURNACE_RETURN_PITCH / 90.0
    aligned_pitch_target, aligned_pitch_watched = \
        public_furnace_support_pitch_targets(
            aligned_pitch_scalars, support_option)
    assert aligned_pitch_watched[0]
    assert aligned_pitch_target[0] == 1
    horizontal_pitch_scalars = support_pitch_scalars.clone()
    horizontal_pitch_scalars[0, BASE_NSCAL + INVENTORY_FEATURE_DIM + 8] = 0.0
    horizontal_pitch_scalars[0, BASE_NSCAL + INVENTORY_FEATURE_DIM + 9] = 0.5
    horizontal_pitch_target, horizontal_pitch_watched = \
        public_furnace_support_pitch_targets(
            horizontal_pitch_scalars, support_option)
    assert horizontal_pitch_watched[0]
    assert horizontal_pitch_target[0] == 0
    saved_support_pitch_gain = net.furnace_support_pitch_prior.clone()
    net.furnace_support_pitch_prior.zero_()
    with torch.no_grad():
        support_pitch_without, _ = net(
            planes.repeat(9, 1, 1, 1), support_pitch_scalars)
    net.furnace_support_pitch_prior.copy_(saved_support_pitch_gain)
    with torch.no_grad():
        support_pitch_with, _ = net(
            planes.repeat(9, 1, 1, 1), support_pitch_scalars)
    for head in range(len(HEADS)):
        for lane in range(9):
            delta = (support_pitch_with[head][lane]
                     - support_pitch_without[head][lane])
            expected = torch.zeros_like(delta)
            if lane == 0 and head == 1:
                expected[0] = FURNACE_SUPPORT_PITCH_GAIN
            assert torch.allclose(delta, expected, atol=2e-6, rtol=0.0)
            assert torch.all(torch.softmax(
                support_pitch_with[head][lane], dim=0) > 0)
    assert torch.equal(
        sampled_support_row,
        acts_to_rows(sampled_support, torch.device("cpu")))

    legacy_support_state = copy.deepcopy(net.state_dict())
    del legacy_support_state["furnace_support_sneak_prior"]
    del legacy_support_state["furnace_support_attack_noop_prior"]
    del legacy_support_state["furnace_support_pitch_prior"]
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(legacy_support_state, tmp.name)
        migrated_support = ChainPolicy()
        migrated = load_policy_state(migrated_support, tmp.name, "cpu")
    assert "public stage24 sampled support-sneak prior" in migrated
    assert "public stage24 support-turn no-attack prior" in migrated
    assert "public stage24 support-route pitch prior" in migrated
    assert migrated_support.furnace_support_sneak_prior[
        FURNACE_RETURN_STAGE] == FURNACE_SUPPORT_SNEAK_GAIN
    with torch.no_grad():
        migrated_logits, _ = migrated_support(
            planes.repeat(9, 1, 1, 1), support_scalars)
    for expected, actual in zip(support_with, migrated_logits):
        assert torch.equal(expected, actual)

    # A checkpoint which already contains the first, weaker support prior
    # must also migrate.  Only the active stage-24 sneak logit may change;
    # all other stages and heads stay bit-exact.
    stale_support_state = copy.deepcopy(net.state_dict())
    stale_support_state["furnace_support_sneak_prior"][
        FURNACE_RETURN_STAGE] = 24.0
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(stale_support_state, tmp.name)
        upgraded_support = ChainPolicy()
        upgraded = load_policy_state(upgraded_support, tmp.name, "cpu")
    assert ("stronger public stage24 sampled support-sneak floor"
            in upgraded)
    assert upgraded_support.furnace_support_sneak_prior[
        FURNACE_RETURN_STAGE] == FURNACE_SUPPORT_SNEAK_GAIN
    assert torch.equal(
        upgraded_support.furnace_support_sneak_prior[:FURNACE_RETURN_STAGE],
        stale_support_state["furnace_support_sneak_prior"][
            :FURNACE_RETURN_STAGE])
    assert torch.equal(
        upgraded_support.furnace_support_sneak_prior[
            FURNACE_RETURN_STAGE + 1:],
        stale_support_state["furnace_support_sneak_prior"][
            FURNACE_RETURN_STAGE + 1:])
    with torch.no_grad():
        upgraded_logits, _ = upgraded_support(
            planes.repeat(9, 1, 1, 1), support_scalars)
    for head in range(len(HEADS)):
        for lane in range(9):
            if lane in (0, 8) and head == SNEAK_HEAD:
                continue
            assert torch.equal(
                upgraded_logits[head][lane], support_with[head][lane])

    # Checkpoint migration and the common train/eval/replay/real-magma forward
    # are exact. The helper has no backend-specific or environment write path.
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        replay = ChainPolicy()
        assert load_policy_state(replay, tmp.name, "cpu") == []
    with torch.no_grad():
        replay_logits, _ = replay(planes, place_scalars)
    for expected, actual in zip(pillar_logits, replay_logits):
        assert torch.equal(expected, actual)


def test_public_staircase_phase_requires_completed_dig_and_roundtrips():
    n = 3
    status = np.zeros((n, 23), dtype=np.int32)
    status[:, 3] = 100
    status[:, 10] = [278, 274, 278]
    cam = np.zeros((n, CAM_H, CAM_W), dtype=np.int16)
    depth = np.zeros((n, CAM_H, CAM_W), dtype=np.uint8)
    cam[:, CY, CX] = 1
    depth[:, CY, CX] = 4
    pose = np.zeros((n, 5), dtype=np.float32)
    pose[:, 4] = -30.0
    stage = np.asarray([35, 35, 34], dtype=np.int32)
    memory = PublicStaircaseMemory(n, enable_clearance=True)
    memory.reset(np.arange(n), np.asarray([0, 1, 1]),
                 status, cam, depth, pose, stage)
    # Reset/first observation cannot manufacture a completion. Wrong-held and
    # wrong-stage lanes are forced to the neutral head phase.
    assert memory.export().tolist() == [0, 0, 0]
    assert not memory.observe(status, cam, depth, pose, stage).any()

    status[0, 12] = 3
    assert not memory.observe(status, cam, depth, pose, stage).any()
    assert not memory.observe(status, cam, depth, pose, stage).any()
    status[0, 12] = 0
    status[0, 3] = 101
    depth[0, CY, CX] = 8
    completed = memory.observe(status, cam, depth, pose, stage)
    assert completed.tolist() == [True, False, False]
    assert memory.export().tolist() == [1, 0, 0]
    # Repeated observation and inventory drop->return cannot replay the high.
    assert not memory.observe(status, cam, depth, pose, stage).any()
    status[0, 3] = 100
    assert not memory.observe(status, cam, depth, pose, stage).any()
    status[0, 3] = 101
    assert not memory.observe(status, cam, depth, pose, stage).any()

    # A depth-only ray transition is not a break. It can be caused by moving
    # or pitching to a different face and must not retarget the head phase.
    status[0, 12] = 2
    depth[0, CY, CX] = 4
    pose[0, 4] = STAIRCASE_FOOT_PITCH
    assert not memory.observe(status, cam, depth, pose, stage).any()
    status[0, 12] = 0
    depth[0, CY, CX] = 8
    assert not memory.observe(status, cam, depth, pose, stage).any()
    assert memory.export().tolist() == [1, 0, 0]

    # Only a same-phase observed dig completion with a genuine current
    # cobblestone increment certifies that the lower block was harvested.
    depth[0, CY, CX] = 4
    status[0, 12] = 700
    assert not memory.observe(status, cam, depth, pose, stage).any()
    status[0, 12] = 0
    status[0, 3] = 102
    depth[0, CY, CX] = 8
    assert memory.observe(status, cam, depth, pose, stage).tolist() == \
        [True, False, False]
    assert memory.export().tolist() == [2, 0, 0]

    # A completed public dig without a later pickup expires after a bounded
    # grace window and cannot be replayed by a much later inventory increase.
    expired = PublicStaircaseMemory(1, enable_clearance=True)
    expiry_status = status[:1].copy()
    expiry_status[0, 3] = 200
    expiry_status[0, 12] = 0
    expiry_pose = pose[:1].copy()
    expiry_pose[0, 4] = -30.0
    expired.reset(np.asarray([0]), np.asarray([0]), expiry_status,
                  cam[:1], depth[:1], expiry_pose, stage[:1])
    expiry_status[0, 12] = 700
    assert not expired.observe(expiry_status, cam[:1], depth[:1],
                               expiry_pose, stage[:1]).any()
    expiry_status[0, 12] = 0
    assert not expired.observe(expiry_status, cam[:1], depth[:1],
                               expiry_pose, stage[:1]).any()
    for _ in range(STAIRCASE_PICKUP_GRACE_DECISIONS + 1):
        assert not expired.observe(expiry_status, cam[:1], depth[:1],
                                   expiry_pose, stage[:1]).any()
    expiry_status[0, 3] = 201
    assert not expired.observe(expiry_status, cam[:1], depth[:1],
                               expiry_pose, stage[:1]).any()
    assert expired.export().tolist() == [0]

    # Repeated apparent open lower rays cannot manufacture an advance. The
    # public center ray can change solely because of pitch, and the measured
    # hier180 loop proved that treating it as clearance retargets the head
    # before the lower block is broken.
    open_memory = PublicStaircaseMemory(3, enable_clearance=True)
    open_status = np.zeros((3, 23), dtype=np.int32)
    open_status[:, 10] = [278, 278, 274]
    open_cam = np.ones((3, CAM_H, CAM_W), dtype=np.int16)
    open_depth = np.full((3, CAM_H, CAM_W), 8, dtype=np.uint8)
    open_pose = np.zeros((3, 5), dtype=np.float32)
    open_pose[:, 4] = [STAIRCASE_FOOT_PITCH, -30.0,
                       STAIRCASE_FOOT_PITCH]
    open_stage = np.asarray([35, 35, 35], dtype=np.int32)
    open_memory.reset(np.arange(3), np.ones(3, dtype=np.uint8),
                      open_status, open_cam, open_depth, open_pose,
                      open_stage)
    assert open_memory.export().tolist() == [1, 1, 0]
    assert not open_memory.observe(open_status, open_cam, open_depth,
                                   open_pose, open_stage).any()
    for _ in range(4):
        opened = open_memory.observe(open_status, open_cam, open_depth,
                                     open_pose, open_stage)
        assert opened.tolist() == [False, False, False]
    assert open_memory.export().tolist() == [1, 1, 0]

    # More inventory and elapsed decisions cannot start another head dig.
    # Horizontal traversal proves the lower passage was entered and may
    # retarget head clearance. A timeout without movement may not.
    status[0, 3] = 103
    assert not memory.observe(status, cam, depth, pose, stage).any()
    pose[0, 0] = STAIRCASE_ADVANCE_DISTANCE - 0.01
    assert not memory.observe(status, cam, depth, pose, stage).any()
    pose[0, 0] = STAIRCASE_ADVANCE_DISTANCE
    assert memory.observe(status, cam, depth, pose, stage).tolist() == \
        [True, False, False]
    assert memory.export().tolist() == [0, 0, 0]
    # Reason telemetry is diagnostic only and distinguishes real head/lower
    # pickups, open-ray lower fallback, and advance completion causes.
    assert memory.transition_counts() == (1, 1, 0, 0, 1, 0, 0, 0, 0, 0,
                                          0, 0)

    # A measured half-block rise also retargets the head phase.
    risen = PublicStaircaseMemory(1, enable_clearance=True)
    rise_pose = pose[:1].copy()
    risen.reset(np.asarray([0]), np.asarray([2], dtype=np.uint8),
                status[:1], cam[:1], depth[:1], rise_pose, stage[:1])
    rise_pose[0, 1] += 0.5
    assert risen.observe(status[:1], cam[:1], depth[:1], rise_pose,
                         stage[:1]).tolist() == [True]
    assert risen.export().tolist() == [0]
    assert risen.transition_counts() == (0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
                                         0, 0)

    # A public inventory/depth completion observed on the wrong phase ray,
    # without any dig progress on the active head ray, is retained as history
    # but cannot advance the staircase phase.
    status[0, 3] = 104
    pose[0, 4] = STAIRCASE_FOOT_PITCH
    assert not memory.observe(status, cam, depth, pose, stage).any()
    assert memory.export().tolist() == [0, 0, 0]
    pose[0, 4] = -30.0
    status[0, 3] = 105
    assert not memory.observe(status, cam, depth, pose, stage).any()
    assert memory.export().tolist() == [0, 0, 0]

    # Durable phase plus the current public observation reproduces the exact
    # evaluator state and does not pay/toggle on snapshot reset.
    saved = np.asarray([2], dtype=np.uint8)
    trainer = PublicStaircaseMemory(1, enable_clearance=True)
    evaluator = PublicStaircaseMemory(1, enable_clearance=True)
    for replica in (trainer, evaluator):
        replica.reset(np.asarray([0]), saved, status[:1], cam[:1],
                      depth[:1], pose[:1], stage[:1])
    assert trainer.export().tolist() == evaluator.export().tolist() == [2]
    assert np.array_equal(trainer.features(), evaluator.features())
    assert not trainer.observe(
        status[:1], cam[:1], depth[:1], pose[:1], stage[:1]).any()

    timed = PublicStaircaseMemory(1, enable_clearance=True)
    timed.reset(np.asarray([0]), saved, status[:1], cam[:1], depth[:1],
                pose[:1], stage[:1])
    for _ in range(STAIRCASE_ADVANCE_DECISIONS - 1):
        assert not timed.observe(
            status[:1], cam[:1], depth[:1], pose[:1], stage[:1]).any()
    assert timed.observe(
        status[:1], cam[:1], depth[:1], pose[:1], stage[:1]).tolist() == \
        [True]
    assert timed.export().tolist() == [1]
    assert timed.transition_counts() == (0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
                                         0, 0)
    assert open_memory.transition_counts() == (0, 0, 0, 0, 0, 0, 0, 0,
                                               0, 0, 0, 0)

    # A strict public current-cobble high schedules a bounded sampled-turn
    # phase. First observation, sub-threshold progress, drop/return replay,
    # wrong tool, and wrong stage cannot trigger it. No action is supplied.
    turn_status = np.zeros((3, 23), dtype=np.int32)
    turn_status[:, IX_COBBLE] = 216
    turn_status[:, IX_HELD] = [278, 274, 278]
    turn_stage = np.asarray([35, 35, 34], dtype=np.int32)
    turn_pose = np.zeros((3, 5), dtype=np.float32)
    turn_cam = np.ones((3, CAM_H, CAM_W), dtype=np.int16)
    turn_depth = np.full((3, CAM_H, CAM_W), 4, dtype=np.uint8)
    turning = PublicStaircaseMemory(3)
    turning.reset(np.arange(3), np.zeros(3, dtype=np.uint8),
                  turn_status, turn_cam, turn_depth, turn_pose, turn_stage)
    turn_status[:, IX_COBBLE] += STRIP_SEGMENT_BLOCKS - 1
    assert not turning.observe(turn_status, turn_cam, turn_depth, turn_pose,
                               turn_stage).any()
    turn_status[:, IX_COBBLE] += 1
    started = turning.observe(turn_status, turn_cam, turn_depth, turn_pose,
                              turn_stage)
    assert started.tolist() == [True, False, False]
    assert turning.export().tolist() == [3, 0, 0]
    assert turning.features()[0, 0] == 1.5
    assert turning.export_yaw_anchor().tolist() == [0.0, 0.0, 0.0]
    assert not turning.observe(turn_status, turn_cam, turn_depth,
                               turn_pose, turn_stage).any()
    turn_pose[0, 3] = STRIP_TURN_YAW_DEGREES + 1.0
    assert not turning.observe(turn_status, turn_cam, turn_depth, turn_pose,
                               turn_stage).any()
    turn_pose[0, 3] = -STRIP_TURN_YAW_DEGREES - 1.0
    assert turning.observe(turn_status, turn_cam, turn_depth, turn_pose,
                           turn_stage).tolist() == [True, False, False]
    assert turning.export().tolist() == [0, 0, 0]
    # Drop/return cannot replay. The next strict public-cobble segment
    # alternates to sampled-right, anchored at the new public yaw, and closes
    # after its bounded signed change rather than repeated spinning.
    turn_status[0, IX_COBBLE] = 216
    turning.observe(turn_status, turn_cam, turn_depth, turn_pose, turn_stage)
    turn_status[0, IX_COBBLE] = 216 + STRIP_SEGMENT_BLOCKS
    assert not turning.observe(turn_status, turn_cam, turn_depth, turn_pose,
                               turn_stage).any()
    turn_status[0, IX_COBBLE] += STRIP_SEGMENT_BLOCKS
    assert turning.observe(turn_status, turn_cam, turn_depth, turn_pose,
                           turn_stage).tolist() == [True, False, False]
    assert turning.export().tolist() == [4, 0, 0]
    anchor = float(turning.export_yaw_anchor([0])[0])
    assert anchor == turn_pose[0, 3]
    # Alternation is preserved, but the right leg is a bounded two-sample
    # turn so each right/left pair sweeps one net 15-degree sector instead of
    # canceling exactly back to the original heading.
    turn_pose[0, 3] = anchor + STRIP_TURN_RIGHT_YAW_DEGREES + 1.0
    assert turning.observe(turn_status, turn_cam, turn_depth, turn_pose,
                           turn_stage).tolist() == [True, False, False]
    assert turning.export().tolist() == [0, 0, 0]
    assert turning.transition_counts()[6:8] == (2, 2)

    # An in-progress turn round-trips its public yaw anchor exactly. Trainer
    # and evaluator therefore make the same next transition after reset.
    saved_phase = np.asarray([4], dtype=np.uint8)
    saved_anchor = np.asarray([35.0], dtype=np.float32)
    turn_pose[:1, 3] = 40.0
    replicas = [PublicStaircaseMemory(1), PublicStaircaseMemory(1)]
    for replica in replicas:
        replica.reset(np.asarray([0]), saved_phase, turn_status[:1],
                      turn_cam[:1], turn_depth[:1], turn_pose[:1],
                      turn_stage[:1], saved_anchor)
    assert replicas[0].export().tolist() == replicas[1].export().tolist() \
        == [4]
    assert replicas[0].export_yaw_anchor().tolist() == \
        replicas[1].export_yaw_anchor().tolist() == [35.0]

    # A real public pick-durability segment opens the identical bounded turn
    # even when delayed cobblestone drops remain flat. Wrong/non-present pick,
    # open GUI, and wrong stage remain inactive. No action row is an input.
    damage_n = 5
    damage_status = np.zeros((damage_n, 23), dtype=np.int32)
    damage_status[:, IX_COBBLE] = 216
    damage_status[:, IX_HELD] = [278, 274, 278, 278, 278]
    damage_status[3, 11] = 1
    damage_stage = np.asarray([35, 35, 35, 35, 34], dtype=np.int32)
    damage_inventory = np.zeros((damage_n, 36, 3), dtype=np.int32)
    damage_inventory[0, 0] = [278, 1, 10]
    damage_inventory[1, 0] = [274, 1, 10]
    # lane 2 deliberately has no live held-pick slot
    damage_inventory[3, 0] = [278, 1, 10]
    damage_inventory[4, 0] = [278, 1, 10]
    damage_memory = PublicStaircaseMemory(damage_n)
    damage_memory.reset(
        np.arange(damage_n), np.zeros(damage_n, dtype=np.uint8),
        damage_status, turn_cam[:1].repeat(damage_n, axis=0),
        turn_depth[:1].repeat(damage_n, axis=0),
        turn_pose[:1].repeat(damage_n, axis=0), damage_stage,
        inventory=damage_inventory)
    for step in range(1, STRIP_SEGMENT_BLOCKS + 1):
        damage_inventory[[0, 3, 4], 0, 2] = 10 + step
        damage_inventory[1, 0, 2] = 10 + step
        transition = damage_memory.observe(
            damage_status, turn_cam[:1].repeat(damage_n, axis=0),
            turn_depth[:1].repeat(damage_n, axis=0),
            turn_pose[:1].repeat(damage_n, axis=0), damage_stage,
            inventory=damage_inventory)
        if step < STRIP_SEGMENT_BLOCKS:
            assert not transition.any()
    assert transition.tolist() == [True, False, False, False, False]
    assert damage_memory.export().tolist() == [3, 0, 0, 0, 0]

    # Close that unchanged 15-degree public turn. The repaired delayed pickup
    # for those same eight breaks must not open a second turn.
    damage_pose = turn_pose[:1].repeat(damage_n, axis=0)
    damage_pose[0, 3] = -STRIP_TURN_YAW_DEGREES - 1.0
    assert damage_memory.observe(
        damage_status, turn_cam[:1].repeat(damage_n, axis=0),
        turn_depth[:1].repeat(damage_n, axis=0), damage_pose,
        damage_stage, inventory=damage_inventory).tolist() == \
        [True, False, False, False, False]
    damage_status[0, IX_COBBLE] += STRIP_SEGMENT_BLOCKS
    assert not damage_memory.observe(
        damage_status, turn_cam[:1].repeat(damage_n, axis=0),
        turn_depth[:1].repeat(damage_n, axis=0), damage_pose,
        damage_stage, inventory=damage_inventory).any()

    # A partial productive segment is observation only. It cannot fire a
    # fixed turn on reset or after the bounded zero-dig window; PPO receives
    # its fractional progress/stall state through a separate option-local
    # feature path.
    partial_status = damage_status[:1].copy()
    partial_status[0, IX_COBBLE] = 216
    partial_status[0, IX_DIG] = 0
    partial_inventory = np.zeros((1, 36, 3), dtype=np.int32)
    partial_inventory[0, 0] = [278, 1, 40]
    partial_memory = PublicStaircaseMemory(1)
    partial_memory.reset(
        np.asarray([0]), np.asarray([0], dtype=np.uint8), partial_status,
        turn_cam[:1], turn_depth[:1], turn_pose[:1], turn_stage[:1],
        inventory=partial_inventory)
    assert not partial_memory.observe(
        partial_status, turn_cam[:1], turn_depth[:1], turn_pose[:1],
        turn_stage[:1], inventory=partial_inventory).any()
    assert np.array_equal(
        partial_memory.search_progress_features(),
        np.zeros((1, PUBLIC_SEARCH_PROGRESS_DIM), dtype=np.float32))
    partial_inventory[0, 0, 2] += 3
    assert not partial_memory.observe(
        partial_status, turn_cam[:1], turn_depth[:1], turn_pose[:1],
        turn_stage[:1], inventory=partial_inventory).any()
    assert np.isclose(
        partial_memory.search_progress_features()[0, 0],
        3.0 / STRIP_SEGMENT_BLOCKS)
    assert partial_memory.search_progress_features()[0, 1] == 0.0
    partial_status[0, IX_DIG] = 1
    for _ in range(DIAMOND_DAMAGE_STALL_DECISIONS + 1):
        assert not partial_memory.observe(
            partial_status, turn_cam[:1], turn_depth[:1], turn_pose[:1],
            turn_stage[:1], inventory=partial_inventory).any()
    partial_status[0, IX_DIG] = 0
    for _ in range(DIAMOND_DAMAGE_STALL_DECISIONS - 1):
        assert not partial_memory.observe(
            partial_status, turn_cam[:1], turn_depth[:1], turn_pose[:1],
            turn_stage[:1], inventory=partial_inventory).any()
    assert not partial_memory.observe(
        partial_status, turn_cam[:1], turn_depth[:1], turn_pose[:1],
        turn_stage[:1], inventory=partial_inventory).any()
    assert partial_memory.export().tolist() == [0]
    progress = partial_memory.search_progress_features()[0]
    assert np.isclose(progress[0], 3.0 / STRIP_SEGMENT_BLOCKS)
    assert progress[1] == 1.0

    # Wrong-stage, lost-tool, and GUI-open transitions clear the public
    # feature without creating a phase transition.
    for mutation in ("stage", "tool", "gui"):
        bad_status = partial_status.copy()
        bad_stage = turn_stage[:1].copy()
        bad_inventory = partial_inventory.copy()
        if mutation == "stage":
            bad_stage[0] -= 1
        elif mutation == "tool":
            bad_status[0, IX_HELD] = 257
            bad_inventory.fill(0)
        else:
            bad_status[0, IX_CONTAINER] = 1
        assert not partial_memory.observe(
            bad_status, turn_cam[:1], turn_depth[:1], turn_pose[:1],
            bad_stage, inventory=bad_inventory).any()
        assert np.array_equal(
            partial_memory.search_progress_features(),
            np.zeros((1, PUBLIC_SEARCH_PROGRESS_DIM), dtype=np.float32))


def test_learned_partial_search_progress_adapter_migrates_and_isolates():
    torch.manual_seed(483)
    source = ChainPolicy()
    legacy = copy.deepcopy(source.state_dict())
    progress_begin = NSCAL - PUBLIC_CONDITION_DIM + 1
    progress_end = progress_begin + PUBLIC_SEARCH_PROGRESS_DIM
    for key in ("fc.0.weight", "value_fc.0.weight"):
        legacy[key] = torch.cat((legacy[key][:, :progress_begin],
                                 legacy[key][:, progress_end:]), dim=1)
    for key in list(legacy):
        if key.startswith("option_search_progress."):
            legacy.pop(key)

    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(legacy, tmp.name)
        net = ChainPolicy()
        migration = load_policy_state(net, tmp.name, "cpu")
    assert "public partial-search progress input" in migration
    assert "trainable public partial-search progress adapter" in migration
    for option in range(N_STAGES):
        assert torch.count_nonzero(net.option_search_progress[option]) == 0

    lanes = 5
    planes = torch.zeros(lanes, NCH, CAM_H, CAM_W)
    scalars = torch.zeros(lanes, NSCAL)
    scalars[:, 0] = DIAMOND_MATERIAL_STAGE / (N_STAGES - 1)
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[:, progress_begin:progress_end] = torch.tensor(
        [[0.375, 1.0], [0.5, 0.75], [0.75, 0.5], [0.0, 0.0],
         [0.625, 1.0]])
    scalars[4, 0] = (DIAMOND_MATERIAL_STAGE - 1) / (N_STAGES - 1)
    zero_progress = scalars.clone()
    zero_progress[:, progress_begin:progress_end] = 0.0
    with torch.no_grad():
        migrated_logits, _ = net(planes, scalars)
        zero_logits, _ = net(planes, zero_progress)
    # Exact-zero migration means even a nonzero new observation has no
    # inference effect until learned parameters receive PPO credit.
    for head in range(len(HEADS)):
        assert torch.equal(migrated_logits[head], zero_logits[head])

    inactive_before = {
        name: parameter.detach().clone()
        for name, parameter in net.named_parameters()
        if any(name.startswith(f"{family}.{DIAMOND_MATERIAL_STAGE - 1}")
               for family in ("option_down", "option_up", "option_biases",
                              "option_memory", "option_inventory",
                              "option_search_progress",
                              "option_table_close"))
    }
    optimizer = torch.optim.Adam(list(net.option_search_progress), lr=0.02)
    # These categorical outcomes stand in for successful sampled PPO rows.
    # Left, no-turn, and right all appear; no target direction is encoded by
    # the feature or the forward decoder.
    sampled_yaw = torch.tensor([0, 1, 2], dtype=torch.int64)
    logits, _ = net(planes, scalars)
    loss = F.cross_entropy(logits[0][:3], sampled_yaw)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    active = net.option_search_progress[DIAMOND_MATERIAL_STAGE]
    assert active.grad is not None and float(active.grad.norm()) > 0.0
    before_active = active.detach().clone()
    net.isolate_option_gradients([DIAMOND_MATERIAL_STAGE], freeze_before=0)
    assert net.option_search_progress[
        DIAMOND_MATERIAL_STAGE - 1].grad is None
    optimizer.step()
    assert not torch.equal(active, before_active)
    for name, parameter in net.named_parameters():
        if name in inactive_before:
            assert torch.equal(parameter, inactive_before[name])

    with torch.no_grad():
        learned_logits, _ = net(planes, scalars)
        learned_zero, _ = net(planes, zero_progress)
    assert not torch.equal(learned_logits[0][0], migrated_logits[0][0])
    # No-progress and another public option remain bit-exact.
    for head in range(len(HEADS)):
        assert torch.equal(learned_logits[head][3], migrated_logits[head][3])
        assert torch.equal(learned_logits[head][4], migrated_logits[head][4])
        assert torch.equal(learned_zero[head], zero_logits[head])
        assert torch.all(torch.softmax(learned_logits[head], dim=1) > 0)

    sampled = torch.tensor(
        [[2, 0, 2, 1, 1, 1, 12, 1, 9, 1, 27, 8, 2]])
    sampled_row = acts_to_rows(sampled, torch.device("cpu")).clone()
    net(planes[:1], scalars[:1])
    assert torch.equal(sampled_row,
                       acts_to_rows(sampled, torch.device("cpu")))


def test_partial_stall_exploration_is_symmetric_and_inference_free():
    torch.manual_seed(484)
    net = ChainPolicy()
    lanes = 6
    planes = torch.zeros(lanes, NCH, CAM_H, CAM_W)
    scalars = torch.zeros(lanes, NSCAL)
    scalars[:, 0] = DIAMOND_MATERIAL_STAGE / (N_STAGES - 1)
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    progress_begin = NSCAL - PUBLIC_CONDITION_DIM + 1
    scalars[:, progress_begin:progress_begin + 2] = torch.tensor(
        [[0.375, 1.0], [0.625, 0.5], [0.0, 1.0], [0.5, 0.25],
         [0.5, 1.0], [0.5, 1.0]])
    scalars[4, 0] = (DIAMOND_MATERIAL_STAGE - 1) / (N_STAGES - 1)
    scalars[5, -PUBLIC_CONDITION_DIM] = 0.0
    logits, _ = net(planes, scalars)
    inference_before = [head.detach().clone() for head in logits]
    logits[0] = logits[0] + torch.tensor([20.0, 0.0, -20.0])
    loss, count = learned_search_progress_exploration_loss(
        net, logits, scalars)
    assert count == 2
    assert torch.isfinite(loss) and float(loss) > 0.0
    net.zero_grad(set_to_none=True)
    loss.backward()
    active = net.option_search_progress[DIAMOND_MATERIAL_STAGE]
    assert active.grad is not None and float(active.grad.norm()) > 0.0
    for option in range(N_STAGES):
        if option != DIAMOND_MATERIAL_STAGE:
            assert net.option_search_progress[option].grad is None \
                or torch.count_nonzero(
                    net.option_search_progress[option].grad) == 0

    # Uniform cross entropy is exactly action-symmetric: relabeling the three
    # yaw columns cannot change the scalar calibration objective.
    permuted = [head.clone() for head in logits]
    permuted[0] = permuted[0][:, torch.tensor([2, 0, 1])]
    permuted_loss, permuted_count = \
        learned_search_progress_exploration_loss(net, permuted, scalars)
    torch.testing.assert_close(loss, permuted_loss)
    assert permuted_count == count
    assert SEARCH_PROGRESS_EXPLORATION_COEF == 0.01
    assert SEARCH_PROGRESS_EXPLORATION_ENTROPY_FLOOR == 0.80

    # Merely evaluating or differentiating the training-only calibration has
    # no inference effect and cannot mutate an already sampled ABI row.
    with torch.no_grad():
        after, _ = net(planes, scalars)
    for expected, actual in zip(inference_before, after):
        assert torch.equal(expected, actual)
        assert torch.all(torch.softmax(actual, dim=1) > 0)
    sampled = torch.tensor(
        [[2, 0, 2, 1, 1, 1, 12, 1, 9, 1, 27, 8, 2]])
    sampled_row = acts_to_rows(sampled, torch.device("cpu")).clone()
    learned_search_progress_exploration_loss(net, after, scalars)
    assert torch.equal(sampled_row,
                       acts_to_rows(sampled, torch.device("cpu")))


def test_public_strip_step_up_is_stall_gated_bounded_and_roundtrips():
    n = 5
    status = np.zeros((n, 23), dtype=np.int32)
    status[:, IX_COBBLE] = 226
    status[:, IX_HELD] = 278
    status[1, IX_HELD] = 257                 # wrong held tool
    stage = np.asarray([35, 35, 34, 35, 35], dtype=np.int32)
    cam = np.zeros((n, CAM_H, CAM_W), dtype=np.int16)
    cam[:, CY, CX] = 1                       # public stone
    cam[3, CY, CX] = 56                      # wrong semantic class
    depth = np.zeros((n, CAM_H, CAM_W), dtype=np.uint8)
    depth[:, CY, CX] = 21
    depth[4, CY, CX] = int(PUBLIC_ATTACK_REACH_DEPTH)  # within dig reach
    pose = np.zeros((n, 5), dtype=np.float32)
    pose[:, 1] = 4.0
    memory = PublicStaircaseMemory(n)
    memory.reset(np.arange(n), np.zeros(n, dtype=np.uint8), status, cam,
                 depth, pose, stage)

    # Reset observation cannot pay/transition. Only a bounded run of unchanged
    # public pose at the just-out-of-reach stone face enters phase 5.
    for _ in range(STRIP_STEP_UP_STALL_DECISIONS - 1):
        assert not memory.observe(status, cam, depth, pose, stage).any()
    entered = memory.observe(status, cam, depth, pose, stage)
    assert entered.tolist() == [True, False, False, False, False]
    assert memory.export().tolist() == [5, 0, 0, 0, 0]
    assert memory.transition_counts()[8:10] == (1, 0)

    scalars = torch.zeros(n, NSCAL)
    scalars[:, 0] = torch.as_tensor(stage) / (N_STAGES - 1)
    scalars[:, BASE_NSCAL - 2] = 4.0 / 64.0
    scalars[:, -PUBLIC_CONDITION_DIM] = torch.as_tensor(
        status[:, IX_HELD] == 278, dtype=torch.float32)
    scalars[:, -1] = torch.as_tensor(memory.features()[:, 0])
    assert public_diamond11_step_up(
        scalars, torch.as_tensor(stage)).tolist() == \
        [True, False, False, False, False]
    assert public_diamond_search_jump_targets(scalars).tolist() == \
        [1, 0, 1, 0, 0]
    assert not public_diamond11_strip_turn(
        scalars, torch.as_tensor(stage)).any()

    # During phase 5 only, a nearer current public stone pixel routes pitch;
    # once that face is centered the ordinary legal-reach contact contract
    # applies even away from level pitch. No sampled action is an input.
    planes = torch.zeros(n, NCH, CAM_H, CAM_W)
    planes[:, -NPLANES + 3, CY, CX] = 1.0
    planes[:, -NPLANES + 6, CY, CX] = 1.0
    planes[:, -NPLANES + 7, CY, CX] = 21.0 / 255.0
    planes[0, -NPLANES + 3, CY + 4, CX] = 1.0
    planes[0, -NPLANES + 6, CY + 4, CX] = 1.0
    planes[0, -NPLANES + 7, CY + 4, CX] = 12.0 / 255.0
    assert public_diamond_search_pitch_targets(
        planes, scalars, torch.as_tensor(stage))[0].item() == 2
    centered = planes[:1].clone()
    centered[0, -NPLANES + 7, CY, CX] = 12.0 / 255.0
    centered_scalars = scalars[:1].clone()
    centered_scalars[:, -2] = 15.0 / 90.0
    assert public_diamond11_staircase_contact(
        centered, centered_scalars, torch.as_tensor(stage[:1])).item()
    level_only = centered_scalars.clone()
    level_only[:, -1] = 0.0
    assert not public_diamond11_staircase_contact(
        centered, level_only, torch.as_tensor(stage[:1])).item()

    # The escape ends on public progress or a strict decision cap and its
    # phase survives an exact frontier reset without any action prefix.
    replica = PublicStaircaseMemory(1)
    replica.reset(np.asarray([0]), np.asarray([5], dtype=np.uint8),
                  status[:1], cam[:1], depth[:1], pose[:1], stage[:1],
                  np.asarray([12.0], dtype=np.float32))
    assert replica.export().tolist() == [5]
    for _ in range(STRIP_STEP_UP_DECISIONS - 1):
        assert not replica.observe(status[:1], cam[:1], depth[:1],
                                   pose[:1], stage[:1]).any()
    assert replica.observe(status[:1], cam[:1], depth[:1], pose[:1],
                           stage[:1]).tolist() == [True]
    assert replica.export().tolist() == [0]
    assert replica.transition_counts()[8:10] == (0, 1)

    moved = PublicStaircaseMemory(1)
    moved.reset(np.asarray([0]), np.asarray([0], dtype=np.uint8), status[:1],
                cam[:1], depth[:1], pose[:1], stage[:1])
    for decision in range(STRIP_STEP_UP_STALL_DECISIONS + 2):
        pose[0, 0] += 0.06
        assert not moved.observe(status[:1], cam[:1], depth[:1], pose[:1],
                                 stage[:1]).any(), decision


def test_public_strip_band_descent_is_inventory_stall_gated_and_bounded():
    n = 6
    status = np.zeros((n, 23), dtype=np.int32)
    status[:, IX_COBBLE] = 411
    status[:, IX_HELD] = 278
    status[1, IX_HELD] = 257                 # wrong held tool
    stage = np.asarray([35, 35, 34, 35, 35, 35], dtype=np.int32)
    cam = np.zeros((n, CAM_H, CAM_W), dtype=np.int16)
    cam[:, CY, CX] = 1                       # centered public stone
    cam[3, 0, 0] = 56                        # visible diamond suppresses exit
    depth = np.zeros((n, CAM_H, CAM_W), dtype=np.uint8)
    depth[:, CY, CX] = 12
    depth[5, CY, CX] = int(STRIP_STEP_UP_MAX_DEPTH) + 1
    pose = np.zeros((n, 5), dtype=np.float32)
    pose[:, 1] = 6.0
    pose[4, 1] = STRIP_DESCENT_TARGET_Y + 0.4
    memory = PublicStaircaseMemory(n)
    memory.reset(np.arange(n), np.zeros(n, dtype=np.uint8), status, cam,
                 depth, pose, stage)

    # Reset observation cannot transition. Only the legal lane enters after
    # the exact no-new-current-cobble high-water window.
    for _ in range(STRIP_DESCENT_STALL_DECISIONS - 1):
        assert not memory.observe(status, cam, depth, pose, stage).any()
    entered = memory.observe(status, cam, depth, pose, stage)
    assert entered.tolist() == [True, False, False, False, False, False]
    assert memory.export().tolist() == [6, 0, 0, 0, 0, 0]
    assert memory.transition_counts()[10:] == (1, 0)

    # A genuine current cobble increment resets only the public stall clock.
    replay = PublicStaircaseMemory(1)
    replay_status = status[:1].copy()
    replay_pose = pose[:1].copy()
    replay.reset(np.asarray([0]), np.asarray([0], dtype=np.uint8),
                 replay_status, cam[:1], depth[:1], replay_pose, stage[:1])
    for _ in range(STRIP_DESCENT_STALL_DECISIONS // 2):
        assert not replay.observe(replay_status, cam[:1], depth[:1],
                                  replay_pose, stage[:1]).any()
    replay_status[0, IX_COBBLE] += 1
    assert not replay.observe(replay_status, cam[:1], depth[:1],
                              replay_pose, stage[:1]).any()
    for _ in range(STRIP_DESCENT_STALL_DECISIONS - 1):
        assert not replay.observe(replay_status, cam[:1], depth[:1],
                                  replay_pose, stage[:1]).any()
    assert replay.observe(replay_status, cam[:1], depth[:1], replay_pose,
                          stage[:1]).tolist() == [True]

    scalars = torch.zeros(1, NSCAL)
    scalars[:, 0] = 35 / (N_STAGES - 1)
    scalars[:, BASE_NSCAL - 2] = 6.0 / 64.0
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[:, -1] = 6.0 / 2.0
    option = torch.as_tensor([35])
    planes = torch.zeros(1, NCH, CAM_H, CAM_W)
    planes[:, -NPLANES + 3, CY, CX] = 1.0
    planes[:, -NPLANES + 6, CY, CX] = 1.0
    planes[:, -NPLANES + 7, CY, CX] = 12.0 / 255.0
    assert public_diamond11_band_descent(scalars, option).item()
    assert public_diamond_search_pitch_targets(
        planes, scalars, option).item() == 2
    assert public_diamond_search_jump_targets(scalars).item() == 0

    # Routed non-level pitch can retain legal contact only during phase 6.
    down = scalars.clone()
    down[:, -2] = 45.0 / 90.0
    assert public_diamond11_staircase_contact(planes, down, option).item()
    level_phase = down.clone()
    level_phase[:, -1] = 0.0
    assert not public_diamond11_staircase_contact(
        planes, level_phase, option).item()

    # Phase and policy routing round-trip without an action prefix. It ends
    # on public Y or the strict decision cap, and target computation cannot
    # mutate an already sampled action row.
    descended = PublicStaircaseMemory(1)
    descended.reset(np.asarray([0]), np.asarray([6], dtype=np.uint8),
                     status[:1], cam[:1], depth[:1], pose[:1], stage[:1])
    descended_pose = pose[:1].copy()
    descended_pose[0, 1] = STRIP_DESCENT_TARGET_Y
    assert descended.observe(status[:1], cam[:1], depth[:1],
                              descended_pose, stage[:1]).tolist() == [True]
    assert descended.export().tolist() == [0]
    assert descended.transition_counts()[10:] == (0, 1)

    timed = PublicStaircaseMemory(1)
    timed.reset(np.asarray([0]), np.asarray([6], dtype=np.uint8), status[:1],
                cam[:1], depth[:1], pose[:1], stage[:1])
    for _ in range(STRIP_DESCENT_DECISIONS - 1):
        assert not timed.observe(status[:1], cam[:1], depth[:1], pose[:1],
                                 stage[:1]).any()
    assert timed.observe(status[:1], cam[:1], depth[:1], pose[:1],
                         stage[:1]).tolist() == [True]
    sampled = torch.tensor([[2, 0, 2, 0, 1, 0, 0, 0, 0, 0, 0, 0]])
    sampled_before = sampled.clone()
    public_diamond_search_pitch_targets(planes, scalars, option)
    public_diamond_search_jump_targets(scalars)
    assert torch.equal(sampled, sampled_before)


def test_legacy_forward_attack_motion_prior_adds_zero_yaw_exactly():
    source = ChainPolicy()
    source.diamond_band_motion_prior[30].data.copy_(
        torch.tensor([0.0, 3.0, 5.0, 0.0, 0.0]))
    planes = torch.rand(2, NCH, CAM_H, CAM_W)
    planes[:, -NPLANES + 10].zero_()
    scalars = torch.rand(2, NSCAL)
    scalars[:, 0] = 30 / (N_STAGES - 1)
    scalars[:, BASE_NSCAL - 2] = 8.0 / 64.0
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    with torch.no_grad():
        expected, _ = source(planes, scalars)
    state = {key: value.detach().clone()
             for key, value in source.state_dict().items()}
    state["diamond_band_motion_prior"] = \
        state["diamond_band_motion_prior"][:, 1:3].clone()
    state.pop("diamond11_turn_prior")
    state.pop("diamond11_strip_turn_prior")
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(state, tmp.name)
        loaded = ChainPolicy()
        migration = load_policy_state(loaded, tmp.name, "cpu")
    assert "public diamond-band neutral-yaw prior" in migration
    assert "public diamond-search no-use/no-interact prior" in migration
    assert "public diamond11 sampled-yaw prior" in migration
    assert "public bounded strip-turn prior" in migration
    assert loaded.diamond_band_motion_prior[30].tolist() == \
        [0.0, 3.0, 5.0, 0.0, 0.0]
    with torch.no_grad():
        actual, _ = loaded(planes, scalars)
    for expected_head, actual_head in zip(expected, actual):
        assert torch.equal(expected_head, actual_head)


def test_diamond11_search_turns_symmetrically_and_suppresses_gui_actions():
    torch.manual_seed(127)
    net = ChainPolicy()
    planes = torch.zeros(4, NCH, CAM_H, CAM_W)
    scalars = torch.rand(4, NSCAL)
    scalars[:, 0] = torch.tensor([35, 35, 34, 35]) / (N_STAGES - 1)
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    # Above the public staircase band the original symmetric exploration
    # distribution remains active.
    scalars[:, BASE_NSCAL - 2] = 13.0 / 64.0
    scalars[:, -PUBLIC_CONDITION_DIM] = torch.tensor([1., 0., 1., 1.])
    planes[3, -NPLANES + 10, CY, CX] = 1.0
    with torch.no_grad():
        before, _ = net(planes, scalars)
    params_before = [p.detach().clone() for p in net.parameters()]

    first, requested1 = apply_diamond11_turn_probability_prior(
        net, 0, 0.001, DIAMOND11_TURN_RECOVERY_PROB)
    second, requested2 = apply_diamond11_turn_probability_prior(
        net, 2, 0.001, DIAMOND11_TURN_RECOVERY_PROB)
    neutral, requested_neutral = apply_diamond11_turn_probability_prior(
        net, 1, 0.001, 0.90)
    assert first == second == OPTION_PRIOR_MAX_LOGIT_STEP
    assert neutral == OPTION_PRIOR_MAX_LOGIT_STEP
    assert requested1 > first and requested2 > second
    assert requested_neutral > neutral
    for head, action in ((5, 0), (7, 0)):
        apply_diamond_band_motion_probability_prior(
            net, 35, head, action, 0.001,
            DIAMOND_BAND_NOJUMP_RECOVERY_PROB)
    with torch.no_grad():
        after, _ = net(planes, scalars)

    delta = OPTION_PRIOR_MAX_LOGIT_STEP
    assert torch.isclose(after[0][0, 0] - before[0][0, 0],
                         torch.tensor(delta))
    assert torch.isclose(after[0][0, 2] - before[0][0, 2],
                         torch.tensor(delta))
    assert torch.isclose(after[0][0, 1] - before[0][0, 1],
                         torch.tensor(delta))
    for head in (5, 7):
        assert torch.isclose(after[head][0, 0] - before[head][0, 0],
                             torch.tensor(OPTION_PRIOR_MAX_LOGIT_STEP))
    for head in range(len(HEADS)):
        assert torch.equal(after[head][1:], before[head][1:])
        assert torch.all(torch.softmax(after[head], dim=1) > 0)
    for old, parameter in zip(params_before, net.parameters()):
        assert torch.equal(old, parameter)

    sampled = torch.tensor([[0, 1, 2, 0, 1, 0, 0, 0, 0, 0, 0, 0]])
    row = acts_to_rows(sampled, torch.device("cpu")).clone()
    apply_diamond11_turn_probability_prior(
        net, 0, 0.001, DIAMOND11_TURN_RECOVERY_PROB)
    assert torch.equal(row, acts_to_rows(sampled, torch.device("cpu")))


def test_diamond_visible_center_prior_is_public_routed_and_sample_only():
    torch.manual_seed(122)
    net = ChainPolicy()
    planes = torch.rand(8, NCH, CAM_H, CAM_W)
    planes[:, -NPLANES + 10].zero_()
    # left, right, above, below, centered, wrong stage, wrong held, absent
    points = ((CY, 10), (CY, 50), (5, CX), (30, CX),
              (CY, CX), (CY, 10), (CY, 50))
    for lane, (y, x) in enumerate(points):
        planes[lane, -NPLANES + 10, y, x] = 1
    scalars = torch.rand(8, NSCAL)
    scalars[:, 0] = 30 / (N_STAGES - 1)
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[5, 0] = 31 / (N_STAGES - 1)
    scalars[6, -PUBLIC_CONDITION_DIM] = 0.0
    stages = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    targets, watched = public_diamond_center_targets(
        planes, scalars, stages)
    assert watched.tolist() == [True, True, True, True,
                                False, False, False, False]
    assert targets[:4].tolist() == [
        [0, 1, CAMERA_SCALE_FINE_ACTION],
        [2, 1, CAMERA_SCALE_FINE_ACTION],
        [1, 0, CAMERA_SCALE_FINE_ACTION],
        [1, 2, CAMERA_SCALE_FINE_ACTION],
    ]

    with torch.no_grad():
        before, _ = net(planes, scalars)
    params_before = [p.detach().clone() for p in net.parameters()]
    for head in DIAMOND_VISIBLE_CENTER_HEADS:
        first, requested1 = apply_diamond_visible_center_probability_prior(
            net, 30, head, 0.001, DIAMOND_BAND_NOJUMP_RECOVERY_PROB)
        second, requested2 = apply_diamond_visible_center_probability_prior(
            net, 30, head, 0.001, DIAMOND_BAND_NOJUMP_RECOVERY_PROB)
        assert first == second == OPTION_PRIOR_MAX_LOGIT_STEP
        assert requested1 > first and requested2 > second
    with torch.no_grad():
        after, _ = net(planes, scalars)
    expected_delta = 2 * OPTION_PRIOR_MAX_LOGIT_STEP
    for head in range(len(HEADS)):
        assert torch.equal(after[head][4:], before[head][4:])
        for lane in range(4):
            for action in range(HEADS[head]):
                delta = after[head][lane, action] - before[head][lane, action]
                changed = False
                if head in DIAMOND_VISIBLE_CENTER_HEADS:
                    target_column = DIAMOND_VISIBLE_CENTER_HEADS.index(head)
                    changed = action == targets[lane, target_column]
                if changed:
                    assert torch.isclose(delta, torch.tensor(expected_delta))
                else:
                    assert float(delta) == 0.0
            assert torch.all(torch.softmax(after[head][lane], dim=0) > 0)
    for old, parameter in zip(params_before, net.parameters()):
        assert torch.equal(old, parameter)

    sampled = torch.tensor([[2, 0, 2, 1, 0, 1, 13, 1, 9, 2, 27, 8]])
    row_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    apply_diamond_visible_center_probability_prior(
        net, 30, 0, 0.001, DIAMOND_BAND_NOJUMP_RECOVERY_PROB)
    assert torch.equal(row_before,
                       acts_to_rows(sampled, torch.device("cpu")))

    # Magnitude is an explicit sampled head, not a target-selected decoder.
    # The same direction sample yields three supported public action rows.
    samples = torch.tensor([
        [2, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [2, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [2, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2],
    ])
    rows = acts_to_rows(samples, torch.device("cpu")).clone()
    torch.testing.assert_close(
        rows[:, 2], torch.tensor([15.0 * scale for scale in CAMERA_SCALES],
                                 dtype=torch.float64))
    torch.testing.assert_close(
        rows[:, 3], torch.tensor([-10.0 * scale for scale in CAMERA_SCALES],
                                 dtype=torch.float64))
    assert rows[0, 2] == 0.9375
    assert rows[0, 3] == -0.625
    for sampled_row, raw_row in zip(samples.tolist(), rows):
        decoded = decode_sampled_action(sampled_row)
        assert decoded["dyaw"] == float(raw_row[2])
        assert decoded["dpitch"] == float(raw_row[3])
    assert torch.all(torch.softmax(after[CAMERA_SCALE_HEAD], dim=1) > 0)


def test_diamond11_strip_turn_prior_is_public_bounded_and_sample_only():
    torch.manual_seed(130)
    net = ChainPolicy()
    planes = torch.zeros(4, NCH, CAM_H, CAM_W)
    scalars = torch.rand(4, NSCAL)
    scalars[:, 0] = torch.tensor([35, 35, 34, 35]) / (N_STAGES - 1)
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[:, BASE_NSCAL - 2] = 5.0 / 64.0
    scalars[:, -PUBLIC_CONDITION_DIM] = torch.tensor([1., 1., 1., 0.])
    scalars[:, -1] = torch.tensor([1.5, 2.0, 1.5, 1.5])
    stages = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    assert public_diamond11_strip_turn(
        scalars, stages).tolist() == [True, True, False, False]
    assert public_diamond11_strip_turn_targets(scalars).tolist() == \
        [0, 2, 0, 0]
    with torch.no_grad():
        before, _ = net(planes, scalars)
    first, requested1 = apply_diamond11_strip_turn_probability_prior(
        net, 0.001, DIAMOND11_STRIP_TURN_RECOVERY_PROB)
    second, requested2 = apply_diamond11_strip_turn_probability_prior(
        net, 0.001, DIAMOND11_STRIP_TURN_RECOVERY_PROB)
    assert first == second == OPTION_PRIOR_MAX_LOGIT_STEP
    assert requested1 > first and requested2 > second
    with torch.no_grad():
        after, _ = net(planes, scalars)
    expected = 2 * OPTION_PRIOR_MAX_LOGIT_STEP
    assert torch.isclose(after[0][0, 0] - before[0][0, 0],
                         torch.tensor(expected))
    assert torch.isclose(after[0][1, 2] - before[0][1, 2],
                         torch.tensor(expected))
    for lane in range(4):
        for head in range(len(HEADS)):
            if head == 0 and lane in (0, 1):
                target = (0, 2)[lane]
                for action in range(HEADS[head]):
                    if action != target:
                        assert float(after[head][lane, action]
                                     - before[head][lane, action]) == 0.0
            else:
                assert torch.equal(after[head][lane], before[head][lane])
            assert torch.all(torch.softmax(after[head][lane], dim=0) > 0)
    sampled = torch.tensor([[1, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 5]])
    row_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    apply_diamond11_strip_turn_probability_prior(
        net, 0.001, DIAMOND11_STRIP_TURN_RECOVERY_PROB)
    assert torch.equal(row_before,
                       acts_to_rows(sampled, torch.device("cpu")))

    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        loaded = ChainPolicy()
        assert load_policy_state(loaded, tmp.name, "cpu") == []
    with torch.no_grad():
        expected, _ = net(planes, scalars)
        actual, _ = loaded(planes, scalars)
    for expected_head, actual_head in zip(expected, actual):
        assert torch.equal(expected_head, actual_head)


def test_table_disengage_prior_is_public_routed_bounded_and_sample_only():
    torch.manual_seed(124)
    net = ChainPolicy()
    planes = torch.rand(7, NCH, CAM_H, CAM_W)
    scalars = torch.rand(7, NSCAL)
    scalars[:, 0] = 34 / (N_STAGES - 1)
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[:, PUBLIC_CONTAINER_INDEX] = 1.0
    scalars[:, WORKSTATION_BEGIN:WORKSTATION_END].zero_()
    scalars[:, WORKSTATION_BEGIN] = 1.0
    # At/open-pose and anchor-ahead both route backward; anchor-behind routes
    # forward. The latter two are current egocentric public-memory features.
    scalars[1, WORKSTATION_BEGIN + 1] = 0.25
    scalars[2, WORKSTATION_BEGIN + 1] = -0.25
    scalars[3, 0] = 33 / (N_STAGES - 1)       # wrong option
    scalars[4, -PUBLIC_CONDITION_DIM] = 0.0   # wrong held item
    scalars[5, WORKSTATION_BEGIN] = 0.0       # invalid table memory
    scalars[6, WORKSTATION_BEGIN] = 0.0
    scalars[6, WORKSTATION_BEGIN + 5] = 1.0   # furnace memory is irrelevant
    stages = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    targets, watched = public_table_disengage_forward_targets(
        scalars, stages)
    assert targets[:3].tolist() == [0, 0, 2]
    assert watched.tolist() == [True, True, True, False,
                                False, False, False]

    with torch.no_grad():
        before, _ = net(planes, scalars)
    probability_sum = torch.zeros(N_STAGES)
    count_sum = torch.zeros(N_STAGES)
    accumulate_table_disengage_probability(
        probability_sum, count_sum, before, scalars, stages)
    expected_probability = torch.softmax(
        before[TABLE_DISENGAGE_HEAD], dim=1)[watched] \
        .gather(1, targets[watched, None]).sum()
    assert torch.equal(probability_sum[34], expected_probability)
    assert float(count_sum[34]) == int(watched.sum()) == 3
    assert 0.0 <= float(probability_sum[34] / count_sum[34]) <= 1.0
    # A changed next-chunk lane mask contributes its own matching numerator
    # and denominator; stale membership cannot leak into reported odds.
    changed_scalars = scalars.clone()
    changed_scalars[0, 0] = 33 / (N_STAGES - 1)
    changed_scalars[5, WORKSTATION_BEGIN] = 1.0
    changed_stages = torch.round(
        changed_scalars[:, 0] * (N_STAGES - 1)).long()
    with torch.no_grad():
        changed_logits, _ = net(planes, changed_scalars)
    changed_targets, changed_watched = \
        public_table_disengage_forward_targets(
            changed_scalars, changed_stages)
    accumulate_table_disengage_probability(
        probability_sum, count_sum, changed_logits, changed_scalars,
        changed_stages)
    changed_expected = torch.softmax(
        changed_logits[TABLE_DISENGAGE_HEAD], dim=1)[changed_watched] \
        .gather(1, changed_targets[changed_watched, None]).sum()
    torch.testing.assert_close(
        probability_sum[34], expected_probability + changed_expected,
        rtol=0, atol=2e-7)
    assert float(count_sum[34]) == 3 + int(changed_watched.sum())
    assert 0.0 <= float(probability_sum[34] / count_sum[34]) <= 1.0
    assert torch.count_nonzero(probability_sum).item() == 1
    assert torch.count_nonzero(count_sum).item() == 1
    params_before = [parameter.detach().clone()
                     for parameter in net.parameters()]
    first, requested1 = apply_table_disengage_probability_prior(
        net, 34, 0.001, TABLE_DISENGAGE_RECOVERY_PROB)
    second, requested2 = apply_table_disengage_probability_prior(
        net, 34, 0.001, TABLE_DISENGAGE_RECOVERY_PROB)
    assert first == second == OPTION_PRIOR_MAX_LOGIT_STEP
    assert requested1 > first and requested2 > second
    with torch.no_grad():
        after, _ = net(planes, scalars)

    expected_delta = 2 * OPTION_PRIOR_MAX_LOGIT_STEP
    for head in range(len(HEADS)):
        assert torch.equal(after[head][3:], before[head][3:])
        for lane in range(3):
            for action in range(HEADS[head]):
                delta = after[head][lane, action] - before[head][lane, action]
                changed = (head == TABLE_DISENGAGE_HEAD
                           and action == targets[lane])
                if changed:
                    assert torch.isclose(delta, torch.tensor(expected_delta))
                else:
                    assert float(delta) == 0.0
            assert torch.all(torch.softmax(after[head][lane], dim=0) > 0)
    for old, parameter in zip(params_before, net.parameters()):
        assert torch.equal(old, parameter)

    sampled = torch.tensor([[2, 0, 2, 1, 0, 1, 13, 1, 9, 2, 27, 8]])
    row_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    apply_table_disengage_probability_prior(
        net, 34, 0.001, TABLE_DISENGAGE_RECOVERY_PROB)
    assert torch.equal(row_before,
                       acts_to_rows(sampled, torch.device("cpu")))

    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        loaded = ChainPolicy()
        assert load_policy_state(loaded, tmp.name, "cpu") == []
    with torch.no_grad():
        expected, _ = net(planes, scalars)
        actual, _ = loaded(planes, scalars)
    for expected_head, actual_head in zip(expected, actual):
        assert torch.equal(expected_head, actual_head)


def test_stage24_ordinary_table_gui_is_not_emergency_dismantle():
    """Only a public sampled placement phase can enter table dismantle."""
    stages = torch.tensor([24, 24, 23, 24])
    scalars = torch.zeros(4, NSCAL)
    scalars[:, 0] = stages.float() / (N_STAGES - 1)
    scalars[:, PUBLIC_CONTAINER_INDEX] = 1.0
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[:, 6 + IX_SPICK] = 1.0 / 15.0
    scalars[:, WORKSTATION_BEGIN] = 1.0
    scalars[1, -1] = RECRAFT_TABLE_DISMANTLE_PHASE / 2.0
    scalars[3, -PUBLIC_CONDITION_DIM] = 0.0
    ordinary_targets, ordinary_watched = \
        public_table_disengage_forward_targets(scalars, stages)
    emergency_watched = public_recraft_table_disengage_condition(
        scalars, stages)
    assert ordinary_targets.tolist() == [0, 0, 0, 0]
    assert ordinary_watched.tolist() == [True, False, False, False]
    assert emergency_watched.tolist() == [False, True, False, False]

    status = np.zeros((1, 23), dtype=np.int32)
    status[0, IX_IRONORE] = 6
    status[0, IX_SPICK] = 1
    status[0, IX_HELD] = 274
    cam = np.zeros((1, CAM_H, CAM_W), dtype=np.uint8)
    depth = np.zeros((1, CAM_H, CAM_W), dtype=np.uint8)
    pose = np.zeros((1, 5), dtype=np.float32)
    stage = np.asarray([24], dtype=np.int64)
    replicas = [PublicStaircaseMemory(1), PublicStaircaseMemory(1)]
    opened = status.copy()
    opened[0, IX_CONTAINER] = 1
    for replica in replicas:
        replica.reset(np.asarray([0]), np.asarray([2], dtype=np.uint8),
                      status, cam, depth, pose, stage)
        replica.observe(opened, cam, depth, pose, stage)
        assert replica.export().tolist() == [0]
    assert np.array_equal(replicas[0].features(), replicas[1].features())

    # A policy-earned placement phase enters direct sampled dismantling while
    # the GUI is open. Trainer/evaluator replicas route identically and never
    # take the old six-block backward-close detour.
    placed_replicas = [PublicStaircaseMemory(1), PublicStaircaseMemory(1)]
    for replica in placed_replicas:
        replica.reset(
            np.asarray([0]),
            np.asarray([RECRAFT_TABLE_PLACED_PHASE], dtype=np.uint8),
            opened, cam, depth, pose, stage)
        assert replica.export().tolist() == [
            RECRAFT_TABLE_DISMANTLE_PHASE]
    assert np.array_equal(placed_replicas[0].features(),
                          placed_replicas[1].features())

    net = ChainPolicy()
    planes = torch.zeros(4, NCH, CAM_H, CAM_W)
    with torch.no_grad():
        before, _ = net(planes, scalars)
    sampled = torch.tensor([[2, 0, 2, 1, 0, 1, 0, 1, 4, 0, 0, 0, 2]])
    sampled_rows = acts_to_rows(sampled, torch.device("cpu")).clone()
    delta, _requested = apply_table_disengage_probability_prior(
        net, 24, 0.001, TABLE_DISENGAGE_RECOVERY_PROB)
    assert delta > 0.0
    with torch.no_grad():
        after, _ = net(planes, scalars)
    for head in range(len(HEADS)):
        for lane in range(4):
            difference = after[head][lane] - before[head][lane]
            if head == TABLE_DISENGAGE_HEAD and lane == 0:
                assert torch.count_nonzero(difference).item() == 1
                assert difference[ordinary_targets[lane]] > 0.0
            else:
                assert torch.equal(difference, torch.zeros_like(difference))
        assert torch.all(torch.softmax(after[head], dim=1) > 0)
    assert torch.equal(sampled_rows,
                       acts_to_rows(sampled, torch.device("cpu")))


def test_stage24_recraft_table_close_is_public_joint_and_sample_only():
    """A sampled replacement pick clears and exits its blocked table GUI."""
    torch.manual_seed(1241)
    net = ChainPolicy()
    for parameter in net.parameters():
        parameter.data.zero_()
    planes = torch.zeros(6, NCH, CAM_H, CAM_W)
    scalars = torch.zeros(6, NSCAL)
    stages = torch.tensor([24, 24, 23, 24, 24, 24])
    scalars[:, 0] = stages.float() / (N_STAGES - 1)
    scalars[:, PUBLIC_CONTAINER_INDEX] = 1.0
    scalars[:, 6 + IX_SPICK] = 1.0 / 15.0
    scalars[:, WORKSTATION_BEGIN] = 1.0
    scalars[:, -1] = RECRAFT_TABLE_DISMANTLE_PHASE / 2.0
    for lane in (0, 1):
        scalars[lane, BASE_NSCAL + 6 * 2] = 274.0 / 1024.0
        scalars[lane, BASE_NSCAL + 6 * 2 + 1] = 1.0 / 64.0
    scalars[3, 6 + IX_SPICK] = 0.0
    scalars[4, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[4, 6 + IX_TABLE] = 1.0 / 64.0
    scalars[5, WORKSTATION_BEGIN] = 0.0
    condition = public_recraft_table_disengage_condition(scalars, stages)
    assert condition.tolist() == [True, True, False, False, False, True]
    equipment_targets, equipment_watched = \
        public_equipment_reacquire_targets(scalars, stages)
    assert equipment_targets[0].tolist() == [7, 0, -1]
    assert equipment_targets[1].tolist() == [7, 0, -1]
    assert not equipment_watched[2:].any()
    # The measured one-block corridor requires dismantling the publicly
    # centered emergency table. Wrong semantic class receives no attack gain.
    planes[:, -NPLANES + 6, CY, CX] = 1.0
    planes[:, -NPLANES + 7, CY, CX] = 4.0 / 255.0
    planes[0, -NPLANES + 5, CY, CX - 1] = 1.0
    targets, watched = public_furnace_close_continuity_targets(
        planes, scalars, stages)
    assert watched.tolist() == condition.tolist()
    assert targets[0].tolist() == [0, 1, 1, 0, 0, 0, 0]
    assert targets[1].tolist() == [1, 1, 1, 0, 0, 0, 0]
    # When the table is off-camera, only the agent-owned GUI-open yaw delta
    # routes a bounded turn. Wrong stage is unwatched, and a delta inside the
    # tolerance is already neutral.
    table_open_yaw_feature = (WORKSTATION_BEGIN
                              + WORKSTATION_LEGACY_FEATURE_DIM
                              + WORKSTATION_ORIENTATION_FEATURE_DIM)
    scalars[1, table_open_yaw_feature] = -30.0 / 180.0
    scalars[2, table_open_yaw_feature] = 30.0 / 180.0
    yaw_targets, yaw_watched = public_furnace_close_continuity_targets(
        planes, scalars, stages)
    assert yaw_targets[1, 0] == 2
    assert not yaw_watched[2]
    scalars[1, table_open_yaw_feature] = 10.0 / 180.0
    neutral_targets, _ = public_furnace_close_continuity_targets(
        planes, scalars, stages)
    assert neutral_targets[1, 0] == 1
    scalars[1, table_open_yaw_feature] = 0.0
    planes[0, -NPLANES + 5, CY, CX - 1] = 0.0
    planes[0, -NPLANES + 5, CY, CX] = 1.0
    targets, watched = public_furnace_close_continuity_targets(
        planes, scalars, stages)
    assert targets[0].tolist() == [1, 1, 1, 0, 1, 0, 0]
    planes[0, -NPLANES + 7, CY, CX] = 6.0 / 255.0
    targets, watched = public_furnace_close_continuity_targets(
        planes, scalars, stages)
    assert targets[0].tolist() == [1, 1, 1, 0, 1, 0, 0]
    # Public semantic contact stays productive beyond the old nine-block
    # diagnostic cutoff; every depth beyond ordinary reach routes approach.
    planes[0, -NPLANES + 7, CY, CX] = 20.0 / 255.0
    far_targets, _ = public_furnace_close_continuity_targets(
        planes, scalars, stages)
    assert far_targets[0].tolist() == [1, 1, 2, 0, 0, 0, 0]
    planes[0, -NPLANES + 7, CY, CX] = 4.0 / 255.0

    # Once a sampled reachable attack produces a public dig transition, the
    # bounded temporal phase holds neutral camera/movement and continues
    # sampled attack even if the semantic pixel shifts. Wrong-stage phase
    # state is untouched, and closure ends the public condition.
    planes[0, -NPLANES + 5, CY, CX] = 0.0
    planes[0, -NPLANES + 6, CY, CX] = 0.0
    scalars[:, -1] = RECRAFT_TABLE_BREAK_PHASE / 2.0
    progress_targets, progress_watched = \
        public_furnace_close_continuity_targets(
            planes, scalars, stages)
    assert progress_watched.tolist() == condition.tolist()
    assert progress_targets[0].tolist() == [1, 1, 1, 0, 1, 0, 0]
    assert progress_targets[2].tolist() == [1, 1, 1, 0, 0, 0, 0]
    scalars[0, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[0, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[0, -1] = RECRAFT_TABLE_TURN_LEFT_PHASE / 2.0
    heading_restore = public_recraft_heading_restore_condition(
        scalars, stages)
    assert heading_restore.tolist() == [True, False, False,
                                        False, False, False]
    restore_targets, restore_watched = \
        public_furnace_close_continuity_targets(planes, scalars, stages)
    assert restore_watched[0]
    assert restore_targets[0].tolist() == [0, 1, 1, 0, 0, 0, 0]
    # Serialized post-close turn phases are driven only by the closed-GUI
    # public heading-restoration condition. Other GUI-open rows cannot inherit
    # the emergency path merely because their numeric phase happens to match.
    scalars[:, -1] = RECRAFT_TABLE_TURN_PHASE / 2.0
    planes[0, -NPLANES + 3, CY, CX] = 1.0
    targets, watched = public_furnace_close_continuity_targets(
        planes, scalars, stages)
    assert watched.tolist() == [True, False, False, False, False, False]
    turn_targets = [2, 1, 1, 0, 0, 0, 0]
    assert targets[0].tolist() == turn_targets
    scalars[:, -1] = RECRAFT_TABLE_TURN_LEFT_PHASE / 2.0
    left_targets, left_watched = public_furnace_close_continuity_targets(
        planes, scalars, stages)
    assert left_watched.tolist() == [True, False, False,
                                     False, False, False]
    assert left_targets[0].tolist() == [0, 1, 1, 0, 0, 0, 0]

    # Recreate the certified GUI-open dismantle observation for the network
    # logit and sampled-row authority checks below.
    scalars[0, PUBLIC_CONTAINER_INDEX] = 1.0
    scalars[0, -PUBLIC_CONDITION_DIM] = 0.0
    scalars[:, -1] = RECRAFT_TABLE_DISMANTLE_PHASE / 2.0
    planes[0, -NPLANES + 5, CY, CX] = 1.0
    planes[0, -NPLANES + 6, CY, CX] = 1.0
    condition = public_recraft_table_disengage_condition(scalars, stages)
    targets, watched = public_furnace_close_continuity_targets(
        planes, scalars, stages)
    assert watched.tolist() == condition.tolist()

    with torch.no_grad():
        logits, _ = net(planes, scalars)
    guarded = {
        head: column for column, (head, _action) in enumerate(
            FURNACE_CLOSE_CONTINUITY_HEAD_ACTIONS)}
    for lane in range(6):
        for head, column in guarded.items():
            target = int(targets[lane, column])
            expected = (RECRAFT_TABLE_DISENGAGE_GAIN
                        if condition[lane] else 0.0)
            assert float(logits[head][lane, target]) == expected
            for action in range(HEADS[head]):
                if action != target:
                    assert float(logits[head][lane, action]) == 0.0
            assert torch.all(torch.softmax(logits[head][lane], dim=0) > 0)
    sampled = torch.tensor([[2, 0, 2, 1, 1, 1, 0, 1, 4, 0, 0, 0, 2]])
    row_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    with torch.no_grad():
        net(planes[:1], scalars[:1])
    assert torch.equal(row_before,
                       acts_to_rows(sampled, torch.device("cpu")))


    # Reproduce the measured failure mode: an option-local visual/base logit
    # can exceed the former fixed +16 gain. Phase 15 must restore every joint
    # target marginal to the documented finite floor, keep all alternatives
    # supported, preserve an unrelated option bit-exactly, and never touch an
    # action row that was already sampled.
    collapsed_scalars = scalars.clone()
    collapsed_scalars[:, -1] = RECRAFT_TABLE_BREAK_PHASE / 2.0
    collapsed_planes = torch.zeros_like(planes)
    collapsed_targets, collapsed_watched = \
        public_furnace_close_continuity_targets(
            collapsed_planes, collapsed_scalars, stages)
    with torch.no_grad():
        baseline_logits, _ = net(collapsed_planes, collapsed_scalars)
        for column, (head, _action) in enumerate(
                FURNACE_CLOSE_CONTINUITY_HEAD_ACTIONS):
            target = int(collapsed_targets[0, column])
            wrong = (target + 1) % HEADS[head]
            net.option_biases[24][HEAD_OFFSETS[head] + wrong] = 40.0
        repaired_logits, _ = net(collapsed_planes, collapsed_scalars)
    assert collapsed_watched.tolist() == condition.tolist()
    for column, (head, _action) in enumerate(
            FURNACE_CLOSE_CONTINUITY_HEAD_ACTIONS):
        for lane in np.flatnonzero(collapsed_watched.numpy()):
            target = int(collapsed_targets[lane, column])
            probabilities = torch.softmax(repaired_logits[head][lane], dim=0)
            assert float(probabilities[target]) >= \
                RECRAFT_TABLE_CONTINUITY_PROB_FLOOR - 1e-5
            assert torch.all(probabilities > 0)
        # Lane two is stage 23 and therefore does not see either the option-24
        # collapse or its phase-15 correction.
        assert torch.equal(repaired_logits[head][2], baseline_logits[head][2])
    assert torch.equal(row_before,
                       acts_to_rows(sampled, torch.device("cpu")))


def test_stage24_recraft_table_recovery_survives_gui_close():
    """Distance closure retains dismantle until public item recovery."""
    status = np.zeros((1, 23), dtype=np.int32)
    status[0, IX_IRONORE] = 8
    status[0, IX_SPICK] = 1
    status[0, IX_HELD] = 274
    status[0, IX_CONTAINER] = 1
    cam = np.zeros((1, CAM_H, CAM_W), dtype=np.uint8)
    cam[0, CY, CX] = 58
    depth = np.zeros((1, CAM_H, CAM_W), dtype=np.uint8)
    depth[0, CY, CX] = 4
    pose = np.zeros((1, 5), dtype=np.float32)
    stage = np.asarray([24], dtype=np.int64)

    # Trainer and evaluator replicas start from the same policy-generated
    # public phase. Destruction closes the GUI before the ordinary drop pickup
    # delay expires, so both hold the bounded stationary phase first.
    replicas = [PublicStaircaseMemory(1), PublicStaircaseMemory(1)]
    closed = status.copy()
    closed[0, IX_CONTAINER] = 0
    for replica in replicas:
        replica.reset(
            np.asarray([0]),
            np.asarray([RECRAFT_TABLE_DISMANTLE_PHASE], dtype=np.uint8),
            status, cam, depth, pose, stage)
        replica.observe(closed, cam, depth, pose, stage)
        assert replica.export().tolist() == [
            RECRAFT_TABLE_CLOSE_PHASE]
    assert np.array_equal(replicas[0].features(), replicas[1].features())

    # A genuine current-table increment during the public grace resumes
    # immediately. Without it, the deterministic public timer enters the
    # recovery head phase after exactly the documented decision count.
    pickup = PublicStaircaseMemory(1)
    pickup.reset(
        np.asarray([0]),
        np.asarray([RECRAFT_TABLE_DISMANTLE_PHASE], dtype=np.uint8),
        status, cam, depth, pose, stage)
    pickup.observe(closed, cam, depth, pose, stage)
    collected = closed.copy()
    collected[0, IX_TABLE] = 1
    pickup.observe(collected, cam, depth, pose, stage)
    assert pickup.export().tolist() == [0]
    for _ in range(RECRAFT_TABLE_PICKUP_GRACE_DECISIONS - 2):
        for replica in replicas:
            replica.observe(closed, cam, depth, pose, stage)
            assert replica.export().tolist() == [
                RECRAFT_TABLE_CLOSE_PHASE]
    for replica in replicas:
        replica.observe(closed, cam, depth, pose, stage)
        assert replica.export().tolist() == [
            RECRAFT_TABLE_RECOVERY_HEAD_PHASE]
    assert np.array_equal(replicas[0].features(), replicas[1].features())

    # The recovery climb advances only from public pitch/open-ray/pose
    # transitions, then cycles for another cell. No action sample is read.
    head_pose = pose.copy()
    head_pose[0, 4] = RECRAFT_TABLE_HEAD_PITCH
    foot_pose = pose.copy()
    foot_pose[0, 4] = RECRAFT_TABLE_FOOT_PITCH
    moved_pose = foot_pose.copy()
    moved_pose[0, 0] = FURNACE_EXIT_ADVANCE_DISTANCE + 0.1
    # Depth uses the public quarter-block ABI. A solid face at depth six is
    # still reachable and must keep the recovery head phase active. Only a
    # face beyond the shared depth-19 attack reach may advance the phase.
    # This guards the measured hier395 head/foot/advance descent loop.
    blocked = PublicStaircaseMemory(1)
    blocked_cam = np.zeros_like(cam)
    blocked_cam[0, CY, CX] = 1
    blocked_depth = np.zeros_like(depth)
    blocked_depth[0, CY, CX] = 6
    blocked.reset(
        np.asarray([0]),
        np.asarray([RECRAFT_TABLE_RECOVERY_HEAD_PHASE], dtype=np.uint8),
        closed, blocked_cam, blocked_depth, pose, stage)
    blocked.observe(closed, blocked_cam, blocked_depth, head_pose, stage)
    assert blocked.export().tolist() == [
        RECRAFT_TABLE_RECOVERY_HEAD_PHASE]
    mined_head = closed.copy()
    mined_head[0, IX_COBBLE] = 1
    blocked.observe(
        mined_head, blocked_cam, blocked_depth, head_pose, stage)
    assert blocked.export().tolist() == [
        RECRAFT_TABLE_RECOVERY_FOOT_PHASE]
    blocked.observe(
        mined_head, blocked_cam, blocked_depth, foot_pose, stage)
    assert blocked.export().tolist() == [
        RECRAFT_TABLE_RECOVERY_FOOT_PHASE]
    mined_foot = mined_head.copy()
    mined_foot[0, IX_COBBLE] = 2
    blocked.observe(
        mined_foot, blocked_cam, blocked_depth, foot_pose, stage)
    assert blocked.export().tolist() == [
        RECRAFT_TABLE_RECOVERY_ADVANCE_PHASE]

    open_ray = PublicStaircaseMemory(1)
    open_depth = blocked_depth.copy()
    open_depth[0, CY, CX] = PUBLIC_ATTACK_REACH_DEPTH + 1
    open_ray.reset(
        np.asarray([0]),
        np.asarray([RECRAFT_TABLE_RECOVERY_HEAD_PHASE], dtype=np.uint8),
        closed, blocked_cam, open_depth, pose, stage)
    open_ray.observe(closed, blocked_cam, open_depth, head_pose, stage)
    assert open_ray.export().tolist() == [
        RECRAFT_TABLE_RECOVERY_FOOT_PHASE]

    # The item can land beyond pickup reach in a sloped shaft. The same
    # public >=90%-dig then reset+receded-ray certificate used by the legal
    # stage-24 staircase must advance one recovery ray without inventing a
    # cobblestone pickup. It is phase-local and cannot replay without another
    # genuine progress cycle.
    receded = PublicStaircaseMemory(1)
    progress = closed.copy()
    progress[0, IX_DIG] = FURNACE_PUBLIC_BREAK_MIN_DIG
    receded.reset(
        np.asarray([0]),
        np.asarray([RECRAFT_TABLE_RECOVERY_HEAD_PHASE], dtype=np.uint8),
        progress, blocked_cam, blocked_depth, pose, stage)
    reset_dig = closed.copy()
    receded_depth = blocked_depth.copy()
    receded_depth[0, CY, CX] += FURNACE_PUBLIC_BREAK_DEPTH_DELTA
    receded.observe(
        reset_dig, blocked_cam, receded_depth, head_pose, stage)
    assert receded.export().tolist() == [
        RECRAFT_TABLE_RECOVERY_FOOT_PHASE]
    receded.observe(
        reset_dig, blocked_cam, receded_depth, foot_pose, stage)
    assert receded.export().tolist() == [
        RECRAFT_TABLE_RECOVERY_FOOT_PHASE]
    foot_progress = reset_dig.copy()
    foot_progress[0, IX_DIG] = FURNACE_PUBLIC_BREAK_MIN_DIG
    receded.observe(
        foot_progress, blocked_cam, receded_depth, foot_pose, stage)
    second_receded = receded_depth.copy()
    second_receded[0, CY, CX] += FURNACE_PUBLIC_BREAK_DEPTH_DELTA
    receded.observe(
        reset_dig, blocked_cam, second_receded, foot_pose, stage)
    assert receded.export().tolist() == [
        RECRAFT_TABLE_RECOVERY_ADVANCE_PHASE]
    for replica in replicas:
        replica.observe(closed, np.zeros_like(cam), depth,
                        head_pose, stage)
        assert replica.export().tolist() == [
            RECRAFT_TABLE_RECOVERY_FOOT_PHASE]
        replica.observe(closed, np.zeros_like(cam), depth,
                        foot_pose, stage)
        assert replica.export().tolist() == [
            RECRAFT_TABLE_RECOVERY_ADVANCE_PHASE]
        replica.observe(closed, np.zeros_like(cam), depth,
                        moved_pose, stage)
        assert replica.export().tolist() == [
            RECRAFT_TABLE_RECOVERY_HEAD_PHASE]
    assert np.array_equal(replicas[0].features(), replicas[1].features())

    scalars = torch.zeros(5, NSCAL)
    stages = torch.tensor([24, 24, 24, 23, 24])
    scalars[:, 0] = stages.float() / (N_STAGES - 1)
    scalars[:, 6 + IX_SPICK] = 1.0 / 15.0
    scalars[:, -1] = RECRAFT_TABLE_RECOVERY_HEAD_PHASE / 2.0
    scalars[1, 6 + IX_TABLE] = 1.0 / 64.0
    scalars[2, 6 + IX_SPICK] = 0.0
    scalars[4, -1] = 0.0
    watched = public_recraft_table_disengage_condition(scalars, stages)
    assert watched.tolist() == [True, False, False, False, False]

    # The ordinary stage-24 ascent controller must not clamp emergency phase
    # 17 to its phase-two advance target. It remains active and unchanged for
    # the real public phases 0..2 only.
    workstation = BASE_NSCAL + INVENTORY_FEATURE_DIM
    scalars[0, workstation + 5] = 1.0
    scalars[0, workstation + 8] = 0.25
    scalars[0, -PUBLIC_CONDITION_DIM] = 1.0
    assert not public_furnace_return_excavation_condition(
        scalars, stages)[0]
    scalars[0, -1] = 0.0
    assert public_furnace_return_excavation_condition(
        scalars, stages)[0]
    scalars[0, -1] = RECRAFT_TABLE_RECOVERY_HEAD_PHASE / 2.0

    planes = torch.zeros(5, NCH, CAM_H, CAM_W)
    planes[0, -NPLANES + 5, CY, CX] = 1.0
    planes[0, -NPLANES + 6, CY, CX] = 1.0
    planes[0, -NPLANES + 7, CY, CX] = 4.0 / 255.0
    targets, target_watched = public_furnace_close_continuity_targets(
        planes, scalars, stages)
    assert target_watched.tolist() == watched.tolist()
    assert targets[0].tolist() == [1, 0, 1, 0, 1, 0, 0]

    # When the table is off-camera after distance closure, the public recovery
    # phase reuses the head/foot/advance staircase. It restores the remembered
    # opening yaw, clears the upper ray, then advances only after both rays.
    planes[0, -NPLANES + 5, CY, CX] = 0.0
    planes[0, -NPLANES + 3, CY, CX] = 1.0
    planes[0, -NPLANES + 6, CY, CX] = 1.0
    planes[0, -NPLANES + 7, CY, CX] = 6.0 / 255.0
    scalars[0, WORKSTATION_BEGIN] = 1.0
    scalars[0, -2] = RECRAFT_TABLE_HEAD_PITCH / 90.0
    head_targets, head_watched = \
        public_furnace_close_continuity_targets(planes, scalars, stages)
    assert head_watched[0]
    assert head_targets[0].tolist() == [1, 1, 1, 0, 1, 0, 0]
    planes[0, -NPLANES + 7, CY, CX] = \
        (PUBLIC_ATTACK_REACH_DEPTH + 1.0) / 255.0
    clear_targets, _ = public_furnace_close_continuity_targets(
        planes, scalars, stages)
    assert clear_targets[0].tolist() == [1, 1, 1, 0, 0, 0, 0]
    scalars[0, -1] = RECRAFT_TABLE_RECOVERY_ADVANCE_PHASE / 2.0
    advance_targets, _ = public_furnace_close_continuity_targets(
        planes, scalars, stages)
    assert advance_targets[0].tolist() == [1, 1, 2, 1, 0, 0, 0]
    scalars[0, -1] = RECRAFT_TABLE_CLOSE_PHASE / 2.0
    scalars[0, PUBLIC_CONTAINER_INDEX] = 1.0
    close_targets, _ = public_furnace_close_continuity_targets(
        planes, scalars, stages)
    assert close_targets[0].tolist() == [1, 1, 2, 0, 0, 0, 0]
    scalars[0, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[0, -1] = RECRAFT_TABLE_RECOVERY_HEAD_PHASE / 2.0
    scalars[0, -2] = 0.0

    # A genuine public 0 -> 1 table-item increment is the only recovery
    # transition. It ends dismantle identically in trainer and evaluator.
    recovered = closed.copy()
    recovered[0, IX_TABLE] = 1
    for replica in replicas:
        replica.observe(recovered, cam, depth, moved_pose, stage)
        assert replica.export().tolist() == [0]
    assert np.array_equal(replicas[0].features(), replicas[1].features())

    # Forward conditioning changes future logits only. The already sampled
    # environment row remains authoritative and every action keeps support.
    net = ChainPolicy()
    sampled = torch.tensor([[2, 0, 2, 1, 1, 1, 0, 1, 4, 0, 0, 0, 2]])
    row_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    with torch.no_grad():
        logits, _ = net(planes, scalars)
    for head_logits in logits:
        assert torch.all(torch.softmax(head_logits, dim=1) > 0)
    assert torch.equal(row_before,
                       acts_to_rows(sampled, torch.device("cpu")))


def test_warm_checkpoint_path_accepts_basename_and_qualified_paths():
    """WARM never duplicates an existing rl/out qualification."""
    with tempfile.TemporaryDirectory() as root:
        out_dir = os.path.join(root, "c", "magma", "rl", "out")
        os.makedirs(out_dir)
        expected = os.path.join(out_dir, "policy.pt")
        assert resolve_warm_checkpoint_path(
            "policy.pt", out_dir) == expected
        assert resolve_warm_checkpoint_path(
            os.path.join("rl", "out", "policy.pt"), out_dir) == expected
        assert resolve_warm_checkpoint_path(
            os.path.join("c", "magma", "rl", "out", "policy.pt"),
            out_dir) == expected
        assert resolve_warm_checkpoint_path(expected, out_dir) == expected


def test_furnace_axis_prior_is_public_local_and_preserves_late_options():
    """Later furnace closure uses only the agent-owned open-pose axis."""
    torch.manual_seed(125)
    net = ChainPolicy()
    planes = torch.rand(8, NCH, CAM_H, CAM_W)
    scalars = torch.rand(8, NSCAL)
    scalars[:, WORKSTATION_BEGIN:WORKSTATION_END].zero_()
    scalars[:, -PUBLIC_CONDITION_DIM] = 0.0
    stages = torch.tensor([21, 21, 21, 26, 21, 21, 34, 35])
    scalars[:, 0] = stages.float() / (N_STAGES - 1)

    # Furnace lanes: at/wrong-side opening-yaw displacement first routes
    # backward. Once public backward displacement is positive, the current
    # egocentric anchor chooses whichever sampled direction continues away.
    # build_scal exports the public GUI-open bit, not the raw container id.
    scalars[:6, PUBLIC_CONTAINER_INDEX] = 1.0
    scalars[:5, WORKSTATION_BEGIN + 5] = 1.0
    scalars[1, WORKSTATION_BEGIN + 6] = -0.5
    scalars[1, WORKSTATION_BEGIN + 11] = -0.1
    scalars[2, WORKSTATION_BEGIN + 6] = -0.5
    scalars[2, WORKSTATION_BEGIN + 11] = 0.1
    scalars[2, WORKSTATION_BEGIN + WORKSTATION_LEGACY_FEATURE_DIM
            + WORKSTATION_ORIENTATION_FEATURE_DIM + 1] = 1.0
    scalars[3, WORKSTATION_BEGIN + 6] = 0.5
    scalars[3, WORKSTATION_BEGIN + 11] = 0.1
    scalars[4, PUBLIC_CONTAINER_INDEX] = 0.0  # already closed
    # Stage 34 retains the bounded legacy contract. Stage 35 is deliberately
    # excluded: its full distribution is learned by option_table_close.
    scalars[6:, PUBLIC_CONTAINER_INDEX] = 1.0
    scalars[6:, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[6:, WORKSTATION_BEGIN] = 1.0
    scalars[7, WORKSTATION_BEGIN + 1] = -0.25

    targets, watched = public_table_disengage_forward_targets(
        scalars, stages)
    assert targets.tolist() == [0, 0, 0, 0, 0, 0, 0, 2]
    assert watched.tolist() == [False, False, False, True,
                                False, False, True, False]

    with torch.no_grad():
        before, _ = net(planes, scalars)
    probability_sum = torch.zeros(N_STAGES)
    count_sum = torch.zeros(N_STAGES)
    accumulate_table_disengage_probability(
        probability_sum, count_sum, before, scalars, stages)
    assert count_sum[[21, 26, 34, 35]].tolist() == [0.0, 1.0, 1.0, 0.0]
    means = probability_sum[[26, 34]] / count_sum[[26, 34]]
    assert torch.all((means >= 0.0) & (means <= 1.0))

    sampled = torch.tensor([[2, 0, 2, 1, 0, 1, 13, 1, 9, 2, 27, 8]])
    sampled_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    first, requested1 = apply_table_disengage_probability_prior(
        net, 26, 0.001, TABLE_DISENGAGE_RECOVERY_PROB)
    second, requested2 = apply_table_disengage_probability_prior(
        net, 26, 0.001, TABLE_DISENGAGE_RECOVERY_PROB)
    assert first == second == OPTION_PRIOR_MAX_LOGIT_STEP
    assert requested1 > first and requested2 > second
    assert torch.equal(sampled_before,
                       acts_to_rows(sampled, torch.device("cpu")))

    with torch.no_grad():
        after, _ = net(planes, scalars)
    expected_delta = 2 * OPTION_PRIOR_MAX_LOGIT_STEP
    for head in range(len(HEADS)):
        # Option-local buffer rows make stage-21 and late table behavior exact.
        assert torch.equal(after[head][:3], before[head][:3])
        assert torch.equal(after[head][4:], before[head][4:])
        for lane in (3,):
            for action in range(HEADS[head]):
                delta = after[head][lane, action] - before[head][lane, action]
                changed = (head == TABLE_DISENGAGE_HEAD
                           and action == targets[lane])
                if changed:
                    assert torch.isclose(delta, torch.tensor(expected_delta))
                else:
                    assert float(delta) == 0.0
            assert torch.all(torch.softmax(after[head][lane], dim=0) > 0)


def test_stage24_public_dig_continuity_is_joint_bounded_and_sample_only():
    """A nearly broken public stone ray cannot be lost to camera jitter."""
    torch.manual_seed(1250)
    net = ChainPolicy()
    planes = torch.rand(8, NCH, CAM_H, CAM_W)
    scalars = torch.zeros(8, NSCAL)
    stages = torch.tensor([24, 24, 24, 24, 23, 24, 24, 24])
    scalars[:, 0] = stages.float() / (N_STAGES - 1)
    scalars[:, PUBLIC_CONTAINER_INDEX] = 0.0
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    phase = torch.tensor([0, 1, 0, 2, 0, 0, 0, 1], dtype=torch.float32)
    dig = torch.tensor([1, 1, 0, 1, 1, 1, 1, 0], dtype=torch.float32)
    scalars[:, -1] = (phase + dig * FURNACE_DIG_PHASE_OFFSET) / 2.0
    scalars[5, PUBLIC_CONTAINER_INDEX] = 1.0
    scalars[6, -PUBLIC_CONDITION_DIM] = 0.0

    watched = public_furnace_dig_continuity_condition(scalars, stages)
    assert watched.tolist() == [True, True, False, False,
                                False, False, False, False]
    targets, joint_watched = public_furnace_close_continuity_targets(
        planes, scalars, stages)
    assert joint_watched.tolist() == watched.tolist()
    expected = [1, 1, 1, 0, 1, 0, 0]
    assert targets[0].tolist() == expected
    assert targets[1].tolist() == expected

    # Removing only the fractional public dig marker leaves the frozen trunk,
    # option adapter, and every unwatched lane bit-exact. The active rows gain
    # only the seven documented target logits by one finite amount.
    baseline_scalars = scalars.clone()
    baseline_scalars[:2, -1] = phase[:2] / 2.0
    with torch.no_grad():
        before, _ = net(planes, baseline_scalars)
        after, _ = net(planes, scalars)
    target_by_head = {
        head: expected[column]
        for column, (head, _action) in enumerate(
            FURNACE_CLOSE_CONTINUITY_HEAD_ACTIONS)}
    for head in range(len(HEADS)):
        assert torch.equal(after[head][2:], before[head][2:])
        for lane in (0, 1):
            for action in range(HEADS[head]):
                delta = after[head][lane, action] - before[head][lane, action]
                if head in target_by_head and action == target_by_head[head]:
                    assert torch.isclose(
                        delta, torch.tensor(FURNACE_DIG_CONTINUITY_GAIN))
                else:
                    assert float(delta) == 0.0
            assert torch.all(torch.softmax(after[head][lane], dim=0) > 0)

    sampled = torch.tensor([[2, 0, 2, 1, 1, 1, 13, 1, 9, 1, 27, 8]])
    sampled_row = acts_to_rows(sampled, torch.device("cpu")).clone()
    public_furnace_dig_continuity_condition(scalars, stages)
    assert torch.equal(sampled_row,
                       acts_to_rows(sampled, torch.device("cpu")))

    # The same public status transition drives trainer/evaluator memory, while
    # durable export remains the original integer phase and reset clears an
    # in-flight marker that snapshot eligibility forbids.
    status = np.zeros((1, 23), dtype=np.int32)
    status[0, IX_SPICK] = 1
    status[0, IX_HELD] = 274
    status[0, IX_IRONORE] = 6
    status[0, IX_DIG] = 7
    cam = np.ones((1, CAM_H, CAM_W), dtype=np.int16)
    depth = np.full((1, CAM_H, CAM_W), 3, dtype=np.uint8)
    pose = np.zeros((1, 5), dtype=np.float32)
    trainer = PublicStaircaseMemory(1)
    evaluator = PublicStaircaseMemory(1)
    for replica in (trainer, evaluator):
        replica.reset(np.asarray([0]), np.asarray([1], dtype=np.uint8),
                      status, cam, depth, pose, np.asarray([24]))
    expected_feature = (1.0 + FURNACE_DIG_PHASE_OFFSET) / 2.0
    assert trainer.features()[0, 0] == expected_feature
    assert np.array_equal(trainer.features(), evaluator.features())
    assert trainer.export()[0] == 1
    status[0, IX_DIG] = 0
    trainer.observe(status, cam, depth, pose, np.asarray([24]))
    assert trainer.features()[0, 0] == 0.5


def test_furnace_close_continuity_is_public_joint_and_sample_only():
    """Stage-21 head/lower/advance control is finite and option-local."""
    torch.manual_seed(1251)
    net = ChainPolicy()
    planes = torch.rand(7, NCH, CAM_H, CAM_W)
    scalars = torch.rand(7, NSCAL)
    scalars[:, WORKSTATION_BEGIN:WORKSTATION_END].zero_()
    stages = torch.tensor([21, 21, 21, 21, 21, 21, 20])
    scalars[:, 0] = stages.float() / (N_STAGES - 1)
    scalars[:, PUBLIC_CONTAINER_INDEX] = 1.0
    scalars[:, WORKSTATION_BEGIN + 5] = 1.0
    scalars[:, -1] = torch.tensor([
        FURNACE_EXIT_HEAD_PHASE, FURNACE_EXIT_HEAD_PHASE,
        FURNACE_EXIT_FOOT_PHASE, FURNACE_EXIT_FOOT_PHASE,
        FURNACE_EXIT_ADVANCE_PHASE, FURNACE_EXIT_TURN_PHASE,
        FURNACE_EXIT_HEAD_PHASE,
    ]).float() / 2.0
    scalars[:, -2] = torch.tensor(
        [79.0, 0.0, 0.0, 40.0, 40.0, 40.0, 0.0]) / 90.0
    planes[:, -NPLANES + 6, CY, CX] = 1.0
    planes[:, -NPLANES + 7, CY, CX] = 3.0 / 255.0
    targets, watched = public_furnace_close_continuity_targets(
        planes, scalars, stages)
    assert watched.tolist() == [True, True, True, True, True, True, False]
    assert targets[0].tolist() == [1, 0, 1, 0, 0, 0, 0]
    assert targets[1].tolist() == [1, 1, 1, 0, 1, 0, 0]
    assert targets[2].tolist() == [1, 2, 1, 0, 0, 0, 0]
    assert targets[3].tolist() == [1, 1, 1, 0, 1, 0, 0]
    assert targets[4].tolist() == [1, 1, 2, 0, 0, 0, 0]
    assert targets[5].tolist() == [2, 1, 1, 0, 0, 0, 0]

    saved_prior = net.furnace_close_continuity_prior.detach().clone()
    with torch.no_grad():
        net.furnace_close_continuity_prior.zero_()
        before, _ = net(planes, scalars)
        net.furnace_close_continuity_prior.copy_(saved_prior)
        after, _ = net(planes, scalars)
    assert torch.all(saved_prior[:21] == 0)
    assert torch.all(saved_prior[22:] == 0)
    assert torch.all(saved_prior[21] == FURNACE_CLOSE_CONTINUITY_INITIAL_GAIN)
    required = set(FURNACE_CLOSE_CONTINUITY_HEAD_ACTIONS)
    for head in range(len(HEADS)):
        assert torch.equal(after[head][6:], before[head][6:])
        for lane in range(6):
            for action in range(HEADS[head]):
                delta = after[head][lane, action] - before[head][lane, action]
                target_by_head = {
                    owned_head: int(targets[lane, column])
                    for column, (owned_head, _owned_action) in enumerate(
                        FURNACE_CLOSE_CONTINUITY_HEAD_ACTIONS)}
                changed = head in target_by_head \
                    and action == target_by_head[head]
                if changed:
                    assert torch.isclose(delta, torch.tensor(
                        FURNACE_CLOSE_CONTINUITY_INITIAL_GAIN))
                else:
                    assert float(delta) == 0.0
            assert torch.all(torch.softmax(after[head][lane], dim=0) > 0)

    sampled = torch.tensor([[2, 0, 2, 1, 1, 1, 13, 1, 9, 1, 27, 8]])
    sampled_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    public_furnace_close_continuity_condition(scalars, stages)
    assert torch.equal(sampled_before,
                       acts_to_rows(sampled, torch.device("cpu")))
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        replay = ChainPolicy()
        assert load_policy_state(replay, tmp.name, "cpu") == []
    with torch.no_grad():
        replay_logits, _ = replay(planes, scalars)
    for expected, actual in zip(after, replay_logits):
        assert torch.equal(expected, actual)


def test_furnace_exit_phase_uses_only_public_history_and_is_bounded():
    n = 4
    memory = PublicStaircaseMemory(n)
    status = np.zeros((n, 23), dtype=np.int32)
    status[:, IX_CONTAINER] = [2, 2, 0, 2]
    stage = np.asarray([21, 20, 21, 21], dtype=np.int32)
    cam = np.ones((n, CAM_H, CAM_W), dtype=np.int16)
    depth = np.full((n, CAM_H, CAM_W), 3, dtype=np.uint8)
    pose = np.zeros((n, 5), dtype=np.float32)
    pose[:, 4] = [79.0, 0.0, 0.0, 0.0]
    memory.reset(np.arange(n), np.zeros(n, dtype=np.uint8), status, cam,
                 depth, pose, stage)
    assert memory.export().tolist() == [FURNACE_EXIT_HEAD_PHASE, 0, 0,
                                        FURNACE_EXIT_HEAD_PHASE]
    # The reset observation only establishes the public phase.
    assert not memory.observe(status, cam, depth, pose, stage).any()

    # Public depth is quarter-block encoded, so only a value beyond the
    # shared depth-19 attack reach enters lower clearance. Wrong stage/closed
    # GUI rows remain bit-exactly outside the state machine.
    pose[0, 4] = 0.0
    depth[0, CY, CX] = PUBLIC_ATTACK_REACH_DEPTH + 1
    changed = memory.observe(status, cam, depth, pose, stage)
    assert changed.tolist() == [True, False, False, False]
    assert memory.export().tolist() == [FURNACE_EXIT_FOOT_PHASE, 0, 0,
                                        FURNACE_EXIT_HEAD_PHASE]

    # The lower phase needs its public 40-degree ray before it can advance.
    assert not memory.observe(status, cam, depth, pose, stage).any()
    pose[0, 4] = 40.0
    assert memory.observe(status, cam, depth, pose, stage).tolist() == \
        [True, False, False, False]
    assert memory.export()[0] == FURNACE_EXIT_ADVANCE_PHASE
    pose[0, 0] += FURNACE_EXIT_ADVANCE_DISTANCE - 0.01
    assert not memory.observe(status, cam, depth, pose, stage).any()
    pose[0, 0] += 0.01
    assert memory.observe(status, cam, depth, pose, stage).tolist() == \
        [True, False, False, False]
    assert memory.export()[0] == FURNACE_EXIT_HEAD_PHASE

    # A blocked public advance makes exactly one bounded public-yaw change,
    # then retries head clearance.
    pose[3, 4] = 0.0
    depth[3, CY, CX] = PUBLIC_ATTACK_REACH_DEPTH + 1
    memory.observe(status, cam, depth, pose, stage)
    pose[3, 4] = 40.0
    memory.observe(status, cam, depth, pose, stage)
    assert memory.export()[3] == FURNACE_EXIT_ADVANCE_PHASE
    for _ in range(FURNACE_EXIT_ADVANCE_DECISIONS - 1):
        assert not memory.observe(status, cam, depth, pose, stage)[3]
    assert memory.observe(status, cam, depth, pose, stage)[3]
    assert memory.export()[3] == FURNACE_EXIT_TURN_PHASE
    pose[3, 3] += FURNACE_EXIT_TURN_YAW_DEGREES
    assert memory.observe(status, cam, depth, pose, stage)[3]
    assert memory.export()[3] == FURNACE_EXIT_HEAD_PHASE

    # Closing the GUI clears the option phase; a saved public phase roundtrip
    # is identical between trainer and evaluator instances.
    status[0, IX_CONTAINER] = 0
    memory.observe(status, cam, depth, pose, stage)
    assert memory.export()[0] == 0
    replicas = [PublicStaircaseMemory(1), PublicStaircaseMemory(1)]
    for replica in replicas:
        replica.reset(np.asarray([0]),
                      np.asarray([FURNACE_EXIT_FOOT_PHASE], dtype=np.uint8),
                      status[3:4], cam[3:4], depth[3:4], pose[3:4],
                      stage[3:4])
    assert np.array_equal(replicas[0].features(), replicas[1].features())
    assert replicas[0].export().tolist() == [FURNACE_EXIT_FOOT_PHASE]


def test_furnace_fuel_prior_is_public_bounded_and_sample_only():
    torch.manual_seed(126)
    net = ChainPolicy()
    planes = torch.rand(5, NCH, CAM_H, CAM_W)
    scalars = torch.rand(5, NSCAL)
    stages = torch.tensor([21, 21, 21, 20, 34])
    scalars[:, 0] = stages.float() / (N_STAGES - 1)
    scalars[:, PUBLIC_COAL_INDEX] = torch.tensor([1 / 15, 0, 1 / 15,
                                                  1 / 15, 1 / 15])
    scalars[:, PUBLIC_CONTAINER_INDEX] = torch.tensor([1, 1, 0, 1, 1])
    watched = public_furnace_fuel_noop_condition(scalars, stages)
    assert watched.tolist() == [True, False, False, False, False]

    with torch.no_grad():
        before, _ = net(planes, scalars)
    sampled = torch.tensor([[2, 0, 2, 1, 0, 1, 13, 1, 9, 1, 27, 8]])
    sampled_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    first, requested1 = apply_furnace_fuel_noop_probability_prior(
        net, 21, 0.001, FURNACE_FUEL_NOOP_RECOVERY_PROB)
    second, requested2 = apply_furnace_fuel_noop_probability_prior(
        net, 21, 0.001, FURNACE_FUEL_NOOP_RECOVERY_PROB)
    assert first == second == OPTION_PRIOR_MAX_LOGIT_STEP
    assert requested1 > first and requested2 > second
    assert torch.equal(sampled_before,
                       acts_to_rows(sampled, torch.device("cpu")))

    with torch.no_grad():
        after, _ = net(planes, scalars)
    expected_delta = 2 * OPTION_PRIOR_MAX_LOGIT_STEP
    for head in range(len(HEADS)):
        # Empty coal, closed GUI, wrong option, and late option are bit exact.
        assert torch.equal(after[head][1:], before[head][1:])
        for action in range(HEADS[head]):
            delta = after[head][0, action] - before[head][0, action]
            if head == FURNACE_FUEL_HEAD and action == 0:
                assert torch.isclose(delta, torch.tensor(expected_delta))
            else:
                assert float(delta) == 0.0
        assert torch.all(torch.softmax(after[head][0], dim=0) > 0)


def test_diamond11_reuses_only_public_search_and_table_close_conditions():
    planes = torch.zeros(4, NCH, CAM_H, CAM_W)
    scalars = torch.zeros(4, NSCAL)
    scalars[:, 0] = torch.tensor([35, 35, 34, 35]) / (N_STAGES - 1)
    scalars[:, BASE_NSCAL - 2] = 8.0 / 64.0
    scalars[:, -PUBLIC_CONDITION_DIM] = torch.tensor([1.0, 0.0, 1.0, 1.0])
    stages = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    assert public_diamond_band_search_condition(
        planes, scalars, stages).tolist() == [True, False, False, True]

    planes[0, -NPLANES + 10, CY, 10] = 1.0
    planes[1, -NPLANES + 10, CY, 50] = 1.0
    targets, watched = public_diamond_center_targets(
        planes, scalars, stages)
    assert watched.tolist() == [True, False, False, False]
    assert targets[0].tolist() == [0, 1, CAMERA_SCALE_FINE_ACTION]

    scalars[:, WORKSTATION_BEGIN:WORKSTATION_END].zero_()
    scalars[:, WORKSTATION_BEGIN] = 1.0
    scalars[:, PUBLIC_CONTAINER_INDEX] = torch.tensor([1.0, 1.0, 1.0, 0.0])
    assert public_diamond_band_search_condition(
        planes, scalars, stages).tolist() == [False, False, False, True]
    close_targets, close_watched = public_table_disengage_forward_targets(
        scalars, stages)
    assert close_targets.tolist() == [0, 0, 0, 0]
    assert close_watched.tolist() == [False, False, True, False]
    close_features, learned_close_watched = \
        public_diamond11_table_close_features(scalars, stages)
    assert close_features.shape == (4, WORKSTATION_FEATURE_DIM + 1)
    # Stage 35 is routed only by public held state, table memory, and an open
    # GUI, but the features do not select any action distribution.
    assert learned_close_watched.tolist() == [True, False, False, False]


def test_public_contact_checkpoint_roundtrip_matches_shared_policy_forward():
    net = ChainPolicy()
    net.mining_contact_prior[22].data.copy_(torch.linspace(
        0.1, 0.7, len(MINING_CONTACT_HEAD_ACTIONS)))
    planes = torch.rand(2, NCH, CAM_H, CAM_W)
    planes[:, -NPLANES:, CY, CX] = 0
    planes[:, -NPLANES + 9, CY, CX] = 1
    scalars = torch.rand(2, NSCAL)
    scalars[:, 0] = 22 / (N_STAGES - 1)
    scalars[:, -PUBLIC_CONDITION_DIM] = 1
    with torch.no_grad():
        expected, _ = net(planes, scalars)
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        loaded = ChainPolicy()
        assert load_policy_state(loaded, tmp.name, "cpu") == []
    with torch.no_grad():
        actual, _ = loaded(planes, scalars)
    for expected_head, actual_head in zip(expected, actual):
        assert torch.equal(expected_head, actual_head)


def test_public_contact_deferred_sync_telemetry_uses_one_device_mask():
    # Simulate lanes changing option/contact state while an older host mask
    # would disagree. The accumulator receives only the current device mask,
    # and uses it for both probability numerator and count denominator.
    stages = torch.tensor([22, 23, 23, 9, 23, 22])
    current_mask = torch.tensor([True, False, True, True, False, True])
    stale_host_mask = torch.tensor([False, True, False, False, True, False])
    logits = [torch.randn(6, size) for size in HEADS]
    sums = torch.zeros(len(MINING_CONTACT_HEAD_ACTIONS), N_STAGES)
    counts = torch.zeros(N_STAGES)
    accumulate_mining_contact_probabilities(
        sums, counts, logits, stages, current_mask)
    assert counts[9] == 1 and counts[22] == 2 and counts[23] == 1
    assert int(counts.sum()) == int(current_mask.sum())
    assert int(counts.sum()) != int(stale_host_mask[stages >= 0].sum()) or \
        not torch.equal(current_mask, stale_host_mask)
    active = counts > 0
    means = sums[:, active] / counts[active]
    assert torch.all(means >= 0)
    assert torch.all(means <= 1)

    # A second lane-state change remains bounded and counts exactly the new
    # mask, rather than pairing new probabilities with stale host lanes.
    next_mask = torch.tensor([False, True, True, False, True, False])
    accumulate_mining_contact_probabilities(
        sums, counts, logits, stages, next_mask)
    assert int(counts.sum()) == int(current_mask.sum() + next_mask.sum())
    active = counts > 0
    means = sums[:, active] / counts[active]
    assert torch.all((means >= 0) & (means <= 1))

    # Stage-35 forward telemetry excludes bounded strip-turn rows because the
    # conditioned policy deliberately targets no-forward there. Numerator and
    # denominator use this exact current device mask under lane changes.
    base = torch.tensor([True, True, False, True, True, True])
    contact = torch.tensor([True, False, True, False, True, False])
    heading = torch.tensor([False, True, False, False, True, False])
    strip = torch.tensor([False, True, False, True, False, True])
    watched = public_diamond11_motion_telemetry_mask(
        base, contact, heading, strip, 2, 2)
    assert watched.tolist() == [True, False, False, False, True, False]
    probs = torch.softmax(logits[2], dim=1)[:, 2]
    numerator = probs[watched].sum()
    denominator = watched.sum()
    mean = numerator / denominator
    assert 0 <= mean <= 1
    stale_strip = ~strip
    assert not torch.equal(
        watched,
        public_diamond11_motion_telemetry_mask(
            base, contact, heading, stale_strip, 2, 2))

    # Partial-stall yaw is excluded from every legacy motion probability
    # correction. Non-yaw telemetry and every non-stalled row remain exact,
    # so future yaw is learned solely through PPO plus symmetric exploration.
    learned_stall = torch.tensor([False, True, False, True, False, False])
    yaw_without_stall = public_diamond11_motion_telemetry_mask(
        base, contact, heading, strip, 0, 1)
    yaw_with_stall = public_diamond11_motion_telemetry_mask(
        base, contact, heading, strip, 0, 1, learned_stall)
    assert torch.equal(yaw_with_stall,
                       yaw_without_stall & ~learned_stall)
    assert torch.equal(
        public_diamond11_motion_telemetry_mask(
            base, contact, heading, strip, 2, 2, learned_stall),
        watched)


def test_public_required_tool_held_predicate_covers_all_mining_tools():
    status = torch.zeros(7, 23, dtype=torch.int32)
    stage = torch.tensor([9, 15, 22, 30, 34, 35, 22])
    status[:, 10] = torch.tensor([270, 274, 274, 257, 278, 278, 263])
    assert public_required_tool_held(status, stage).flatten().tolist() == \
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]


def test_option_diagnostic_ids_follow_shuffled_sample_rows():
    options = np.asarray([0, 16, 4, 16, 18, 7], dtype=np.uint8)
    sample = torch.tensor([4, 1, 5, 3], dtype=torch.int64)
    assert diagnostic_option_rows(options, sample).tolist() == [18, 16, 7, 16]


def test_initial_curriculum_sampling_uses_t0_and_only_available_frontiers():
    curriculum = StageCurriculum(3, np.random.default_rng(7))
    curriculum.avail[0, 1:17] = True
    curriculum.avail[1, 1:23] = True
    curriculum.avail[2, 1:22] = True
    seeds, stages = curriculum.sample(4096)
    assert np.any(stages == 0)
    assert np.any(stages > 0)
    assert int(stages.max()) == 22
    assert np.all(curriculum.avail[seeds, stages])

    slots = np.where(
        stages == 0, seeds,
        3 + seeds * (N_STAGES - 1) + (stages - 1))
    assert np.all(slots[stages == 0] == seeds[stages == 0])
    assert int(slots.max()) < 3 + 3 * (N_STAGES - 1)


def test_curriculum_pin_rehearses_verified_stage_without_changing_t0():
    pinned = StageCurriculum(1, np.random.default_rng(73), pin_stage=21)
    pinned.avail[0, 1:23] = True
    seeds, stages = pinned.sample(20_000)
    assert np.all(seeds == 0)
    assert np.any(stages == 0)  # unchanged true cold-spawn allocation
    nonzero = stages[stages != 0]
    assert np.mean(nonzero == 21) > 0.45
    assert np.all(pinned.avail[seeds, stages])
    # An unavailable pin never fabricates or selects a snapshot slot.
    unavailable = StageCurriculum(
        1, np.random.default_rng(73), pin_stage=21)
    unavailable.avail[0, 1:20] = True
    _, unavailable_stages = unavailable.sample(20_000)
    assert not np.any(unavailable_stages == 21)
    assert np.all(unavailable.avail[0, unavailable_stages])


def test_first_forward_uses_public_reset_stage_without_action_prefix():
    history = np.zeros((2, 23), dtype=np.int32)
    current = np.zeros((2, 23), dtype=np.int32)
    # Lane 0 is an empty-inventory t0 reset. Lane 1 is a retained-material
    # table-open frontier whose consumed milestones live in public history.
    history[1, [0, 1, 2, 4, 11]] = [10, 40, 16, 6, 1]
    current[1, [0, 1, 2, 4, 11]] = [8, 3, 2, 5, 1]
    stage = curriculum_stage_at_observation_numpy(
        history, diamond_units_numpy(current), current)
    assert stage.tolist() == [0, 7]

    cam = torch.zeros(2, CAM_H, CAM_W, dtype=torch.int16)
    cam[1, CAM_H // 2, CAM_W // 2] = 58
    depth = torch.full((2, CAM_H, CAM_W), 255, dtype=torch.uint8)
    edge = torch.zeros_like(depth)
    env_scal = torch.zeros(2, 6)
    status = torch.as_tensor(current)
    pose = torch.zeros(2, 5)
    stack = torch.empty(2, NCH, CAM_H, CAM_W, dtype=torch.uint8)
    policy_scal = torch.empty(2, NSCAL)
    prime_policy_inputs(
        stack, policy_scal, cam, depth, edge, env_scal, status, pose,
        torch.zeros(2), torch.as_tensor(stage))

    net = ChainPolicy()
    for parameter in net.parameters():
        parameter.data.zero_()
    net.option_biases[7].data[HEAD_OFFSETS[6] + 4] = 5.0
    logits, _ = net(stack.float(), policy_scal)
    assert torch.count_nonzero(logits[6][0]) == 0
    assert float(logits[6][1, 4]) == 5.0
    assert float(policy_scal[0, 0]) == 0.0
    assert torch.isclose(policy_scal[1, 0], torch.tensor(7 / 41))
    # The table plane is present before action 1; no burn-in action exists.
    assert int(stack[1, 5, CAM_H // 2, CAM_W // 2]) == 1


def test_initial_and_later_frontier_resets_restore_identical_public_history():
    slot_best = np.zeros((4, 23), dtype=np.int32)
    slot_units = np.zeros(4, dtype=np.int32)
    slot_stage = np.zeros(4, dtype=np.int64)
    # Consumed table/open history cannot be reconstructed from current items.
    slot_best[1, [0, 1, 2, 4, 11]] = [10, 40, 16, 6, 1]
    slot_stage[1] = 7
    # Identical six-ingot inventory can represent two ordered observations;
    # captured public temporal history is authoritative on reset.
    slot_best[2, [14, 15, 16]] = [6, 6, 0]
    slot_stage[2] = 25
    slot_units[2] = 3
    lane_snap = np.array([0, 1, 2], dtype=np.int64)

    initial = restore_public_slot_history(
        lane_snap, slot_best, slot_units, slot_stage)
    later = restore_public_slot_history(
        lane_snap, slot_best, slot_units, slot_stage)
    for initial_value, later_value in zip(initial, later):
        assert np.array_equal(initial_value, later_value)
    best, units, stages = initial
    assert stages.tolist() == [0, 7, 25]
    assert units.tolist() == [0, 0, 3]
    assert best[1, 4] == 6 and best[2, 15] == 6
    # The helper returns copies: online history advancement cannot mutate the
    # durable snapshot ledger used by a future reset.
    best[1, 4] = 0
    stages[2] = 0
    assert slot_best[1, 4] == 6 and slot_stage[2] == 25


def test_first_forward_preserves_ambiguous_captured_temporal_stage():
    history = np.zeros((1, 23), dtype=np.int32)
    history[0, [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 13, 14, 15]] = \
        [10, 40, 16, 11, 6, 1, 1, 2, 1, 2, 1, 6, 6]
    current = history.copy()
    # Counts alone read as ingot6. The captured public temporal history says
    # this is the preceding ingot1 observation of the same restorable batch.
    assert curriculum_stage_at_observation_numpy(
        history, diamond_units_numpy(current), current).tolist() == [26]
    captured_public_stage = torch.tensor([25], dtype=torch.int64)
    stack = torch.empty(1, NCH, CAM_H, CAM_W, dtype=torch.uint8)
    policy_scal = torch.empty(1, NSCAL)
    prime_policy_inputs(
        stack, policy_scal,
        torch.zeros(1, CAM_H, CAM_W, dtype=torch.int16),
        torch.full((1, CAM_H, CAM_W), 255, dtype=torch.uint8),
        torch.zeros(1, CAM_H, CAM_W, dtype=torch.uint8),
        torch.zeros(1, 6), torch.as_tensor(current), torch.zeros(1, 5),
        torch.zeros(1), captured_public_stage)
    assert torch.isclose(policy_scal[0, 0], torch.tensor(25 / 41))


def test_trainer_capture_path_rejects_consumed_frontier_material():
    """The trainer must apply the public-inventory retention contract."""
    current = np.zeros((2, 23), dtype=np.int32)
    history = np.zeros_like(current)
    history[:, 6] = 1                 # stone pick achieved
    history[:, 7] = 1                 # historical coal is insufficient
    current[:, 3] = 8                 # retained post-stone-pick cobble
    current[:, 6] = 1
    current[:, 10] = 274
    current[1, 7] = 1                 # only lane 1 retains the coal
    mask = policy_frontier_capture_mask(
        np.array([16, 16], dtype=np.int64), current, history)
    assert mask.tolist() == [False, True]

    # The stage-14 capture must retain the actual stone pick, not merely its
    # historical high from a same-decision destructive action.
    current[:, 7] = 0
    current[:, 6] = 0
    mask = policy_frontier_capture_mask(
        np.array([14, 14], dtype=np.int64), current, history)
    assert mask.tolist() == [False, False]
    current[0, 6] = 1
    mask = policy_frontier_capture_mask(
        np.array([14, 14], dtype=np.int64), current, history)
    assert mask.tolist() == [True, False]


def test_stage22_capture_requires_exact_serialized_furnace_fuel():
    current = np.zeros((1, 23), dtype=np.int32)
    history = np.zeros_like(current)
    current[0, IX_SPICK] = 1
    current[0, IX_HELD] = 274
    history[0, IX_SPICK] = 1
    history[0, 7] = 1
    history[0, IX_CONTAINER] = 2
    # Player-held coal may be zero after the legal sampled smelt primitive;
    # the provisional capture is admitted only for exact v3 validation.
    assert policy_frontier_capture_mask(
        np.asarray([22]), current, history).tolist() == [True]
    prior_close = np.repeat(current, 4, axis=0)
    post_close = prior_close.copy()
    prior_close[:, IX_CONTAINER] = [2, 1, 2, 2]
    post_close[:, IX_CONTAINER] = [0, 0, 2, 1]
    assert furnace_closed_frontier_transition_mask(
        prior_close, post_close).tolist() == [True, False, False, False]
    empty_stack = {"item": 0, "count": 0, "meta": 0}
    inactive = {
        "active": False, "position": [0, 0, 0],
        "input": empty_stack.copy(), "fuel": empty_stack.copy(),
        "output": empty_stack.copy(), "burn_time": 0,
        "current_burn_time": 0, "cook_time": 0, "total_cook": 0,
    }
    furnace = copy.deepcopy(inactive)
    furnace.update({
        "active": True, "position": [4, 42, 9],
        "fuel": {"item": 263, "count": 1, "meta": 0},
    })
    state = {
        "snapshot_version": 3, "furnace_state_version": 1,
        "active_furnace": -1,
        "furnaces": [furnace] + [copy.deepcopy(inactive) for _ in range(15)],
    }
    summary = snapshot_furnace_continuation_metadata(state)
    assert summary["serialized_furnace_fuel_coal"] == 1
    assert summary["serialized_furnace_fuel_ticks"] == 1600
    assert summary["continuation_required_smelt_count"] == 6
    assert summary["continuation_required_fuel_ticks"] == 1200
    assert summary["continuation_fuel_margin_ticks"] == 400
    burned = copy.deepcopy(state)
    burned["furnaces"][0]["fuel"] = empty_stack.copy()
    burned["furnaces"][0]["burn_time"] = 1200
    burned["furnaces"][0]["current_burn_time"] = 20000
    burned_summary = snapshot_furnace_continuation_metadata(burned)
    assert burned_summary["serialized_furnace_fuel_coal"] == 0
    assert burned_summary["serialized_furnace_fuel_ticks"] == 1200
    # current_burn_time is historical/reference duration, not energy.
    assert burned_summary["continuation_available_fuel_ticks"] == 1200
    inventory = np.zeros((36, 3), dtype=np.int32)
    inventory[:6] = np.asarray([
        [263, 1, 0], [280, 2, 0], [17, 1, 0], [5, 1, 0],
        [332, 1, 0], [386, 1, 0]], dtype=np.int32)
    no_furnace_fuel = copy.deepcopy(state)
    no_furnace_fuel["furnaces"][0]["fuel"] = empty_stack.copy()
    inventory_summary = snapshot_furnace_continuation_metadata(
        no_furnace_fuel, inventory, current_ingots=1)
    assert inventory_summary["continuation_inventory_fuel_ticks"] == \
        1600 + 2 * 100 + 300 + 300 + 20000 + 2400
    assert inventory_summary["continuation_required_smelt_count"] == 5
    assert inventory_summary["continuation_required_fuel_ticks"] == 1000
    in_flight = copy.deepcopy(state)
    in_flight["furnaces"][0]["input"] = {
        "item": 15, "count": 3, "meta": 0}
    in_flight["furnaces"][0]["output"] = {
        "item": 265, "count": 1, "meta": 0}
    in_flight["furnaces"][0]["cook_time"] = 50
    in_flight_summary = snapshot_furnace_continuation_metadata(
        in_flight, np.zeros((36, 3), dtype=np.int32), current_ingots=1)
    assert in_flight_summary["serialized_furnace_input_iron"] == 3
    assert in_flight_summary["serialized_furnace_output_ingot"] == 1
    assert in_flight_summary["continuation_required_smelt_count"] == 4
    assert in_flight_summary["continuation_cook_progress_ticks"] == 50
    assert in_flight_summary["continuation_required_fuel_ticks"] == 750
    invalid = copy.deepcopy(state)
    invalid["furnaces"][0]["fuel"] = empty_stack.copy()
    assert snapshot_furnace_continuation_metadata(
        invalid)["serialized_furnace_fuel_ticks"] == 0


def test_pre_v3_stage22_bundle_is_preserved_but_quarantined():
    with tempfile.TemporaryDirectory() as root:
        snap, meta = frontier_bundle_paths(root, 2, 22)
        with open(snap, "wb") as stream:
            stream.write(b"unaltered-pre-v3-evidence")
        payload = {
            "bundle_version": FRONTIER_BUNDLE_VERSION,
            "seed": 2, "stage": 22,
            "source": "sampled_policy_rollout",
            "status_abi": 23, "action_abi": 15,
            "public_history_stage": 22,
            "historical_best23": [0] * 23,
        }
        with open(meta, "w") as stream:
            json.dump(payload, stream)
        before = open(snap, "rb").read()
        assert load_frontier_bundle_metadata(root, [2], N_STAGES) == {}
        assert open(snap, "rb").read() == before
        with open(meta) as stream:
            assert json.load(stream) == payload


def test_strict_cold_stage22_loader_requires_exact_full_action_trace():
    with tempfile.TemporaryDirectory() as root:
        snap, meta_path = frontier_bundle_paths(root, 2, 22)
        policy_path = os.path.join(root, "seed2_stage22.policy.pt")
        trace_path = os.path.join(root, "seed2_stage22.actions.npy")
        with open(snap, "wb") as stream:
            stream.write(b"strict-cold-stage22-world")
        with open(policy_path, "wb") as stream:
            stream.write(b"strict-frozen-policy")
        rows = np.zeros((3, 15), dtype=np.float64)
        rows[-1, 0] = 1.0
        write_action_trace_atomic(trace_path, rows)
        status = np.zeros(23, dtype=np.int32)
        status[IX_SPICK] = 1
        status[IX_HELD] = 274
        pre = status.copy()
        pre[IX_CONTAINER] = 2
        payload = {
            "bundle_version": FRONTIER_BUNDLE_VERSION,
            "snapshot_version": 3,
            "seed": 2, "stage": 22,
            "source": "sampled_policy_rollout",
            "status_abi": 23, "action_abi": 15,
            "public_history_stage": 22,
            "status23": status.tolist(),
            "historical_best23": status.tolist(),
            "public_inventory_layout": np.zeros((36, 3),
                                                 dtype=np.int32).tolist(),
            "public_workstation_memory": np.zeros(
                WORKSTATION_STATE_DIM, dtype=np.float32).tolist(),
            "public_staircase_phase": 0,
            "public_staircase_yaw_anchor": 0.0,
            "public_entry_turn_direction": 0,
            "public_entry_heading_turns": 0,
            "public_entry_heading_ready": False,
            "cold_spawn_lineage": True,
            "capture_only_no_updates": True,
            "sampled_action_authoritative": True,
            "sampled_action_row_15": rows[-1].tolist(),
            "sampled_action_row_sha256": sampled_action_row_sha256(rows[-1]),
            "sampled_lineage_id": "1" * 64,
            "pre_status23": pre.tolist(),
            "pre_container": 2, "post_container": 0,
            "sampling_policy_checkpoint": os.path.basename(policy_path),
            "sampling_policy_sha256": file_sha256(policy_path),
            "policy_parameter_sha256": "2" * 64,
            "loaded_policy_parameter_sha256": "2" * 64,
            "snapshot_sha256": file_sha256(snap),
            "world_snapshot_sha256": file_sha256(snap),
            "full_cold_action_trace": os.path.basename(trace_path),
            "full_cold_action_trace_rows": len(rows),
            "full_cold_action_trace_sha256": file_sha256(trace_path),
            "full_cold_action_rows_sha256": hashlib.sha256(
                np.ascontiguousarray(rows).tobytes()).hexdigest(),
            "full_cold_action_trace_starts_t0": True,
            "full_cold_action_trace_action_abi": 15,
        }
        payload.update(exact_test_furnace_snapshot_metadata())
        with open(meta_path, "w") as stream:
            json.dump(payload, stream)
        loaded = load_frontier_bundle_metadata(root, [2], N_STAGES)
        assert (0, 22) in loaded
        tampered = rows.copy()
        tampered[0, 0] = 2.0
        write_action_trace_atomic(trace_path, tampered)
        try:
            load_frontier_bundle_metadata(root, [2], N_STAGES)
            raise AssertionError("tampered cold trace was admitted")
        except RuntimeError:
            pass


def test_furnace_return_height_reservoir_is_public_durable_and_stage_safe():
    # Vertical stillness alone is insufficient on a one-block support. A
    # horizontally sliding lane resets the stage-24 stability counter even
    # when it remains in the same integer Y cell; a fully motionless public
    # pose reaches the bounded capture threshold deterministically.
    prior_pose = np.zeros((3, 3), dtype=np.float32)
    current_pose = prior_pose.copy()
    current_pose[0, 0] = 0.06
    current_pose[1, 2] = 0.04
    current_pose[2, 1] = 0.06
    counted = advance_furnace_return_pose_stability(
        np.asarray([2, 2, 2], dtype=np.uint8), prior_pose, current_pose)
    assert counted.tolist() == [0, 3, 0]
    replayed = advance_furnace_return_pose_stability(
        counted, current_pose, current_pose)
    assert replayed.tolist() == [1, 4, 1]

    status = np.zeros((8, 23), dtype=np.int32)
    status[:, IX_IRONORE] = 6
    status[:, IX_TABLE] = 1
    status[:, IX_HELD] = 274
    stage = np.full(8, FURNACE_RETURN_STAGE, dtype=np.int64)
    pose_y = np.asarray([12.1, 12.9, 13.0, 13.2, 14.0, 14.1, 15.0, 16.0])
    captured = np.asarray([11, 12, 12, 13, 13, 13, 14, 15])
    stable = np.full(
        8, FURNACE_RETURN_LANDED_STABLE_DECISIONS, dtype=np.uint8)
    homing = np.zeros((8, 8), dtype=np.float32)
    homing[:, 3] = 1.0
    status[3, IX_IRONORE] = 5       # current batch loss
    status[4, IX_HELD] = 257        # wrong tool
    status[5, IX_CONTAINER] = 2     # GUI open
    stage[6] = 23                   # wrong public option
    homing[7, 3] = 0.0              # no public furnace memory
    phase = np.zeros(8, dtype=np.uint8)
    mask = furnace_return_height_capture_mask(
        status, stage, pose_y, phase, stable, captured, homing)
    assert mask.tolist() == [True, False, True, False,
                             False, False, False, False]
    # No first-observation payout/capture and a 13->12->13 replay cannot
    # replace the retained high. A strict later current high can.
    assert not furnace_return_height_capture_mask(
        status[:1], stage[:1], np.asarray([13.1]),
        phase[:1],
        np.asarray([FURNACE_RETURN_LANDED_STABLE_DECISIONS - 1]),
        np.asarray([12]), homing[:1]).any()
    assert not furnace_return_height_capture_mask(
        status[:1], stage[:1], np.asarray([12.9]),
        phase[:1],
        np.asarray([FURNACE_RETURN_LANDED_STABLE_DECISIONS]),
        np.asarray([13]), homing[:1]).any()
    assert not furnace_return_height_capture_mask(
        status[:1], stage[:1], np.asarray([13.9]),
        phase[:1],
        np.asarray([FURNACE_RETURN_LANDED_STABLE_DECISIONS]),
        np.asarray([13]), homing[:1]).any()
    assert furnace_return_height_capture_mask(
        status[:1], stage[:1], np.asarray([14.0]),
        phase[:1],
        np.asarray([FURNACE_RETURN_LANDED_STABLE_DECISIONS]),
        np.asarray([13]), homing[:1]).tolist() == [True]
    extra_ore = status[:1].copy()
    extra_ore[0, IX_IRONORE] = 7
    assert furnace_return_height_capture_mask(
        extra_ore, stage[:1], np.asarray([14.0]),
        phase[:1],
        np.asarray([FURNACE_RETURN_LANDED_STABLE_DECISIONS]),
        np.asarray([13]), homing[:1]).tolist() == [True]
    # A transient pillar settle has an unserialized landing baseline. Even at
    # a stable new integer height it cannot be relabeled as a phase-0 restart.
    assert not furnace_return_height_capture_mask(
        status[:1], stage[:1], np.asarray([14.0]),
        np.asarray([FURNACE_PILLAR_SETTLE_PHASE], dtype=np.uint8),
        np.asarray([FURNACE_RETURN_LANDED_STABLE_DECISIONS]),
        np.asarray([13]), homing[:1]).any()
    # A completed public post-settle -> sampled-pick-reacquire transition is
    # already backed by the bounded landing window. It captures immediately
    # after the live controller has entered overhead clearance. Without that
    # transition, the same single phase-0 observation remains ineligible, and
    # resource/tool predicates stay authoritative.
    one_observation = np.asarray([0], dtype=np.uint8)
    assert not furnace_return_height_capture_mask(
        status[:1], stage[:1], np.asarray([14.0]), phase[:1],
        one_observation, np.asarray([13]), homing[:1],
        np.asarray([False])).any()
    landed_phase = np.asarray(
        [FURNACE_PILLAR_OVERHEAD_PHASE], dtype=np.uint8)
    assert furnace_return_height_capture_mask(
        status[:1], stage[:1], np.asarray([14.0]), landed_phase,
        one_observation, np.asarray([13]), homing[:1],
        np.asarray([True])).tolist() == [True]
    wrong_held = status[:1].copy()
    wrong_held[0, IX_HELD] = 4
    assert not furnace_return_height_capture_mask(
        wrong_held, stage[:1], np.asarray([14.0]), landed_phase,
        one_observation, np.asarray([13]), homing[:1],
        np.asarray([True])).any()
    assert not furnace_return_height_capture_mask(
        status[:1], stage[:1], np.asarray([13.9]), landed_phase,
        one_observation, np.asarray([13]), homing[:1],
        np.asarray([True])).any()

    # Once the current reverse waypoint is level, strict decreasing public
    # horizontal-distance highs share the same fixed stage-24 slot. The
    # stability window rejects reset observation 1, and a 7 -> 8 -> 7 replay
    # cannot farm or replace the retained high.
    horizontal_status = np.zeros((8, 23), dtype=np.int32)
    horizontal_status[:, IX_IRONORE] = 6
    horizontal_status[:, IX_TABLE] = 1
    horizontal_status[:, IX_HELD] = 274
    horizontal_stage = np.full(8, FURNACE_RETURN_STAGE, dtype=np.int64)
    horizontal_phase = np.zeros(8, dtype=np.uint8)
    horizontal_stable = np.full(
        8, FURNACE_RETURN_STABLE_DECISIONS, dtype=np.uint8)
    horizontal_features = np.zeros(
        (8, WORKSTATION_FEATURE_DIM), dtype=np.float32)
    horizontal_features[:, 5] = 1.0
    horizontal_features[:, 8] = 0.0
    horizontal_homing = np.zeros((8, 8), dtype=np.float32)
    horizontal_homing[:, 3] = 1.0
    horizontal_homing[:, 4] = np.asarray(
        [7.0, 7.6, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0])
    horizontal_captured = np.full(8, 8.0, dtype=np.float32)
    horizontal_status[2, IX_IRONORE] = 5
    horizontal_status[3, IX_TABLE] = 0
    horizontal_status[4, IX_HELD] = 4
    horizontal_stage[5] = 23
    horizontal_phase[6] = 1
    horizontal_features[7, 8] = 1.0 / 32.0
    horizontal_mask = furnace_return_horizontal_capture_mask(
        horizontal_status, horizontal_stage, horizontal_phase,
        horizontal_stable, horizontal_features, horizontal_homing,
        horizontal_captured)
    assert horizontal_mask.tolist() == [True, False, False, False,
                                        False, False, False, False]
    assert not furnace_return_horizontal_capture_mask(
        horizontal_status[:1], horizontal_stage[:1], horizontal_phase[:1],
        np.asarray([FURNACE_RETURN_STABLE_DECISIONS - 1]),
        horizontal_features[:1], horizontal_homing[:1],
        horizontal_captured[:1]).any()
    replay_homing = horizontal_homing[:1].copy()
    replay_homing[0, 4] = 8.0
    assert not furnace_return_horizontal_capture_mask(
        horizontal_status[:1], horizontal_stage[:1], horizontal_phase[:1],
        horizontal_stable[:1], horizontal_features[:1], replay_homing,
        np.asarray([7.0], dtype=np.float32)).any()
    replay_homing[0, 4] = 7.0
    assert not furnace_return_horizontal_capture_mask(
        horizontal_status[:1], horizontal_stage[:1], horizontal_phase[:1],
        horizontal_stable[:1], horizontal_features[:1], replay_homing,
        np.asarray([7.0], dtype=np.float32)).any()
    replay_homing[0, 4] = 6.4
    assert furnace_return_horizontal_capture_mask(
        horizontal_status[:1], horizontal_stage[:1], horizontal_phase[:1],
        horizontal_stable[:1], horizontal_features[:1], replay_homing,
        np.asarray([7.0], dtype=np.float32)).tolist() == [True]
    vertical_mismatch = replay_homing.copy()
    vertical_mismatch[0, 5] = 3.0
    assert not furnace_return_horizontal_capture_mask(
        horizontal_status[:1], horizontal_stage[:1], horizontal_phase[:1],
        horizontal_stable[:1], horizontal_features[:1],
        vertical_mismatch, np.asarray([7.0], dtype=np.float32)).any()
    with tempfile.TemporaryDirectory() as root:
        snap, meta = furnace_return_horizontal_bundle_paths(root, 10, 6)
        assert snap.endswith("seed10_stage24_horizontal06.bsnp")
        assert meta.endswith("seed10_stage24_horizontal06.json")

    # A same-height emergency recraft is retained only after an online public
    # table GUI close and current table-item recovery. A reset observation
    # cannot arm the window, and historical/current material loss cannot be
    # hidden by the prior milestone highs.
    recraft = np.zeros((8, 23), dtype=np.int32)
    recraft[:, IX_IRONORE] = 6
    recraft[:, IX_SPICK] = 1
    recraft[:, IX_HELD] = 274
    recraft[:, IX_TABLE] = 1
    recraft_stage = np.full(8, FURNACE_RETURN_STAGE, dtype=np.int64)
    prior = recraft.copy()
    pending = np.zeros(8, dtype=np.uint8)
    unchanged = recraft.copy()
    # Identical closed reset rows are first observations, not transitions.
    pending = advance_furnace_recraft_capture_pending(
        pending, prior, recraft, recraft_stage, recraft_stage)
    assert pending.tolist() == [0] * 8
    assert np.array_equal(recraft, unchanged)
    recraft_homing = np.zeros((8, 8), dtype=np.float32)
    recraft_homing[:, 3] = 1.0
    recraft_phase = np.zeros(8, dtype=np.uint8)
    assert not furnace_return_recraft_capture_mask(
        prior, recraft, recraft_stage, np.full(8, 20.2), np.full(8, 20),
        pending, recraft_homing, recraft_phase,
        np.zeros(8, dtype=bool)).any()

    # The preferred retention point is the genuine public 0 -> 1 stone-pick
    # craft while the GUI remains open. It preserves a strict new Y high and
    # serializes phase 14 so reset continues the sampled dismantle option.
    craft_prior = recraft.copy()
    craft_prior[:, IX_SPICK] = 0
    craft_prior[:, IX_HELD] = 0
    craft_prior[:, IX_CONTAINER] = 1
    crafted = recraft.copy()
    crafted[:, IX_HELD] = 0
    crafted[:, IX_CONTAINER] = 1
    crafted_phase = np.full(
        8, RECRAFT_TABLE_DISMANTLE_PHASE, dtype=np.uint8)
    crafted_mask = furnace_return_recraft_capture_mask(
        craft_prior, crafted, recraft_stage, np.full(8, 21.2),
        np.full(8, 20), pending, recraft_homing, crafted_phase,
        np.zeros(8, dtype=bool))
    assert crafted_mask.tolist() == [True] * 8
    extra_craft_prior = craft_prior[:1].copy()
    extra_crafted = crafted[:1].copy()
    extra_craft_prior[0, IX_IRONORE] = 7
    extra_crafted[0, IX_IRONORE] = 7
    assert furnace_return_recraft_capture_mask(
        extra_craft_prior, extra_crafted, recraft_stage[:1],
        np.asarray([21.2]), np.asarray([20]), pending[:1],
        recraft_homing[:1], crafted_phase[:1],
        np.asarray([False])).tolist() == [True]
    # Identical GUI-open reset rows cannot replay. A genuine craft at the same
    # durable integer cell is the material progress being retained; a lower
    # cell remains a regression and is rejected.
    assert not furnace_return_recraft_capture_mask(
        crafted, crafted, recraft_stage, np.full(8, 21.2),
        np.full(8, 20), pending, recraft_homing, crafted_phase,
        np.zeros(8, dtype=bool)).any()
    assert furnace_return_recraft_capture_mask(
        craft_prior, crafted, recraft_stage, np.full(8, 20.9),
        np.full(8, 20), pending, recraft_homing, crafted_phase,
        np.zeros(8, dtype=bool)).tolist() == [True] * 8
    assert not furnace_return_recraft_capture_mask(
        craft_prior, crafted, recraft_stage, np.full(8, 19.9),
        np.full(8, 20), pending, recraft_homing, crafted_phase,
        np.zeros(8, dtype=bool)).any()

    # The table item may trail closure by several public observations.
    prior[:, IX_CONTAINER] = 1
    closed = recraft.copy()
    closed[:, IX_TABLE] = 0
    pending = advance_furnace_recraft_capture_pending(
        pending, prior, closed, recraft_stage, recraft_stage)
    assert np.all(pending == RECRAFT_COMPLETE_GRACE_DECISIONS)
    assert not furnace_return_recraft_capture_mask(
        prior, closed, recraft_stage, np.full(8, 20.2), np.full(8, 20),
        pending, recraft_homing, recraft_phase,
        np.zeros(8, dtype=bool)).any()
    pending = advance_furnace_recraft_capture_pending(
        pending, closed, recraft, recraft_stage, recraft_stage)
    invalid = recraft.copy()
    invalid[1, IX_IRONORE] = 5       # current batch loss
    invalid[2, IX_SPICK] = 0         # replacement pick lost
    invalid[3, IX_HELD] = 270        # wrong held tool
    invalid[4, IX_TABLE] = 0         # recovered table absent
    invalid[5, IX_CONTAINER] = 1     # GUI reopened
    invalid[6, IX_DIG] = 1           # mid-break
    invalid_stage = recraft_stage.copy()
    invalid_stage[7] = 23
    invalid_homing = recraft_homing.copy()
    invalid_phase = recraft_phase.copy()
    invalid_phase[6] = 12            # public heading restore unfinished
    captured = np.zeros(8, dtype=bool)
    captured[5] = True               # replay of an accepted event
    recraft_mask = furnace_return_recraft_capture_mask(
        closed, invalid, invalid_stage, np.full(8, 20.2), np.full(8, 20),
        pending, invalid_homing, invalid_phase, captured)
    assert recraft_mask.tolist() == [True, False, False, False,
                                     False, False, False, False]
    # A lower pose cannot replace the monotonic durable height, and clearing
    # pending on reset makes even an otherwise identical row ineligible.
    assert not furnace_return_recraft_capture_mask(
        recraft[:1], recraft[:1], recraft_stage[:1], np.asarray([19.9]),
        np.asarray([20]), pending[:1], recraft_homing[:1],
        recraft_phase[:1], np.asarray([False])).any()
    assert not furnace_return_recraft_capture_mask(
        recraft[:1], recraft[:1], recraft_stage[:1], np.asarray([20.2]),
        np.asarray([20]), np.asarray([0]), recraft_homing[:1],
        recraft_phase[:1], np.asarray([False])).any()
    # The bounded window expires without replaying the original close.
    expiring = pending[:1]
    for _ in range(RECRAFT_COMPLETE_GRACE_DECISIONS):
        expiring = advance_furnace_recraft_capture_pending(
            expiring, recraft[:1], recraft[:1], recraft_stage[:1],
            recraft_stage[:1])
    assert expiring.tolist() == [0]

    # Matched reset traces prove that neither partial clearance phase is a
    # durable restart: a pose can satisfy the public stability window yet
    # slide from the unsupported ledge after reset. All partial phases are
    # therefore rejected regardless of otherwise legal current resources.
    phase_status = np.repeat(status[:1], 9, axis=0)
    phase_status[:, IX_HELD] = 274
    phase_status[:, IX_IRONORE] = 6
    phase_stage = np.full(9, FURNACE_RETURN_STAGE, dtype=np.int64)
    phase_y = np.full(9, 19.4, dtype=np.float32)
    phase = np.asarray([1, 2, 1, 0, 1, 1, 1, 1, 1])
    phase_stable = np.full(
        9, FURNACE_RETURN_LANDED_STABLE_DECISIONS, dtype=np.uint8)
    captured_progress = np.asarray([57, 58, 58, 57, 57, 57, 57, 57, 57])
    phase_homing = np.repeat(homing[:1], 9, axis=0)
    phase_status[4, IX_IRONORE] = 5
    phase_stage[5] = 23
    phase_status[6, IX_HELD] = 257
    phase_status[7, IX_DIG] = 1
    phase_homing[8, 3] = 0.0
    assert furnace_return_progress_code(
        phase_y[:3], phase[:3]).tolist() == [58, 59, 58]
    phase_mask = furnace_return_phase_capture_mask(
        phase_status, phase_stage, phase_y, phase, phase_stable,
        captured_progress,
        phase_homing)
    assert phase_mask.tolist() == [False] * 9
    extra_phase_status = phase_status[:1].copy()
    extra_phase_status[0, IX_IRONORE] = 7
    assert not furnace_return_phase_capture_mask(
        extra_phase_status, phase_stage[:1], phase_y[:1], phase[:1],
        phase_stable[:1],
        captured_progress[:1], phase_homing[:1]).any()
    # A newer phase code observed at a sampled jump apex is not a restorable
    # curriculum anchor. It may not overwrite the settled canonical slot
    # until the public pose has remained stable for the complete landing
    # interval.
    assert not furnace_return_phase_capture_mask(
        extra_phase_status, phase_stage[:1], phase_y[:1],
        np.asarray([2]),
        np.asarray([FURNACE_RETURN_LANDED_STABLE_DECISIONS - 1]),
        np.asarray([57]), phase_homing[:1]).any()
    # A phase-2 jump into the next integer cell is not restorable because its
    # live advance origin is intentionally not snapshot state. Only the
    # settled height gate may move the durable cell boundary.
    assert not furnace_return_phase_capture_mask(
        extra_phase_status, phase_stage[:1], np.asarray([20.1]),
        np.asarray([2]), phase_stable[:1], np.asarray([57]),
        phase_homing[:1]).any()

    # Recycle only a bounded subset of the matching sampled-policy option;
    # t0, another option, another seed, and terminated lanes are invariant.
    recycled = option_frontier_rehearsal_recycle_mask(
        np.asarray([0, 0, 0, 0, 1, 0]),
        np.asarray([24, 24, 24, 23, 24, 0]),
        np.asarray([False, False, False, False, False, True]),
        0, 1, FURNACE_RETURN_STAGE)
    assert recycled.tolist() == [True, True, False, False, False, False]
    sampled_seeds = np.asarray([2, 1, 0, 2])
    sampled_stages = np.asarray([0, 12, 30, 18])
    ended = np.asarray([1, 3, 4, 5])
    prior_seeds = np.asarray([0, 0, 1, 0])
    forced = np.asarray([False, True, False, False, True, False])
    routed_seeds, routed_stages = route_public_option_restarts(
        sampled_seeds, sampled_stages, ended, prior_seeds, forced,
        FURNACE_RETURN_STAGE)
    assert routed_seeds.tolist() == [0, 1, 1, 2]
    assert routed_stages.tolist() == [24, 12, 24, 18]
    # Caller arrays and unselected reset rows remain bit-exact.
    assert sampled_seeds.tolist() == [2, 1, 0, 2]
    assert sampled_stages.tolist() == [0, 12, 30, 18]

    # The canonical same-slot restart and durable evidence variant preserve
    # the exact world bytes, current/history ABI, workstation memory, and
    # staircase state. No extra snapshot-slot identity is represented.
    with tempfile.TemporaryDirectory() as root:
        seed, level = 2, 14
        canonical_snap, canonical_meta = frontier_bundle_paths(
            root, seed, FURNACE_RETURN_STAGE)
        variant_snap, variant_meta = furnace_return_height_bundle_paths(
            root, seed, level)
        phase_snap, phase_meta = furnace_return_phase_bundle_paths(
            root, seed, level, 2)
        recraft_snap, recraft_meta = furnace_return_recraft_bundle_paths(
            root, seed, level)
        public = status[0].tolist()
        history = public.copy()
        memory = np.zeros(WORKSTATION_STATE_DIM, dtype=np.float32)
        memory[4] = 1.0              # public furnace-open pose is valid
        memory[5:8] = [0.0, 52.0, 0.0]
        memory[WORKSTATION_ANCHOR_STATE_DIM] = 3
        memory[WORKSTATION_ANCHOR_STATE_DIM + 1] = 2
        trail = WORKSTATION_ANCHOR_STATE_DIM + 2
        memory[trail:trail + 9] = [0.0, 52.0, 0.0,
                                   1.0, 44.0, 0.0,
                                   2.0, 36.0, 0.0]
        assert public_furnace_breadcrumb_capture_eligible(memory)
        memory = memory.tolist()
        empty_stack = {"item": 0, "count": 0, "meta": 0}
        inactive_furnace = {
            "active": False, "position": [0, 0, 0],
            "input": empty_stack.copy(), "fuel": empty_stack.copy(),
            "output": empty_stack.copy(), "burn_time": 0,
            "current_burn_time": 0, "cook_time": 0, "total_cook": 0,
        }
        live_furnace = copy.deepcopy(inactive_furnace)
        live_furnace.update({
            "active": True, "position": [0, 52, 0],
            "fuel": {"item": 263, "count": 1, "meta": 0},
        })
        furnace_state = {
            "snapshot_version": 3, "furnace_state_version": 1,
            "active_furnace": -1,
            "furnaces": [live_furnace] + [
                copy.deepcopy(inactive_furnace) for _ in range(15)],
        }
        furnace_summary = snapshot_furnace_continuation_metadata(
            furnace_state)
        payload = {
            "bundle_version": FRONTIER_BUNDLE_VERSION,
            **furnace_summary,
            "serialized_furnace_state": furnace_state,
            "seed": seed, "stage": FURNACE_RETURN_STAGE,
            "source": "sampled_policy_rollout", "status_abi": 23,
            "action_abi": 15,
            "public_history_stage": FURNACE_RETURN_STAGE,
            "status23": public, "historical_best23": history,
            "public_inventory_layout": np.zeros(
                (36, 3), dtype=np.int32).tolist(),
            "diamond_units": 0, "furnace_return_height_level": level,
            "furnace_return_progress_code": level * 3 + 2,
            "public_workstation_memory": memory,
            "public_staircase_phase": 2,
            "public_staircase_yaw_anchor": 37.5,
        }
        for path in (canonical_snap, variant_snap, phase_snap, recraft_snap):
            with open(path, "wb") as f:
                f.write(b"sampled-stage24-height-world")
        for path in (canonical_meta, variant_meta, phase_meta, recraft_meta):
            with open(path, "w") as f:
                json.dump(payload, f)
        loaded = load_frontier_bundle_metadata(
            root, [seed], FURNACE_RETURN_STAGE + 2)
        loaded_snap, loaded_meta = loaded[(0, FURNACE_RETURN_STAGE)]
        with open(loaded_snap, "rb") as f:
            assert f.read() == b"sampled-stage24-height-world"
        assert loaded_meta == payload
        with open(variant_snap, "rb") as f:
            assert f.read() == b"sampled-stage24-height-world"
        with open(variant_meta) as f:
            assert json.load(f) == payload
        with open(phase_snap, "rb") as f:
            assert f.read() == b"sampled-stage24-height-world"
        with open(phase_meta) as f:
            assert json.load(f) == payload
        with open(recraft_snap, "rb") as f:
            assert f.read() == b"sampled-stage24-height-world"
        with open(recraft_meta) as f:
            assert json.load(f) == payload

        # READY is not inferred from an old height or phase sidecar. It is a
        # durable claim only when the same sidecar explicitly records the
        # observed sampled-placement, landing, and pick-reacquisition event.
        # Missing proof and a proof/phase mismatch are quarantined without
        # rewriting the preserved world bytes.
        ready_payload = payload.copy()
        ready_payload["public_staircase_phase"] = \
            FURNACE_PILLAR_READY_PHASE
        with open(canonical_meta, "w") as f:
            json.dump(ready_payload, f)
        assert (0, FURNACE_RETURN_STAGE) not in \
            load_frontier_bundle_metadata(
                root, [seed], FURNACE_RETURN_STAGE + 2)
        ready_payload["public_pillar_landed_support"] = True
        with open(canonical_meta, "w") as f:
            json.dump(ready_payload, f)
        restored_ready = load_frontier_bundle_metadata(
            root, [seed], FURNACE_RETURN_STAGE + 2)
        assert restored_ready[(0, FURNACE_RETURN_STAGE)][1] == ready_payload
        mismatched_payload = ready_payload.copy()
        mismatched_payload["public_staircase_phase"] = 0
        with open(canonical_meta, "w") as f:
            json.dump(mismatched_payload, f)
        assert (0, FURNACE_RETURN_STAGE) not in \
            load_frontier_bundle_metadata(
                root, [seed], FURNACE_RETURN_STAGE + 2)

        # A horizontal-distance sidecar is restorable only in the same
        # public vertical interaction band. The older seed-2 overshoot was
        # horizontally near but 32 blocks above its furnace and must remain
        # evidence, never a curriculum anchor.
        horizontal_payload = payload.copy()
        horizontal_payload["public_staircase_phase"] = 0
        horizontal_payload["public_pillar_landed_support"] = False
        horizontal_payload["furnace_return_horizontal_distance"] = 3.5
        horizontal_payload["public_workstation_homing"] = [
            0.0, 0.0, 0.0, 1.0, 3.5, 1.0, 0.0, 0.0]
        with open(canonical_meta, "w") as f:
            json.dump(horizontal_payload, f)
        restored_horizontal = load_frontier_bundle_metadata(
            root, [seed], FURNACE_RETURN_STAGE + 2)
        assert restored_horizontal[(0, FURNACE_RETURN_STAGE)][1] == \
            horizontal_payload
        # A live strict monotonic horizontal capture is independently
        # restart-safe even before a furnace reopen. The proof is written
        # only inside that capture branch. Missing metadata remains
        # quarantined; the loader never infers it from phase, height,
        # distance, or migrated memory shape.
        proven_payload = copy.deepcopy(horizontal_payload)
        short_memory = np.zeros(
            WORKSTATION_STATE_DIM, dtype=np.float32)
        short_memory[4] = 1.0
        short_memory[5:8] = [2.0, 14.0, 3.0]
        short_memory[WORKSTATION_ANCHOR_STATE_DIM] = 1
        short_memory[WORKSTATION_ANCHOR_STATE_DIM + 1] = 0
        short_memory[WORKSTATION_ANCHOR_STATE_DIM + 2:
                     WORKSTATION_ANCHOR_STATE_DIM + 5] = \
            [2.0, 14.0, 3.0]
        assert not public_furnace_breadcrumb_capture_eligible(
            short_memory)
        proven_payload["public_workstation_memory"] = short_memory.tolist()
        with open(canonical_meta, "w") as f:
            json.dump(proven_payload, f)
        assert (0, FURNACE_RETURN_STAGE) not in \
            load_frontier_bundle_metadata(
                root, [seed], FURNACE_RETURN_STAGE + 2)
        proven_payload["public_furnace_horizontal_capture_proven"] = True
        with open(canonical_meta, "w") as f:
            json.dump(proven_payload, f)
        restored_proven = load_frontier_bundle_metadata(
            root, [seed], FURNACE_RETURN_STAGE + 2)
        assert restored_proven[(0, FURNACE_RETURN_STAGE)][1] == \
            proven_payload
        horizontal_payload["public_workstation_homing"][5] = 32.0
        with open(canonical_meta, "w") as f:
            json.dump(horizontal_payload, f)
        assert (0, FURNACE_RETURN_STAGE) not in \
            load_frontier_bundle_metadata(
                root, [seed], FURNACE_RETURN_STAGE + 2)

    # The reservoir does not relax the following ingot frontier: stage 25
    # still requires all six public ingots, not historical ore or height.
    current = np.zeros((2, 23), dtype=np.int32)
    history = np.zeros_like(current)
    current[:, IX_INGOT] = [5, 6]
    current[:, IX_TABLE] = 1
    history[:, IX_IRONORE] = 6
    assert policy_frontier_capture_mask(
        np.asarray([25, 25]), current, history).tolist() == [False, True]


def test_iron_heldout_anchor_order_is_distinct_and_restores_exact_history():
    def record(slot, marker, elapsed):
        status = np.zeros(23, dtype=np.int32)
        status[IX_IRONORE] = 1
        status[IX_HELD] = 274
        best = status.copy()
        best[IX_COBBLE] = marker
        digest = lambda name: hashlib.sha256(
            f"{marker}:{name}".encode()).hexdigest()
        snapshot = digest("snapshot")
        meta = {
            "status23": status.tolist(),
            "historical_best23": best.tolist(),
            "public_history_stage": IRON_MATERIAL_STAGE,
            "sampled_lineage_decision": elapsed,
            "cold_spawn_lineage": True,
            "capture_only_no_updates": True,
            "sampled_action_authoritative": True,
            "snapshot_sha256": snapshot,
            "world_snapshot_sha256": snapshot,
            "full_cold_action_trace_sha256": digest("trace"),
            "public_observation_stack_sha256": digest("stack"),
        }
        return (slot, 0, f"anchor-{marker}.bsnp", meta)

    first = record(9, 101, 2752)
    second = record(4, 202, 4916)
    ordered = deterministic_iron_heldout_anchor_records(
        [first, second], required=2)
    expected = sorted([first, second], key=lambda value: (
        value[3]["snapshot_sha256"],
        value[3]["full_cold_action_trace_sha256"],
        value[3]["public_observation_stack_sha256"],
        value[1], value[0]))
    assert [value[0] for value in ordered] == \
        [value[0] for value in expected]
    for field in ("snapshot_sha256", "world_snapshot_sha256",
                  "full_cold_action_trace_sha256",
                  "public_observation_stack_sha256"):
        assert len({value[3][field] for value in ordered}) == 2

    slot_best = np.zeros((12, 23), dtype=np.int32)
    slot_units = np.zeros(12, dtype=np.int32)
    slot_stage = np.zeros(12, dtype=np.int32)
    slot_elapsed = np.zeros(12, dtype=np.int32)
    for slot, _seed_i, _path, meta, elapsed in ordered:
        slot_best[slot] = meta["historical_best23"]
        slot_stage[slot] = meta["public_history_stage"]
        slot_elapsed[slot] = elapsed
    slots = np.asarray([value[0] for value in ordered], dtype=np.int64)
    restored_elapsed = trainer.restore_public_elapsed_decisions(
        slots, slot_elapsed)
    restored_best, restored_units, restored_stage = \
        restore_public_slot_history(
            slots, slot_best, slot_units, slot_stage)
    assert restored_elapsed.tolist() == [value[4] for value in ordered]
    assert restored_stage.tolist() == [IRON_MATERIAL_STAGE] * 2
    assert restored_units.tolist() == [0, 0]
    assert restored_best[:, IX_COBBLE].tolist() == [
        value[3]["historical_best23"][IX_COBBLE] for value in ordered]

    duplicate = copy.deepcopy(second)
    duplicate[3]["public_observation_stack_sha256"] = \
        first[3]["public_observation_stack_sha256"]
    try:
        deterministic_iron_heldout_anchor_records(
            [first, duplicate], required=2)
        raise AssertionError("duplicate held-out stack proof was accepted")
    except RuntimeError as error:
        assert "share public_observation_stack_sha256" in str(error)


def test_stage22_heldout_anchors_require_adjacent_close_and_distinct_proof():
    def record(slot, marker, elapsed):
        status = np.zeros(23, dtype=np.int32)
        status[IX_SPICK] = 1
        pre = status.copy()
        pre[IX_CONTAINER] = 2
        inventory = np.zeros((36, 3), dtype=np.int32)
        inventory[11] = [274, 1, marker]
        row = np.arange(15, dtype="<f8") + marker
        digest = lambda name: hashlib.sha256(
            f"{marker}:{name}".encode()).hexdigest()
        snapshot = digest("snapshot")
        meta = {
            "snapshot_version": trainer.BLAZE_SNAPSHOT_VERSION,
            "stage": 22,
            "status23": status.tolist(),
            "pre_status23": pre.tolist(),
            "public_inventory_layout": inventory.tolist(),
            "historical_best23": status.tolist(),
            "public_history_stage": 22,
            "sampled_lineage_decision": elapsed,
            "cold_spawn_lineage": True,
            "capture_only_no_updates": True,
            "source": "sampled_policy_rollout",
            "sampled_action_authoritative": True,
            "sampled_action_row_15": row.tolist(),
            "sampled_action_row_sha256": sampled_action_row_sha256(row),
            "sampled_lineage_id": digest("lineage"),
            "snapshot_sha256": snapshot,
            "world_snapshot_sha256": snapshot,
            "full_cold_action_trace_sha256": digest("trace"),
            "public_observation_stack_sha256": digest("stack"),
            "full_cold_action_trace_starts_t0": True,
            "full_cold_action_trace_action_abi": 15,
            "policy_parameter_sha256": digest("policy"),
            "loaded_policy_parameter_sha256": digest("policy"),
            "cpu_metal_reset_parity": True,
            "cpu_metal_reset_parity_snapshot_sha256": snapshot,
        }
        return (slot, 0, f"stage22-{marker}.bsnp", meta)

    first = record(4, 11, 1800)
    second = record(5, 22, 4200)
    ordered = trainer.deterministic_stage22_heldout_anchor_records(
        [second, first], required=2)
    assert len(ordered) == 2
    assert {entry[3]["sampled_lineage_id"] for entry in ordered} == {
        first[3]["sampled_lineage_id"], second[3]["sampled_lineage_id"]}
    invalid = copy.deepcopy(second)
    invalid[3]["pre_status23"][IX_CONTAINER] = 1
    try:
        trainer.deterministic_stage22_heldout_anchor_records(
            [first, invalid], required=2)
        raise AssertionError("non-furnace close stage22 proof was admitted")
    except RuntimeError:
        pass

    impossible = copy.deepcopy(second)
    impossible[3]["public_inventory_layout"][11] = [257, 1, 0]
    try:
        trainer.deterministic_stage22_heldout_anchor_records(
            [first, impossible], required=2)
        raise AssertionError("stage22 anchor without stone pick was admitted")
    except RuntimeError:
        pass

    replayed = copy.deepcopy(second)
    replayed_meta = replayed[3]
    replayed_meta.update({
        "source": "authoritative_sampled_action_replay",
        "replay_derived_from_authoritative_t0_trace": True,
        "replay_counts_as_independent_lineage": False,
        "replay_parent_ore1_lineage_id":
            replayed_meta["sampled_lineage_id"],
        "replay_boundary_action_prefix_sha256":
            replayed_meta["full_cold_action_trace_sha256"],
        "replay_final_matches_parent_ore1": True,
        "replay_parent_ore1_snapshot_sha256":
            hashlib.sha256(b"parent-world").hexdigest(),
        "replay_parent_ore1_action_trace_sha256":
            hashlib.sha256(b"parent-trace").hexdigest(),
        "replay_final_ore1_snapshot_sha256":
            hashlib.sha256(b"parent-world").hexdigest(),
    })
    accepted = trainer.deterministic_stage22_heldout_anchor_records(
        [first, replayed], required=2)
    assert len(accepted) == 2
    mislabeled = copy.deepcopy(replayed)
    mislabeled[3]["replay_counts_as_independent_lineage"] = True
    try:
        trainer.deterministic_stage22_heldout_anchor_records(
            [first, mislabeled], required=2)
        raise AssertionError("replay-derived stage22 counted as independent")
    except RuntimeError:
        pass
    duplicate = copy.deepcopy(second)
    duplicate[3]["full_cold_action_trace_sha256"] = \
        first[3]["full_cold_action_trace_sha256"]
    try:
        trainer.deterministic_stage22_heldout_anchor_records(
            [first, duplicate], required=2)
        raise AssertionError("duplicate stage22 trace was admitted")
    except RuntimeError:
        pass


def test_iron_heldout_eval_has_fail_closed_frontier_write_barrier():
    calls = []

    def forbidden(name):
        def writer():
            calls.append(name)
            raise AssertionError(f"held-out invoked {name}")
        return writer

    writers = [forbidden(name) for name in (
        "capture", "save_snapshot", "write_policy",
        "write_frontier_json", "write_public_stack")]
    for writer in writers:
        eligible = heldout_frontier_capture_mask(
            np.ones(4, dtype=bool), heldout_eval=True)
        if eligible.any():
            writer()
    assert calls == []
    assert heldout_frontier_capture_mask(
        np.asarray([True, False]), heldout_eval=False).tolist() == \
        [True, False]


def test_iron_heldout_completion_counts_only_live_exact_ore1_crossing():
    start = np.asarray([1, 1, 6, 1, 1, 1, 1], dtype=np.int32)
    prior = np.asarray([5, 5, 6, 6, 5, 4, 2], dtype=np.int32)
    current = np.asarray([6, 8, 6, 8, 6, 5, 1], dtype=np.int32)
    already = np.asarray(
        [False, False, False, False, True, False, False])
    held = np.full(7, 274, dtype=np.int32)
    container = np.zeros(7, dtype=np.int32)
    done = np.zeros(7, dtype=bool)
    mask = heldout_iron_completion_transition_mask(
        start, prior, current, held, held, container, done, already)
    assert mask.tolist() == [True, True, False, False, False, False, False]

    # A historical/stale maximum is deliberately absent from the predicate:
    # only the adjacent live public inventory transition can contribute.
    stale_historical_high = np.full(7, 999, dtype=np.int32)
    assert stale_historical_high.max() == 999
    assert np.array_equal(mask, heldout_iron_completion_transition_mask(
        start, prior, current, held, held, container, done, already))

    # Stage22 evaluation uses the same adjacent live predicate with an exact
    # loaded zero count. Historical maxima, stale post-load counts, and a
    # previously completed lane never contribute.
    start0 = np.asarray([0, 0, 1, 0, 0], dtype=np.int32)
    prior0 = np.asarray([0, 0, 0, 1, 0], dtype=np.int32)
    current0 = np.asarray([1, 2, 1, 1, 1], dtype=np.int32)
    ended0 = np.asarray([False, False, False, False, True])
    held0 = np.full(5, 274, dtype=np.int32)
    container0 = np.zeros(5, dtype=np.int32)
    stage22 = heldout_iron_completion_transition_mask(
        start0, prior0, current0, held0, held0, container0, ended0,
        np.zeros(5, dtype=bool), required_start=0,
        required_target=1)
    assert stage22.tolist() == [True, True, False, False, False]

    # Item 274 is the legal stone pick for natural iron. The later iron pick
    # (257), an open GUI, or a terminal/reset row cannot satisfy the proof.
    held0[1] = 257
    prior_held0 = held0.copy()
    container0[2] = 2
    ended0[3] = True
    strict = heldout_iron_completion_transition_mask(
        np.zeros(5, dtype=np.int32), np.zeros(5, dtype=np.int32),
        np.ones(5, dtype=np.int32), prior_held0, held0, container0, ended0,
        np.zeros(5, dtype=bool), required_start=0, required_target=1)
    assert strict.tolist() == [True, False, False, False, False]

    adjacent_held = heldout_iron_completion_transition_mask(
        np.zeros(3, dtype=np.int32), np.zeros(3, dtype=np.int32),
        np.ones(3, dtype=np.int32), np.asarray([274, 0, 257]),
        np.asarray([0, 274, 257]), np.zeros(3, dtype=np.int32),
        np.zeros(3, dtype=bool), np.zeros(3, dtype=bool),
        required_start=0, required_target=1)
    assert adjacent_held.tolist() == [True, True, False]


def test_iron_transition_resume_evidence_is_exact_checkpoint_bound():
    with tempfile.TemporaryDirectory() as root:
        warm = os.path.join(root, "warm.pt")
        sidecar = os.path.join(root, "training.json")
        evidence = os.path.join(root, "resume.json")
        with open(warm, "wb") as stream:
            stream.write(b"exact option23 checkpoint")
        source = {
            "iron_adjacent_transition_counts": {
                "1->2": 60, "2->3": 106, "3->4": 127,
                "4->5": 89, "5->6": 117,
            },
            "iron_cold_anchor_transition_counts": {"42": 27, "46": 33},
        }
        with open(sidecar, "w", encoding="utf-8") as stream:
            json.dump(source, stream, sort_keys=True)
        canonical = json.dumps({
            "adjacent": [60, 106, 127, 89, 117],
            "cold": {"42": 27, "46": 33},
        }, sort_keys=True, separators=(",", ":")).encode()
        payload = {
            "format": "iron_transition_resume_evidence_v1",
            "warm_checkpoint_sha256": file_sha256(warm),
            "source_training_sidecar": sidecar,
            "source_training_sidecar_sha256": file_sha256(sidecar),
            "counter_sha256": hashlib.sha256(canonical).hexdigest(),
        }
        with open(evidence, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, sort_keys=True)
        adjacent, cold = load_iron_transition_resume_evidence(
            evidence, warm, (42, 46))
        assert adjacent.tolist() == [60, 106, 127, 89, 117]
        assert cold == {42: 27, 46: 33}

        # Counts are admission telemetry only. Loading them cannot touch an
        # already sampled ABI-15 row or any policy tensor.
        sampled = np.arange(30, dtype=np.float64).reshape(2, 15)
        sampled_before = sampled.copy()
        policy = trainer.ChainPolicy()
        policy_before = {k: v.detach().clone()
                         for k, v in policy.state_dict().items()}
        load_iron_transition_resume_evidence(evidence, warm, (42, 46))
        assert np.array_equal(sampled, sampled_before)
        assert all(torch.equal(policy.state_dict()[k], v)
                   for k, v in policy_before.items())

        for mutation in ("warm", "sidecar", "anchors"):
            if mutation == "warm":
                with open(warm, "ab") as stream:
                    stream.write(b"changed")
                args = (evidence, warm, (42, 46))
            elif mutation == "sidecar":
                with open(warm, "wb") as stream:
                    stream.write(b"exact option23 checkpoint")
                with open(sidecar, "a", encoding="utf-8") as stream:
                    stream.write(" ")
                args = (evidence, warm, (42, 46))
            else:
                with open(sidecar, "w", encoding="utf-8") as stream:
                    json.dump(source, stream, sort_keys=True)
                args = (evidence, warm, (42, 47))
            try:
                load_iron_transition_resume_evidence(*args)
                raise AssertionError(f"accepted invalid {mutation} evidence")
            except ValueError:
                pass


def test_progressive_iron_reservoir_is_monotonic_durable_and_stage_safe():
    # A freshly sampled legal stage-23 frontier seeds the progressive ledger
    # at one.  Wrong-stage/out-of-order states cannot initialize it, and an
    # established high can neither regress nor jump through this base path.
    assert iron_material_level_after_stage_capture(0, 23, 1) == 1
    assert iron_material_level_after_stage_capture(0, 22, 1) == 0
    assert iron_material_level_after_stage_capture(0, 23, 2) == 0
    assert iron_material_level_after_stage_capture(3, 23, 1) == 3
    assert iron_material_level_after_stage_capture(3, 23, 4) == 3

    # Sparse option-22 rehearsal cycles validated geometry slots exactly,
    # independent of actions/rewards. Wrong option rows stay bit-exact and an
    # irregular second reset batch resumes the per-seed cursor.
    base_slots = np.asarray([9, 9, 9, 7, 7, 7, 4], dtype=np.int64)
    route_seeds = np.asarray([0, 0, 0, 1, 1, 1, 0], dtype=np.int64)
    route_stages = np.asarray([22, 22, 22, 22, 21, 22, 0], dtype=np.int64)
    choices = {0: [42, 43, 44], 1: [60, 61]}
    cursor = np.zeros(2, dtype=np.int64)
    routed = route_strict_stage22_balanced_slots(
        base_slots, route_seeds, route_stages, choices, cursor)
    assert routed.tolist() == [42, 43, 44, 60, 7, 61, 4]
    assert cursor.tolist() == [0, 0]
    sampled_rows = np.arange(45, dtype=np.float64).reshape(3, 15)
    sampled_before = sampled_rows.copy()
    routed_again = route_strict_stage22_balanced_slots(
        np.asarray([9, 9, 9, 9]), np.asarray([0, 0, 1, 1]),
        np.asarray([22, 22, 22, 21]), choices, cursor)
    assert routed_again.tolist() == [42, 43, 60, 9]
    assert cursor.tolist() == [2, 1]
    assert np.array_equal(sampled_rows, sampled_before)

    status = np.zeros((7, 23), dtype=np.int32)
    stage = np.full(7, IRON_MATERIAL_STAGE, dtype=np.int64)
    level = np.array([1, 1, 2, 3, 3, 3, 5], dtype=np.int32)
    status[:, IX_HELD] = 274
    status[:, IX_IRONORE] = [2, 1, 3, 4, 2, 3, 6]
    status[1, IX_HELD] = 0
    mask = iron_material_capture_mask(status, stage, level)
    # Ordered 1->2, 2->3 and 3->4 highs are accepted. Wrong tool/current
    # loss, 3->2->3 replay, and terminal iron6 are not reservoir captures.
    assert mask.tolist() == [True, False, True, True, False, False, False]
    wrong_stage = stage.copy()
    wrong_stage[0] = 22
    assert not bool(iron_material_capture_mask(
        status, wrong_stage, level)[0])

    # Adjacent-transition telemetry must use a boolean lane mask even though
    # deferred-sync Metal publishes done as uint8.  Each legal 1->2 through
    # 5->6 transition is counted once; terminal/off-option/wrong-tool/GUI
    # rows cannot turn into integer fancy indices.
    prior_status = np.zeros((9, 23), dtype=np.int32)
    current_status = np.zeros_like(prior_status)
    public_stage = np.full(9, IRON_MATERIAL_STAGE, dtype=np.int32)
    done = np.zeros(9, dtype=np.uint8)
    prior_status[:, IX_IRONORE] = [1, 2, 3, 4, 5, 1, 2, 3, 4]
    current_status[:, IX_IRONORE] = [2, 3, 4, 5, 6, 2, 3, 4, 5]
    current_status[:, IX_HELD] = 274
    done[5] = 1
    public_stage[6] = IRON_MATERIAL_STAGE - 1
    current_status[7, IX_HELD] = 0
    current_status[8, IX_CONTAINER] = 2
    transition_indices = legal_iron_adjacent_transition_indices(
        prior_status, current_status, public_stage, done)
    assert transition_indices.tolist() == [0, 1, 2, 3, 4]
    transition_mask = legal_iron_adjacent_transition_mask(
        prior_status, current_status, public_stage, done)
    assert transition_mask.dtype == np.bool_
    assert np.flatnonzero(transition_mask).tolist() == [0, 1, 2, 3, 4]

    # Strict-geometry stage-22 attribution counts only the live closed-GUI,
    # held-stone-pick zero-to-one transition. Done rows and similar-looking
    # off-stage/tool/GUI/non-adjacent rows cannot be credited to an anchor.
    search_prior = np.zeros((7, 23), dtype=np.int32)
    search_current = np.zeros_like(search_prior)
    search_stage = np.full(7, 22, dtype=np.int32)
    search_done = np.zeros(7, dtype=np.uint8)
    search_prior[:, IX_HELD] = 274
    search_current[:, IX_HELD] = 274
    search_current[:, IX_IRONORE] = 1
    search_prior[0, IX_HELD] = 0  # sampled selection on break is legal
    search_stage[1] = 21
    search_prior[2, IX_HELD] = 257
    search_current[2, IX_HELD] = 257
    search_prior[3, IX_CONTAINER] = 2
    search_current[4, IX_CONTAINER] = 2
    search_done[5] = 1
    search_prior[6, IX_IRONORE] = 1
    search_current[6, IX_IRONORE] = 2
    search_mask = legal_iron_search_transition_mask(
        search_prior, search_current, search_stage, search_done)
    assert search_mask.dtype == np.bool_
    assert search_mask.tolist() == [True, False, False, False,
                                    False, False, False]

    # Stage-24 legality requires current six-ore plus the portable table
    # budget used by the shared post-diamond local crafting route; the
    # reservoir never labels ore2..5 as iron6.
    current = np.zeros((2, 23), dtype=np.int32)
    history = np.zeros_like(current)
    current[:, IX_HELD] = 274
    current[:, 6] = 1                 # current stone pick
    current[:, 7] = 1                 # retained smelting coal
    current[:, IX_TABLE] = 1          # retained portable table
    current[:, IX_IRONORE] = [5, 6]
    history[:, IX_IRONORE] = 6
    legal24 = policy_frontier_capture_mask(
        np.array([24, 24], dtype=np.int64), current, history)
    assert legal24.tolist() == [False, True]

    # Every material file remains durable, but one stage-23 key/slot restores
    # the highest contiguous variant with exact world bytes and public
    # history/workstation memory.
    with tempfile.TemporaryDirectory() as root:
        seed = 3
        memory_array = np.zeros(WORKSTATION_STATE_DIM, dtype=np.float32)
        memory_array[4] = 1.0
        memory_array[5:8] = [0.0, 52.0, 0.0]
        memory_array[WORKSTATION_ANCHOR_STATE_DIM] = 3
        memory_array[WORKSTATION_ANCHOR_STATE_DIM + 1] = 2
        trail = WORKSTATION_ANCHOR_STATE_DIM + 2
        memory_array[trail:trail + 9] = [0.0, 52.0, 0.0,
                                        1.0, 44.0, 0.0,
                                        2.0, 36.0, 0.0]
        assert public_furnace_breadcrumb_capture_eligible(memory_array)
        memory = memory_array.tolist()

        def metadata(count, material=False):
            public = [0] * 23
            public[IX_IRONORE] = count
            public[IX_HELD] = 274
            public[IX_SPICK] = 1
            public[IX_COAL] = 1
            best = public.copy()
            inventory = np.zeros((36, 3), dtype=np.int32)
            inventory[0] = [274, 1, 17]
            out = {
                "bundle_version": FRONTIER_BUNDLE_VERSION,
                "seed": seed, "stage": IRON_MATERIAL_STAGE,
                "source": "sampled_policy_rollout", "status_abi": 23,
                "action_abi": 15,
                "public_history_stage": IRON_MATERIAL_STAGE,
                "status23": public, "historical_best23": best,
                "public_inventory_layout": inventory.tolist(),
                "public_workstation_memory": memory,
            }
            empty = {"item": 0, "count": 0, "meta": 0}
            inactive = {
                "active": False, "position": [0, 0, 0],
                "input": empty.copy(), "fuel": empty.copy(),
                "output": empty.copy(), "burn_time": 0,
                "current_burn_time": 0, "cook_time": 0,
                "total_cook": 0,
            }
            active = copy.deepcopy(inactive)
            active.update({
                "active": True, "position": [0, 52, 0],
                "fuel": {"item": 263, "count": 1, "meta": 0},
            })
            furnace_state = {
                "snapshot_version": 3, "furnace_state_version": 1,
                "active_furnace": -1,
                "furnaces": [active] + [copy.deepcopy(inactive)
                                         for _ in range(15)],
            }
            out.update(snapshot_furnace_continuation_metadata(
                furnace_state))
            out["serialized_furnace_state"] = furnace_state
            if material:
                row = np.zeros(15, dtype="<f8")
                out.update({
                    "iron_material_count": count,
                    "material_acquisition_proof_version":
                        IRON_MATERIAL_PROOF_VERSION,
                    "sampled_action_authoritative": True,
                    "sampled_action_row": row.tolist(),
                    "sampled_action_row_sha256":
                        sampled_action_row_sha256(row),
                    "sampled_lineage_id": f"lineage-{count}",
                    "sampled_lineage_generation": 0,
                    "sampled_lineage_decision": count,
                    "cold_spawn_lineage": True,
                    "held_tool_damage": 17,
                })
            return out

        base_snap, base_meta = frontier_bundle_paths(
            root, seed, IRON_MATERIAL_STAGE)
        with open(base_snap, "wb") as f:
            f.write(b"world-iron-1")
        base_policy = frontier_policy_path(
            root, seed, IRON_MATERIAL_STAGE)
        with open(base_policy, "wb") as f:
            f.write(b"strict-cold-policy")
        base_row = np.zeros(15, dtype="<f8")
        trace_name = "seed3_stage23.actions.npy"
        trace_path = os.path.join(root, trace_name)
        trace = np.stack((base_row, base_row))
        with open(trace_path, "wb") as f:
            np.save(f, trace, allow_pickle=False)
        base_payload = metadata(1)
        base_payload.update({
            "capture_only_no_updates": True,
            "cold_spawn_lineage": True,
            "sampled_action_authoritative": True,
            "sampled_action_row_15": base_row.tolist(),
            "sampled_action_row_sha256":
                sampled_action_row_sha256(base_row),
            "sampling_policy_checkpoint": os.path.basename(base_policy),
            "sampling_policy_sha256": file_sha256(base_policy),
            "policy_parameter_sha256": "frozen-policy",
            "loaded_policy_parameter_sha256": "frozen-policy",
            "snapshot_sha256": file_sha256(base_snap),
            "world_snapshot_sha256": file_sha256(base_snap),
            "full_cold_action_trace": trace_name,
            "full_cold_action_trace_rows": len(trace),
            "full_cold_action_trace_sha256": file_sha256(trace_path),
            "full_cold_action_rows_sha256": hashlib.sha256(
                np.ascontiguousarray(trace).tobytes()).hexdigest(),
            "full_cold_action_trace_starts_t0": True,
            "full_cold_action_trace_action_abi": 15,
            "sampled_lineage_id": "strict-cold-lineage-1",
        })
        with open(base_meta, "w") as f:
            json.dump(base_payload, f)
        for count in (2, 3):
            snap, meta = iron_material_bundle_paths(root, seed, count)
            policy = iron_material_policy_path(root, seed, count)
            with open(snap, "wb") as f:
                f.write(f"world-iron-{count}".encode())
            with open(policy, "wb") as f:
                f.write(f"policy-iron-{count}".encode())
            material_payload = metadata(count, material=True)
            material_payload.update({
                "sampling_policy_checkpoint": os.path.basename(policy),
                "sampling_policy_sha256": file_sha256(policy),
                "snapshot_sha256": file_sha256(snap),
                "world_snapshot_sha256": file_sha256(snap),
            })
            with open(meta, "w") as f:
                json.dump(material_payload, f)

        loaded = load_frontier_bundle_metadata(
            root, [seed], IRON_MATERIAL_STAGE + 2)
        assert list(loaded) == [(0, IRON_MATERIAL_STAGE)]
        snap, meta = loaded[(0, IRON_MATERIAL_STAGE)]
        with open(snap, "rb") as f:
            assert f.read() == b"world-iron-3"
        assert meta["status23"][IX_IRONORE] == 3
        assert meta["historical_best23"] == metadata(
            3, material=True)["historical_best23"]
        assert meta["public_workstation_memory"] == memory

        # Balanced repair retains the canonical highest count and loads every
        # lower strict count into an independent slot. Routing is uniform and
        # depends only on public option/seed, never on an action or outcome.
        lower = select_iron_material_rehearsal_metadata(
            root, [seed], loaded, max_extras=2)
        assert [record[2]["status23"][IX_IRONORE]
                for record in lower] == [1, 2]
        slots = {0: {1: [101], 2: [102], 3: [103]}}
        stages = np.full(600, IRON_MATERIAL_STAGE, dtype=np.int64)
        routed = route_iron_material_rehearsal_slots(
            np.full(600, 77, dtype=np.int64),
            np.zeros(600, dtype=np.int64), stages, slots,
            np.random.default_rng(9))
        counts = np.bincount(routed - 101, minlength=3)
        assert np.all(counts > 150), counts
        off_stage = route_iron_material_rehearsal_slots(
            np.asarray([77]), np.asarray([0]), np.asarray([22]), slots,
            np.random.default_rng(9))
        assert off_stage.tolist() == [77]

        # Two independently proven ore1 worlds do not double ore1's count
        # mass: count is uniform first, then variant. Copied/replayed cold
        # lineage/world/trace proofs fail closed.
        duplicate_world = copy.deepcopy(base_payload)
        duplicate_world["sampled_lineage_id"] = "strict-cold-lineage-2"
        duplicate_world["full_cold_action_trace_sha256"] = "trace-2"
        try:
            validate_unique_cold_iron_rehearsal_records([
                (0, base_snap, base_payload),
                (0, base_snap, duplicate_world)])
            raise AssertionError("copied cold ore1 world was accepted")
        except RuntimeError as error:
            assert "copied/replayed strict cold ore1 world" in str(error)
        two_ore1 = {0: {1: [101, 104], 2: [102], 3: [103]}}
        routed = route_iron_material_rehearsal_slots(
            np.full(900, 77, dtype=np.int64),
            np.zeros(900, dtype=np.int64),
            np.full(900, IRON_MATERIAL_STAGE, dtype=np.int64), two_ore1,
            np.random.default_rng(19))
        count_bins = np.asarray([
            1 if slot in (101, 104) else 2 if slot == 102 else 3
            for slot in routed])
        count_hist = np.bincount(count_bins, minlength=4)[1:]
        assert np.all(count_hist > 250), count_hist
        ore1_variants = np.bincount(
            (routed[count_bins == 1] == 104).astype(np.int64), minlength=2)
        assert np.all(ore1_variants > 100), ore1_variants

        # Progressive snapshots are exact continuation states, not just
        # current-material counters. Missing public slots or a sidecar that
        # disagrees with the serialized v3 furnace payload must fail closed.
        _snap3, meta3 = iron_material_bundle_paths(root, seed, 3)
        with open(meta3) as f:
            exact_payload = json.load(f)
        missing_inventory = copy.deepcopy(exact_payload)
        missing_inventory.pop("public_inventory_layout")
        with open(meta3, "w") as f:
            json.dump(missing_inventory, f)
        try:
            load_frontier_bundle_metadata(
                root, [seed], IRON_MATERIAL_STAGE + 2)
            raise AssertionError("missing material inventory was accepted")
        except RuntimeError as error:
            assert "incompatible iron material metadata" in str(error)
        bad_fuel = copy.deepcopy(exact_payload)
        bad_fuel["serialized_furnace_fuel_ticks"] += 1
        with open(meta3, "w") as f:
            json.dump(bad_fuel, f)
        try:
            load_frontier_bundle_metadata(
                root, [seed], IRON_MATERIAL_STAGE + 2)
            raise AssertionError("mismatched material furnace was accepted")
        except RuntimeError as error:
            assert "iron material furnace metadata" in str(error)

    # A legacy progressive variant may still be durable evidence, but it
    # cannot replace a route-bearing base stage-23 world.  The loader keeps
    # the highest contiguous route-valid level and leaves the old file alone.
    with tempfile.TemporaryDirectory() as root:
        seed = 3
        base_snap, base_meta = frontier_bundle_paths(
            root, seed, IRON_MATERIAL_STAGE)
        base_payload = metadata(1)
        with open(base_snap, "wb") as f:
            f.write(b"route-bearing-base")
        with open(base_meta, "w") as f:
            json.dump(base_payload, f)
        old_snap, old_meta = iron_material_bundle_paths(root, seed, 2)
        old_payload = metadata(2, material=True)
        old_payload.pop("material_acquisition_proof_version")
        old_payload["public_workstation_memory"] = [0.0] * \
            WORKSTATION_ANCHOR_STATE_DIM
        with open(old_snap, "wb") as f:
            f.write(b"legacy-endpoints-only")
        with open(old_meta, "w") as f:
            json.dump(old_payload, f)
        loaded = load_frontier_bundle_metadata(
            root, [seed], IRON_MATERIAL_STAGE + 2)
        selected_snap, selected_meta = loaded[(0, IRON_MATERIAL_STAGE)]
        with open(selected_snap, "rb") as f:
            assert f.read() == b"route-bearing-base"
        assert selected_meta["status23"][IX_IRONORE] == 1
        with open(old_snap, "rb") as f:
            assert f.read() == b"legacy-endpoints-only"


def test_progressive_diamond_reservoir_is_monotonic_durable_and_stage_safe():
    status = np.zeros((7, 23), dtype=np.int32)
    stage = np.full(7, DIAMOND_MATERIAL_STAGE, dtype=np.int64)
    level = np.array([4, 4, 5, 6, 6, 6, 10], dtype=np.int32)
    status[:, IX_HELD] = 278
    status[:, IX_DPICK] = 1
    # Represented units are raw + three for the current crafted pick.
    status[:, IX_DIAMOND] = np.array([2, 1, 3, 4, 2, 3, 8])
    status[1, IX_HELD] = 257
    mask = diamond_material_capture_mask(status, stage, level)
    # Strict 4->5, 5->6 and 6->7 highs are accepted. Wrong tool, current
    # loss, 6->6 replay, and terminal 11 units are not reservoir captures.
    assert mask.tolist() == [True, False, True, True, False, False, False]
    wrong_stage = stage.copy()
    wrong_stage[0] = 34
    assert not bool(diamond_material_capture_mask(
        status, wrong_stage, level)[0])
    open_gui = status.copy()
    open_gui[0, 11] = 1
    assert not bool(diamond_material_capture_mask(
        open_gui, stage, level)[0])

    # Stage-36 legality remains the original current-eleven represented-unit
    # contract; the stage-35 reservoir cannot label ten units as diamond11.
    current = np.zeros((2, 23), dtype=np.int32)
    history = np.zeros_like(current)
    current[:, IX_HELD] = 278
    current[:, IX_DPICK] = 1
    current[:, IX_DIAMOND] = [7, 8]  # represented 10 / 11
    history[:, IX_DPICK] = 1
    history[:, IX_DIAMOND] = 8
    legal36 = policy_frontier_capture_mask(
        np.array([36, 36], dtype=np.int64), current, history)
    assert legal36.tolist() == [False, True]

    # Distinct evidence files survive, while the single stage-35 slot loads
    # the highest contiguous world + history + workstation-memory variant.
    with tempfile.TemporaryDirectory() as root:
        seed = 10
        memory = [float(i) for i in range(WORKSTATION_STATE_DIM)]

        def metadata(count, material=False):
            public = [0] * 23
            public[IX_DIAMOND] = count - 3
            public[IX_DPICK] = 1
            public[IX_HELD] = 278
            best = public.copy()
            out = {
                "bundle_version": FRONTIER_BUNDLE_VERSION,
                "seed": seed, "stage": DIAMOND_MATERIAL_STAGE,
                "source": "sampled_policy_rollout", "status_abi": 23,
                "action_abi": 15,
                "public_history_stage": DIAMOND_MATERIAL_STAGE,
                "status23": public, "historical_best23": best,
                "diamond_units": count,
                "public_workstation_memory": memory,
            }
            out.update(exact_test_furnace_snapshot_metadata())
            layout = np.zeros((36, 3), dtype=np.int32)
            layout[0] = [278, 1, 7]
            layout[1] = [264, count - 3, 0]
            out.update(diamond_frontier_inventory_metadata(
                np.asarray(public, dtype=np.int32), layout))
            if material:
                out["diamond_material_count"] = count
            return out

        base_snap, base_meta = frontier_bundle_paths(
            root, seed, DIAMOND_MATERIAL_STAGE)
        with open(base_snap, "wb") as f:
            f.write(b"world-diamond-4")
        with open(base_meta, "w") as f:
            json.dump(metadata(4), f)
        sampled_row = np.asarray(
            [1., 1., 0., 0., 1., 0., 0., 1., 1., -1., -1., 0., 0.,
             -1., -1.], dtype=np.float64)
        for count in (5, 6):
            snap, meta = diamond_material_bundle_paths(root, seed, count)
            with open(snap, "wb") as f:
                f.write(f"world-diamond-{count}".encode())
            policy = diamond_material_policy_path(root, seed, count)
            with open(policy, "wb") as f:
                f.write(f"policy-diamond-{count}".encode())
            out = metadata(count, material=True)
            prior = np.asarray(out["status23"], dtype=np.int32)
            prior[IX_DIAMOND] -= 1
            out.update({
                "material_acquisition_proof_version":
                    DIAMOND_MATERIAL_PROOF_VERSION,
                "pre_status23": prior.tolist(),
                "pre_container": 0, "post_container": 0,
                "sampled_material_increment_proven": True,
                "sampled_action_authoritative": True,
                "sampled_action_row_15": sampled_row.tolist(),
                "sampled_action_row_sha256":
                    sampled_action_row_sha256(sampled_row),
                "sampled_lineage_id": ("5" if count == 5 else "6") * 64,
                "sampled_lineage_generation": count,
                "sampled_lineage_decision": count * 7,
                "same_lineage_transition": True,
                "sampling_policy_checkpoint": os.path.basename(policy),
                "sampling_policy_sha256": file_sha256(policy),
                "snapshot_sha256": file_sha256(snap),
            })
            with open(meta, "w") as f:
                json.dump(out, f)

        loaded = load_frontier_bundle_metadata(
            root, [seed], DIAMOND_MATERIAL_STAGE + 2)
        assert list(loaded) == [(0, DIAMOND_MATERIAL_STAGE)]
        snap, meta = loaded[(0, DIAMOND_MATERIAL_STAGE)]
        with open(snap, "rb") as f:
            assert f.read() == b"world-diamond-6"
        assert diamond_units_numpy(np.asarray(
            meta["status23"], dtype=np.int32)[None]).tolist() == [6]
        assert meta["historical_best23"] == metadata(
            6, material=True)["historical_best23"]
        assert meta["public_workstation_memory"] == memory

        # An old variant without live transition proof remains evidence but
        # cannot replace the highest restartable contiguous world. The loader
        # falls back to the preceding proof-backed level.
        broken = metadata(6, material=True)
        with open(meta_path := diamond_material_bundle_paths(
                root, seed, 6)[1], "w") as f:
            json.dump(broken, f)
        loaded = load_frontier_bundle_metadata(
            root, [seed], DIAMOND_MATERIAL_STAGE + 2)
        snap, meta = loaded[(0, DIAMOND_MATERIAL_STAGE)]
        with open(snap, "rb") as f:
            assert f.read() == b"world-diamond-5"
        assert meta["diamond_material_count"] == 5


def test_progressive_diamond_height_reservoir_is_public_and_durable():
    status = np.zeros((8, 23), dtype=np.int32)
    status[:, IX_HELD] = 278
    status[:, IX_DPICK] = 1
    status[:, IX_DIAMOND] = 6            # exactly nine represented units
    stage = np.full(8, DIAMOND_MATERIAL_STAGE, dtype=np.int64)
    pose_y = np.asarray([4.1, 4.9, 5.0, 5.2, 6.0, 6.1, 13.0, 7.0])
    prior = np.asarray([3, 4, 4, 5, 5, 5, 5, 6])
    material = np.full(8, 9, dtype=np.int32)
    stable = np.asarray([3, 3, 3, 3, 3, 3, 3, 2], dtype=np.uint8)
    status[3, IX_HELD] = 257             # wrong tool
    status[4, IX_DIAMOND] = 5            # current material loss
    status[5, 11] = 1                   # GUI open
    stage[7] = 34                        # wrong public option
    mask = diamond_height_capture_mask(
        status, stage, pose_y, stable, prior, material)
    assert mask.tolist() == [True, False, True, False,
                             False, False, False, False]
    assert not diamond_height_capture_mask(
        status[:1], stage[:1], np.asarray([6.1]), np.asarray([2]),
        np.asarray([5]), material[:1]).any()
    # 5->4->5 replay is rejected by the strict retained high.
    replay_status = status[:1].copy()
    replay_stage = stage[:1].copy()
    replay_material = material[:1].copy()
    assert not diamond_height_capture_mask(
        replay_status, replay_stage, np.asarray([4.9]),
        np.asarray([3]), np.asarray([5]), replay_material).any()
    assert not diamond_height_capture_mask(
        replay_status, replay_stage, np.asarray([5.9]),
        np.asarray([3]), np.asarray([5]), replay_material).any()

    # The canonical stage-35 pair restores the exact highest world, public
    # history, workstation state, staircase phase, and signed-turn anchor.
    with tempfile.TemporaryDirectory() as root:
        seed = 10
        snap, meta_path = frontier_bundle_paths(
            root, seed, DIAMOND_MATERIAL_STAGE)
        variant_snap, variant_meta = diamond_height_bundle_paths(
            root, seed, 7)
        memory = [float(i) for i in range(WORKSTATION_STATE_DIM)]
        public = status[0].tolist()
        payload = {
            "bundle_version": FRONTIER_BUNDLE_VERSION,
            "seed": seed, "stage": DIAMOND_MATERIAL_STAGE,
            "source": "sampled_policy_rollout", "status_abi": 23,
            "action_abi": 15,
            "public_history_stage": DIAMOND_MATERIAL_STAGE,
            "status23": public, "historical_best23": public,
            "diamond_units": 9, "diamond_material_count": 9,
            "diamond_height_level": 7,
            "public_workstation_memory": memory,
            "public_staircase_phase": 4,
            "public_staircase_yaw_anchor": -75.0,
        }
        payload.update(exact_test_furnace_snapshot_metadata())
        layout = np.zeros((36, 3), dtype=np.int32)
        layout[0] = [278, 1, 12]
        layout[1] = [264, 6, 0]
        payload.update(diamond_frontier_inventory_metadata(
            np.asarray(public, dtype=np.int32), layout))
        for path, body in ((snap, b"world-height-7"),
                           (variant_snap, b"world-height-7")):
            with open(path, "wb") as f:
                f.write(body)
        for path in (meta_path, variant_meta):
            with open(path, "w") as f:
                json.dump(payload, f)
        loaded = load_frontier_bundle_metadata(
            root, [seed], DIAMOND_MATERIAL_STAGE + 2)
        loaded_snap, loaded_meta = loaded[(0, DIAMOND_MATERIAL_STAGE)]
        with open(loaded_snap, "rb") as f:
            assert f.read() == b"world-height-7"
        assert loaded_meta["diamond_height_level"] == 7
        assert loaded_meta["public_workstation_memory"] == memory
        assert loaded_meta["public_staircase_phase"] == 4
        assert loaded_meta["public_staircase_yaw_anchor"] == -75.0


def test_height_frontier_rehearsal_recycle_is_bounded_and_option_local():
    seed = np.asarray([0, 0, 0, 0, 0, 1, 0, 0], dtype=np.int32)
    start = np.asarray([35, 35, 35, 35, 34, 35, 35, 0], dtype=np.int32)
    terminated = np.asarray(
        [False, False, False, False, False, False, True, False])
    mask = height_frontier_rehearsal_recycle_mask(
        seed, start, terminated, seed_index=0, capture_lane=2)
    # Four eligible live seed-0 stage-35 lanes yield exactly two cuts.  The
    # capture lane is included; seed/stage/terminal mismatches are untouched.
    assert mask.tolist() == [True, False, True, False,
                             False, False, False, False]
    assert mask.sum() == 2
    # A capture lane outside the exact rehearsal option must not recycle any
    # unrelated lane, and a one-lane option still makes forward progress.
    assert not height_frontier_rehearsal_recycle_mask(
        seed, start, terminated, 0, 4).any()
    one = height_frontier_rehearsal_recycle_mask(
        seed, start, terminated, 1, 5)
    assert one.tolist() == [False, False, False, False,
                            False, True, False, False]


def test_diamond_search_reservoir_is_monotonic_public_and_durable():
    status = np.zeros((7, 23), dtype=np.int32)
    status[:, IX_HELD] = 278
    status[:, IX_DPICK] = 1
    status[:, IX_DIAMOND] = 6
    status[:, IX_COBBLE] = [129, 128, 133, 140, 140, 140, 140]
    stage = np.full(7, DIAMOND_MATERIAL_STAGE, dtype=np.int64)
    prior = np.asarray([125, 125, 129, 136, 136, 136, 136])
    material = np.full(7, 9, dtype=np.int32)
    status[3, IX_HELD] = 257
    status[4, IX_DIAMOND] = 5
    status[5, 11] = 1
    stage[6] = 34
    mask = diamond_search_capture_mask(status, stage, prior, material)
    assert mask.tolist() == [True, False, True, False,
                             False, False, False]
    # 129 -> 125 -> 129 cannot replay a retained high, and current material
    # loss is rejected rather than certified by historical status.
    assert not diamond_search_capture_mask(
        status[:1], stage[:1], np.asarray([129]), material[:1]).any()
    # The measured units-7 plateau is eligible for the same public-only
    # excavation reservoir. Units 6 remains ineligible, so the repair cannot
    # pre-charge earlier diamond crafting/search options.
    units7 = status[:1].copy()
    units7[:, IX_DIAMOND] = 4
    assert diamond_search_capture_mask(
        units7, stage[:1], np.asarray([125]),
        np.asarray([7], dtype=np.int32)).item()
    units6 = units7.copy()
    units6[:, IX_DIAMOND] = 3
    assert not diamond_search_capture_mask(
        units6, stage[:1], np.asarray([125]),
        np.asarray([6], dtype=np.int32)).any()

    with tempfile.TemporaryDirectory() as root:
        seed = 10
        snap, meta_path = frontier_bundle_paths(
            root, seed, DIAMOND_MATERIAL_STAGE)
        variant_snap, variant_meta = diamond_search_bundle_paths(
            root, seed, 141)
        memory = [float(i) for i in range(WORKSTATION_STATE_DIM)]
        public = status[0].copy()
        public[IX_COBBLE] = 141
        payload = {
            "bundle_version": FRONTIER_BUNDLE_VERSION,
            "seed": seed, "stage": DIAMOND_MATERIAL_STAGE,
            "source": "sampled_policy_rollout", "status_abi": 23,
            "action_abi": 15,
            "public_history_stage": DIAMOND_MATERIAL_STAGE,
            "status23": public.tolist(),
            "historical_best23": public.tolist(),
            "diamond_units": 9, "diamond_material_count": 9,
            "diamond_height_level": 5,
            "diamond_search_cobble_count": 141,
            "public_workstation_memory": memory,
            "public_staircase_phase": 4,
            "public_staircase_yaw_anchor": 75.0,
        }
        payload.update(exact_test_furnace_snapshot_metadata())
        layout = np.zeros((36, 3), dtype=np.int32)
        layout[0] = [278, 1, 14]
        layout[1] = [264, 6, 0]
        payload.update(diamond_frontier_inventory_metadata(public, layout))
        for path in (snap, variant_snap):
            with open(path, "wb") as f:
                f.write(b"world-search-cobble-141")
        for path in (meta_path, variant_meta):
            with open(path, "w") as f:
                json.dump(payload, f)
        loaded = load_frontier_bundle_metadata(
            root, [seed], DIAMOND_MATERIAL_STAGE + 2)
        loaded_snap, loaded_meta = loaded[(0, DIAMOND_MATERIAL_STAGE)]
        with open(loaded_snap, "rb") as f:
            assert f.read() == b"world-search-cobble-141"
        assert loaded_meta["status23"][IX_COBBLE] == 141
        assert loaded_meta["diamond_search_cobble_count"] == 141
        assert loaded_meta["public_workstation_memory"] == memory
        assert loaded_meta["public_staircase_phase"] == 4
        assert loaded_meta["public_staircase_yaw_anchor"] == 75.0


def test_strict_diamond_search_variants_are_sampled_hashed_and_deduplicated():
    n = 5
    previous = np.zeros((n, 23), dtype=np.int32)
    current = np.zeros((n, 23), dtype=np.int32)
    previous[:, IX_HELD] = current[:, IX_HELD] = 278
    previous[:, IX_DPICK] = current[:, IX_DPICK] = 1
    previous[:, IX_DIAMOND] = current[:, IX_DIAMOND] = 4
    previous[:, IX_COBBLE] = [221, 222, 221, 221, 221]
    current[:, IX_COBBLE] = [222, 222, 222, 222, 222]
    stage = np.full(n, DIAMOND_MATERIAL_STAGE, dtype=np.int64)
    captured = np.full(n, 218, dtype=np.int32)
    material = np.full(n, 7, dtype=np.int32)
    prior_damage = np.full(n, 128, dtype=np.int32)
    prior_damage[1] = 129
    inventory = np.zeros((n, 36, 3), dtype=np.int32)
    inventory[:, 0] = [278, 1, 129]
    current[2, IX_HELD] = 257
    current[3, IX_CONTAINER] = 1
    current[4, IX_DIAMOND] = 3
    terminated = np.zeros(n, dtype=np.bool_)
    mask = diamond_search_transition_capture_mask(
        previous, current, stage, captured, material, prior_damage,
        inventory, terminated)
    # Current cobble/durability progress is required on the sampled decision;
    # first-observation equality, wrong tool, GUI-open, and material loss are
    # independently rejected.
    assert mask.tolist() == [True, False, False, False, False]

    def expect_runtime_error(call, text):
        try:
            call()
        except RuntimeError as exc:
            assert text in str(exc), exc
        else:
            raise AssertionError(f"expected RuntimeError containing {text}")

    def write_variant(root, seed, count, lineage, decision, pose,
                      world_bytes, damage=129):
        status = np.zeros(23, dtype=np.int32)
        status[IX_HELD] = 278
        status[IX_DPICK] = 1
        status[IX_DIAMOND] = 4
        status[IX_COBBLE] = count
        pre = status.copy()
        pre[IX_COBBLE] -= 1
        layout = np.zeros((36, 3), dtype=np.int32)
        layout[0] = [278, 1, damage]
        row = np.zeros(15, dtype=np.float64)
        row[0] = float((decision % 3) - 1)
        row_hash = sampled_action_row_sha256(row)
        inventory_meta = diamond_frontier_inventory_metadata(status, layout)
        bins = diamond_search_public_bins(
            np.asarray(pose, dtype=np.float64), count,
            inventory_meta["held_tool_damage"])
        variant = diamond_search_variant_id(
            lineage, decision, count, bins, row_hash)
        snap, meta_path, policy = diamond_search_proven_bundle_paths(
            root, seed, count, variant)
        with open(snap, "wb") as stream:
            stream.write(world_bytes)
        with open(policy, "wb") as stream:
            stream.write(f"policy-{decision}".encode())
        payload = {
            "bundle_version": FRONTIER_BUNDLE_VERSION,
            "search_progress_proof_version": 1,
            "seed": seed, "stage": DIAMOND_MATERIAL_STAGE,
            "stage_name": "diamond_pick_held",
            "source": "sampled_policy_rollout",
            "status_abi": 23, "action_abi": 15,
            "public_history_stage": DIAMOND_MATERIAL_STAGE,
            "status23": status.tolist(), "pre_status23": pre.tolist(),
            "historical_best23": status.tolist(),
            "diamond_units": 7, "diamond_material_count": 7,
            "diamond_search_cobble_count": count,
            "diamond_search_variant_id": variant,
            "sampled_search_progress_proven": True,
            "sampled_action_authoritative": True,
            "sampled_action_row_15": row.tolist(),
            "sampled_action_row_sha256": row_hash,
            "sampled_lineage_id": lineage,
            "sampled_lineage_generation": decision + 1,
            "sampled_lineage_decision": decision,
            "same_lineage_transition": True,
            "pre_held_tool_damage": damage - 1,
            "public_pose5": list(pose),
            "curriculum_only_search_restart": True,
            "cold_eval_replay_start_eligible": False,
            "counts_as_stage_success": False,
            "public_workstation_memory":
                [float(i) for i in range(WORKSTATION_STATE_DIM)],
            "public_staircase_phase": 0,
            "public_staircase_yaw_anchor": float(pose[3]),
            "sampling_policy_checkpoint": os.path.basename(policy),
            "sampling_policy_sha256": file_sha256(policy),
            "snapshot_sha256": file_sha256(snap),
        }
        payload.update(inventory_meta)
        payload.update(bins)
        with open(meta_path, "w") as stream:
            json.dump(payload, stream)
        validated = validate_diamond_search_frontier_metadata(
            meta_path, snap, policy, seed)
        assert validated["diamond_search_variant_id"] == variant
        return snap, meta_path, policy, payload

    def base_loaded(root, seed=2):
        status = np.zeros(23, dtype=np.int32)
        status[IX_HELD] = 278
        status[IX_DPICK] = 1
        status[IX_DIAMOND] = 4
        status[IX_COBBLE] = 218
        return {(0, DIAMOND_MATERIAL_STAGE): (
            os.path.join(root, "base.bsnp"),
            {"status23": status.tolist()})}

    with tempfile.TemporaryDirectory() as root:
        seed = 2
        records = [
            write_variant(root, seed, 222, "1" * 64, 10,
                          [0., 8., 0., 0., 0.], b"world-a"),
            write_variant(root, seed, 226, "2" * 64, 11,
                          [9., 8., 0., 45., 0.], b"world-b"),
            write_variant(root, seed, 230, "3" * 64, 12,
                          [17., 8., 9., 90., 0.], b"world-c"),
        ]
        selected = select_diamond_search_reservoir_metadata(
            root, [seed], base_loaded(root), max_extras=3)
        assert len(selected) == 3
        assert len({record[2]["sampled_lineage_id"]
                    for record in selected}) == 3
        assert len({record[2]["snapshot_sha256"]
                    for record in selected}) == 3
        # Reset routing changes only the curriculum snapshot id. Cold and
        # other option starts are exact, and the sampled action remains a
        # policy concern after reset.
        routed = route_diamond_entry_reservoir_slots(
            np.asarray([0, 35, 36]), np.zeros(3, dtype=np.int64),
            np.asarray([0, 35, 36]), {0: [40, 41, 42]},
            np.random.default_rng(5), option_stage=35)
        assert routed[0] == 0 and routed[2] == 36
        assert routed[1] in (40, 41, 42)
        assert all(record[2]["cold_eval_replay_start_eligible"] is False
                   for record in selected)

    with tempfile.TemporaryDirectory() as root:
        seed = 2
        lineage = "a" * 64
        write_variant(root, seed, 222, lineage, 20,
                      [0., 8., 0., 0., 0.], b"lineage-world-a")
        write_variant(root, seed, 226, lineage, 21,
                      [9., 8., 0., 45., 0.], b"lineage-world-b")
        expect_runtime_error(
            lambda: select_diamond_search_reservoir_metadata(
                root, [seed], base_loaded(root), max_extras=2),
            "replayed diamond search lineage")

    with tempfile.TemporaryDirectory() as root:
        seed = 2
        shared_world = b"copied-world-payload"
        write_variant(root, seed, 222, "b" * 64, 30,
                      [0., 8., 0., 0., 0.], shared_world)
        write_variant(root, seed, 226, "c" * 64, 31,
                      [9., 8., 0., 45., 0.], shared_world)
        expect_runtime_error(
            lambda: select_diamond_search_reservoir_metadata(
                root, [seed], base_loaded(root), max_extras=2),
            "copied diamond search world")

    with tempfile.TemporaryDirectory() as root:
        seed = 2
        # Independent lineages in the same public pose/yaw/progress bin are
        # legal evidence but deduplicate to one curriculum slot.
        write_variant(root, seed, 222, "d" * 64, 40,
                      [0., 8., 0., 0., 0.], b"bin-world-a")
        write_variant(root, seed, 223, "e" * 64, 41,
                      [1., 8., 1., 5., 0.], b"bin-world-b")
        selected = select_diamond_search_reservoir_metadata(
            root, [seed], base_loaded(root), max_extras=2)
        assert len(selected) == 1


def test_stage30_search_reservoir_is_public_bounded_and_durable():
    n = 9
    status = np.zeros((n, 23), dtype=np.int32)
    status[:, IX_COBBLE] = [102, 101, 104, 102, 102, 102, 102, 102, 102]
    status[:, IX_IPICK] = 2
    status[:, IX_HELD] = 257
    stage = np.full(n, DIAMOND_ENTRY_STAGE, dtype=np.int64)
    captured = np.full(n, 100, dtype=np.int32)
    stage[3] = 29                         # wrong public option
    status[4, IX_HELD] = 278             # wrong held tool
    status[5, IX_IPICK] = 1              # lost policy-crafted spare
    status[6, IX_DIAMOND] = 1            # material already advanced
    status[7, IX_CONTAINER] = 1          # GUI-open state is not searchable
    inventory = np.zeros((n, 36, 3), dtype=np.int32)
    inventory[:, 0] = [257, 1, 0]
    inventory[:, 1] = [257, 1, 0]
    inventory[2, 0, 2] = STAGE30_PICK_MAX_DAMAGE
    inventory[8, 0, 2] = STAGE30_PICK_MAX_DAMAGE + 1
    inventory[8, 1, 2] = STAGE30_PICK_MAX_DAMAGE + 1
    mask = diamond_entry_search_capture_mask(
        status, stage, captured, inventory)
    assert mask.tolist() == [True, False, True, False,
                             False, False, False, False, False]
    # A 102 -> loss -> 102 inventory replay cannot re-open the same high.
    assert not diamond_entry_search_capture_mask(
        status[:1], stage[:1], np.asarray([102]), inventory[:1]).any()
    # The measured 512-decision episode mines about three blocks. Preserve a
    # strict two-block high so progress can chain without lengthening the
    # trainer-only horizon into public pick exhaustion.
    assert DIAMOND_ENTRY_SEARCH_INCREMENT == 2

    # The contact subfrontier is current-public-state-only: centered semantic
    # diamond, legal materials, correct held pick, and useful ABI-v6 damage.
    contact_cam = np.zeros((9, CAM_H, CAM_W), dtype=np.int16)
    contact_cam[:, CY, CX] = 56
    contact_status = status.copy()
    contact_stage = stage.copy()
    contact_inventory = inventory.copy()
    contact_cam[1, CY, CX] = 1
    contact_status[2, IX_HELD] = 278
    contact_status[3, IX_IPICK] = 1
    contact_status[4, IX_DIAMOND] = 1
    contact_status[5, IX_CONTAINER] = 1
    contact_stage[6] = DIAMOND_ENTRY_STAGE - 1
    contact_inventory[7, 0, 2] = STAGE30_PICK_MAX_DAMAGE + 1
    contact_inventory[7, 1, 2] = STAGE30_PICK_MAX_DAMAGE + 1
    contact_cam[8, CY, CX] = 1
    contact_cam[8, CY, CX + 1] = 56
    assert diamond_entry_contact_capture_mask(
        contact_status, contact_stage, contact_cam,
        contact_inventory).tolist() == \
        [True, False, False, False, False, False, False, False, False]
    sampled_contact = torch.tensor(
        [[2, 0, 2, 0, 1, 0, 0, 0, 0, 0, 0, 8, 2]])
    sampled_contact_row = acts_to_rows(
        sampled_contact, torch.device("cpu")).clone()
    diamond_entry_contact_capture_mask(
        contact_status[:1], contact_stage[:1], contact_cam[:1],
        contact_inventory[:1])
    assert torch.equal(
        sampled_contact_row,
        acts_to_rows(sampled_contact, torch.device("cpu")))

    # Every stage-30+ generic sidecar can retain current represented diamonds
    # and exact public tool damage without consulting an action or hidden map.
    metadata_status = contact_status[0].copy()
    metadata_status[IX_DIAMOND] = 2
    metadata_inventory = contact_inventory[0].copy()
    metadata_inventory[0] = [257, 1, 119]
    metadata_inventory[1] = [257, 1, 121]
    metadata_inventory[2] = [264, 2, 0]
    metadata = diamond_frontier_inventory_metadata(
        metadata_status, metadata_inventory)
    assert metadata["current_diamond_units"] == 2
    assert metadata["held_item_id"] == 257
    assert metadata["held_tool_damage"] == 119
    assert metadata["iron_pick_damage"] == 119
    assert np.asarray(metadata["public_inventory_layout"]).shape == (36, 3)
    assert torch.equal(
        sampled_contact_row,
        acts_to_rows(sampled_contact, torch.device("cpu")))

    # The active and alternate policy-generated worlds own independent
    # high-water marks. Advancing one lineage cannot raise the other's gate.
    lineage_status = np.repeat(status[:1], 2, axis=0)
    lineage_status[:, IX_COBBLE] = [295, 235]
    lineage_stage = np.full(2, DIAMOND_ENTRY_STAGE, dtype=np.int64)
    lineage_inventory = np.repeat(inventory[:1], 2, axis=0)
    lane_snapshot = np.asarray([30, 126], dtype=np.int64)
    slot_levels = np.zeros(128, dtype=np.int32)
    slot_levels[30] = 293
    slot_levels[126] = 233
    assert diamond_entry_lineage_capture_mask(
        lineage_status, lineage_stage, lane_snapshot, slot_levels,
        lineage_inventory).tolist() == [True, True]
    slot_levels[30] = 295
    assert diamond_entry_lineage_capture_mask(
        lineage_status, lineage_stage, lane_snapshot, slot_levels,
        lineage_inventory).tolist() == [False, True]
    assert slot_levels[126] == 233

    # Public low-band entry is a separate strict curriculum dimension. It
    # never captures on the first surface observation, below the stable Y12
    # entry, a revisit, active digging, or a state that lost the legal
    # tool/material contract.
    depth_status = np.repeat(status[:1], 10, axis=0)
    depth_status[:, IX_COBBLE] = 108
    depth_stage = np.full(10, DIAMOND_ENTRY_STAGE, dtype=np.int64)
    pose_y = np.asarray(
        [12.9, 13.0, 11.9, 12.9, 12.9, 12.9, 12.9, 12.9, 9.9, 12.9])
    depth_high = np.asarray([13, 13, 12, 12, 13, 13, 13, 13, 13, 13])
    depth_stage[4] = DIAMOND_ENTRY_STAGE - 1
    depth_status[5, IX_HELD] = 278
    depth_status[6, IX_IPICK] = 1
    depth_status[7, IX_DIG] = 1
    depth_inventory = np.repeat(inventory[:1], 10, axis=0)
    depth_inventory[9, 0, 2] = STAGE30_PICK_MAX_DAMAGE + 1
    depth_inventory[9, 1, 2] = STAGE30_PICK_MAX_DAMAGE + 1
    assert diamond_entry_depth_capture_mask(
        depth_status, depth_stage, pose_y, depth_high,
        depth_inventory).tolist() == \
        [True, False, False, False, False, False, False, False, False,
         False]

    seed_lane = np.asarray([0, 0, 0, 0, 1, 0], dtype=np.int32)
    start = np.asarray([30, 30, 30, 29, 30, 0], dtype=np.int32)
    terminated = np.asarray([False, False, False, False, False, False])
    recycled = option_frontier_rehearsal_recycle_mask(
        seed_lane, start, terminated, 0, 1, DIAMOND_ENTRY_STAGE)
    assert recycled.tolist() == [True, True, False, False, False, False]
    assert recycled.sum() == 2

    # Unlike a terminal material milestone, a strict search-progress capture
    # is observation-only. It must not cut the capture lane or its peers:
    # uninterrupted sampled continuity runs until the independent public
    # stage-30 horizon. Wrong-stage/material rows were already rejected by
    # ``mask`` above, and this scheduling helper cannot change an action row.
    assert not diamond_entry_capture_recycle_mask(mask).any()
    sampled = torch.tensor(
        [[2, 1, 2, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1]])
    sampled_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    diamond_entry_capture_recycle_mask(mask)
    assert torch.equal(
        sampled_before, acts_to_rows(sampled, torch.device("cpu")))

    with tempfile.TemporaryDirectory() as root:
        seed = 3
        snap, meta_path = frontier_bundle_paths(
            root, seed, DIAMOND_ENTRY_STAGE)
        variant_snap, variant_meta = diamond_entry_search_bundle_paths(
            root, seed, 104)
        public = status[2].copy()
        memory = [float(i) for i in range(WORKSTATION_STATE_DIM)]
        public_inventory = np.zeros((36, 3), dtype=np.int32)
        public_inventory[0] = [257, 1, STAGE30_PICK_MAX_DAMAGE]
        public_inventory[1] = [257, 1, STAGE30_PICK_MAX_DAMAGE]
        payload = {
            "bundle_version": FRONTIER_BUNDLE_VERSION,
            "seed": seed, "stage": DIAMOND_ENTRY_STAGE,
            "source": "sampled_policy_rollout", "status_abi": 23,
            "action_abi": 15,
            "public_history_stage": DIAMOND_ENTRY_STAGE,
            "status23": public.tolist(),
            "historical_best23": public.tolist(),
            "diamond_units": 0,
            "diamond_entry_search_cobble_count": 104,
            "public_inventory_layout": public_inventory.tolist(),
            "iron_pick_damage": STAGE30_PICK_MAX_DAMAGE,
            "public_workstation_memory": memory,
            "public_staircase_phase": 3,
            "public_staircase_yaw_anchor": -30.0,
        }
        payload.update(exact_test_furnace_snapshot_metadata())
        for path in (snap, variant_snap):
            with open(path, "wb") as f:
                f.write(b"sampled-stage30-search-world")
        for path in (meta_path, variant_meta):
            with open(path, "w") as f:
                json.dump(payload, f)
        loaded = load_frontier_bundle_metadata(
            root, [seed], DIAMOND_ENTRY_STAGE + 2)
        loaded_snap, loaded_meta = loaded[(0, DIAMOND_ENTRY_STAGE)]
        with open(loaded_snap, "rb") as f:
            assert f.read() == b"sampled-stage30-search-world"
        assert loaded_meta["diamond_entry_search_cobble_count"] == 104
        assert loaded_meta["public_workstation_memory"] == memory
        assert loaded_meta["public_staircase_phase"] == 3
        assert loaded_meta["public_staircase_yaw_anchor"] == -30.0


def test_stage30_history_reservoir_is_public_bounded_and_reproducible():
    def payload(seed, count):
        status = np.zeros(23, dtype=np.int32)
        status[IX_COBBLE] = count
        status[IX_TABLE] = 1
        status[IX_IPICK] = 2
        status[IX_HELD] = 257
        public_inventory = np.zeros((36, 3), dtype=np.int32)
        public_inventory[0] = [257, 1, 0]
        public_inventory[1] = [257, 1, 0]
        result = {
            "bundle_version": FRONTIER_BUNDLE_VERSION,
            "seed": seed, "stage": DIAMOND_ENTRY_STAGE,
            "source": "sampled_policy_rollout", "status_abi": 23,
            "action_abi": 15,
            "public_history_stage": DIAMOND_ENTRY_STAGE,
            "status23": status.tolist(),
            "historical_best23": status.tolist(),
            "diamond_units": 0,
            "diamond_entry_search_cobble_count": count,
            "public_inventory_layout": public_inventory.tolist(),
            "iron_pick_damage": 0,
            "public_workstation_memory":
                [0.0] * WORKSTATION_STATE_DIM,
            "public_staircase_phase": 0,
            "public_staircase_yaw_anchor": 0.0,
            "public_entry_turn_direction": 0,
            "public_entry_heading_turns": DIAMOND_ENTRY_INITIAL_TURNS,
            "public_entry_heading_ready": True,
        }
        result.update(exact_test_furnace_snapshot_metadata())
        return result

    # Wrong public option and lost material/tool contracts are rejected before
    # a snapshot can enter the reset reservoir.
    valid = payload(2, 80)
    assert validate_diamond_entry_reservoir_metadata(valid, 2) == 80
    for mutate in (
            lambda x: x.update(public_history_stage=29),
            lambda x: x["status23"].__setitem__(IX_TABLE, 0),
            lambda x: x["status23"].__setitem__(IX_IPICK, 1),
            lambda x: x["status23"].__setitem__(IX_HELD, 278),
            lambda x: x["status23"].__setitem__(IX_DIAMOND, 1),
            lambda x: (
                x["public_inventory_layout"][0].__setitem__(
                    2, STAGE30_PICK_MAX_DAMAGE + 1),
                x["public_inventory_layout"][1].__setitem__(
                    2, STAGE30_PICK_MAX_DAMAGE + 1))):
        wrong = json.loads(json.dumps(valid))
        mutate(wrong)
        try:
            validate_diamond_entry_reservoir_metadata(wrong, 2)
        except RuntimeError:
            pass
        else:
            raise AssertionError("invalid stage-30 reservoir state accepted")

    with tempfile.TemporaryDirectory() as root:
        seeds = [2, 10]
        for seed, fixed_count, alternate_counts in (
                (2, 120, (60, 80, 100)),
                (10, 96, (40, 64, 80))):
            fixed_snap, fixed_meta = frontier_bundle_paths(
                root, seed, DIAMOND_ENTRY_STAGE)
            with open(fixed_snap, "wb") as f:
                f.write(f"fixed-{seed}".encode())
            with open(fixed_meta, "w") as f:
                json.dump(payload(seed, fixed_count), f)
            for alternate_count in alternate_counts:
                alt_snap, alt_meta = diamond_entry_search_bundle_paths(
                    root, seed, alternate_count)
                with open(alt_snap, "wb") as f:
                    f.write(f"alternate-{seed}-{alternate_count}".encode())
                with open(alt_meta, "w") as f:
                    json.dump(payload(seed, alternate_count), f)
        # Lower policy-earned depth evidence remains durable and unused. The
        # active fixed slot resumes at the public median while the extra slot
        # retains the lower quartile; old highs remain count-qualified files.
        depth_snap, depth_meta = diamond_entry_depth_bundle_paths(root, 2, 12)
        depth_payload = payload(2, 90)
        depth_payload["diamond_entry_depth_level"] = 12
        depth_payload["public_entry_turn_direction"] = -1
        with open(depth_snap, "wb") as f:
            f.write(b"policy-low-band-seed2-y12")
        with open(depth_meta, "w") as f:
            json.dump(depth_payload, f)
        loaded = load_frontier_bundle_metadata(
            root, seeds, DIAMOND_ENTRY_STAGE + 1)
        records = load_diamond_entry_reservoir_metadata(
            root, seeds, loaded,
            max_extras=DIAMOND_ENTRY_RESERVOIR_EXTRA_SLOTS)
        assert len(records) == DIAMOND_ENTRY_RESERVOIR_EXTRA_SLOTS == 2
        assert [(seeds[si], meta["diamond_entry_search_cobble_count"])
                for si, _path, meta in records] == [(2, 60), (10, 40)]
        bases, paired_records = select_diamond_entry_restart_metadata(
            root, seeds, loaded,
            max_extras=DIAMOND_ENTRY_RESERVOIR_EXTRA_SLOTS)
        assert [(seeds[si], record[2][
                    "diamond_entry_search_cobble_count"])
                for si, record in bases.items()] == [(2, 80), (10, 64)]
        with open(bases[0][1], "rb") as f:
            assert f.read() == b"alternate-2-80"
        assert [(seeds[si], meta["diamond_entry_search_cobble_count"])
                for si, _path, meta in paired_records] == \
            [(2, 60), (10, 40)]
        # Selection itself is read-only. The prior canonical ledger and its
        # count-qualified evidence are unchanged until a new sampled-policy
        # active-lineage capture is written.
        assert loaded[(0, DIAMOND_ENTRY_STAGE)][1][
            "diamond_entry_search_cobble_count"] == 120
        assert loaded[(1, DIAMOND_ENTRY_STAGE)][1][
            "diamond_entry_search_cobble_count"] == 96
        # A newly captured active lineage resumes exactly, while the median
        # becomes its one bounded diversity slot on the next launch.
        loaded[(0, DIAMOND_ENTRY_STAGE)][1][
            "diamond_entry_active_lineage"] = True
        active_bases, active_extras = select_diamond_entry_restart_metadata(
            root, seeds[:1], {(0, DIAMOND_ENTRY_STAGE):
                              loaded[(0, DIAMOND_ENTRY_STAGE)]},
            max_extras=1)
        assert active_bases[0][2][
            "diamond_entry_search_cobble_count"] == 120
        assert active_extras[0][2][
            "diamond_entry_search_cobble_count"] == 80
        # A legal ABI-v6 high-damage active state remains durable evidence but
        # cannot seed a 128-decision curriculum window that may exhaust it.
        # Selection falls back to low-damage policy histories only; snapshot
        # legality and all cold/evaluator/replay semantics remain unchanged.
        assert STAGE30_RESTART_PICK_MAX_DAMAGE < STAGE30_PICK_MAX_DAMAGE
        loaded[(0, DIAMOND_ENTRY_STAGE)][1]["iron_pick_damage"] = \
            STAGE30_RESTART_PICK_MAX_DAMAGE + 1
        loaded[(0, DIAMOND_ENTRY_STAGE)][1][
            "public_inventory_layout"][0][2] = \
            STAGE30_RESTART_PICK_MAX_DAMAGE + 1
        loaded[(0, DIAMOND_ENTRY_STAGE)][1][
            "public_inventory_layout"][1][2] = \
            STAGE30_RESTART_PICK_MAX_DAMAGE + 1
        low_damage_base, low_damage_extras = \
            select_diamond_entry_restart_metadata(
                root, seeds[:1], {(0, DIAMOND_ENTRY_STAGE):
                                  loaded[(0, DIAMOND_ENTRY_STAGE)]},
                max_extras=3)
        selected = [low_damage_base[0], *low_damage_extras]
        assert all(record[2]["iron_pick_damage"]
                   <= STAGE30_RESTART_PICK_MAX_DAMAGE
                   for record in selected)
        assert low_damage_base[0][2][
            "diamond_entry_search_cobble_count"] == 80
        loaded[(0, DIAMOND_ENTRY_STAGE)][1]["iron_pick_damage"] = 0
        loaded[(0, DIAMOND_ENTRY_STAGE)][1][
            "public_inventory_layout"][0][2] = 0
        loaded[(0, DIAMOND_ENTRY_STAGE)][1][
            "public_inventory_layout"][1][2] = 0
        # An active marker cannot promote an unfinished heading state into
        # the fixed search slot. Once ready policy histories exist, the same
        # public-ready median replacement applies.
        loaded[(0, DIAMOND_ENTRY_STAGE)][1][
            "public_entry_heading_ready"] = False
        loaded[(0, DIAMOND_ENTRY_STAGE)][1][
            "public_entry_heading_turns"] = 0
        unready_active_base, _ = select_diamond_entry_restart_metadata(
            root, seeds[:1], {(0, DIAMOND_ENTRY_STAGE):
                              loaded[(0, DIAMOND_ENTRY_STAGE)]},
            max_extras=1)
        assert unready_active_base[0][2][
            "diamond_entry_search_cobble_count"] == 80
        loaded[(0, DIAMOND_ENTRY_STAGE)][1][
            "public_entry_heading_ready"] = True
        loaded[(0, DIAMOND_ENTRY_STAGE)][1][
            "public_entry_heading_turns"] = DIAMOND_ENTRY_INITIAL_TURNS
        # The configured cap is strict even when more legal files exist.
        assert len(load_diamond_entry_reservoir_metadata(
            root, seeds, loaded, max_extras=1)) == 1

        # A centered-contact bundle is a distinct, exact policy-generated
        # world and is the first bounded extra regardless of cobble quantile.
        contact_snap, contact_meta = diamond_entry_contact_bundle_paths(
            root, 2)
        contact_payload = payload(2, 90)
        contact_payload["diamond_entry_public_contact"] = True
        contact_payload["diamond_entry_public_center_item"] = 56
        with open(contact_snap, "wb") as f:
            f.write(b"policy-centered-diamond-contact")
        with open(contact_meta, "w") as f:
            json.dump(contact_payload, f)
        _contact_base, contact_extras = \
            select_diamond_entry_restart_metadata(
                root, seeds[:1], {(0, DIAMOND_ENTRY_STAGE):
                                  loaded[(0, DIAMOND_ENTRY_STAGE)]},
                max_extras=1)
        assert contact_extras[0][1] == contact_snap
        assert contact_extras[0][2]["diamond_entry_public_contact"] is True
        with open(contact_extras[0][1], "rb") as f:
            assert f.read() == b"policy-centered-diamond-contact"

        # An unfinished public entry-heading history remains durable but does
        # not displace search-ready quantiles once ready histories exist.
        # Selection reads no geometry or outcome field.
        unready_snap, unready_meta = diamond_entry_search_bundle_paths(
            root, 2, 70)
        unready_payload = payload(2, 70)
        unready_payload["public_entry_heading_turns"] = 0
        unready_payload["public_entry_heading_ready"] = False
        with open(unready_snap, "wb") as f:
            f.write(b"policy-unfinished-heading")
        with open(unready_meta, "w") as f:
            json.dump(unready_payload, f)
        _ready_base, ready_extras = select_diamond_entry_restart_metadata(
            root, seeds[:1], {(0, DIAMOND_ENTRY_STAGE):
                              loaded[(0, DIAMOND_ENTRY_STAGE)]},
            max_extras=4)
        ready_counts = [record[2]["diamond_entry_search_cobble_count"]
                        for record in ready_extras]
        assert sorted(ready_counts) == [60, 80, 90, 100]
        assert 70 not in ready_counts

        # A policy-earned contact file from the retired one-pick contract is
        # durable audit evidence, not a legal two-pick reset. The selector
        # skips it without deleting or rewriting either side of the bundle.
        one_pick_contact = json.loads(json.dumps(contact_payload))
        one_pick_contact["status23"][IX_IPICK] = 1
        one_pick_contact["public_inventory_layout"][1] = [0, 0, 0]
        with open(contact_meta, "w") as f:
            json.dump(one_pick_contact, f)
        _legal_base, legal_extras = select_diamond_entry_restart_metadata(
            root, seeds[:1], {(0, DIAMOND_ENTRY_STAGE):
                              loaded[(0, DIAMOND_ENTRY_STAGE)]},
            max_extras=1)
        assert legal_extras[0][1] != contact_snap
        with open(contact_snap, "rb") as f:
            assert f.read() == b"policy-centered-diamond-contact"
        with open(contact_meta) as f:
            assert json.load(f)["status23"][IX_IPICK] == 1

    base = np.asarray([30, 30, 5, 70, 70, 1], dtype=np.int64)
    lane_seed = np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int64)
    lane_stage = np.asarray([30, 29, 30, 30, 31, 0], dtype=np.int64)
    slots = {0: [30, 126], 1: [70, 127]}
    routed_a = route_diamond_entry_reservoir_slots(
        base, lane_seed, lane_stage, slots, np.random.default_rng(19))
    routed_b = route_diamond_entry_reservoir_slots(
        base, lane_seed, lane_stage, slots, np.random.default_rng(19))
    assert np.array_equal(routed_a, routed_b)
    # Stage-30 rehearsal selects only the two public-progress histories for
    # that seed. Non-stage-30 rows remain bit-exact.
    assert routed_a[0] in (30, 126) and routed_a[2] in (30, 126)
    assert routed_a[3] in (70, 127)
    assert routed_a[[1, 4, 5]].tolist() == base[[1, 4, 5]].tolist()
    assert routed_a.max() < 128
    many_base = np.full(128, 30, dtype=np.int64)
    many_seed = np.zeros(128, dtype=np.int64)
    many_stage = np.full(128, DIAMOND_ENTRY_STAGE, dtype=np.int64)
    many_routed = route_diamond_entry_reservoir_slots(
        many_base, many_seed, many_stage, slots,
        np.random.default_rng(7))
    assert set(many_routed.tolist()) == {30, 126}
    # Reset routing has no action input and cannot edit an already sampled
    # environment row. Train/eval/replay keep the same shared decoder.
    sampled = torch.tensor(
        [[2, 1, 2, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1]])
    before = acts_to_rows(sampled, torch.device("cpu")).clone()
    route_diamond_entry_reservoir_slots(
        base, lane_seed, lane_stage, slots, np.random.default_rng(20))
    assert torch.equal(before, acts_to_rows(sampled, torch.device("cpu")))


def test_stage30_public_turn_is_capped_replay_safe_and_shared():
    # The measured middle cadence is deliberate: two blocks curved into a
    # tight circle, while 32 blocks missed same-band ore only five mining
    # steps away before the bounded curriculum horizon. Stage 35 uses the
    # same eight-block public-material cadence.
    assert DIAMOND_ENTRY_SEGMENT_BLOCKS == STRIP_SEGMENT_BLOCKS == 8
    n = 5
    status = np.zeros((n, 23), dtype=np.int32)
    status[:, IX_COBBLE] = 100
    status[:, IX_IPICK] = 2
    status[:, IX_HELD] = 257
    stage = np.full(n, DIAMOND_ENTRY_STAGE, dtype=np.int32)
    stage[1] = 29
    status[2, IX_HELD] = 278
    status[3, IX_IPICK] = 1
    status[4, IX_DIAMOND] = 1
    cam = np.ones((n, CAM_H, CAM_W), dtype=np.int16)
    depth = np.full((n, CAM_H, CAM_W), 4, dtype=np.uint8)
    pose = np.zeros((n, 5), dtype=np.float32)
    pose[:, 1] = 5.0
    trainer = PublicStaircaseMemory(n)
    trainer.reset(np.arange(n), np.zeros(n, dtype=np.uint8), status, cam,
                  depth, pose, stage)
    trainer.entry_heading_ready[:] = True
    # Reset/first observation and a sub-threshold high never start a turn.
    assert not trainer.observe(status, cam, depth, pose, stage).any()
    status[:, IX_COBBLE] += DIAMOND_ENTRY_SEGMENT_BLOCKS - 1
    assert not trainer.observe(status, cam, depth, pose, stage).any()
    status[:, IX_COBBLE] += 1
    entered = trainer.observe(status, cam, depth, pose, stage)
    assert entered.tolist() == [True, False, False, False, False]
    assert trainer.export()[0] == DIAMOND_ENTRY_DIVERSITY_PHASE
    saved_phase = trainer.export([0])
    saved_anchor = trainer.export_yaw_anchor([0])

    # With no yaw progress the closed loop ends at the exact public decision
    # cap. It cannot farm/replay until another genuine cobblestone high.
    for _ in range(STRIP_TURN_DECISIONS - 1):
        assert not trainer.observe(status, cam, depth, pose, stage).any()
    assert trainer.observe(status, cam, depth, pose, stage).tolist() == \
        [True, False, False, False, False]
    assert trainer.export()[0] == 0
    assert not trainer.observe(status, cam, depth, pose, stage).any()

    # Trainer, Blaze evaluator, real evaluator, replay, and video all import
    # this same memory and ChainPolicy forward. An in-progress public phase
    # therefore round-trips to bit-identical conditioned logits.
    replicas = [PublicStaircaseMemory(1), PublicStaircaseMemory(1)]
    for replica in replicas:
        replica.reset(np.asarray([0]), saved_phase, status[:1], cam[:1],
                      depth[:1], pose[:1], stage[:1], saved_anchor)
        replica.entry_heading_ready[:] = True
    assert np.array_equal(replicas[0].features(), replicas[1].features())
    net = ChainPolicy()
    for parameter in net.parameters():
        parameter.data.zero_()
    planes = torch.zeros(1, NCH, CAM_H, CAM_W)
    scalars = torch.zeros(1, NSCAL)
    scalars[:, 0] = DIAMOND_ENTRY_STAGE / (N_STAGES - 1)
    scalars[:, BASE_NSCAL - 2] = 5.0 / 64.0
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[:, -1] = torch.as_tensor(replicas[0].features()[:, 0])
    # Public inventory layout: held iron pick plus the policy-crafted spare.
    scalars[0, BASE_NSCAL] = 257 / 1024.0
    scalars[0, BASE_NSCAL + 1] = 1 / 64.0
    scalars[0, BASE_NSCAL + 2] = 257 / 1024.0
    scalars[0, BASE_NSCAL + 3] = 1 / 64.0
    option = torch.as_tensor([DIAMOND_ENTRY_STAGE])
    assert not public_diamond11_strip_turn(scalars, option).item()
    assert public_diamond_entry_diversity_turn(scalars, option).item()
    initial_logits, _ = net(planes, scalars)
    initial_probs = torch.softmax(initial_logits[0], dim=1)[0]
    assert initial_probs[0] + initial_probs[2] >= \
        DIAMOND_ENTRY_DIVERSITY_PROB_FLOOR
    # Repeated collapse is repaired by bounded joint-marginal corrections.
    # Equal gains preserve the policy's relative sampled left/right choice.
    for _collapse in range(2):
        with torch.no_grad():
            net.diamond_entry_diversity_prior[
                DIAMOND_ENTRY_STAGE, (0, 2)] = -12.0
        correction_count = 0
        for _ in range(8):
            current_logits, _ = net(planes, scalars)
            current_prob = torch.softmax(current_logits[0], dim=1)[0]
            observed = float((current_prob[0] + current_prob[2]).detach())
            if observed >= DIAMOND_ENTRY_DIVERSITY_RECOVERY_PROB - 1e-6:
                break
            delta, _requested = \
                apply_diamond_entry_diversity_probability_prior(
                    net, observed, DIAMOND_ENTRY_DIVERSITY_RECOVERY_PROB)
            assert 0.0 < delta <= OPTION_PRIOR_MAX_LOGIT_STEP
            correction_count += 1
        assert correction_count >= 2
    logits_a, _ = net(planes, scalars)
    logits_b, _ = net(planes, scalars.clone())
    assert torch.equal(logits_a[0], logits_b[0])
    probs = torch.softmax(logits_a[0], dim=1)
    assert probs[0, 0] + probs[0, 2] >= \
        DIAMOND_ENTRY_DIVERSITY_RECOVERY_PROB - 1e-6
    assert torch.equal(probs[0, 0], probs[0, 2])
    assert torch.all(probs > 0)
    sampled = torch.tensor([[2, 0, 2, 0, 1, 0, 0, 0, 0, 0, 0, 0]])
    sampled_before = sampled.clone()
    net(planes, scalars)
    assert torch.equal(sampled, sampled_before)

    yaw_replica = PublicStaircaseMemory(1)
    yaw_replica.reset(np.asarray([0]), saved_phase, status[:1], cam[:1],
                      depth[:1], pose[:1], stage[:1], saved_anchor)
    yaw_replica.entry_heading_ready[:] = True
    turned_pose = pose[:1].copy()
    turned_pose[0, 3] += STRIP_TURN_YAW_DEGREES
    assert yaw_replica.observe(
        status[:1], cam[:1], depth[:1], turned_pose, stage[:1]).item()
    assert yaw_replica.export()[0] == 0
    # The action itself was sampled before this observation.  Only its public
    # yaw consequence locks the direction for later bounded turns.
    assert yaw_replica.export_entry_turn_direction().tolist() == [1]
    saved_direction = yaw_replica.export_entry_turn_direction()
    persistent = PublicStaircaseMemory(1)
    persistent.reset(
        np.asarray([0]), np.asarray([0], dtype=np.uint8), status[:1],
        cam[:1], depth[:1], turned_pose, stage[:1],
        yaw_replica.export_yaw_anchor(), saved_direction)
    persistent.entry_heading_ready[:] = True
    assert persistent.export_entry_turn_direction().tolist() == [1]
    next_material = status[:1].copy()
    next_material[0, IX_COBBLE] += DIAMOND_ENTRY_SEGMENT_BLOCKS
    assert persistent.observe(
        next_material, cam[:1], depth[:1], turned_pose, stage[:1]).item()
    assert persistent.export().tolist() == [4]
    directed_scalars = scalars.clone()
    directed_scalars[:, -1] = 2.0
    assert public_diamond11_strip_turn(
        directed_scalars, option).item()
    assert not public_diamond_entry_diversity_turn(
        directed_scalars, option).item()
    assert public_diamond11_strip_turn_targets(
        directed_scalars).item() == 2
    # Negative public yaw locks the other supported direction, while an
    # inactive/wrong-stage observation clears episode-local history.
    left = PublicStaircaseMemory(1)
    left_pose = pose[:1].copy()
    left.reset(np.asarray([0]), saved_phase, status[:1], cam[:1], depth[:1],
               pose[:1], stage[:1], saved_anchor)
    left.entry_heading_ready[:] = True
    left_pose[0, 3] -= STRIP_TURN_YAW_DEGREES
    assert left.observe(
        status[:1], cam[:1], depth[:1], left_pose, stage[:1]).item()
    assert left.export_entry_turn_direction().tolist() == [-1]
    wrong_stage_np = np.asarray([DIAMOND_ENTRY_STAGE - 1], dtype=np.int32)
    left.observe(status[:1], cam[:1], depth[:1], left_pose, wrong_stage_np)
    assert left.export_entry_turn_direction().tolist() == [0]

    wrong_stage = scalars.clone()
    wrong_stage[:, 0] = 29 / (N_STAGES - 1)
    wrong_held = scalars.clone()
    wrong_held[:, -PUBLIC_CONDITION_DIM] = 0.0
    wrong_material = scalars.clone()
    wrong_material[0, BASE_NSCAL + 3] = 0.0
    zero_phase = scalars.clone()
    zero_phase[:, -1] = 0.0
    for wrong in (wrong_stage, wrong_held, wrong_material, zero_phase):
        wrong_logits, _ = net(planes, wrong)
        assert torch.equal(wrong_logits[0], torch.zeros_like(wrong_logits[0]))


def test_stage30_public_stall_turn_is_bounded_and_replay_safe():
    n = 6
    status = np.zeros((n, 23), dtype=np.int32)
    status[:, IX_COBBLE] = 200
    status[:, IX_IPICK] = 2
    status[:, IX_HELD] = 257
    stage = np.full(n, DIAMOND_ENTRY_STAGE, dtype=np.int32)
    stage[1] = DIAMOND_ENTRY_STAGE - 1
    status[2, IX_HELD] = 278
    status[4, IX_IPICK] = 1
    # An open public ray is the measured hier377 dead-end signature. A solid
    # reachable ray must never enter the escape lesson.
    cam = np.zeros((n, CAM_H, CAM_W), dtype=np.int16)
    cam[3, CY, CX] = 56
    cam[5, CY, CX] = 1
    depth = np.full((n, CAM_H, CAM_W), 230, dtype=np.uint8)
    depth[5, CY, CX] = 4
    pose = np.zeros((n, 5), dtype=np.float32)
    pose[:, 1] = 5.0
    memory = PublicStaircaseMemory(n)
    memory.reset(np.arange(n), np.zeros(n, dtype=np.uint8), status, cam,
                 depth, pose, stage)
    memory.entry_heading_ready[:] = True
    # No first-observation payout/transition. Phase 0 publicly certifies the
    # open upper ray, then the policy-observed +30 pitch exposes the missing
    # lower face. Only the fully legal public row reaches the exact bounded
    # open-ray threshold; wrong stage/tool/material, visible diamond, and a
    # reachable solid are invariant.
    for _ in range(STAGE30_HEAD_OPEN_STALL_DECISIONS):
        memory.observe(status, cam, depth, pose, stage)
    # The visible-diamond row may enter the ordinary lower-ray phase, but the
    # escape transition below remains suppressed by semantic contact.
    assert memory.export().tolist() == [1, 0, 0, 1, 0, 0]
    pose[:, 4] = STAGE30_STRIP_FOOT_PITCH
    remaining_open = (DIAMOND_ENTRY_STALL_DECISIONS
                      - STAGE30_HEAD_OPEN_STALL_DECISIONS)
    for _ in range(remaining_open - 1):
        assert not memory.observe(status, cam, depth, pose, stage).any()
    entered = memory.observe(status, cam, depth, pose, stage)
    assert entered.tolist() == [True, False, False, False, False, False]
    # With no previously observed sampled direction the first bounded turn
    # remains symmetric and policy-sampled.
    assert memory.export()[0] == DIAMOND_ENTRY_DIVERSITY_PHASE
    # End the finite sampled-yaw phase without changing any action row.
    for _ in range(STRIP_TURN_DECISIONS):
        ended = memory.observe(status, cam, depth, pose, stage)
    assert ended.tolist() == [True, False, False, False, False, False]
    assert memory.export()[0] == 0
    # Exercise the remaining fixed per-material diversity budget. Each turn
    # requires a fresh full public stall window and ends at the same cap.
    for _turn in range(1, DIAMOND_ENTRY_STALL_TURN_CAP):
        pose[0, 4] = 0.0
        for _ in range(STAGE30_HEAD_OPEN_STALL_DECISIONS):
            memory.observe(status, cam, depth, pose, stage)
        pose[0, 4] = STAGE30_STRIP_FOOT_PITCH
        for _ in range(remaining_open - 1):
            assert not memory.observe(status, cam, depth, pose, stage).any()
        entered = memory.observe(status, cam, depth, pose, stage)
        assert entered.tolist() == [True, False, False, False, False, False]
        for _ in range(STRIP_TURN_DECISIONS):
            ended = memory.observe(status, cam, depth, pose, stage)
        assert ended.tolist() == [True, False, False, False, False, False]
    assert memory.entry_stall_turns[0] == DIAMOND_ENTRY_STALL_TURN_CAP
    reopen = copy.deepcopy(memory)
    # The fixed cap cannot be farmed by waiting or inventory drop/return.
    for _ in range(DIAMOND_ENTRY_STALL_DECISIONS + 1):
        memory.observe(status, cam, depth, pose, stage)
        assert memory.export()[0] != DIAMOND_ENTRY_DIVERSITY_PHASE
        assert memory.entry_stall_turns[0] == DIAMOND_ENTRY_STALL_TURN_CAP
    status[5, IX_COBBLE] -= 1
    memory.observe(status, cam, depth, pose, stage)
    status[5, IX_COBBLE] += 1
    for _ in range(DIAMOND_ENTRY_STALL_DECISIONS + 1):
        memory.observe(status, cam, depth, pose, stage)
        assert memory.export()[0] != DIAMOND_ENTRY_DIVERSITY_PHASE
    # A sub-segment +1 cannot reset the cap or dead-zone the stall timer.
    status[0, IX_COBBLE] += 1
    for _ in range(DIAMOND_ENTRY_STALL_DECISIONS + 1):
        memory.observe(status, cam, depth, pose, stage)
        assert memory.export()[0] != DIAMOND_ENTRY_DIVERSITY_PHASE
    # Only the same full public strip segment used by the material turn
    # reopens the bounded direction budget.
    reopen_status = status.copy()
    reopen_status[0, IX_COBBLE] += DIAMOND_ENTRY_SEGMENT_BLOCKS - 1
    event = reopen.observe(reopen_status, cam, depth, pose, stage)
    assert event.tolist() == [True, False, False, False, False, False]
    # The stage-30 cadence is option-local, while stage 35 retains its
    # eight-block strip cadence tested above.
    # A fresh evaluator/replay memory computes the same reset baseline; no
    # snapshot slot identity or sampled action is an input.
    replica = PublicStaircaseMemory(1)
    replica.reset(np.asarray([0]), np.asarray([0], dtype=np.uint8),
                  status[:1], cam[:1], depth[:1], pose[:1], stage[:1])
    replica.entry_heading_ready[:] = True
    assert replica.export()[0] == 0
    sampled = torch.tensor(
        [[2, 0, 2, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2]])
    before = acts_to_rows(sampled, torch.device("cpu")).clone()
    replica.observe(status[:1], cam[:1], depth[:1], pose[:1], stage[:1])
    assert torch.equal(before, acts_to_rows(sampled, torch.device("cpu")))


def test_stage30_entry_heading_is_sampled_bounded_and_shared():
    n = 4
    status = np.zeros((n, 23), dtype=np.int32)
    status[:, IX_COBBLE] = 349
    status[:, IX_IPICK] = 2
    status[:, IX_HELD] = 257
    stage = np.full(n, DIAMOND_ENTRY_STAGE, dtype=np.int32)
    stage[1] -= 1
    status[2, IX_HELD] = 278
    status[3, IX_DIAMOND] = 1
    cam = np.ones((n, CAM_H, CAM_W), dtype=np.int16)
    depth = np.full((n, CAM_H, CAM_W), 4, dtype=np.uint8)
    pose = np.zeros((n, 5), dtype=np.float32)
    pose[:, 1] = 12.0
    trainer = PublicStaircaseMemory(n)
    evaluator = PublicStaircaseMemory(n)
    for replica in (trainer, evaluator):
        replica.reset(np.arange(n), np.zeros(n, dtype=np.uint8), status,
                      cam, depth, pose, stage)
        assert replica.entry_heading_turns.tolist() == [0, 0, 0, 0]
        assert not replica.entry_heading_ready.any()

    # The first observation after reset cannot start a turn. The next public
    # observation starts only the fully legal option, with no sampled action
    # as an input. Trainer/evaluator/replay share the same state transition.
    entered = [replica.observe(status, cam, depth, pose, stage)
               for replica in (trainer, evaluator)]
    assert entered[0].tolist() == [True, False, False, False]
    assert np.array_equal(entered[0], entered[1])
    assert trainer.export().tolist() == evaluator.export().tolist() == \
        [DIAMOND_ENTRY_DIVERSITY_PHASE, 0, 0, 0]

    # Six independently sampled +/-15-degree consequences form a bounded
    # radial heading distribution. The memory observes public yaw only and
    # never selects the alternating sequence used by this test.
    public_pose = pose.copy()
    for turn in range(DIAMOND_ENTRY_INITIAL_TURNS):
        public_pose[0, 3] += (STRIP_TURN_YAW_DEGREES + 1.0) \
            * (1.0 if turn % 2 == 0 else -1.0)
        ended = [replica.observe(status, cam, depth, public_pose, stage)
                 for replica in (trainer, evaluator)]
        assert ended[0].tolist() == [True, False, False, False]
        assert np.array_equal(ended[0], ended[1])
        assert trainer.entry_heading_turns[0] == turn + 1
        if turn + 1 < DIAMOND_ENTRY_INITIAL_TURNS:
            started = [replica.observe(status, cam, depth, public_pose, stage)
                       for replica in (trainer, evaluator)]
            assert started[0].tolist() == [True, False, False, False]
            assert np.array_equal(started[0], started[1])
            assert trainer.export()[0] == DIAMOND_ENTRY_DIVERSITY_PHASE
    assert trainer.entry_heading_ready.tolist() == \
        evaluator.entry_heading_ready.tolist() == [True, False, False, False]
    assert trainer.export()[0] == evaluator.export()[0] == 0
    assert not trainer.observe(status, cam, depth, public_pose, stage).any()

    # A policy-generated frontier preserves this agent-owned public yaw
    # history. Resetting the captured low-band state therefore does not repeat
    # the six-turn setup, while a t0/wrong-stage lane still starts at zero.
    captured_turns = trainer.export_entry_heading_turns()
    captured_ready = trainer.export_entry_heading_ready()
    restored = PublicStaircaseMemory(n)
    restored.reset(
        np.arange(n), trainer.export(), status, cam, depth, public_pose, stage,
        trainer.export_yaw_anchor(), trainer.export_entry_turn_direction(),
        captured_turns, captured_ready)
    assert restored.entry_heading_turns.tolist() == \
        [DIAMOND_ENTRY_INITIAL_TURNS, 0, 0, 0]
    assert restored.entry_heading_ready.tolist() == \
        [True, False, False, False]
    assert not restored.observe(
        status, cam, depth, public_pose, stage).any()
    t0_stage = np.zeros(n, dtype=np.int32)
    t0 = PublicStaircaseMemory(n)
    t0.reset(
        np.arange(n), trainer.export(), status, cam, depth, public_pose,
        t0_stage, trainer.export_yaw_anchor(),
        trainer.export_entry_turn_direction(), captured_turns, captured_ready)
    assert not t0.entry_heading_ready.any()
    assert not t0.entry_heading_turns.any()

    sampled = torch.tensor(
        [[2, 0, 2, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2]])
    rows_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    evaluator.observe(status, cam, depth, public_pose, stage)
    assert torch.equal(rows_before,
                       acts_to_rows(sampled, torch.device("cpu")))


def test_stage30_low_band_requires_public_head_foot_and_advance():
    n = 2
    status = np.zeros((n, 23), dtype=np.int32)
    status[:, IX_COBBLE] = 260
    status[:, IX_IPICK] = 2
    status[:, IX_HELD] = [257, 278]
    stage = np.full(n, DIAMOND_ENTRY_STAGE, dtype=np.int32)
    cam = np.ones((n, CAM_H, CAM_W), dtype=np.int16)
    depth = np.full((n, CAM_H, CAM_W), 4, dtype=np.uint8)
    pose = np.zeros((n, 5), dtype=np.float32)
    pose[:, 1] = 12.0
    memory = PublicStaircaseMemory(n)
    memory.reset(np.arange(n), np.zeros(n, dtype=np.uint8), status, cam,
                 depth, pose, stage)
    memory.entry_heading_ready[:] = True
    assert memory.export().tolist() == [0, 0]
    assert not memory.observe(status, cam, depth, pose, stage).any()

    # A distant/open upper ray plus bounded lack of public horizontal motion
    # certifies only that the reachable head segment is already clear. It
    # advances to lower clearance without inventing a cobble increment. A
    # reachable ray, wrong-held lane, or genuine movement cannot trigger it.
    head_open = PublicStaircaseMemory(n)
    far_depth = np.full_like(depth, 8)
    head_open.reset(np.arange(n), np.zeros(n, dtype=np.uint8), status, cam,
                    far_depth, pose, stage)
    head_open.entry_heading_ready[:] = True
    for _ in range(STAGE30_HEAD_OPEN_STALL_DECISIONS - 1):
        assert not head_open.observe(
            status, cam, far_depth, pose, stage).any()
    event = head_open.observe(status, cam, far_depth, pose, stage)
    assert event.tolist() == [True, False]
    assert head_open.export().tolist() == [1, 0]
    assert head_open.transition_counts()[:2] == (0, 0)

    reachable = PublicStaircaseMemory(1)
    reachable.reset(np.asarray([0]), np.asarray([0], dtype=np.uint8),
                    status[:1], cam[:1], depth[:1], pose[:1], stage[:1])
    reachable.entry_heading_ready[:] = True
    for _ in range(STAGE30_HEAD_OPEN_STALL_DECISIONS + 1):
        assert not reachable.observe(status[:1], cam[:1], depth[:1],
                                     pose[:1], stage[:1]).any()
    moving = PublicStaircaseMemory(1)
    moving.reset(np.asarray([0]), np.asarray([0], dtype=np.uint8), status[:1],
                 cam[:1], far_depth[:1], pose[:1], stage[:1])
    moving.entry_heading_ready[:] = True
    moving_pose = pose[:1].copy()
    for _ in range(STAGE30_HEAD_OPEN_STALL_DECISIONS + 1):
        moving_pose[0, 0] += STAGE30_HEAD_OPEN_PROGRESS_DISTANCE + 0.01
        assert not moving.observe(status[:1], cam[:1], far_depth[:1],
                                  moving_pose, stage[:1]).any()
    assert moving.export().tolist() == [0]

    # A public reachable dig reset plus a strict current cobble high certifies
    # the head block. Wrong-held state cannot enter the transferable phase.
    digging = status.copy()
    digging[:, IX_DIG] = 3
    assert not memory.observe(digging, cam, depth, pose, stage).any()
    head = status.copy()
    head[:, IX_COBBLE] += 1
    assert memory.observe(head, cam, depth, pose, stage).tolist() == \
        [True, False]
    assert memory.export().tolist() == [1, 0]

    # Phase 1 is durable public history. Trainer, evaluator, replay, and video
    # reconstruct it from the same bundle field without a first-observation
    # transition or reward.
    saved = memory.export([0])
    replica = PublicStaircaseMemory(1)
    foot_pose = pose[:1].copy()
    foot_pose[0, 4] = STAGE30_STRIP_FOOT_PITCH
    replica.reset(np.asarray([0]), saved, head[:1], cam[:1], depth[:1],
                  foot_pose, stage[:1])
    replica.entry_heading_ready[:] = True
    assert replica.export().tolist() == [1]
    assert not replica.observe(head[:1], cam[:1], depth[:1], foot_pose,
                               stage[:1]).any()

    foot_dig = head[:1].copy()
    foot_dig[0, IX_DIG] = 3
    assert not replica.observe(foot_dig, cam[:1], depth[:1], foot_pose,
                               stage[:1]).any()
    foot = head[:1].copy()
    foot[0, IX_COBBLE] += 1
    assert replica.observe(foot, cam[:1], depth[:1], foot_pose,
                           stage[:1]).tolist() == [True]
    assert replica.export().tolist() == [2]
    # Inventory replay cannot certify another lower block or advance.
    foot[0, IX_COBBLE] -= 1
    assert not replica.observe(foot, cam[:1], depth[:1], foot_pose,
                               stage[:1]).any()
    foot[0, IX_COBBLE] += 1
    assert not replica.observe(foot, cam[:1], depth[:1], foot_pose,
                               stage[:1]).any()
    advance_pose = foot_pose.copy()
    advance_pose[0, 0] += STAIRCASE_ADVANCE_DISTANCE
    assert replica.observe(foot, cam[:1], depth[:1], advance_pose,
                           stage[:1]).tolist() == [True]
    assert replica.export().tolist() == [0]
    assert replica.transition_counts()[:6] == (0, 1, 0, 0, 1, 0)

    # The identical trainer/evaluator/replay forward routes the finite motion
    # prior to attack while clearing phases 0/1, then to no-attack plus jump
    # while phase 2 crosses the certified opening. Wrong stage, wrong-held,
    # and visible-diamond lanes are bit-exact. No sampled row is consulted or
    # rewritten, and all categorical actions retain nonzero support.
    lanes = 6
    scalars = torch.zeros(lanes, NSCAL)
    scalars[:, 0] = DIAMOND_ENTRY_STAGE / (N_STAGES - 1)
    scalars[:, BASE_NSCAL - 2] = 12.0 / 64.0
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[:, -1] = torch.tensor([0.0, 0.5, 1.0, 1.0, 1.0, 1.0])
    scalars[3, 0] = 29 / (N_STAGES - 1)
    scalars[4, -PUBLIC_CONDITION_DIM] = 0.0
    option = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    planes = torch.zeros(lanes, NCH, CAM_H, CAM_W)
    planes[5, -NPLANES + 10, CY, CX] = 1.0
    assert public_diamond_entry_strip_advance(
        scalars, option).tolist() == [False, False, True, False, False, True]
    assert public_diamond_search_jump_targets(scalars).tolist() == \
        [0, 0, 1, 0, 0, 1]

    route = ChainPolicy()
    attack_column = DIAMOND_BAND_MOTION_HEAD_ACTIONS.index((4, 1))
    forward_column = DIAMOND_BAND_MOTION_HEAD_ACTIONS.index((2, 2))
    with torch.no_grad():
        before, _ = route(planes, scalars)
        route.diamond_band_nojump_prior[DIAMOND_ENTRY_STAGE] = 3.0
        route.diamond_band_motion_prior[
            DIAMOND_ENTRY_STAGE, attack_column] = 3.0
        route.diamond_band_motion_prior[
            DIAMOND_ENTRY_STAGE, forward_column] = 3.0
        after, _ = route(planes, scalars)
    for lane in (0, 1):
        assert torch.isclose(after[3][lane, 0] - before[3][lane, 0],
                             torch.tensor(3.0))
        assert torch.isclose(after[4][lane, 1] - before[4][lane, 1],
                             torch.tensor(3.0))
        assert torch.isclose(after[2][lane, 2] - before[2][lane, 2],
                             torch.tensor(3.0))
    assert torch.isclose(after[3][2, 1] - before[3][2, 1],
                         torch.tensor(3.0))
    assert torch.isclose(after[4][2, 0] - before[4][2, 0],
                         torch.tensor(3.0))
    assert torch.isclose(after[2][2, 2] - before[2][2, 2],
                         torch.tensor(3.0))
    for lane in (3, 4, 5):
        for head in (2, 3, 4):
            assert torch.equal(after[head][lane], before[head][lane])
    for head in (2, 3, 4):
        assert torch.all(torch.softmax(after[head], dim=1) > 0)
    sampled = torch.tensor(
        [[2, 2, 2, 1, 1, 1, 12, 1, 9, 1, 27, 8, 2]])
    sampled_rows = acts_to_rows(sampled, torch.device("cpu")).clone()
    route(planes, scalars)
    assert torch.equal(sampled_rows,
                       acts_to_rows(sampled, torch.device("cpu")))

    # Leaving the public option clears the phase. No sampled action is read or
    # mutated by any transition above.
    replica.phase[0] = 1
    wrong_stage = np.asarray([DIAMOND_ENTRY_STAGE - 1], dtype=np.int32)
    replica.observe(foot, cam[:1], depth[:1], advance_pose, wrong_stage)
    assert replica.export().tolist() == [0]
    sampled = torch.tensor(
        [[2, 0, 2, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2]])
    sampled_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    replica.observe(foot, cam[:1], depth[:1], advance_pose, stage[:1])
    assert torch.equal(sampled_before,
                       acts_to_rows(sampled, torch.device("cpu")))


def test_stage30_cardinal_alignment_is_public_bounded_and_shared():
    lanes = 7
    yaw = torch.tensor([192.0, -44.0, 0.0, 192.0, 192.0, 192.0,
                        192.0])
    scalars = torch.zeros(lanes, NSCAL)
    scalars[:, 0] = DIAMOND_ENTRY_STAGE / (N_STAGES - 1)
    scalars[:, BASE_NSCAL - 2] = 12.0 / 64.0
    scalars[:, -PUBLIC_CONDITION_DIM] = 1.0
    scalars[:, -4] = torch.sin(torch.deg2rad(yaw))
    scalars[:, -3] = torch.cos(torch.deg2rad(yaw))
    scalars[:, -1] = 1.0                 # certified advance phase
    scalars[3, 0] = 29 / (N_STAGES - 1)  # wrong public option
    scalars[4, -PUBLIC_CONDITION_DIM] = 0.0  # wrong-held
    # The same non-cardinal public yaw after completed entry turns must retain
    # the policy-sampled strip heading instead of snapping back to the axis.
    scalars[6, -1] += DIAMOND_ENTRY_HEADING_READY_PHASE_OFFSET / 2.0
    option = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    planes = torch.zeros(lanes, NCH, CAM_H, CAM_W)
    planes[5, -NPLANES + 10, CY, CX] = 1.0  # visible diamond owns camera
    targets, watched = public_diamond_entry_cardinal_targets(
        planes, scalars, option)
    assert targets[:, 0].tolist() == [0, 2, 1, 0, 0, 0, 0]
    assert targets[:, 1].tolist() == [CAMERA_SCALE_FINE_ACTION] * lanes
    assert watched.tolist() == [True, True, False, False, False, False,
                                False]

    route = ChainPolicy()
    attack_column = DIAMOND_BAND_MOTION_HEAD_ACTIONS.index((4, 1))
    forward_column = DIAMOND_BAND_MOTION_HEAD_ACTIONS.index((2, 2))
    with torch.no_grad():
        route.diamond_entry_cardinal_prior.zero_()
        base, _ = route(planes, scalars)
        route.diamond_band_nojump_prior[DIAMOND_ENTRY_STAGE] = 3.0
        route.diamond_band_motion_prior[
            DIAMOND_ENTRY_STAGE, attack_column] = 3.0
        route.diamond_band_motion_prior[
            DIAMOND_ENTRY_STAGE, forward_column] = 3.0
        routed, _ = route(planes, scalars)
        route.diamond_entry_cardinal_prior[
            DIAMOND_ENTRY_STAGE].fill_(
                DIAMOND_ENTRY_CARDINAL_INITIAL_GAIN)
        aligned, _ = route(planes, scalars)
    for lane, yaw_action in ((0, 0), (1, 2)):
        assert torch.isclose(
            aligned[0][lane, yaw_action] - routed[0][lane, yaw_action],
            torch.tensor(DIAMOND_ENTRY_CARDINAL_INITIAL_GAIN))
        assert torch.isclose(
            aligned[CAMERA_SCALE_HEAD][lane, CAMERA_SCALE_FINE_ACTION]
            - routed[CAMERA_SCALE_HEAD][lane, CAMERA_SCALE_FINE_ACTION],
            torch.tensor(DIAMOND_ENTRY_CARDINAL_INITIAL_GAIN))
        # During alignment, the existing finite motion prior is routed to a
        # stationary no-attack turn. Phase-2 jump resumes after alignment.
        assert torch.isclose(routed[2][lane, 1] - base[2][lane, 1],
                             torch.tensor(3.0))
        assert torch.isclose(routed[4][lane, 0] - base[4][lane, 0],
                             torch.tensor(3.0))
        assert torch.isclose(routed[3][lane, 0] - base[3][lane, 0],
                             torch.tensor(3.0))
    assert torch.isclose(routed[2][2, 2] - base[2][2, 2],
                         torch.tensor(3.0))
    assert torch.isclose(routed[4][2, 0] - base[4][2, 0],
                         torch.tensor(3.0))
    assert torch.isclose(routed[3][2, 1] - base[3][2, 1],
                         torch.tensor(3.0))
    for lane in (2, 3, 4, 5, 6):
        assert torch.equal(aligned[0][lane], routed[0][lane])
        assert torch.equal(aligned[CAMERA_SCALE_HEAD][lane],
                           routed[CAMERA_SCALE_HEAD][lane])
    for head in range(len(HEADS)):
        assert torch.all(torch.softmax(aligned[head], dim=1) > 0)
    sampled = torch.tensor(
        [[2, 2, 2, 1, 1, 1, 12, 1, 9, 1, 27, 8, 2]])
    sampled_rows = acts_to_rows(sampled, torch.device("cpu")).clone()
    public_diamond_entry_cardinal_targets(planes, scalars, option)
    route(planes, scalars)
    assert torch.equal(sampled_rows,
                       acts_to_rows(sampled, torch.device("cpu")))

    # Captured heading-ready history survives reset and drives the identical
    # first policy condition in trainer/evaluator/replay instances.  The
    # marker never changes the rounded phase or an already sampled row.
    status = np.zeros((1, 23), dtype=np.int32)
    status[0, IX_IPICK] = 2
    status[0, IX_HELD] = 257
    cam = np.ones((1, CAM_H, CAM_W), dtype=np.int16)
    depth = np.full((1, CAM_H, CAM_W), 4, dtype=np.uint8)
    pose = np.zeros((1, 5), dtype=np.float32)
    pose[0, 1] = 5.0
    stage = np.asarray([DIAMOND_ENTRY_STAGE], dtype=np.int32)
    replicas = [PublicStaircaseMemory(1), PublicStaircaseMemory(1)]
    for replica in replicas:
        replica.reset(
            np.asarray([0]), np.asarray([2], dtype=np.uint8), status, cam,
            depth, pose, stage, entry_turn_direction=np.asarray([-1]),
            entry_heading_turns=np.asarray([DIAMOND_ENTRY_INITIAL_TURNS]),
            entry_heading_ready=np.asarray([True]))
    expected = (2.0 + DIAMOND_ENTRY_HEADING_READY_PHASE_OFFSET) / 2.0
    assert replicas[0].features()[0, 0] == expected
    assert np.array_equal(replicas[0].features(), replicas[1].features())
    assert round(float(replicas[0].features()[0, 0]) * 2.0) == 2
    sampled_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    assert torch.equal(sampled_before,
                       acts_to_rows(sampled, torch.device("cpu")))

def test_stage21_retry_horizon_is_fixed_public_and_training_only():
    import ast
    from pathlib import Path

    assert FURNACE_CLOSE_FRONTIER_DEC == 512
    ep = np.full(6, 512, dtype=np.int32)
    age = np.asarray([511, 512, 512, 512, 512, 512], dtype=np.int32)
    starts = np.asarray([21, 21, 0, 20, 21, 21], dtype=np.int32)
    public = np.asarray([21, 21, 21, 21, 20, 21], dtype=np.int32)
    terminated = np.asarray([False, False, False, False, False, True])
    expected = np.asarray([False, True, False, False, False, False])
    first = curriculum_truncation_mask(
        ep, age, starts, public, terminated)
    second = curriculum_truncation_mask(
        ep, age, starts, public, terminated)
    assert np.array_equal(first, expected)
    assert np.array_equal(first, second)

    # A reset public option age deterministically opens the full retry window.
    reset_age = age.copy()
    reset_age[1] = 0
    assert not curriculum_truncation_mask(
        ep, reset_age, starts, public, terminated)[1]

    # Sample identity cannot affect a helper that accepts only public elapsed
    # decisions/stages/termination. Keep two deliberately different rows as
    # sentinels and prove they remain byte-exact across both computations.
    sampled_a = np.zeros((6, 15), dtype=np.int32)
    sampled_b = np.arange(90, dtype=np.int32).reshape(6, 15)
    before_a, before_b = sampled_a.copy(), sampled_b.copy()
    curriculum_truncation_mask(ep, age, starts, public, terminated)
    assert np.array_equal(sampled_a, before_a)
    assert np.array_equal(sampled_b, before_b)

    # The cutoff is trainer-only. Neither cold evaluator, deterministic
    # replay, nor video code imports/calls it, so their 8,000-decision public
    # episode semantics are structurally unchanged.
    rl = Path(__file__).resolve().parents[1]
    for relative in ("eval_diamond_rl.py",
                     "blaze/eval_diamond_batched.py",
                     "verify_learned_diamond_replay.py",
                     "make_learned_diamond_video.py"):
        path = rl / relative
        tree = ast.parse(path.read_text())
        assert not any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "curriculum_truncation_mask"
            for node in ast.walk(tree)), path

    # The trainer must restore a cut stage-21 lane to the verified stage-21
    # open-furnace bundle. Routing it to FURNACE_RETURN_STAGE (24) silently
    # drains the rehearsal population after the first cutoff.
    trainer_source = Path(__file__).with_name("ppo_chain_cu.py").read_text()
    assert ("trunc_h & (lane_stage_start == 21)\n"
            "                & (lane_stage == "
            "FURNACE_CLOSE_CONTINUITY_STAGE))" in trainer_source)
    assert ("route_training_same_option_restarts(\n"
            "                    seeds_n, stages_n, idx_h, prior_seeds_n,"
            in trainer_source)
    sampled_seeds = np.asarray([0, 0])
    sampled_stages = np.asarray([7, 24])
    ended = np.asarray([1, 3])
    prior_seeds = np.asarray([0, 0])
    same_option = np.asarray([False, True, False, True])
    routed_seeds, routed_stages = route_public_option_restarts(
        sampled_seeds, sampled_stages, ended, prior_seeds, same_option,
        FURNACE_CLOSE_CONTINUITY_STAGE)
    assert routed_seeds.tolist() == [0, 0]
    assert routed_stages.tolist() == [21, 21]


def test_stage23_material_retry_horizon_is_fixed_public_and_training_only():
    assert IRON_MATERIAL_FRONTIER_DEC == 512
    ep = np.full(7, IRON_MATERIAL_FRONTIER_DEC, dtype=np.int32)
    age = np.asarray([511, 512, 512, 512, 512, 512, 512], dtype=np.int32)
    starts = np.asarray([23, 23, 0, 22, 23, 23, 24], dtype=np.int32)
    public = np.asarray([23, 23, 23, 23, 22, 23, 23], dtype=np.int32)
    terminated = np.asarray([False, False, False, False,
                             False, True, False])
    expected = np.asarray([False, True, False, False,
                           False, False, False])
    first = curriculum_truncation_mask(
        ep, age, starts, public, terminated)
    second = curriculum_truncation_mask(
        ep, age, starts, public, terminated)
    assert np.array_equal(first, expected)
    assert np.array_equal(first, second)

    # Reset timing consumes only public option age/stage and termination. It
    # cannot inspect or alter any already sampled action row.
    rows = np.arange(7 * 15, dtype=np.int32).reshape(7, 15)
    rows_before = rows.copy()
    curriculum_truncation_mask(ep, age, starts, public, terminated)
    assert np.array_equal(rows, rows_before)

    # A reset option age opens the complete fixed window again, while true
    # cold lanes retain EP_DEC even if their online public stage is 23.
    reset_age = age.copy()
    reset_age[1] = 0
    assert not curriculum_truncation_mask(
        ep, reset_age, starts, public, terminated)[1]
    cold_ep = np.asarray([EP_DEC - 1, EP_DEC], dtype=np.int32)
    cold_age = np.full(2, IRON_MATERIAL_FRONTIER_DEC, dtype=np.int32)
    cold_start = np.zeros(2, dtype=np.int32)
    cold_stage = np.full(2, IRON_MATERIAL_STAGE, dtype=np.int32)
    assert curriculum_truncation_mask(
        cold_ep, cold_age, cold_start, cold_stage,
        np.zeros(2, dtype=bool)).tolist() == [False, True]


def test_stage30_curriculum_horizon_is_public_t0_invariant_and_sample_safe():
    assert STAGE30_FRONTIER_DEC == 128
    assert STAGE30_CONTACT_GRACE_DEC == 64
    assert FURNACE_RETURN_FRONTIER_DEC == 128
    furnace_ep = np.asarray([7999, 8000, 100, 100, 100, 100, 100, 100])
    furnace_age = np.asarray([
        FURNACE_RETURN_FRONTIER_DEC,
        FURNACE_RETURN_FRONTIER_DEC,
        FURNACE_RETURN_FRONTIER_DEC - 1,
        FURNACE_RETURN_FRONTIER_DEC,
        FURNACE_RETURN_FRONTIER_DEC,
        FURNACE_RETURN_FRONTIER_DEC,
        FURNACE_RETURN_FRONTIER_DEC,
        FURNACE_RETURN_FRONTIER_DEC])
    furnace_start = np.asarray([0, 0, 24, 24, 23, 24, 24, 24])
    furnace_public = np.asarray([24, 24, 24, 24, 24, 25, 23, 24])
    furnace_terminated = np.asarray(
        [False, False, False, False, False, False, False, True])
    furnace_expected = np.asarray(
        [False, True, False, True, True, False, False, False])
    assert np.array_equal(
        curriculum_truncation_mask(
            furnace_ep, furnace_age, furnace_start, furnace_public,
            furnace_terminated), furnace_expected)
    assert np.array_equal(
        curriculum_truncation_mask(
            furnace_ep, furnace_age, furnace_start, furnace_public,
            furnace_terminated), furnace_expected)
    # A freshly observed public stage-24 transition gets a new full window.
    reset_furnace_age = furnace_age.copy()
    reset_furnace_age[4] = 0
    assert not curriculum_truncation_mask(
        furnace_ep, reset_furnace_age, furnace_start, furnace_public,
        furnace_terminated)[4]

    # A stage-24 lane whose public inventory has exhausted both picks routes
    # through the existing learned table-open then stone-pick options. Its
    # trainer-only horizon becomes the ordinary frontier horizon; t0 and every
    # lane with a usable pick remain bit-exact.
    emergency_status = np.zeros((8, 23), dtype=np.int32)
    emergency_status[:, IX_TABLE] = 1
    emergency_status[:, IX_STICK] = 2
    emergency_status[:, IX_COBBLE] = 3
    emergency_status[0, IX_WPICK] = 1
    emergency_status[2, IX_CONTAINER] = 1
    routed_np = public_policy_option_stage(
        emergency_status, furnace_public)
    routed_t = public_policy_option_stage(
        torch.from_numpy(emergency_status), torch.from_numpy(furnace_public))
    assert routed_np.tolist() == [24, 7, 13, 7, 7, 25, 23, 7]
    assert routed_t.tolist() == routed_np.tolist()
    close_status = emergency_status[[1]].copy()
    close_status[0, IX_SPICK] = 1
    close_status[0, IX_CONTAINER] = 1
    assert public_policy_option_stage(
        close_status, np.asarray([24])).tolist() == [24]
    # Stage 32 reuses the same neural table-place/open option with one current
    # table. A certified public sampled-placement phase keeps the option alive
    # after that item is consumed. Lanes with neither budget nor placement
    # history retain the one-pick-capable navigation option.
    diamond_local = np.zeros((5, 23), dtype=np.int32)
    diamond_local[:, IX_DIAMOND] = 3
    diamond_local[:, IX_IPICK] = 1
    diamond_local[:, IX_HELD] = 257
    diamond_local[:, IX_TABLE] = np.asarray([2, 1, 3, 2, 2])
    diamond_local[2, IX_CONTAINER] = 1
    diamond_history = np.asarray([32, 32, 32, 31, 33])
    diamond_routed_np = public_policy_option_stage(
        diamond_local, diamond_history)
    diamond_routed_t = public_policy_option_stage(
        torch.from_numpy(diamond_local), torch.from_numpy(diamond_history))
    assert diamond_routed_np.tolist() == [7, 7, 32, 31, 33]
    assert diamond_routed_t.tolist() == diamond_routed_np.tolist()
    routed_scalars = build_scal(
        torch.zeros(5, 6), torch.from_numpy(diamond_local),
        torch.zeros(5, 5), torch.zeros(5),
        torch.from_numpy(diamond_history))
    encoded = torch.round(routed_scalars[:, 0] * (N_STAGES - 1)).long()
    assert encoded.tolist() == diamond_routed_t.tolist()
    assert public_policy_option_stage(
        torch.from_numpy(close_status), torch.tensor([24])).tolist() == [24]
    close_status[0, IX_CONTAINER] = 0
    assert public_policy_option_stage(
        close_status, np.asarray([24])).tolist() == [24]
    emergency_age = np.full(8, FURNACE_RETURN_FRONTIER_DEC, dtype=np.int32)
    emergency_cut = curriculum_truncation_mask(
        np.full(8, 100), emergency_age, furnace_start, furnace_public,
        furnace_terminated, emergency_status)
    assert not emergency_cut[2] and not emergency_cut[3]
    emergency_age[[2, 3]] = 2000
    emergency_cut = curriculum_truncation_mask(
        np.full(8, 2000), emergency_age, furnace_start, furnace_public,
        furnace_terminated, emergency_status)
    assert emergency_cut[2] and emergency_cut[3]
    assert not emergency_cut[1]  # uninterrupted t0 remains EP_DEC
    depleted = emergency_status[[3]].copy()
    depleted[0, IX_TABLE] = 0
    assert not curriculum_truncation_mask(
        np.asarray([300]), np.asarray([FURNACE_RETURN_FRONTIER_DEC]),
        np.asarray([24]), np.asarray([24]), np.asarray([False]),
        depleted)[0]

    # Public routed-option transitions, including the successful recraft back
    # to stage 24, start a new local age window. A stable option increments
    # normally. This is deterministic trainer bookkeeping only.
    age = np.asarray(
        [199, 199, FURNACE_RETURN_FRONTIER_DEC - 1,
         FURNACE_RETURN_FRONTIER_DEC - 1], dtype=np.int32)
    before_stage = np.asarray([7, 13, 24, 24], dtype=np.int64)
    history_stage = np.full(4, 24, dtype=np.int64)
    post = np.zeros((4, 23), dtype=np.int32)
    post[:, IX_TABLE] = 1
    post[:, IX_STICK] = 2
    post[:, IX_COBBLE] = 3
    post[0, IX_CONTAINER] = 1       # table-open 7 -> stone-pick craft 13
    post[1, IX_SPICK] = 1           # stone-pick craft 13 -> return 24
    post[1, IX_HELD] = 274
    post[2, IX_SPICK] = 1           # stable return option
    post[2, IX_HELD] = 274
    post[3, IX_WPICK] = 1           # stable legal wood fallback
    post[3, IX_HELD] = 270
    next_age, routed_after = advance_public_option_age(
        age, post, history_stage, before_stage)
    assert routed_after.tolist() == [13, 24, 24, 24]
    assert next_age.tolist() == [0, 0, FURNACE_RETURN_FRONTIER_DEC,
                                 FURNACE_RETURN_FRONTIER_DEC]
    recraft_cut = curriculum_truncation_mask(
        np.full(4, 300), next_age, np.full(4, 24), history_stage,
        np.zeros(4, dtype=bool), post)
    assert recraft_cut.tolist() == [False, False, True, True]
    sampled_transition = torch.tensor(
        [[2, 0, 2, 1, 0, 1, 0, 1, 3, 0, 0, 0, 2]])
    sampled_row = acts_to_rows(
        sampled_transition, torch.device("cpu")).clone()
    advance_public_option_age(age[:1], post[:1], history_stage[:1],
                              before_stage[:1])
    assert torch.equal(
        sampled_row, acts_to_rows(sampled_transition, torch.device("cpu")))

    # The public table close itself gives the closed ascent its own local
    # durability window even though the routed option remains stage 24.
    prior_close = post[[2]].copy()
    prior_close[0, IX_CONTAINER] = 1
    after_close = post[[2]].copy()
    after_close[0, IX_CONTAINER] = 0
    close_age, close_stage = advance_public_option_age(
        np.asarray([127]), after_close, np.asarray([24]),
        np.asarray([24]), prior_close)
    assert close_stage.tolist() == [24]
    assert close_age.tolist() == [0]
    assert not curriculum_truncation_mask(
        np.asarray([300]), close_age, np.asarray([24]), np.asarray([24]),
        np.asarray([False]), after_close)[0]
    open_with_pick = prior_close.copy()
    assert not curriculum_truncation_mask(
        np.asarray([300]), np.asarray([FURNACE_RETURN_FRONTIER_DEC]),
        np.asarray([24]), np.asarray([24]), np.asarray([False]),
        open_with_pick)[0]
    assert curriculum_truncation_mask(
        np.asarray([2000]), np.asarray([2000]), np.asarray([24]),
        np.asarray([24]), np.asarray([False]), open_with_pick)[0]
    assert curriculum_truncation_mask(
        np.asarray([300]), np.asarray([FURNACE_RETURN_FRONTIER_DEC]),
        np.asarray([24]), np.asarray([24]), np.asarray([False]),
        after_close)[0]

    # A first public semantic-diamond observation adds exactly one bounded
    # contact window.  No-contact stage 30 still cuts at 128, the grace cuts
    # at 192 even under repeated visibility, and t0/wrong-stage routes remain
    # bit-exact.  This function never receives or mutates an action row.
    contact_age = np.asarray([
        STAGE30_FRONTIER_DEC - 1,
        STAGE30_FRONTIER_DEC,
        STAGE30_FRONTIER_DEC,
        STAGE30_FRONTIER_DEC + STAGE30_CONTACT_GRACE_DEC - 1,
        STAGE30_FRONTIER_DEC + STAGE30_CONTACT_GRACE_DEC,
        STAGE30_FRONTIER_DEC + STAGE30_CONTACT_GRACE_DEC,
    ])
    contact_start = np.asarray([30, 30, 30, 30, 30, 0])
    contact_stage = np.asarray([30, 30, 30, 30, 29, 30])
    contact_seen = np.asarray([False, False, True, True, True, True])
    contact_cut = curriculum_truncation_mask(
        np.full(6, 300), contact_age, contact_start, contact_stage,
        np.zeros(6, dtype=bool), stage30_contact_seen=contact_seen)
    assert contact_cut.tolist() == [False, True, False, False, False, False]
    assert curriculum_truncation_mask(
        np.asarray([300]),
        np.asarray([STAGE30_FRONTIER_DEC + STAGE30_CONTACT_GRACE_DEC]),
        np.asarray([30]), np.asarray([30]), np.asarray([False]),
        stage30_contact_seen=np.asarray([True])).tolist() == [True]
    assert np.array_equal(
        contact_cut,
        curriculum_truncation_mask(
            np.full(6, 300), contact_age, contact_start, contact_stage,
            np.zeros(6, dtype=bool), stage30_contact_seen=contact_seen))
    sampled_contact = torch.tensor(
        [[0, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0, 8, 2]])
    sampled_contact_row = acts_to_rows(
        sampled_contact, torch.device("cpu")).clone()
    curriculum_truncation_mask(
        np.asarray([300]), contact_age[:1], contact_start[:1],
        contact_stage[:1], np.asarray([False]),
        stage30_contact_seen=contact_seen[:1])
    assert torch.equal(
        sampled_contact_row,
        acts_to_rows(sampled_contact, torch.device("cpu")))

    # The same public emergency must preserve, but never advance, a certified
    # staircase phase while the policy places/opens a table and crafts. Once
    # a usable pick returns in the open GUI, one bounded public-yaw about-face
    # starts before clearance; the observed close then resets ordinary ascent
    # at the actual post-close pose.
    staircase = PublicStaircaseMemory(1)
    cam0 = np.ones((1, CAM_H, CAM_W), dtype=np.uint8)
    depth0 = np.full((1, CAM_H, CAM_W), 2, dtype=np.uint8)
    pose0 = np.zeros((1, 6), dtype=np.float32)
    pose0[0, 3] = 25.0
    active_status = np.zeros((1, 23), dtype=np.int32)
    active_status[0, IX_IRONORE] = 6
    active_status[0, IX_SPICK] = 1
    active_status[0, IX_HELD] = 274
    stage24 = np.asarray([24], dtype=np.int64)
    staircase.reset(np.asarray([0]), np.asarray([0], dtype=np.uint8),
                    active_status, cam0, depth0, pose0, stage24)
    staircase.phase[0] = 1
    emergency = active_status.copy()
    emergency[0, IX_SPICK] = 0
    emergency[0, IX_HELD] = 0
    emergency[0, IX_TABLE] = 1
    emergency[0, IX_STICK] = 2
    emergency[0, IX_COBBLE] = 3
    for container in (0, 1, 0):
        emergency[0, IX_CONTAINER] = container
        assert not staircase.observe(
            emergency, cam0, depth0, pose0, stage24).any()
        assert staircase.export()[0] == 1

    # Current table consumption is not itself sufficient: a simultaneously
    # visible semantic table makes the sampled placement public and opens the
    # durable awaiting-open phase. Wrong stage, absent semantic evidence, a
    # reset first observation, and material loss cannot manufacture it.
    placement_memory = PublicStaircaseMemory(3)
    placement_before = np.repeat(emergency, 3, axis=0)
    placement_before[:, IX_CONTAINER] = 0
    placement_cam = np.ones((3, CAM_H, CAM_W), dtype=np.uint8)
    placement_depth = np.full((3, CAM_H, CAM_W), 2, dtype=np.uint8)
    placement_pose = np.zeros((3, 6), dtype=np.float32)
    placement_stage = np.asarray([24, 23, 24], dtype=np.int64)
    placement_memory.reset(
        np.arange(3), np.zeros(3, dtype=np.uint8), placement_before,
        placement_cam, placement_depth, placement_pose, placement_stage)
    assert placement_memory.export().tolist() == [0, 0, 0]
    placement_after = placement_before.copy()
    placement_after[:, IX_TABLE] = 0
    placement_cam[0, CY, CX] = 58
    placement_cam[1, CY, CX] = 58
    placement_memory.observe(
        placement_after, placement_cam, placement_depth, placement_pose,
        placement_stage)
    assert placement_memory.export().tolist() == [
        RECRAFT_TABLE_PLACED_PHASE, 0, 0]
    pending_feature = placement_memory.features()
    assert public_policy_option_stage(
        placement_after, placement_stage,
        pending_feature).tolist() == [7, 23, 24]
    assert public_policy_option_stage(
        torch.from_numpy(placement_after),
        torch.from_numpy(placement_stage),
        torch.from_numpy(pending_feature)).tolist() == [7, 23, 24]
    placement_open = placement_after.copy()
    placement_open[0, IX_CONTAINER] = 1
    placement_memory.observe(
        placement_open, placement_cam, placement_depth, placement_pose,
        placement_stage)
    assert placement_memory.export()[0] == RECRAFT_TABLE_PLACED_PHASE
    assert public_policy_option_stage(
        placement_open, placement_stage,
        placement_memory.features()).tolist()[0] == 13
    placement_replica = PublicStaircaseMemory(1)
    placement_replica.reset(
        np.asarray([0]),
        np.asarray([RECRAFT_TABLE_PLACED_PHASE], dtype=np.uint8),
        placement_after[:1], placement_cam[:1], placement_depth[:1],
        placement_pose[:1], placement_stage[:1])
    assert placement_replica.export()[0] == RECRAFT_TABLE_PLACED_PHASE
    depleted_placement = placement_after[:1].copy()
    depleted_placement[0, IX_STICK] = 1
    placement_replica.observe(
        depleted_placement, placement_cam[:1], placement_depth[:1],
        placement_pose[:1], placement_stage[:1])
    assert placement_replica.export()[0] == 0
    placement_replica.observe(
        placement_after[:1], placement_cam[:1], placement_depth[:1],
        placement_pose[:1], placement_stage[:1])
    assert placement_replica.export()[0] == 0
    restored = emergency.copy()
    restored[0, IX_SPICK] = 1
    restored[0, IX_HELD] = 274
    restored[0, IX_CONTAINER] = 1
    restored[0, IX_TABLE] = 0
    # An ordinary table GUI with no certified sampled replacement-table
    # placement is not the emergency dismantle path. It resets the inactive
    # staircase phase and is handled by the separate public move-away prior.
    pose0[0, 3] = 190.0
    assert not staircase.observe(
        restored, cam0, depth0, pose0, stage24).any()
    assert staircase.export()[0] == 0

    # The same current state enters direct semantic dismantling only after the
    # policy's public table-item decrement plus semantic observation certified
    # placement. The policy still samples the attack; this public controller
    # changes only future logits/history and never edits the sampled row.
    staircase.phase[0] = RECRAFT_TABLE_PLACED_PHASE
    staircase.turn_yaw_anchor[0] = 25.0
    assert not staircase.observe(
        restored, cam0, depth0, pose0, stage24).any()
    assert staircase.export()[0] == RECRAFT_TABLE_DISMANTLE_PHASE
    assert staircase.export_yaw_anchor()[0] == 25.0

    # The post-action public dig signal is retained as a short serialized
    # phase for the next policy forwards. It expires back to semantic
    # recovery if ordinary table break/pickup does not occur.
    table_cam = cam0.copy()
    table_cam[0, CY, CX] = 58
    restored[0, IX_DIG] = 1
    assert staircase.observe(
        restored, table_cam, depth0, pose0, stage24).tolist() == [True]
    assert staircase.export()[0] == RECRAFT_TABLE_BREAK_PHASE
    restored[0, IX_DIG] = 0
    for _ in range(RECRAFT_TABLE_BREAK_DECISIONS - 2):
        assert not staircase.observe(
            restored, table_cam, depth0, pose0, stage24).any()
        assert staircase.export()[0] == RECRAFT_TABLE_BREAK_PHASE
    assert staircase.observe(
        restored, table_cam, depth0, pose0, stage24).tolist() == [True]
    assert staircase.export()[0] == RECRAFT_TABLE_RECOVERY_HEAD_PHASE

    # Captured phase+yaw metadata produces the same first public feature in
    # trainer and evaluator/replay instances without consulting slot identity.
    turn_restored = restored.copy()
    turn_restored[0, IX_CONTAINER] = 0
    replicas = [PublicStaircaseMemory(1), PublicStaircaseMemory(1)]
    for replica in replicas:
        replica.reset(
            np.asarray([0]),
            np.asarray([RECRAFT_TABLE_TURN_LEFT_PHASE], dtype=np.uint8),
            turn_restored, cam0, depth0, pose0, stage24,
            turn_yaw_anchor=np.asarray([25.0], dtype=np.float32))
    assert replicas[0].export().tolist() == [RECRAFT_TABLE_TURN_LEFT_PHASE], \
        replicas[0].export()
    assert np.array_equal(replicas[0].features(), replicas[1].features())
    assert np.array_equal(replicas[0].export_yaw_anchor(),
                          replicas[1].export_yaw_anchor())

    timeout = PublicStaircaseMemory(1)
    pose_timeout = pose0.copy()
    pose_timeout[0, 3] = -140.0
    timeout.reset(
        np.asarray([0]),
        np.asarray([RECRAFT_TABLE_TURN_PHASE], dtype=np.uint8),
        turn_restored, cam0, depth0, pose_timeout, stage24,
        turn_yaw_anchor=np.asarray([25.0], dtype=np.float32))
    assert timeout.export()[0] == RECRAFT_TABLE_TURN_PHASE
    for _ in range(RECRAFT_TABLE_TURN_DECISIONS - 1):
        assert not timeout.observe(
            turn_restored, cam0, depth0, pose_timeout, stage24).any()
    assert timeout.observe(
        turn_restored, cam0, depth0, pose_timeout, stage24).tolist() == [True]
    # The emergency about-face rejoins the ordinary stage-24 staircase at
    # its public head phase (0), not the distinct stage-21 furnace-exit phase.
    assert timeout.export()[0] == 0

    restored[0, IX_CONTAINER] = 0
    restored[0, IX_TABLE] = 1
    assert not staircase.observe(
        restored, cam0, depth0, pose0, stage24).any()
    assert staircase.export()[0] == RECRAFT_TABLE_TURN_LEFT_PHASE
    pose0[0, 3] = 25.0
    assert staircase.observe(
        restored, cam0, depth0, pose0, stage24).tolist() == [True]
    assert staircase.export()[0] == 0
    # Losing the public material budget is not a legal recraft interval and
    # therefore clears stale phase state exactly as ordinary inactivity does.
    invalid = emergency.copy()
    invalid[0, IX_COBBLE] = 2
    staircase.observe(invalid, cam0, depth0, pose0, stage24)
    assert staircase.export()[0] == 0

    # build_scal is the single trainer/evaluator/replay entry point. The
    # public option feature therefore carries the same emergency dispatch,
    # while history stage 24 and the environment state are unchanged.
    status_t = torch.from_numpy(emergency_status[[1, 2]])
    history_t = torch.tensor([24, 24])
    scal = build_scal(
        torch.zeros(2, 6), status_t, torch.zeros(2, 5), torch.zeros(2),
        history_t, inventory=torch.zeros(2, 36, 2, dtype=torch.int16))
    assert torch.allclose(
        scal[:, 0], torch.tensor([7, 13], dtype=torch.float32) / 41)
    assert history_t.tolist() == [24, 24]
    assert np.all(emergency_status[[1, 2], IX_SPICK] == 0)

    inventory = torch.zeros(2, 36, 2, dtype=torch.int16)
    inventory[:, 0, 0] = 58
    inventory[:, 0, 1] = 1
    scal = build_scal(
        torch.zeros(2, 6), status_t, torch.zeros(2, 5), torch.zeros(2),
        history_t, inventory=inventory)
    routed = torch.tensor([7, 13])
    targets, watched = public_equipment_reacquire_targets(scal, routed)
    assert targets[0].tolist() == [1, 0, -1]
    assert watched[0].tolist() == [True, True, False]
    emergency_attack = public_emergency_table_attack_noop_condition(
        scal, routed)
    assert emergency_attack.tolist() == [True, False]
    torch.manual_seed(181)
    net = ChainPolicy()
    planes = torch.zeros(2, NCH, CAM_H, CAM_W)
    planes[0, -NPLANES + 5, CY, CX] = 1
    visible_open = public_emergency_table_visible_open_condition(
        planes, scal, routed)
    assert visible_open.tolist() == [True, False]
    pending_status = emergency_status[[1]].copy()
    pending_status[0, IX_TABLE] = 0
    pending_scal = build_scal(
        torch.zeros(1, 6), torch.from_numpy(pending_status),
        torch.zeros(1, 5), torch.zeros(1), torch.tensor([24]),
        inventory=torch.zeros(1, 36, 2, dtype=torch.int16),
        staircase_phase=torch.tensor(
            [[RECRAFT_TABLE_PLACED_PHASE / 2.0]]))
    pending_option = torch.round(pending_scal[:, 0] * 41).long()
    pending_planes = torch.zeros(1, NCH, CAM_H, CAM_W)
    pending_planes[0, -NPLANES + 5, CY, CX] = 1
    assert pending_option.tolist() == [7]
    assert public_emergency_table_attack_noop_condition(
        pending_scal, pending_option).tolist() == [True]
    assert public_emergency_table_visible_open_condition(
        pending_planes, pending_scal, pending_option).tolist() == [True]
    sampled = torch.tensor([[2, 2, 0, 1, 1, 1, 0, 1, 4, 2, 0, 0, 2]])
    sampled_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    with torch.no_grad():
        logits, _ = net(planes, scal)
    assert torch.all(torch.softmax(logits[4][0], dim=0) > 0)
    assert torch.softmax(logits[4][0], dim=0)[0] > 0.95
    assert torch.all(torch.softmax(logits[5][0], dim=0) > 0)
    assert torch.softmax(logits[5][0], dim=0)[0] > 0.95
    assert torch.all(torch.softmax(logits[7][0], dim=0) > 0)
    assert torch.softmax(logits[7][0], dim=0)[1] > 0.95
    assert torch.equal(sampled_before,
                       acts_to_rows(sampled, torch.device("cpu")))

    # Deep emergency placement is conditioned only after the sampled slot
    # controller has publicly selected the table.  It corrects the measured
    # +87-degree under-player placement failure into a bounded pitch band;
    # wrong-held, visible-table, and wrong-stage rows remain bit-exact.
    placement_status = np.repeat(emergency_status[[1]], 6, axis=0)
    placement_status[:5, IX_HELD] = 58
    placement_status[3, IX_HELD] = 0
    placement_pose = torch.zeros(6, 5)
    placement_pose[:, 4] = torch.tensor([80., 45., 20., 45., 45., 45.])
    placement_history = torch.tensor([24, 24, 24, 24, 24, 23])
    placement_inventory = torch.zeros(6, 36, 2, dtype=torch.int16)
    placement_inventory[:, 0, 0] = 58
    placement_inventory[:, 0, 1] = 1
    placement_scal = build_scal(
        torch.zeros(6, 6), torch.from_numpy(placement_status),
        placement_pose, torch.zeros(6), placement_history,
        inventory=placement_inventory)
    placement_planes = torch.zeros(6, NCH, CAM_H, CAM_W)
    placement_planes[4, -NPLANES + 5, CY, CX] = 1
    placement_option = torch.round(
        placement_scal[:, 0] * 41).long()
    placement_targets, placement_watched = \
        public_emergency_table_placement_targets(
            placement_planes, placement_scal, placement_option)
    assert placement_watched.tolist() == [True, True, True,
                                          False, False, False]
    assert placement_targets[:3, 1].tolist() == [0, 1, 2]
    assert placement_targets[:3, 5].tolist() == [0, 1, 0]
    assert set(EMERGENCY_TABLE_PLACEMENT_HEADS).isdisjoint({8, 10, 11})

    sampled_place = torch.tensor(
        [[2, 2, 0, 1, 1, 1, 0, 1, 4, 2, 0, 0, 2]])
    sampled_place_row = acts_to_rows(
        sampled_place, torch.device("cpu")).clone()
    import ppo_chain_cu as trainer_module
    old_gain = trainer_module.EMERGENCY_TABLE_PLACEMENT_GAIN
    trainer_module.EMERGENCY_TABLE_PLACEMENT_GAIN = 0.0
    with torch.no_grad():
        logits_without, _ = net(placement_planes, placement_scal)
    trainer_module.EMERGENCY_TABLE_PLACEMENT_GAIN = old_gain
    with torch.no_grad():
        logits_with, _ = net(placement_planes, placement_scal)
    for row in range(6):
        for head in range(len(HEADS)):
            delta = logits_with[head][row] - logits_without[head][row]
            if placement_watched[row] and head in \
                    EMERGENCY_TABLE_PLACEMENT_HEADS:
                column = EMERGENCY_TABLE_PLACEMENT_HEADS.index(head)
                target = int(placement_targets[row, column])
                expected = torch.zeros_like(delta)
                expected[target] = EMERGENCY_TABLE_PLACEMENT_GAIN
                assert torch.allclose(delta, expected, atol=2e-6, rtol=0.0)
                assert torch.all(torch.softmax(
                    logits_with[head][row], dim=0) > 0)
            else:
                assert torch.equal(delta, torch.zeros_like(delta))
    assert torch.equal(sampled_place_row,
                       acts_to_rows(sampled_place, torch.device("cpu")))

    ep_dec = np.asarray([7999, 8000, 100, 100, 100, 100, 100, 100])
    option_dec = np.asarray([
        STAGE30_FRONTIER_DEC, STAGE30_FRONTIER_DEC,
        STAGE30_FRONTIER_DEC - 1, STAGE30_FRONTIER_DEC,
        STAGE30_FRONTIER_DEC, STAGE30_FRONTIER_DEC,
        STAGE30_FRONTIER_DEC, STAGE30_FRONTIER_DEC])
    start = np.asarray([0, 0, 30, 30, 29, 30, 31, 30])
    public = np.asarray([30, 30, 30, 30, 29, 31, 30, 30])
    terminated = np.asarray(
        [False, False, False, False, False, False, False, True])
    expected = np.asarray(
        [False, True, False, True, False, False, True, False])
    actual = curriculum_truncation_mask(
        ep_dec, option_dec, start, public, terminated)
    assert np.array_equal(actual, expected)
    assert np.array_equal(
        curriculum_truncation_mask(
            ep_dec, option_dec, start, public, terminated), expected)
    # A public option transition resets option age, so the new stage-30 lesson
    # gets the full deterministic window rather than inheriting episode age.
    reset_age = option_dec.copy()
    reset_age[6] = 0
    assert not curriculum_truncation_mask(
        ep_dec, reset_age, start, public, terminated)[6]

    torch.manual_seed(137)
    net = ChainPolicy()
    planes = torch.rand(2, NCH, CAM_H, CAM_W)
    scalars = torch.rand(2, NSCAL)
    scalars[:, 0] = 30 / (N_STAGES - 1)
    with torch.no_grad():
        before_logits, _ = net(planes, scalars)
    sampled = torch.tensor([
        [2, 1, 2, 0, 1, 0, 0, 0, 4, 0, 0, 0, 1],
        [0, 2, 1, 1, 0, 1, 3, 1, 7, 1, 12, 6, 2]])
    rows_before = acts_to_rows(sampled, torch.device("cpu")).clone()
    # Curriculum timing has no policy/checkpoint/evaluator/replay consumer.
    curriculum_truncation_mask(
        ep_dec, option_dec, start, public, terminated)
    with torch.no_grad():
        after_logits, _ = net(planes, scalars)
    for before_head, after_head in zip(before_logits, after_logits):
        assert torch.equal(before_head, after_head)
    assert torch.equal(rows_before,
                       acts_to_rows(sampled, torch.device("cpu")))
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        replay = ChainPolicy()
        assert load_policy_state(replay, tmp.name, "cpu") == []
    with torch.no_grad():
        replay_logits, _ = replay(planes, scalars)
    for after_head, replay_head in zip(after_logits, replay_logits):
        assert torch.equal(after_head, replay_head)


def test_stage32_local_table_dispatch_survives_sampled_placement():
    """Trainer/evaluator share 2 -> 1 -> open public routing exactly."""
    status = np.zeros((1, 23), dtype=np.int32)
    status[0, IX_TABLE] = 2
    status[0, IX_STICK] = 2
    status[0, IX_IPICK] = 1
    status[0, IX_HELD] = 257
    status[0, IX_DIAMOND] = 3
    stage = np.asarray([DIAMOND_TABLE_RETURN_STAGE], dtype=np.int64)
    cam = np.zeros((1, CAM_H, CAM_W), dtype=np.uint8)
    depth = np.zeros((1, CAM_H, CAM_W), dtype=np.uint8)
    pose = np.zeros((1, 5), dtype=np.float32)
    memories = [PublicStaircaseMemory(1), PublicStaircaseMemory(1)]
    for memory in memories:
        memory.reset(np.asarray([0]), np.asarray([0], dtype=np.uint8),
                     status, cam, depth, pose, stage)

    # Before placement, one or more current tables select the learned neural
    # place/open option. These are policy option logits only: the sampled row
    # remains the sole action consumed by the environment.
    for memory in memories:
        assert public_policy_option_stage(
            status, stage, memory.features()).tolist() == [7]
    sampled_place = torch.tensor(
        [[2, 1, 2, 1, 0, 1, 0, 0, 5, 0, 12, 7, 2]])
    sampled_rows = acts_to_rows(
        sampled_place, torch.device("cpu")).clone()

    placed = status.copy()
    placed[0, IX_TABLE] = 1
    placed_cam = cam.copy()
    placed_cam[0, CY, CX] = 58
    for memory in memories:
        memory.observe(placed, placed_cam, depth, pose, stage)
        assert memory.export().tolist() == [RECRAFT_TABLE_PLACED_PHASE]
        assert public_policy_option_stage(
            placed, stage, memory.features()).tolist() == [7]
        assert public_policy_option_stage(
            torch.from_numpy(placed), torch.from_numpy(stage),
            torch.from_numpy(memory.features())).tolist() == [7]
        scalars = build_scal(
            torch.zeros(1, 6), torch.from_numpy(placed),
            torch.from_numpy(pose), torch.zeros(1),
            torch.from_numpy(stage), staircase_phase=memory.features())
        assert round(float(scalars[0, 0]) * (N_STAGES - 1)) == 7

    # The same certified event also permits the cheaper one-table route after
    # count 1 -> 0. It is public history, not slot identity or an action read.
    consumed = placed.copy()
    consumed[0, IX_TABLE] = 0
    for memory in memories:
        memory.observe(consumed, placed_cam, depth, pose, stage)
        assert public_policy_option_stage(
            consumed, stage, memory.features()).tolist() == [7]

    opened = consumed.copy()
    opened[0, IX_CONTAINER] = 1
    best = opened.copy()
    best[0, IX_TABLE] = 6
    advanced = advance_curriculum_stage_numpy(
        stage, best, np.asarray([3], dtype=np.int32), opened)
    assert advanced.tolist() == [33]
    assert public_policy_option_stage(
        opened, advanced, memories[0].features()).tolist() == [33]
    assert np.array_equal(memories[0].features(), memories[1].features())
    assert torch.equal(
        sampled_rows, acts_to_rows(sampled_place, torch.device("cpu")))


def test_stage35_closed_frontier_requires_live_sampled_proof():
    """Only a hash-backed current-lineage 1 -> 0 capture may restart."""
    prior = np.zeros((6, 23), dtype=np.int32)
    current = np.zeros((6, 23), dtype=np.int32)
    inventory = np.zeros((6, 36, 3), dtype=np.int32)
    features = np.zeros((6, WORKSTATION_STATE_DIM * 0
                         + trainer.WORKSTATION_FEATURE_DIM),
                        dtype=np.float32)
    prior[:, IX_CONTAINER] = 1
    prior[:, IX_HELD] = 278
    prior[:, IX_DPICK] = 1
    prior[:, IX_DIAMOND] = 7
    current[:] = prior
    current[:, IX_CONTAINER] = 0
    inventory[:, 0] = np.asarray([278, 1, 17], dtype=np.int32)
    inventory[:, 1] = np.asarray([264, 7, 0], dtype=np.int32)
    features[:, 0] = 1.0
    stage = np.full(6, DIAMOND_MATERIAL_STAGE, dtype=np.int64)
    terminated = np.zeros(6, dtype=bool)
    # Wrong stage, no public memory, retained GUI, wrong held item, and a
    # terminated lane cannot become proof-bearing restart states.
    stage[1] -= 1
    features[2, 0] = 0.0
    current[3, IX_CONTAINER] = 1
    current[4, IX_HELD] = 257
    terminated[5] = True
    sampled_row = np.asarray(
        [0., 0., 0., 0., 0., 0., 0., 0., 0., -1., -1., 0., 0., -1., -1.],
        dtype=np.float64)
    sampled_before = sampled_row.copy()
    eligible = diamond_closed_capture_mask(
        prior, current, stage, inventory, features, terminated)
    assert eligible.tolist() == [True, False, False, False, False, False]
    assert np.array_equal(sampled_row, sampled_before)

    with tempfile.TemporaryDirectory() as tmp:
        seed = 2
        base_snap, base_meta_path = frontier_bundle_paths(
            tmp, seed, DIAMOND_MATERIAL_STAGE)
        closed_snap, closed_meta_path, policy_path = \
            diamond_closed_bundle_paths(tmp, seed)
        with open(base_snap, "wb") as stream:
            stream.write(b"base-open-snapshot")
        with open(closed_snap, "wb") as stream:
            stream.write(b"closed-snapshot")
        with open(policy_path, "wb") as stream:
            stream.write(b"exact-sampling-weights")

        legal_status = current[0].copy()
        legal_prior = prior[0].copy()
        legal_inventory = inventory[0].copy()
        memory = np.zeros(WORKSTATION_STATE_DIM, dtype=np.float32)
        memory[0] = 1.0
        base_status = legal_prior.copy()
        base_payload = {
            "bundle_version": trainer.FRONTIER_BUNDLE_VERSION,
            "seed": seed, "stage": DIAMOND_MATERIAL_STAGE,
            "stage_name": trainer.MILE_NAMES[DIAMOND_MATERIAL_STAGE],
            "status_abi": 23, "action_abi": 15,
            "status23": base_status.tolist(),
            "historical_best23": base_status.tolist(),
            "diamond_units": 10,
            "public_history_stage": DIAMOND_MATERIAL_STAGE,
            "public_inventory_layout": legal_inventory.tolist(),
            "public_workstation_memory": memory.tolist(),
            "source": "sampled_policy_rollout",
        }
        base_payload.update(exact_test_furnace_snapshot_metadata())
        base_payload.update(diamond_frontier_inventory_metadata(
            base_status, legal_inventory))
        with open(base_meta_path, "w") as stream:
            json.dump(base_payload, stream)

        closed_payload = {
            **base_payload,
            "closure_proof_version": DIAMOND_CLOSED_PROOF_VERSION,
            "status23": legal_status.tolist(),
            "pre_status23": legal_prior.tolist(),
            "historical_best23": legal_status.tolist(),
            "diamond_material_count": 10,
            "pre_container": 1, "post_container": 0,
            "sampled_container_close_proven": True,
            "sampled_action_authoritative": True,
            "sampled_action_row_15": sampled_row.tolist(),
            "sampled_action_row_sha256":
                sampled_action_row_sha256(sampled_row),
            "sampled_lineage_id": "a" * 64,
            "sampled_lineage_generation": 1,
            "sampled_lineage_decision": 7,
            "same_lineage_transition": True,
            "sampling_policy_checkpoint": os.path.basename(policy_path),
            "sampling_policy_sha256": file_sha256(policy_path),
            "snapshot_sha256": file_sha256(closed_snap),
            "curriculum_only_closed_gui_restart": True,
            "cold_eval_replay_start_eligible": False,
            "counts_as_stage_success": False,
        }
        closed_payload.update(diamond_frontier_inventory_metadata(
            legal_status, legal_inventory))
        with open(closed_meta_path, "w") as stream:
            json.dump(closed_payload, stream)

        validated = validate_diamond_closed_frontier_metadata(
            closed_meta_path, closed_snap, policy_path, seed,
            expected_units=10)
        assert validated["sampled_lineage_id"] == "a" * 64
        loaded = load_frontier_bundle_metadata(
            tmp, [seed], N_STAGES)
        assert loaded[(0, DIAMOND_MATERIAL_STAGE)][0] == closed_snap
        assert loaded[(0, DIAMOND_MATERIAL_STAGE)][1][
            "counts_as_stage_success"] is False

        # An old sidecar without explicit live proof is fatal, never migrated
        # from its closed inventory/container bits.
        unproven = dict(closed_payload)
        del unproven["sampled_container_close_proven"]
        with open(closed_meta_path, "w") as stream:
            json.dump(unproven, stream)
        try:
            load_frontier_bundle_metadata(tmp, [seed], N_STAGES)
            raise AssertionError("unproven close sidecar was accepted")
        except RuntimeError as exc:
            assert "unproven stage-35 closed frontier" in str(exc)

        # A changed sampled row or checkpoint cannot borrow the same proof.
        with open(closed_meta_path, "w") as stream:
            json.dump(closed_payload, stream)
        changed = dict(closed_payload)
        changed["sampled_action_row_15"] = list(
            closed_payload["sampled_action_row_15"])
        changed["sampled_action_row_15"][0] = 1.0
        with open(closed_meta_path, "w") as stream:
            json.dump(changed, stream)
        try:
            validate_diamond_closed_frontier_metadata(
                closed_meta_path, closed_snap, policy_path, seed, 10)
            raise AssertionError("mutated sampled row was accepted")
        except RuntimeError as exc:
            assert "action hash mismatch" in str(exc)
        assert np.array_equal(sampled_row, sampled_before)


def test_diamond_material_frontier_requires_sampled_increment_proof():
    """A current +1 high is insufficient without its live sampled lineage."""
    prior = np.zeros((5, 23), dtype=np.int32)
    current = np.zeros((5, 23), dtype=np.int32)
    inventory = np.zeros((5, 36, 3), dtype=np.int32)
    prior[:, IX_DPICK] = 1
    prior[:, IX_HELD] = 278
    current[:] = prior
    current[:, IX_DIAMOND] = 1
    inventory[:, 0] = np.asarray([278, 1, 31], dtype=np.int32)
    inventory[:, 1] = np.asarray([264, 1, 0], dtype=np.int32)
    stage = np.full(5, DIAMOND_MATERIAL_STAGE, dtype=np.int64)
    level = np.full(5, 3, dtype=np.int32)
    terminated = np.zeros(5, dtype=bool)
    stage[1] -= 1
    current[2, IX_HELD] = 257
    current[3, IX_DIAMOND] = 0
    terminated[4] = True
    before = current.copy()
    eligible = diamond_material_transition_capture_mask(
        prior, current, stage, level, inventory, terminated)
    assert eligible.tolist() == [True, False, False, False, False]
    assert np.array_equal(current, before)

    with tempfile.TemporaryDirectory() as tmp:
        snap_path, meta_path = diamond_material_bundle_paths(tmp, 2, 4)
        policy_path = diamond_material_policy_path(tmp, 2, 4)
        with open(snap_path, "wb") as stream:
            stream.write(b"sampled-material-world")
        with open(policy_path, "wb") as stream:
            stream.write(b"sampled-material-policy")
        row = np.asarray(
            [1., 1., 0., 0., 1., 0., 0., 1., 1., -1., -1., 0., 0.,
             -1., -1.], dtype=np.float64)
        status = current[0]
        layout = inventory[0]
        payload = {
            "bundle_version": trainer.FRONTIER_BUNDLE_VERSION,
            "material_acquisition_proof_version":
                DIAMOND_MATERIAL_PROOF_VERSION,
            "seed": 2, "stage": DIAMOND_MATERIAL_STAGE,
            "status_abi": 23, "action_abi": 15,
            "public_history_stage": DIAMOND_MATERIAL_STAGE,
            "diamond_material_count": 4,
            "status23": status.tolist(),
            "pre_status23": prior[0].tolist(),
            "historical_best23": status.tolist(),
            "diamond_units": 4,
            "public_inventory_layout": layout.tolist(),
            "public_workstation_memory":
                np.zeros(WORKSTATION_STATE_DIM, dtype=np.float32).tolist(),
            "public_search_progress_features": [0.375, 0.25],
            "pre_container": 0, "post_container": 0,
            "sampled_material_increment_proven": True,
            "sampled_action_authoritative": True,
            "sampled_action_row_15": row.tolist(),
            "sampled_action_row_sha256": sampled_action_row_sha256(row),
            "sampled_lineage_id": "b" * 64,
            "sampled_lineage_generation": 2,
            "sampled_lineage_decision": 19,
            "same_lineage_transition": True,
            "sampling_policy_checkpoint": os.path.basename(policy_path),
            "sampling_policy_sha256": file_sha256(policy_path),
            "snapshot_sha256": file_sha256(snap_path),
            "source": "sampled_policy_rollout",
        }
        payload.update(diamond_frontier_inventory_metadata(status, layout))
        with open(meta_path, "w") as stream:
            json.dump(payload, stream)
        proven = validate_diamond_material_frontier_metadata(
            meta_path, snap_path, policy_path, 2, 4)
        assert proven["current_diamond_units"] == 4
        invalid_progress = dict(payload)
        invalid_progress["public_search_progress_features"] = [0.5, 1.5]
        with open(meta_path, "w") as stream:
            json.dump(invalid_progress, stream)
        try:
            validate_diamond_material_frontier_metadata(
                meta_path, snap_path, policy_path, 2, 4)
            raise AssertionError("invalid public search progress was accepted")
        except RuntimeError as exc:
            assert "invalid public search progress" in str(exc)

        unproven = dict(payload)
        del unproven["pre_status23"]
        with open(meta_path, "w") as stream:
            json.dump(unproven, stream)
        try:
            validate_diamond_material_frontier_metadata(
                meta_path, snap_path, policy_path, 2, 4)
            raise AssertionError("unproven material sidecar was accepted")
        except RuntimeError as exc:
            assert "unproven diamond material frontier" in str(exc)
        assert np.array_equal(current, before)


def test_stage24_portable_table_retention_is_public_and_sample_safe():
    """A held retained table cannot be placed during pick reacquisition."""
    status = np.zeros((6, 23), dtype=np.int32)
    status[:, IX_IRONORE] = 6
    status[:, IX_SPICK] = 1
    status[:, IX_TABLE] = 1
    status[:, IX_HELD] = 58
    history = torch.tensor([24, 23, 24, 24, 24, 24])
    status[2, IX_TABLE] = 0
    status[3, IX_HELD] = 274
    status[4, IX_CONTAINER] = 1
    # With no picks, the same public state must route to learned emergency
    # option 7, where sampled table placement remains enabled.
    status[5, IX_SPICK] = 0
    status[5, IX_WPICK] = 0
    status[5, IX_STICK] = 2
    status[5, IX_COBBLE] = 3
    scalars = build_scal(
        torch.zeros(6, 6), torch.from_numpy(status), torch.zeros(6, 5),
        torch.zeros(6), history,
        inventory=torch.zeros(6, 36, 2, dtype=torch.int16))
    options = torch.round(scalars[:, 0] * (N_STAGES - 1)).long()
    assert options.tolist() == [24, 23, 24, 24, 24, 7]
    watched = public_stage24_portable_table_retention_condition(
        scalars, options)
    assert watched.tolist() == [True, False, False, False, False, False]

    torch.manual_seed(241)
    net = ChainPolicy()
    planes = torch.zeros(6, NCH, CAM_H, CAM_W)
    sampled = torch.tensor([[2, 1, 2, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1]])
    sampled_rows = acts_to_rows(sampled, torch.device("cpu")).clone()
    import ppo_chain_cu as trainer_module
    old_gain = trainer_module.PORTABLE_TABLE_RETENTION_GAIN
    trainer_module.PORTABLE_TABLE_RETENTION_GAIN = 0.0
    with torch.no_grad():
        without, _ = net(planes, scalars)
    trainer_module.PORTABLE_TABLE_RETENTION_GAIN = old_gain
    with torch.no_grad():
        with_prior, _ = net(planes, scalars)
    for head in range(len(HEADS)):
        for lane in range(6):
            delta = with_prior[head][lane] - without[head][lane]
            if lane == 0 and head in (5, 7):
                expected = torch.zeros_like(delta)
                expected[0] = PORTABLE_TABLE_RETENTION_GAIN
                assert torch.allclose(delta, expected, atol=2e-6, rtol=0.0)
            else:
                assert torch.equal(delta, torch.zeros_like(delta))
            assert torch.all(torch.softmax(
                with_prior[head][lane], dim=0) > 0)
    # Both no-op heads have a realistic joint probability without masking;
    # the exact row sampled before the forward remains authoritative.
    joint = (torch.softmax(with_prior[5][0], dim=0)[0]
             * torch.softmax(with_prior[7][0], dim=0)[0])
    assert float(joint) > 0.99
    assert torch.equal(sampled_rows,
                       acts_to_rows(sampled, torch.device("cpu")))

    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(net.state_dict(), tmp.name)
        replay = ChainPolicy()
        assert load_policy_state(replay, tmp.name, "cpu") == []
    with torch.no_grad():
        replay_logits, _ = replay(planes, scalars)
    for expected, actual in zip(with_prior, replay_logits):
        assert torch.equal(expected, actual)


def test_option22_symmetric_logit_bound_restores_actual_sampler_support():
    # Adversarially underflow each of all 16 heads in its own option-22 row.
    # This prevents a measured-head allowlist from masquerading as a global
    # support proof.
    raw = torch.zeros(len(HEADS) + 2, sum(HEADS), dtype=torch.float32)
    for head, (begin, end) in enumerate(zip(
            HEAD_OFFSETS[:-1], HEAD_OFFSETS[1:])):
        raw[head, begin] = 1000.0
        raw[head, end - 1] = -1000.0
        assert torch.any(torch.distributions.Categorical(
            logits=raw[head, begin:end]).probs == 0.0), head
    raw[-2:].normal_()
    option = torch.tensor(
        [22] * len(HEADS) + [21, 23], dtype=torch.int64)
    before = raw.clone()

    bounded = trainer.option22_symmetric_bounded_logits(raw, option)
    assert torch.equal(bounded[-2:], before[-2:])
    for head, (begin, end) in enumerate(zip(
            HEAD_OFFSETS[:-1], HEAD_OFFSETS[1:])):
        head_logits = bounded[head, begin:end]
        assert float(head_logits.max() - head_logits.min()) <= \
            trainer.OPTION22_MAX_LOGIT_RANGE + 2e-5
        distribution = torch.distributions.Categorical(logits=head_logits)
        assert torch.isfinite(distribution.probs).all(), head
        assert torch.all(distribution.probs > 0.0), head
        # Every safe head in that adversarial row stays bit-exact.
        for safe_head, (safe_begin, safe_end) in enumerate(zip(
                HEAD_OFFSETS[:-1], HEAD_OFFSETS[1:])):
            if safe_head != head:
                assert torch.equal(
                    bounded[head, safe_begin:safe_end],
                    raw[head, safe_begin:safe_end])

        # The same map for every category makes it exactly equivariant to a
        # category permutation. There is no target action hidden in it.
        permutation = torch.arange(end - begin - 1, -1, -1)
        permuted = raw[head:head + 1].clone()
        permuted[:, begin:end] = permuted[:, begin:end][:, permutation]
        permuted_bounded = trainer.option22_symmetric_bounded_logits(
            permuted, option[head:head + 1])
        torch.testing.assert_close(
            permuted_bounded[:, begin:end],
            bounded[head:head + 1, begin:end][:, permutation],
            rtol=0.0, atol=2e-5)

    # Identity is byte-exact at the safe boundary. Just above it, every head
    # has finite, nonzero gradients and actual sampler support.
    differentiable = torch.zeros(2, sum(HEADS), dtype=torch.float32)
    for begin, end in zip(HEAD_OFFSETS[:-1], HEAD_OFFSETS[1:]):
        differentiable[0, begin] = trainer.OPTION22_SAFE_LOGIT_RANGE
        differentiable[1, begin] = \
            trainer.OPTION22_SAFE_LOGIT_RANGE + 8.0
    boundary_before = differentiable[0].clone()
    differentiable.requires_grad_(True)
    differentiable_bounded = trainer.option22_symmetric_bounded_logits(
        differentiable, torch.tensor([22, 22]))
    assert torch.equal(differentiable_bounded[0], boundary_before)
    loss = sum(-torch.log_softmax(
        differentiable_bounded[:, begin:end], dim=1)[:, 0].mean()
        for begin, end in zip(HEAD_OFFSETS[:-1], HEAD_OFFSETS[1:]))
    loss.backward()
    assert differentiable.grad is not None
    assert torch.isfinite(differentiable.grad).all()
    for begin, end in zip(HEAD_OFFSETS[:-1], HEAD_OFFSETS[1:]):
        assert torch.count_nonzero(differentiable.grad[:, begin:end]) > 0
        assert torch.all(torch.distributions.Categorical(
            logits=differentiable_bounded[:, begin:end]).probs > 0.0)

    # Parameter serialization and an already sampled ABI-15 row are outside
    # the transform and remain byte-exact.
    net = trainer.ChainPolicy()
    parameter_hash = trainer.policy_parameter_sha256(net)
    sampled = torch.zeros(1, len(HEADS), dtype=torch.int64)
    sampled_row = trainer.acts_to_rows(sampled, torch.device("cpu")).clone()
    trainer.option22_symmetric_bounded_logits(raw[:1], option[:1])
    assert parameter_hash == trainer.policy_parameter_sha256(net)
    assert torch.equal(
        sampled_row, trainer.acts_to_rows(sampled, torch.device("cpu")))


def test_stage22_outcome_objective_is_clipped_sign_correct_and_isolated():
    ratio = torch.tensor([1.2, 0.8, 1.0], requires_grad=True)
    advantage = torch.tensor([1.0, -1.0, 0.5])
    surrogate, clipped = outcome_trainer.clipped_outcome_surrogate(
        ratio, advantage, 0.1)
    torch.testing.assert_close(
        surrogate, torch.tensor([1.1, -0.9, 0.5]))
    torch.testing.assert_close(clipped, torch.tensor([1.1, 0.9, 1.0]))
    (-surrogate.sum()).backward()
    assert torch.isfinite(ratio.grad).all()

    net = trainer.ChainPolicy()
    allowed = outcome_trainer.option22_parameter_names(net)
    assert allowed == {
        "option_down.22", "option_up.22", "option_memory.22",
        "option_inventory.22", "option_search_progress.22",
        "option_table_close.22", "option_biases.22"}
    for name, parameter in net.named_parameters():
        parameter.requires_grad_(name in allowed)
    assert {name for name, parameter in net.named_parameters()
            if parameter.requires_grad} == allowed


def test_stage22_sparse_temporal_credit_is_exact_balanced_and_action_free():
    elapsed = {
        "success": np.asarray([10, 11, 12]),
        "failure": np.asarray([10, 11, 12]),
    }
    credit, baseline = outcome_trainer.discounted_transition_credit(
        elapsed, {"success": 13}, gamma=0.5)
    np.testing.assert_array_equal(
        credit["success"]["returns"], np.asarray([0.25, 0.5, 1.0],
                                                  dtype=np.float32))
    np.testing.assert_array_equal(
        credit["failure"]["returns"], np.zeros(3, dtype=np.float32))
    assert baseline == {10: 0.125, 11: 0.25, 12: 0.5}
    np.testing.assert_array_equal(
        credit["success"]["advantages"],
        np.asarray([0.125, 0.25, 0.5], dtype=np.float32))
    np.testing.assert_array_equal(
        credit["failure"]["advantages"],
        np.asarray([-0.125, -0.25, -0.5], dtype=np.float32))
    assert outcome_trainer.GAE_LAMBDA == 1.0
    # Explicit lambda=1 GAE recurrence using the same geometry-local public
    # time baseline. This must equal return-minus-baseline exactly, so gamma is
    # the only decay and there is no hand-selected credit window.
    for lineage, rewards in (
            ("success", np.asarray([0.0, 0.0, 1.0])),
            ("failure", np.asarray([0.0, 0.0, 0.0]))):
        values = np.asarray([baseline[10], baseline[11], baseline[12], 0.0])
        gae = np.zeros(3, dtype=np.float64)
        carried = 0.0
        for index in reversed(range(3)):
            delta = rewards[index] + 0.5 * values[index + 1] - values[index]
            carried = delta + 0.5 * outcome_trainer.GAE_LAMBDA * carried
            gae[index] = carried
        np.testing.assert_allclose(
            gae, credit[lineage]["advantages"], rtol=0.0, atol=0.0)

    # Credit lookup depends only on lineage and public elapsed decision. An
    # arbitrary permutation of unrelated sampled action rows cannot alter it.
    lineages = np.asarray(["success", "failure", "success", "failure"])
    decisions = np.asarray([12, 10, 10, 12])
    expected = np.asarray([0.5, -0.125, 0.125, -0.5], np.float32)
    first = outcome_trainer.credit_for_rows(lineages, decisions, credit)
    actions = np.arange(4 * 15).reshape(4, 15)
    actions = actions[[3, 1, 0, 2]]  # deliberately unused
    second = outcome_trainer.credit_for_rows(lineages, decisions, credit)
    np.testing.assert_array_equal(first, expected)
    np.testing.assert_array_equal(second, expected)
    assert actions.shape == (4, 15)

    # Exact geometry balancing gives each of three complete datasets one
    # third of the objective, regardless of canonical horizon/row count.
    geometry_totals = []
    for rows in (7, 19, 31):
        weights = np.full(
            rows, outcome_trainer.geometry_row_weight(3, rows),
            dtype=np.float64)
        geometry_totals.append(float(weights.sum()))
    assert all(abs(total - 1.0 / 3.0) < 1e-12
               for total in geometry_totals)
    assert abs(sum(geometry_totals) - 1.0) < 1e-12
    for invalid in ((0, 1), (3, 0)):
        try:
            outcome_trainer.geometry_row_weight(*invalid)
            raise AssertionError("invalid geometry weight accepted")
        except ValueError:
            pass
    assert tuple(inspect.signature(
        outcome_trainer.discounted_transition_credit).parameters) == (
            "episode_elapsed", "success_after", "gamma")

    for bad_elapsed, bad_event in (
            ({"s": [1, 3]}, {"s": 4}),
            ({"s": [1, 2]}, {"s": 2})):
        try:
            outcome_trainer.discounted_transition_credit(
                bad_elapsed, bad_event, gamma=0.5)
            raise AssertionError("invalid temporal sequence was accepted")
        except RuntimeError:
            pass


def test_outcome_dataset_split_excludes_geometry_holdout_and_roundtrips_rows():
    assert trainer.validate_iron_outcome_training_split(
        [1, 0], [3, 2], geometry_count=4) == (0, 1)
    assert trainer.validate_iron_outcome_training_split(
        [2, 0, 1], [4, 3], geometry_count=5) == (0, 1, 2)
    for anchors, holdout, count in (
            ([0, 2], [2, 3], 4), ([0], [2, 3], 3),
            ([0, 0], [2, 3], 4), ([0, 1], [3], 4)):
        try:
            trainer.validate_iron_outcome_training_split(
                anchors, holdout, geometry_count=count)
            raise AssertionError("invalid outcome geometry split accepted")
        except ValueError:
            pass

    with tempfile.TemporaryDirectory() as tmp:
        hashes = [f"{index + 1:064x}" for index in range(25)]
        roots = [os.path.join(tmp, f"strict-stage22-{index}")
                 for index in range(5)]
        records = []
        declared = []
        for index, root in enumerate(roots):
            os.makedirs(root)
            meta = {
                "seed": 2,
                "snapshot_sha256": hashes[index],
                "world_snapshot_sha256": hashes[index + 4],
                "full_cold_action_trace_sha256": hashes[index + 8],
                "public_observation_stack_sha256": hashes[index + 12],
                "sampled_lineage_id": hashes[index + 16],
            }
            sidecar = os.path.join(root, "seed2_stage22.json")
            with open(sidecar, "w", encoding="utf-8") as stream:
                json.dump(meta, stream, sort_keys=True)
            records.append((40 + index, 0, f"snapshot-{index}", meta, 100))
            declared.append({
                "index": index, **meta,
                "sidecar_sha256": trainer.file_sha256(sidecar)})
        split = {
            "format": "iron_outcome_geometry_split_v1",
            "immutable": True,
            "policy_parameter_sha256": "policy-hash",
            "ordered_roots": roots,
            "ordered_anchors": declared,
            "training_indices": [0, 1, 2],
            "holdout_indices": [3, 4],
        }
        assert trainer.validate_iron_outcome_split_manifest(
            split, records, roots, active_anchor=0,
            configured_holdouts=(3, 4),
            expected_policy_sha256="policy-hash") == ((0, 1, 2), (3, 4))
        for mutation in ("root", "anchor", "holdout", "active", "sidecar"):
            candidate = copy.deepcopy(split)
            candidate_roots = list(roots)
            active = 0
            if mutation == "root":
                candidate_roots[0] += "-different"
            elif mutation == "anchor":
                candidate["ordered_anchors"][0]["snapshot_sha256"] = hashes[9]
            elif mutation == "holdout":
                candidate["holdout_indices"] = [2, 4]
            elif mutation == "sidecar":
                candidate["ordered_anchors"][0]["sidecar_sha256"] = hashes[9]
            else:
                active = 3
            try:
                trainer.validate_iron_outcome_split_manifest(
                    candidate, records, candidate_roots, active_anchor=active,
                    configured_holdouts=(3, 4),
                    expected_policy_sha256="policy-hash")
                raise AssertionError(
                    f"mutable outcome split accepted: {mutation}")
            except (RuntimeError, ValueError):
                pass

    # The collector persists the exact sampled ABI-15 row, categorical
    # action, behavior log probabilities, and ordinary public observations.
    # Compression/atomic publication must not change a byte or fabricate an
    # omitted field.
    with tempfile.TemporaryDirectory() as root:
        path = os.path.join(root, "chunk_00001.npz")
        row = np.arange(15, dtype="<f8").reshape(1, 1, 15)
        stack = np.arange(NCH * CAM_H * CAM_W, dtype=np.uint8).reshape(
            1, 1, NCH, CAM_H, CAM_W)
        scalars = np.arange(NSCAL, dtype=np.float32).reshape(1, 1, NSCAL)
        trainer.write_npz_atomic(
            path, policy_observation_stack=stack,
            public_scalars=scalars, sampled_action_rows_abi15=row,
            behavior_log_probability=np.asarray([[-3.0]], np.float32),
            public_status23=np.zeros((1, 1, 23), np.int32),
            public_pose=np.zeros((1, 1, 5), np.float32))
        with np.load(path, allow_pickle=False) as saved:
            assert np.array_equal(saved["policy_observation_stack"], stack)
            assert np.array_equal(saved["public_scalars"], scalars)
            assert np.array_equal(saved["sampled_action_rows_abi15"], row)
            assert float(saved["behavior_log_probability"][0, 0]) == -3.0


def main():
    test_option_adapter_uses_public_stage_feature()
    test_cold_stage23_equipment_audit_is_public_passive_and_exact()
    test_frozen_policy_hash_schedule_is_bounded_and_fail_closed()
    test_trainer_status_progression_indices_match_public_abi23()
    test_legacy_checkpoint_migration_is_logit_exact()
    test_optimizer_step_is_actor_logit_isolated_across_options()
    test_actor_freeze_boundary_preserves_early_adapter_and_adam_state()
    test_actor_train_only_option_preserves_all_other_actor_bytes_and_moments()
    test_zero_migration_adapter_updates_on_first_step()
    test_public_workstation_vector_uses_only_container_transitions()
    test_public_workstation_memory_capture_reset_parity()
    test_public_furnace_breadcrumb_capture_reset_migration_and_policy_parity()
    test_active_option_memory_adapter_learns_without_cross_option_change()
    test_inventory_adapter_first_step_and_cross_option_invariance()
    test_inventory_damage_migration_is_exact_and_trainable()
    test_inventory_and_action_head_migration_is_exact()
    test_public_homing_reward_reaches_option18_ppo_gradient()
    test_legacy_zero_memory_logits_are_exact()
    test_combined_workstation_and_public_condition_migration_is_exact()
    test_cold_progress_and_repeated_retention_recovery_are_public_only()
    test_host_reward_action_round_trip()
    test_craft_recovery_delta_restores_uniform_probability()
    test_craft_guard_covers_no_craft_without_overriding_optional_recipe()
    test_no_craft_recovery_supports_a_complete_coal_break_sequence()
    test_hotbar_noop_guard_follows_public_held_tool_requirements()
    test_joint_equipment_noop_recovery_supports_mining_sequence()
    test_closed_loop_prior_repairs_recollapse_and_is_strictly_local()
    test_closed_loop_prior_never_edits_or_masks_sampled_actions()
    test_equipment_prior_is_wrong_held_invariant_and_repairs_recollapse()
    test_public_slot_reacquisition_is_bounded_sampled_and_invariant()
    test_coal_options_reacquire_stone_pick_from_public_slot_only()
    test_iron_options_reacquire_stone_pick_from_public_slot_only()
    test_stage24_public_wood_pick_fallback_is_sampled_and_strict()
    test_new_diamond_pick_uses_public_slot_reacquisition_only()
    test_stage30_pick_retention_is_public_complete_and_shared()
    test_unconditional_equipment_checkpoint_migrates_to_public_condition()
    test_public_contact_prior_is_conditioned_bounded_and_sample_only()
    test_public_contact_joint_probability_makes_six_decisions_realistic()
    test_diamond11_contact_floor_is_immediate_public_and_sample_only()
    test_diamond11_open_table_closure_is_learned_public_and_sample_only()
    test_open_gui_disables_only_mining_priors_before_learned_table_adapter()
    test_table_close_lr_multiplier_owns_only_trainable_adapter_parameters()
    test_table_close_exploration_is_symmetric_ratio_safe_and_inference_free()
    test_furnace_close_exploration_is_permutation_symmetric_and_learned()
    test_diamond_band_nojump_prior_is_public_local_repeatable_and_sample_only()
    test_coal_descent_prior_is_public_bounded_shared_and_sample_only()
    test_coal_visible_center_prior_is_public_routed_and_sample_only()
    test_coal_center_closed_loop_repair_and_telemetry_are_mask_exact()
    test_iron_visible_center_is_public_bounded_repeatable_and_shared()
    test_coal_visible_approach_is_depth_gated_and_sample_only()
    test_coal_approach_closed_loop_repair_is_routed_bounded_and_repeatable()
    test_iron_low_band_bridge_is_public_bounded_shared_and_sample_only()
    test_iron5_diversity_turn_is_public_bounded_migrated_and_sample_only()
    test_furnace_return_excavation_is_public_bounded_and_sample_only()
    test_stage32_table_return_is_fully_sampled_public_policy_behavior()
    test_stage24_furnace_horizontal_route_is_public_local_and_sample_only()
    test_diamond_band_motion_prior_is_public_head_local_and_sample_only()
    test_diamond_stage30_search_prior_covers_descent_with_public_pitch()
    test_stage30_high_descent_is_public_phased_shared_and_sample_only()
    test_low_diamond_band_pitch_bridge_is_public_head_local_and_sample_only()
    test_stage24_public_clearance_phase_requires_real_breaks_and_roundtrips()
    test_stage24_public_pillar_fallback_is_sampled_narrow_and_conserved()
    test_public_staircase_phase_requires_completed_dig_and_roundtrips()
    test_learned_partial_search_progress_adapter_migrates_and_isolates()
    test_partial_stall_exploration_is_symmetric_and_inference_free()
    test_public_strip_step_up_is_stall_gated_bounded_and_roundtrips()
    test_public_strip_band_descent_is_inventory_stall_gated_and_bounded()
    test_legacy_forward_attack_motion_prior_adds_zero_yaw_exactly()
    test_diamond11_search_turns_symmetrically_and_suppresses_gui_actions()
    test_diamond11_strip_turn_prior_is_public_bounded_and_sample_only()
    test_diamond_visible_center_prior_is_public_routed_and_sample_only()
    test_table_disengage_prior_is_public_routed_bounded_and_sample_only()
    test_stage24_ordinary_table_gui_is_not_emergency_dismantle()
    test_stage24_recraft_table_close_is_public_joint_and_sample_only()
    test_stage24_recraft_table_recovery_survives_gui_close()
    test_warm_checkpoint_path_accepts_basename_and_qualified_paths()
    test_furnace_axis_prior_is_public_local_and_preserves_late_options()
    test_stage24_public_dig_continuity_is_joint_bounded_and_sample_only()
    test_furnace_close_continuity_is_public_joint_and_sample_only()
    test_furnace_exit_phase_uses_only_public_history_and_is_bounded()
    test_furnace_fuel_prior_is_public_bounded_and_sample_only()
    test_diamond11_reuses_only_public_search_and_table_close_conditions()
    test_public_contact_checkpoint_roundtrip_matches_shared_policy_forward()
    test_public_contact_deferred_sync_telemetry_uses_one_device_mask()
    test_public_required_tool_held_predicate_covers_all_mining_tools()
    test_option_diagnostic_ids_follow_shuffled_sample_rows()
    test_initial_curriculum_sampling_uses_t0_and_only_available_frontiers()
    test_curriculum_pin_rehearses_verified_stage_without_changing_t0()
    test_first_forward_uses_public_reset_stage_without_action_prefix()
    test_initial_and_later_frontier_resets_restore_identical_public_history()
    test_first_forward_preserves_ambiguous_captured_temporal_stage()
    test_trainer_capture_path_rejects_consumed_frontier_material()
    test_cold_furnace_open_admission_is_adjacent_exact_and_fail_closed()
    test_capture_only_action_trace_is_exact_and_does_not_mutate_rows()
    test_capture_only_resets_always_route_to_true_t0_without_action_change()
    test_frontier_reset_restores_public_elapsed_time_while_t0_stays_zero()
    test_frontier_reset_restores_exact_public_frame_stack_proof()
    test_cold_furnace_open_reservoir_loader_requires_independent_proofs()
    test_stage22_capture_requires_exact_serialized_furnace_fuel()
    test_pre_v3_stage22_bundle_is_preserved_but_quarantined()
    test_strict_cold_stage22_loader_requires_exact_full_action_trace()
    test_furnace_return_height_reservoir_is_public_durable_and_stage_safe()
    test_iron_heldout_anchor_order_is_distinct_and_restores_exact_history()
    test_stage22_heldout_anchors_require_adjacent_close_and_distinct_proof()
    test_iron_heldout_eval_has_fail_closed_frontier_write_barrier()
    test_iron_heldout_completion_counts_only_live_exact_ore1_crossing()
    test_iron_transition_resume_evidence_is_exact_checkpoint_bound()
    test_progressive_iron_reservoir_is_monotonic_durable_and_stage_safe()
    test_progressive_diamond_reservoir_is_monotonic_durable_and_stage_safe()
    test_progressive_diamond_height_reservoir_is_public_and_durable()
    test_height_frontier_rehearsal_recycle_is_bounded_and_option_local()
    test_diamond_search_reservoir_is_monotonic_public_and_durable()
    test_strict_diamond_search_variants_are_sampled_hashed_and_deduplicated()
    test_stage30_search_reservoir_is_public_bounded_and_durable()
    test_stage30_history_reservoir_is_public_bounded_and_reproducible()
    test_stage30_public_turn_is_capped_replay_safe_and_shared()
    test_stage30_public_stall_turn_is_bounded_and_replay_safe()
    test_stage30_entry_heading_is_sampled_bounded_and_shared()
    test_stage30_low_band_requires_public_head_foot_and_advance()
    test_stage30_cardinal_alignment_is_public_bounded_and_shared()
    test_stage21_retry_horizon_is_fixed_public_and_training_only()
    test_stage23_material_retry_horizon_is_fixed_public_and_training_only()
    test_stage30_curriculum_horizon_is_public_t0_invariant_and_sample_safe()
    test_stage32_local_table_dispatch_survives_sampled_placement()
    test_stage35_closed_frontier_requires_live_sampled_proof()
    test_diamond_material_frontier_requires_sampled_increment_proof()
    test_stage24_portable_table_retention_is_public_and_sample_safe()
    test_option22_symmetric_logit_bound_restores_actual_sampler_support()
    test_stage22_outcome_objective_is_clipped_sign_correct_and_isolated()
    test_stage22_sparse_temporal_credit_is_exact_balanced_and_action_free()
    test_outcome_dataset_split_excludes_geometry_holdout_and_roundtrips_rows()
    print("policy option adapters PASS")


if __name__ == "__main__":
    main()
