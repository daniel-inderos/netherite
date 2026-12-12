#!/usr/bin/env python3
"""Focused invariants for the status-only learned diamond reward."""
import torch

from reward_diamond import (CURRICULUM_NAMES, DiamondReward, DiamondRewardSpec,
                            IX_LOG, IX_PLANK, IX_STICK, IX_TABLE, IX_WPICK,
                            IX_SPICK,
                            IX_HELD, IX_CONTAINER, IX_COBBLE, IX_COAL,
                            IX_TORCH, IX_FURN,
                            IX_IRONORE, IX_INGOT, IX_IPICK, IX_DIAMOND,
                            IX_DPICK, IX_DSHOVEL, IX_DAXE, IX_DHOE, IX_DSWORD,
                            all_tools, curriculum_stage_of_best,
                            curriculum_stage_of_best_numpy,
                            curriculum_stage_at_observation_numpy,
                            advance_curriculum_stage_numpy, diamond_units,
                            diamond_units_numpy, frontier_retains_material_numpy,
                            option_stage_features, stage_of_best,
                            ALLOWED_CRAFT_BY_STAGE, REQUIRED_CRAFT_BY_STAGE)


def blank(n=1):
    status = torch.zeros((n, 23), dtype=torch.int32)
    cam = torch.zeros((n, 36, 64), dtype=torch.int16)
    acts = torch.zeros((n, 12), dtype=torch.int64)
    pose = torch.zeros((n, 5), dtype=torch.float32)
    scal = torch.zeros((n, 6), dtype=torch.float32)
    done = torch.zeros(n, dtype=torch.uint8)
    depth = torch.zeros((n, 36, 64), dtype=torch.uint8)
    return status, cam, depth, acts, pose, scal, done


def test_depth_reset_sentinel():
    spec = DiamondRewardSpec(time_cost=0.0, hold_tool=0.0,
                             diamond_depth_coef=1.0)
    rew = DiamondReward(1, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank()
    # A valid stage-8 frontier: iron pick held, no diamond pick yet.
    status[0, 16] = 1
    status[0, 10] = 257
    rew.reset(torch.tensor([0]), status.clone())
    pose[0, 1] = 12.0
    first = rew.step(status, cam, depth, acts, pose, scal, done)
    assert float(first[0]) == 0.0, first
    pose[0, 1] = 11.0
    second = rew.step(status, cam, depth, acts, pose, scal, done)
    assert float(second[0]) == 1.0, second


def test_coal_search_frontier_rewards_new_depth_after_first_observation():
    spec = DiamondRewardSpec(
        time_cost=0.0, hold_tool=0.0, visible_attack=0.0,
        visible_center=0.0, visible_approach=0.0, digprog_coef=0.0,
        descend_coef=1.0, diamond_depth_coef=0.0)
    rew = DiamondReward(1, torch.device("cpu"), spec)
    history, cam, depth, acts, pose, scal, done = blank()
    history[0, 6] = 1  # stone pick milestone in public history
    history[0, 10] = 274
    rew.reset(torch.tensor([0]), history.clone())
    fine = torch.tensor([16], dtype=torch.int64)

    pose[0, 1] = 33.0
    first = rew.step(
        history, cam, depth, acts, pose, scal, done, fine)
    assert float(first[0]) == 0.0, first

    pose[0, 1] = 32.0
    second = rew.step(
        history, cam, depth, acts, pose, scal, done, fine)
    assert float(second[0]) == 1.0, second


def test_frontier_is_not_terminal():
    status = torch.zeros((1, 23), dtype=torch.int32)
    status[0, IX_DIAMOND] = 8
    status[0, IX_DPICK] = 1
    units = diamond_units(status)
    assert int(units[0]) == 11
    assert int(stage_of_best(status, units)[0]) == 10
    assert not bool(all_tools(status)[0])
    status[0, IX_DSHOVEL] = 1
    status[0, IX_DAXE] = 1
    status[0, IX_DHOE] = 1
    status[0, IX_DSWORD] = 1
    assert bool(all_tools(status)[0])


def test_first_frontier_is_policy_log():
    status = torch.zeros((1, 23), dtype=torch.int32)
    assert int(stage_of_best(status)[0]) == 0
    status[0, 0] = 1
    assert int(stage_of_best(status)[0]) == 1


def test_fine_curriculum_keeps_macro_stage_ten():
    import numpy as np
    best = np.zeros((1, 23), dtype=np.int32)
    units = np.zeros(1, dtype=np.int32)
    best[0, 0] = 3
    assert int(curriculum_stage_of_best_numpy(best, units)[0]) == 1
    best[0, 0] = 7
    assert int(curriculum_stage_of_best_numpy(best, units)[0]) == 1
    best[0, 0] = 10
    assert int(curriculum_stage_of_best_numpy(best, units)[0]) == 2
    best[0, 1] = 4
    assert int(curriculum_stage_of_best_numpy(best, units)[0]) == 3
    best[0, 1] = 20
    assert int(curriculum_stage_of_best_numpy(best, units)[0]) == 3
    best[0, 1] = 40
    assert int(curriculum_stage_of_best_numpy(best, units)[0]) == 4
    best[0, 2] = 16
    assert int(curriculum_stage_of_best_numpy(best, units)[0]) == 5
    best[0, 4] = 6
    assert int(curriculum_stage_of_best_numpy(best, units)[0]) == 6
    best[0, 11] = 1
    assert int(curriculum_stage_of_best_numpy(best, units)[0]) == 7

    status = torch.zeros((1, 23), dtype=torch.int32)
    status[0, IX_DPICK] = 1
    status[0, IX_DIAMOND] = 8
    assert int(stage_of_best(status, diamond_units(status))[0]) == 10
    assert not bool(all_tools(status)[0])


def test_tool_contact_requires_attack():
    spec = DiamondRewardSpec(
        time_cost=0.0, hold_tool=1.0, visible_attack=0.0,
        visible_center=0.0, visible_approach=0.0, digprog_coef=0.0,
        descend_coef=0.0, diamond_depth_coef=0.0)
    rew = DiamondReward(1, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank()
    status[0, 5] = 1
    status[0, 10] = 270
    cam[0, 18, 32] = 2
    rew.reset(torch.tensor([0]), status.clone())
    fine = torch.tensor([11], dtype=torch.int64)
    passive = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    assert float(passive[0]) == 0.0, passive
    acts[0, 4] = 1
    static_contact = rew.step(
        status, cam, depth, acts, pose, scal, done, fine)
    assert float(static_contact[0]) == 0.0, static_contact
    status[0, 12] = 1
    contact = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    assert float(contact[0]) == 1.0, contact


def test_tool_selection_is_explicit_and_one_time_per_option():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_tool_select=3.0, hold_tool=0.0,
        visible_attack=0.0, visible_center=0.0, visible_approach=0.0,
        digprog_coef=0.0, descend_coef=0.0, diamond_depth_coef=0.0)
    rew = DiamondReward(1, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank()
    status[0, 6] = 1
    status[0, 10] = 274
    fine = torch.tensor([16], dtype=torch.int64)
    rew.reset(torch.tensor([0]), status.clone())

    passive = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    assert float(passive[0]) == 0.0, passive
    rew.reset(torch.tensor([0]), status.clone())
    acts[0, 8] = 1
    selected = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    assert float(selected[0]) == 3.0, selected
    repeated = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    assert float(repeated[0]) == 0.0, repeated


def test_iron_search_options_select_stone_pick_before_iron_pick_exists():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_tool_select=3.0,
        wrong_tool_select_penalty=0.25, wrong_tool_select_clamp=2,
        hold_tool=0.0, visible_attack=0.0, visible_center=0.0,
        visible_approach=0.0, digprog_coef=0.0, descend_coef=0.0,
        diamond_depth_coef=0.0)
    status, cam, depth, acts, pose, scal, done = blank(3)
    # Both natural-iron options precede the iron-pick craft. Selecting the
    # public stone pick must be rewarded; an impossible future iron pick or
    # another item must not satisfy the option contract.
    status[:, IX_HELD] = torch.tensor([274, 257, 17], dtype=torch.int32)
    acts[:, 8] = 1
    stages = torch.tensor([22, 23, 22], dtype=torch.int64)
    rew = DiamondReward(3, torch.device("cpu"), spec)
    rew.reset(torch.arange(3))
    out = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert out.tolist() == [3.0, -0.25, -0.25], out


def test_stage22_novelty_only_disables_targets_but_keeps_public_progress():
    spec = DiamondRewardSpec(
        time_cost=0.0, iron_search_novelty_only=1.0,
        w_tool_select=3.0, wrong_tool_select_penalty=0.5,
        visible_attack=1.0, visible_center=1.0, visible_approach=4.0,
        digprog_coef=1.0, hold_tool=1.0, descend_coef=0.0,
        diamond_depth_coef=0.0, wrong_craft_penalty=0.0,
        wrong_attack_penalty=0.0, iron_centering_progress_coef=4.0,
        iron_center_streak_coef=1.0, iron_search_progress_coef=0.0,
        iron_tunnel_cobble_per=0.0)
    rew = DiamondReward(2, torch.device("cpu"), spec)
    history, cam, depth, acts, pose, scal, done = blank(2)
    status = history.clone()
    status[:, IX_HELD] = 274
    status[:, 12] = 1  # positive public dig progress
    cam[:, 18, 32] = 15
    depth[:, 18, 32] = 64
    acts[:, 4] = 1
    acts[:, 8] = 1
    stages = torch.tensor([22, 23], dtype=torch.int64)
    rew.reset(torch.arange(2), history)
    paid = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert float(paid[0]) == 0.0, paid
    assert float(paid[1]) > 0.0, paid
    assert float(rew.last_iron_centering_pay[0]) == 0.0
    assert int(rew.selection_paid_stage[0]) == -1

    # Public pose/cobblestone progress remains available and is independent
    # of both semantic visibility and the authoritative sampled action row.
    progress_spec = DiamondRewardSpec(
        time_cost=0.0, iron_search_novelty_only=1.0,
        w_tool_select=0.0, wrong_craft_penalty=0.0,
        wrong_tool_select_penalty=0.0, wrong_attack_penalty=0.0,
        visible_attack=0.0, visible_center=0.0, visible_approach=0.0,
        digprog_coef=0.0, hold_tool=0.0, descend_coef=0.0,
        diamond_depth_coef=0.0, iron_centering_progress_coef=0.0,
        iron_center_streak_coef=0.0, iron_search_progress_coef=0.5,
        iron_search_progress_clamp=2.0, iron_tunnel_cobble_per=0.25,
        iron_tunnel_cobble_clamp=8)
    rew = DiamondReward(2, torch.device("cpu"), progress_spec)
    status, cam, depth, acts, pose, scal, done = blank(2)
    status[:, IX_HELD] = 274
    status[:, IX_COBBLE] = 10
    cam[0, 18, 32] = 15
    acts[1] = torch.tensor([2, 2, 2, 1, 1, 1, 12, 3, 8, 1, 36, 8])
    stages = torch.full((2,), 22, dtype=torch.int64)
    rew.reset(torch.arange(2), status.clone())
    baseline = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert baseline.tolist() == [0.0, 0.0], baseline
    status[:, IX_COBBLE] += 1
    pose[:, 0] += 1.0
    paid = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert paid.tolist() == [0.5, 0.5], paid

    # Every action category is irrelevant when the ordinary post-step public
    # observation is held fixed. Permutation cannot change reward, and reward
    # evaluation may update only its private high-water state, never caller
    # observation/action tensors (or an environment/world object, which is
    # deliberately absent from the interface).
    import inspect
    params = inspect.signature(DiamondReward.step).parameters
    assert not ({"world", "geometry", "target", "target_coordinates"}
                & set(params))
    rew_a = DiamondReward(4, torch.device("cpu"), progress_spec)
    rew_b = DiamondReward(4, torch.device("cpu"), progress_spec)
    status, cam, depth, acts, pose, scal, done = blank(4)
    status[:, IX_HELD] = 274
    status[:, IX_COBBLE] = 10
    stages = torch.full((4,), 22, dtype=torch.int64)
    rew_a.reset(torch.arange(4), status.clone())
    rew_b.reset(torch.arange(4), status.clone())
    rew_a.step(status, cam, depth, acts, pose, scal, done, stages)
    rew_b.step(status, cam, depth, acts, pose, scal, done, stages)
    status[:, IX_COBBLE] += 1
    pose[:, 0] += 1.0
    acts[:] = torch.tensor([
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 2, 1, 1, 1, 1, 6, 1, 3, 1, 7, 8],
        [2, 1, 2, 0, 1, 0, 12, 2, 9, 0, 36, 0],
        [2, 2, 2, 1, 0, 1, 3, 3, 5, 1, 21, 4],
    ])
    permuted = acts[torch.tensor([2, 0, 3, 1])].clone()
    before = tuple(x.clone() for x in
                   (status, cam, depth, acts, pose, scal, done, stages))
    out_a = rew_a.step(status, cam, depth, acts, pose, scal, done, stages)
    out_b = rew_b.step(
        status, cam, depth, permuted, pose, scal, done, stages)
    assert torch.equal(out_a, out_b), (out_a, out_b)
    for actual, expected in zip(
            (status, cam, depth, acts, pose, scal, done, stages), before):
        assert torch.equal(actual, expected)


def test_stage22_public_semantic_credit_is_action_symmetric_and_side_effect_free():
    spec = DiamondRewardSpec(
        time_cost=0.0, iron_search_public_semantic_only=1.0,
        w_tool_select=9.0, wrong_tool_select_penalty=9.0,
        wrong_craft_penalty=9.0, wrong_attack_penalty=9.0,
        visible_attack=9.0, visible_center=9.0, visible_approach=4.0,
        digprog_coef=9.0, hold_tool=9.0, descend_coef=0.0,
        diamond_depth_coef=0.0, iron_centering_progress_coef=2.0,
        iron_centering_progress_clamp=2.0, iron_center_streak_coef=0.25,
        iron_center_streak_clamp=2.0, iron_search_progress_coef=0.0,
        iron_tunnel_cobble_per=0.0)
    rew_a = DiamondReward(4, torch.device("cpu"), spec)
    rew_b = DiamondReward(4, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank(4)
    status[:, IX_HELD] = 274
    stages = torch.full((4,), 22, dtype=torch.int64)
    # Two ordinary public semantic observations and two wrong-class controls.
    cam[0, 18, 8] = 15
    cam[1, 18, 8] = 15
    cam[2:, 18, 8] = 16
    depth[:, 18, 8] = 200
    rew_a.reset(torch.arange(4), status.clone())
    rew_b.reset(torch.arange(4), status.clone())
    first_a = rew_a.step(
        status, cam, depth, acts, pose, scal, done, stages)
    first_b = rew_b.step(
        status, cam, depth, acts.flip(0), pose, scal, done, stages)
    assert torch.equal(first_a, first_b)
    assert float(first_a[0]) > 0.0 and float(first_a[1]) > 0.0
    assert first_a[2:].tolist() == [0.0, 0.0], first_a

    # Move the public iron pixel closer and reduce its public depth. Every
    # action category differs between the two reward instances, including
    # attack, craft, and hotbar selection, but reward must remain identical.
    cam.zero_()
    cam[0, 18, 24] = 15
    cam[1, 18, 24] = 15
    cam[2:, 18, 24] = 16
    depth[:, 18, 24] = 100
    status[:, 12] = 100  # public dig-progress ABI column
    acts[:] = torch.tensor([
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 2, 1, 1, 1, 1, 6, 1, 3, 1, 7, 8],
        [2, 1, 2, 0, 1, 0, 12, 2, 9, 0, 36, 0],
        [2, 2, 2, 1, 0, 1, 3, 3, 5, 1, 21, 4],
    ])
    before = tuple(x.clone() for x in
                   (status, cam, depth, acts, pose, scal, done, stages))
    paid_a = rew_a.step(
        status, cam, depth, acts, pose, scal, done, stages)
    paid_b = rew_b.step(
        status, cam, depth, acts.flip(0), pose, scal, done, stages)
    assert torch.equal(paid_a, paid_b), (paid_a, paid_b)
    assert float(paid_a[0]) > 0.0 and float(paid_a[1]) > 0.0
    assert paid_a[2:].tolist() == [0.0, 0.0], paid_a
    assert rew_a.wrong_craft_count.tolist() == [0, 0, 0, 0]
    assert rew_a.wrong_tool_select_count.tolist() == [0, 0, 0, 0]
    for actual, expected in zip(
            (status, cam, depth, acts, pose, scal, done, stages), before):
        assert torch.equal(actual, expected)


def test_deeper_mining_selection_follows_public_tool_craft_order():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_tool_select=3.0,
        wrong_tool_select_penalty=0.25, wrong_tool_select_clamp=2,
        hold_tool=0.0, visible_attack=0.0, visible_center=0.0,
        visible_approach=0.0, digprog_coef=0.0, descend_coef=0.0,
        diamond_depth_coef=0.0)
    status, cam, depth, acts, pose, scal, done = blank(7)
    # Stage 29 crafts/selects the iron pick; stages 30/31 still mine with it.
    # Only after stage 34 crafts the diamond pick do stages 34/35 select it.
    status[:, IX_HELD] = torch.tensor(
        [274, 274, 257, 257, 257, 278, 278], dtype=torch.int32)
    acts[:, 8] = 1
    stages = torch.tensor([22, 23, 29, 30, 31, 34, 35])
    rew = DiamondReward(7, torch.device("cpu"), spec)
    rew.reset(torch.arange(7))
    out = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert out.tolist() == [3.0] * 7, out


def test_wrong_craft_penalty_correct_none_wrong_and_bounded():
    spec = DiamondRewardSpec(
        time_cost=0.0, wrong_craft_penalty=0.5, wrong_craft_clamp=2,
        w_tool_select=0.0, hold_tool=0.0, visible_attack=0.0,
        visible_center=0.0, visible_approach=0.0, digprog_coef=0.0,
        descend_coef=0.0, diamond_depth_coef=0.0)
    rew = DiamondReward(3, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank(3)
    fine = torch.tensor([15, 17, 17], dtype=torch.int64)
    acts[:, 6] = torch.tensor([0, REQUIRED_CRAFT_BY_STAGE[17], 5])
    rew.reset(torch.tensor([0, 1, 2]))

    # No-craft during mining and the required torch recipe are unpenalized.
    # A different nonzero recipe is charged once on this decision.
    first = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    assert first.tolist() == [0.0, 0.0, -0.5], first

    # The charge is bounded independently for each public option.
    second = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    third = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    assert second.tolist() == [0.0, 0.0, -0.5], second
    assert third.tolist() == [0.0, 0.0, 0.0], third

    # Torch is wrong before stage 17 and becomes correct only at stage 17.
    rew_one = DiamondReward(1, torch.device("cpu"), spec)
    one = blank()
    status1, cam1, depth1, acts1, pose1, scal1, done1 = one
    acts1[0, 6] = REQUIRED_CRAFT_BY_STAGE[17]
    rew_one.reset(torch.tensor([0]))
    before = rew_one.step(
        status1, cam1, depth1, acts1, pose1, scal1, done1,
        torch.tensor([16], dtype=torch.int64))
    at_torch = rew_one.step(
        status1, cam1, depth1, acts1, pose1, scal1, done1,
        torch.tensor([17], dtype=torch.int64))
    assert before.tolist() == [-0.5], before
    assert at_torch.tolist() == [0.0], at_torch


def test_prerequisite_planks_are_legal_but_torch_is_not():
    spec = DiamondRewardSpec(
        time_cost=0.0, wrong_craft_penalty=0.5, wrong_craft_clamp=20,
        visible_attack=0.0, visible_center=0.0, visible_approach=0.0,
        digprog_coef=0.0, descend_coef=0.0, diamond_depth_coef=0.0,
        hold_tool=0.0)
    status, cam, depth, acts, pose, scal, done = blank(4)
    rew = DiamondReward(4, torch.device("cpu"), spec)
    rew.reset(torch.arange(4))
    # Sticks, tables, and table-opening options may convert retained logs to
    # planks first. No-craft remains legal. An early torch is always wrong.
    fine = torch.tensor([4, 5, 6, 6], dtype=torch.int64)
    acts[:, 6] = torch.tensor([1, 1, 0, REQUIRED_CRAFT_BY_STAGE[17]])
    out = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    assert ALLOWED_CRAFT_BY_STAGE[4] == (1, 2)
    assert ALLOWED_CRAFT_BY_STAGE[5] == (1, 3)
    assert ALLOWED_CRAFT_BY_STAGE[6] == (1,)
    assert out[:3].tolist() == [0.0, 0.0, 0.0], out
    assert float(out[3]) == -0.5, out


def test_wrong_tool_selection_penalty_correct_none_wrong_and_bounded():
    spec = DiamondRewardSpec(
        time_cost=0.0, wrong_craft_penalty=0.0,
        wrong_tool_select_penalty=0.25, wrong_tool_select_clamp=2,
        w_tool_select=0.0, hold_tool=0.0, visible_attack=0.0,
        visible_center=0.0, visible_approach=0.0, digprog_coef=0.0,
        descend_coef=0.0, diamond_depth_coef=0.0)
    rew = DiamondReward(3, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank(3)
    fine = torch.tensor([9, 9, 9], dtype=torch.int64)
    status[:, 10] = torch.tensor([270, 270, 17], dtype=torch.int32)
    acts[:, 8] = torch.tensor([0, 1, 1], dtype=torch.int64)
    rew.reset(torch.tensor([0, 1, 2]))

    # No selection and a selection that leaves the required tool held are
    # unpenalized. Selecting a slot that leaves another item held is charged.
    first = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    second = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    third = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    assert first.tolist() == [0.0, 0.0, -0.25], first
    assert second.tolist() == [0.0, 0.0, -0.25], second
    assert third.tolist() == [0.0, 0.0, 0.0], third

    # The same hotbar choice is not shaped outside a tool-selection option.
    rew.reset(torch.tensor([0, 1, 2]))
    outside = rew.step(
        status, cam, depth, acts, pose, scal, done,
        torch.tensor([7, 7, 7], dtype=torch.int64))
    assert outside.tolist() == [0.0, 0.0, 0.0], outside


def test_wrong_attack_penalty_is_scoped_bounded_and_resets_on_transition():
    spec = DiamondRewardSpec(
        time_cost=0.0, wrong_craft_penalty=0.0,
        wrong_tool_select_penalty=0.0, wrong_attack_penalty=0.5,
        wrong_attack_clamp=2, w_tool_select=0.0, hold_tool=0.0,
        visible_attack=0.0, visible_center=0.0, visible_approach=0.0,
        digprog_coef=0.0, descend_coef=0.0, diamond_depth_coef=0.0)
    rew = DiamondReward(3, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank(3)
    fine = torch.tensor([18, 18, 15], dtype=torch.int64)
    acts[:, 4] = torch.tensor([0, 1, 1], dtype=torch.int64)
    rew.reset(torch.arange(3))

    # No attack is free. Attack is charged while returning to the table, but
    # remains legal and unpenalized during the coal-mining option.
    first = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    second = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    repeated = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    assert first.tolist() == [0.0, -0.5, 0.0], first
    assert second.tolist() == [0.0, -0.5, 0.0], second
    assert repeated.tolist() == [0.0, 0.0, 0.0], repeated

    # Stage 20 is charged only now that its own destructive-attack failure has
    # been measured. Returning to stage 18 starts a fresh bounded lesson;
    # merely repeating the stage does not reset it.
    outside_later = rew.step(
        status, cam, depth, acts, pose, scal, done,
        torch.tensor([18, 20, 15], dtype=torch.int64))
    furnace_close = rew.step(
        status, cam, depth, acts, pose, scal, done,
        torch.tensor([18, 21, 15], dtype=torch.int64))
    returned = rew.step(
        status, cam, depth, acts, pose, scal, done,
        torch.tensor([18, 18, 15], dtype=torch.int64))
    repeated_return = rew.step(
        status, cam, depth, acts, pose, scal, done,
        torch.tensor([18, 18, 15], dtype=torch.int64))
    exhausted_return = rew.step(
        status, cam, depth, acts, pose, scal, done,
        torch.tensor([18, 18, 15], dtype=torch.int64))
    assert outside_later.tolist() == [0.0, -0.5, 0.0], outside_later
    assert furnace_close.tolist() == [0.0, -0.5, 0.0], furnace_close
    assert returned.tolist() == [0.0, -0.5, 0.0], returned
    assert repeated_return.tolist() == [0.0, -0.5, 0.0], repeated_return
    assert exhausted_return.tolist() == [0.0, 0.0, 0.0], exhausted_return

    # Stone-pick crafting exhibited the same measured table-destruction
    # failure while learning its required GUI closure.
    stone_close = rew.step(
        status, cam, depth, acts, pose, scal, done,
        torch.tensor([18, 14, 15], dtype=torch.int64))
    assert stone_close.tolist() == [0.0, -0.5, 0.0], stone_close


def test_furnace_placement_reward_requires_public_transition_and_is_once():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_furnace_first=0.0, w_furnace_place=5.0,
        w_furnace_open=0.0, w_container_close=0.0,
        wrong_craft_penalty=0.0, wrong_tool_select_penalty=0.0,
        wrong_attack_penalty=0.0, w_tool_select=0.0, hold_tool=0.0,
        visible_attack=0.0, visible_center=0.0, visible_approach=0.0,
        digprog_coef=0.0, descend_coef=0.0, diamond_depth_coef=0.0)
    status, cam, depth, acts, pose, scal, done = blank(3)
    history = status.clone()
    history[:, IX_FURN] = 1
    stages = torch.tensor([20, 20, 19], dtype=torch.int64)
    cam[0, 18, 32] = 61
    cam[1, 18, 32] = 61
    cam[2, 18, 32] = 61
    acts[0, 5] = 1
    acts[2, 5] = 1
    rew = DiamondReward(3, torch.device("cpu"), spec)
    rew.reset(torch.arange(3), history)

    # Only use + public furnace-inventory decrease + visible placed furnace
    # in the measured placement option certifies the transition.
    first = rew.step(
        status, cam, depth, acts, pose, scal, done, stages)
    assert first.tolist() == [5.0, 0.0, 0.0], first
    repeated = rew.step(
        status, cam, depth, acts, pose, scal, done, stages)
    assert repeated.tolist() == [0.0, 0.0, 0.0], repeated

    no_camera = cam.clone()
    no_camera.zero_()
    rew.reset(torch.tensor([0]), history[0:1])
    missing_public_block = rew.step(
        status, no_camera, depth, acts, pose, scal, done, stages)
    assert float(missing_public_block[0]) == 0.0, missing_public_block


def test_furnace_selection_requires_public_held_transition_and_is_once():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_furnace_first=0.0, w_furnace_select=3.0,
        w_furnace_place=0.0, w_furnace_open=0.0,
        w_container_close=0.0, wrong_craft_penalty=0.0,
        wrong_tool_select_penalty=0.0, wrong_attack_penalty=0.0,
        w_tool_select=0.0, hold_tool=0.0, visible_attack=0.0,
        visible_center=0.0, visible_approach=0.0, digprog_coef=0.0,
        descend_coef=0.0, diamond_depth_coef=0.0,
        homing_progress_coef=0.0, disengage_progress_coef=0.0)
    status, cam, depth, acts, pose, scal, done = blank(4)
    history = status.clone()
    history[:, IX_FURN] = 1
    status[:, IX_FURN] = 1
    status[:, IX_CONTAINER] = torch.tensor([0, 0, 0, 1])
    status[:, IX_HELD] = 61
    acts[[0, 2, 3], 8] = 1
    stages = torch.tensor([20, 20, 19, 20], dtype=torch.int64)
    rew = DiamondReward(4, torch.device("cpu"), spec)
    rew.reset(torch.arange(4), history)

    # Only stage-20, closed-container, sampled hotbar -> public-held furnace
    # is the legal selection lesson. No-hotbar, wrong stage, and open table
    # cannot receive it.
    first = rew.step(
        status, cam, depth, acts, pose, scal, done, stages)
    assert first.tolist() == [3.0, 0.0, 0.0, 0.0], first
    repeated = rew.step(
        status, cam, depth, acts, pose, scal, done, stages)
    assert repeated.tolist() == [0.0, 0.0, 0.0, 0.0], repeated


def test_furnace_swap_uses_sampled_slots_and_public_layout_once():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_furnace_first=0.0, w_furnace_swap=4.0,
        w_furnace_select=0.0, w_furnace_place=0.0, w_furnace_open=0.0,
        w_container_close=0.0, wrong_craft_penalty=0.0,
        wrong_tool_select_penalty=0.0, wrong_attack_penalty=0.0,
        w_tool_select=0.0, hold_tool=0.0, visible_attack=0.0,
        visible_center=0.0, visible_approach=0.0, digprog_coef=0.0,
        descend_coef=0.0, diamond_depth_coef=0.0,
        homing_progress_coef=0.0, disengage_progress_coef=0.0)
    status, cam, depth, acts, pose, scal, done = blank(5)
    history = status.clone()
    history[:, IX_FURN] = 1
    status[:, IX_FURN] = 1
    stages = torch.tensor([20, 20, 19, 20, 20], dtype=torch.int64)
    status[4, IX_CONTAINER] = 1
    inventory = torch.zeros((5, 36, 2), dtype=torch.int32)
    # All lanes sample source category 1 (public slot 9), destination 4.
    # Only lanes 0/2/4 publicly show a furnace at that sampled destination.
    acts[:, 10] = 1
    acts[:, 11] = 4
    inventory[[0, 2, 4], 4, 0] = 61
    inventory[[0, 2, 4], 4, 1] = 1
    # Lane 1 has a furnace in a different hotbar slot; the reward must not
    # perform an item-ID search or reinterpret the sampled destination.
    inventory[1, 7, 0] = 61
    inventory[1, 7, 1] = 1
    # Lane 3 did not sample a source action.
    acts[3, 10] = 0

    rew = DiamondReward(5, torch.device("cpu"), spec)
    rew.reset(torch.arange(5), history)
    first = rew.step(status, cam, depth, acts, pose, scal, done, stages,
                     inventory=inventory)
    assert first.tolist() == [4.0, 0.0, 0.0, 0.0, 0.0], first
    repeated = rew.step(status, cam, depth, acts, pose, scal, done, stages,
                        inventory=inventory)
    assert repeated.tolist() == [0.0] * 5, repeated


def test_tool_swap_rewards_only_sampled_destination_and_required_option():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_tool_swap=4.0, w_furnace_swap=0.0,
        w_furnace_select=0.0, w_container_close=0.0,
        wrong_craft_penalty=0.0, wrong_tool_select_penalty=0.0,
        wrong_attack_penalty=0.0, w_tool_select=0.0, hold_tool=0.0,
        visible_attack=0.0, visible_center=0.0, visible_approach=0.0,
        digprog_coef=0.0, descend_coef=0.0, diamond_depth_coef=0.0,
        homing_progress_coef=0.0, disengage_progress_coef=0.0)
    status, cam, depth, acts, pose, scal, done = blank(6)
    stages = torch.tensor([8, 14, 29, 34, 14, 15], dtype=torch.int64)
    inventory = torch.zeros((6, 36, 2), dtype=torch.int32)
    acts[:, 10] = 1                 # sampled non-none source category
    acts[:, 11] = 4                 # sampled destination hotbar slot
    inventory[0, 4] = torch.tensor([270, 1])
    inventory[1, 4] = torch.tensor([274, 1])
    inventory[2, 4] = torch.tensor([257, 1])
    inventory[3, 4] = torch.tensor([278, 1])
    inventory[4, 7] = torch.tensor([274, 1])  # right item, wrong destination
    inventory[5, 4] = torch.tensor([274, 1])  # right item, wrong option
    rew = DiamondReward(6, torch.device("cpu"), spec)
    rew.reset(torch.arange(6))
    first = rew.step(status, cam, depth, acts, pose, scal, done, stages,
                     inventory=inventory)
    assert first.tolist() == [4.0, 4.0, 4.0, 4.0, 0.0, 0.0], first
    repeated = rew.step(status, cam, depth, acts, pose, scal, done, stages,
                        inventory=inventory)
    assert repeated.tolist() == [0.0] * 6, repeated

    rew.reset(torch.tensor([1]))
    acts[1, 10] = 0                 # no sampled source swap
    missing_action = rew.step(
        status, cam, depth, acts, pose, scal, done, stages,
        inventory=inventory)
    assert float(missing_action[1]) == 0.0, missing_action


def test_default_noop_penalties_are_dense_and_bounded():
    spec = DiamondRewardSpec()
    # Cover enough of a 1,200-decision local option for PPO to keep seeing
    # the signal, while preserving the previous total maximum cost of ten.
    assert spec.wrong_craft_clamp == 50
    assert spec.wrong_tool_select_clamp == 500
    assert spec.wrong_attack_clamp == 50
    assert abs(spec.wrong_craft_penalty * spec.wrong_craft_clamp - 10.0) < 1e-9
    assert abs(spec.wrong_tool_select_penalty
               * spec.wrong_tool_select_clamp - 10.0) < 1e-9
    assert abs(spec.wrong_attack_penalty
               * spec.wrong_attack_clamp - 10.0) < 1e-9


def test_container_closure_is_transition_only_and_one_time():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_container_close=5.0, w_tool_select=0.0,
        hold_tool=0.0, visible_attack=0.0, visible_center=0.0,
        visible_approach=0.0, digprog_coef=0.0, descend_coef=0.0,
        diamond_depth_coef=0.0)
    rew = DiamondReward(5, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank(5)
    history = status.clone()
    history[:, 11] = torch.tensor([1, 1, 2, 1, 1], dtype=torch.int32)
    fine = torch.tensor([14, 20, 21, 35, 21], dtype=torch.int64)
    rew.reset(torch.arange(5), history)

    # Policy-earned movement first changes the public container from open to
    # closed. Stage 21 pays only for the adjacent public furnace 2 -> 0
    # transition; a later table 1 -> 0 cannot supply false PPO credit.
    acts[2, 0] = 1
    status[:, 11] = 0
    closed = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    assert closed.tolist() == [5.0, 5.0, 5.0, 5.0, 0.0], closed
    idle = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    assert idle.tolist() == [0.0] * 5, idle

    # Starting closed without a previous public-open observation cannot pay.
    rew.reset(
        torch.arange(5), torch.zeros((5, 23), dtype=torch.int32))
    no_transition = rew.step(
        status, cam, depth, acts, pose, scal, done, fine)
    assert no_transition.tolist() == [0.0] * 5, no_transition


def test_consumed_progression_history_survives_reset():
    import numpy as np
    history = torch.zeros((1, 23), dtype=torch.int32)
    history[0, 0] = 10
    history[0, 1] = 40
    history[0, 2] = 16
    history[0, 4] = 6
    history[0, 11] = 1
    units = np.zeros(1, dtype=np.int32)
    assert int(curriculum_stage_of_best_numpy(history.numpy(), units)[0]) == 7

    current, cam, depth, acts, pose, scal, done = blank()
    current[0, 2] = 2
    current[0, 11] = 1
    assert int(curriculum_stage_of_best_numpy(current.numpy(), units)[0]) == 0
    rew = DiamondReward(1, torch.device("cpu"),
                        DiamondRewardSpec(time_cost=0.0))
    rew.reset(torch.tensor([0]), history)
    out = rew.step(current, cam, depth, acts, pose, scal, done)
    assert float(out[0]) == 0.0, out
    assert int(rew.best[0, 4]) == 6

    # Raw-diamond and crafted-pick high-water counts need not have coexisted.
    # The separately captured represented-unit high prevents double counting
    # across the consumption boundary and prevents reward from being repaid.
    history[0, IX_DIAMOND] = 8
    history[0, IX_DPICK] = 1
    current.zero_()
    current[0, IX_DPICK] = 1
    rew.reset(torch.tensor([0]), history, torch.tensor([8]))
    out = rew.step(current, cam, depth, acts, pose, scal, done)
    assert float(out[0]) == 0.0, out
    assert int(rew.best_diamond_units[0]) == 8


def test_online_option_stage_numpy_torch_parity_after_consumption():
    """Trainer host control and evaluators encode identical public history."""
    import numpy as np
    history = np.zeros((4, 23), dtype=np.int32)
    # Consumed wood/table state, table open.
    history[0, [0, 1, 2, 4, 11]] = [10, 40, 16, 6, 1]
    # Later crafted tools with their ingredients no longer in inventory.
    history[1] = history[0]
    history[1, [5, 3, 6, 7, 8, 13, 14, 15, 16]] = \
        [1, 11, 1, 2, 1, 1, 6, 6, 1]
    history[1, 11] = 2
    history[2] = history[1]
    history[2, [17, 18]] = [8, 1]
    history[3] = history[2]
    history[3, 18:23] = 1
    units = np.array([0, 0, 11, 11], dtype=np.int32)
    host_stage = curriculum_stage_of_best_numpy(history, units)
    eval_stage = curriculum_stage_of_best(
        torch.as_tensor(history), torch.as_tensor(units))
    assert np.array_equal(host_stage, eval_stage.numpy())
    assert host_stage.tolist() == [7, 29, 36, 41]
    train_encoding = option_stage_features(torch.as_tensor(host_stage))
    eval_encoding = option_stage_features(eval_stage)
    assert torch.equal(train_encoding, eval_encoding)

    # The learned two-pick route is part of the shared public option
    # progression, not a snapshot-slot rule. After the first iron pick, both
    # uninterrupted evaluation and host curriculum control remain on option
    # 29 until a second current pick is publicly observed and the sampled
    # policy has closed the GUI while holding an iron pick.
    pick_history = history[[1]].copy()
    pick_history[0, IX_IPICK] = 1
    pick_current = pick_history.copy()
    pick_current[0, IX_INGOT] = 3
    pick_current[0, IX_CONTAINER] = 1
    units0 = np.zeros(1, dtype=np.int32)
    assert curriculum_stage_at_observation_numpy(
        pick_history, units0, pick_current).tolist() == [29]
    previous_pick = np.array([29], dtype=np.int64)
    assert advance_curriculum_stage_numpy(
        previous_pick, pick_history, units0, pick_current).tolist() == [29]
    pick_current[0, IX_IPICK] = 2
    pick_current[0, IX_INGOT] = 0
    assert advance_curriculum_stage_numpy(
        previous_pick, pick_history, units0, pick_current).tolist() == [29]
    pick_current[0, IX_CONTAINER] = 0
    pick_current[0, IX_HELD] = 257
    assert advance_curriculum_stage_numpy(
        previous_pick, pick_history, units0, pick_current).tolist() == [30]
    assert curriculum_stage_at_observation_numpy(
        pick_history, units0, pick_current).tolist() == [30]
    pick_current[0, IX_IPICK] = 1
    assert advance_curriculum_stage_numpy(
        previous_pick, pick_history, units0, pick_current).tolist() == [29]
    assert curriculum_stage_at_observation_numpy(
        pick_history, units0, pick_current).tolist() == [29]
    assert REQUIRED_CRAFT_BY_STAGE[29] == 8

    # Historical table-open alone cannot satisfy the ordered return-table
    # event.  It advances only when current public status observes the table
    # open after the cobble11 option.  Eleven is intentional: three are spent
    # on the stone pick and eight remain for the later furnace.
    cobble_best = history[[0]].copy()
    cobble_best[0, [5, 3]] = [1, 11]
    current = cobble_best.copy()
    current[0, 11] = 0
    previous = np.array([12], dtype=np.int64)
    assert int(advance_curriculum_stage_numpy(
        previous, cobble_best, np.zeros(1, np.int32), current)[0]) == 12
    current[0, 11] = 1
    assert int(advance_curriculum_stage_numpy(
        previous, cobble_best, np.zeros(1, np.int32), current)[0]) == 13


    # A held-tool option is not complete while a GUI remains open. Training
    # and uninterrupted evaluation both wait for the public closed state.
    current[0, 3] = 8
    current[0, 6] = 1
    current[0, 10] = 274
    previous[0] = 14
    assert int(advance_curriculum_stage_numpy(
        previous, cobble_best, np.zeros(1, np.int32), current)[0]) == 14
    current[0, 11] = 0
    assert int(advance_curriculum_stage_numpy(
        previous, cobble_best, np.zeros(1, np.int32), current)[0]) == 15

    # Navigation frontiers are policy-earned only after closing each GUI.
    furnace_best = history[[1]].copy()
    previous[0] = 21
    current = furnace_best.copy()
    current[0, 11] = 2
    assert int(advance_curriculum_stage_numpy(
        previous, furnace_best, np.zeros(1, np.int32), current)[0]) == 21
    furnace_open = current.copy()
    current[0, 11] = 0
    assert int(advance_curriculum_stage_numpy(
        previous, furnace_best, np.zeros(1, np.int32), current,
        furnace_open)[0]) == 22

    previous[0] = 26
    current[0, 11] = 2
    assert int(advance_curriculum_stage_numpy(
        previous, furnace_best, np.zeros(1, np.int32), current)[0]) == 26
    current[0, 11] = 0
    assert int(advance_curriculum_stage_numpy(
        previous, furnace_best, np.zeros(1, np.int32), current)[0]) == 27

    # A multi-head decision may obtain a resource and open a nearby GUI at
    # once. Mining frontiers wait for a policy-earned public closed state so
    # the next navigation option never starts inside a GUI.
    mining_cases = ((9, 3, 1), (10, 3, 3), (11, 3, 11),
                    (15, 7, 1), (16, 7, 2), (22, 14, 1), (23, 14, 6),
                    (30, 17, 1), (31, 17, 3), (35, 17, 11))
    for before, column, value in mining_cases:
        mining_best = furnace_best.copy()
        mining_best[0, column] = value
        if before >= 30:
            mining_best[0, 16] = 2
        if before >= 35:
            mining_best[0, 18] = 1
        units = diamond_units_numpy(mining_best)
        previous[0] = before
        current = mining_best.copy()
        if before == 15:
            current[0, IX_HELD] = 274
        current[0, 11] = 1
        assert int(advance_curriculum_stage_numpy(
            previous, mining_best, units, current)[0]) == before
        current[0, 11] = 0
        assert int(advance_curriculum_stage_numpy(
            previous, mining_best, units, current)[0]) == before + 1

    # Later crafting is also split from navigation. A historical table-open
    # bit cannot satisfy these ordered events; current public status must.
    for before, after in ((18, 19), (27, 28), (32, 33), (36, 37)):
        previous[0] = before
        current[0, 11] = 0
        assert int(advance_curriculum_stage_numpy(
            previous, furnace_best, np.zeros(1, np.int32), current)[0]) \
            == before
        current[0, 11] = 1
        assert int(advance_curriculum_stage_numpy(
            previous, furnace_best, np.zeros(1, np.int32), current)[0]) \
            == after


def test_policy_captured_temporal_stage_survives_restart_action():
    """Captured public history, rather than slot identity, anchors restarts."""
    import numpy as np
    best = np.zeros((1, 23), dtype=np.int32)
    best[0, 5] = 1
    current = best.copy()
    current[0, 10] = 270
    current[0, 11] = 0
    stage = advance_curriculum_stage_numpy(
        np.array([8], dtype=np.int64), best,
        np.zeros(1, np.int32), current)
    assert stage.tolist() == [9]

    # The first sampled action after restoring the policy-earned snapshot may
    # change hotbar. The already observed held-tool event remains part of the
    # public temporal history, exactly as in an uninterrupted trajectory.
    current[0, 10] = 0
    restarted = advance_curriculum_stage_numpy(
        stage.copy(), best, np.zeros(1, np.int32), current)
    uninterrupted = advance_curriculum_stage_numpy(
        stage.copy(), best, np.zeros(1, np.int32), current)
    assert restarted.tolist() == [9]
    assert np.array_equal(restarted, uninterrupted)


def test_furnace_close_requires_adjacent_public_2_to_0_everywhere():
    """Only one live adjacent furnace-close advances the shared decoder."""
    import ast
    import numpy as np
    from pathlib import Path

    best = np.zeros((1, 23), dtype=np.int32)
    best[0, [IX_LOG, IX_PLANK, IX_STICK, IX_COBBLE, IX_TABLE,
             IX_WPICK, IX_SPICK, IX_COAL, IX_TORCH, IX_FURN]] = \
        [10, 40, 16, 11, 6, 1, 1, 2, 1, 1]
    units = np.zeros(1, dtype=np.int32)
    previous = np.array([21], dtype=np.int64)
    furnace_open = best.copy()
    furnace_open[0, IX_CONTAINER] = 2
    table_open = best.copy()
    table_open[0, IX_CONTAINER] = 1
    closed = best.copy()
    closed[0, IX_CONTAINER] = 0

    # The actual adjacent public transition advances exactly once.
    advanced = advance_curriculum_stage_numpy(
        previous, best, units, closed, furnace_open)
    assert advanced.tolist() == [22]
    assert advance_curriculum_stage_numpy(
        advanced, best, units, closed, furnace_open).tolist() == [22]

    # Open-furnace -> open-table, and the later table -> closed observation,
    # do not turn historical furnace-open into a false closure event.
    assert advance_curriculum_stage_numpy(
        previous, best, units, table_open, furnace_open).tolist() == [21]
    assert advance_curriculum_stage_numpy(
        previous, best, units, closed, table_open).tolist() == [21]

    # Already closed startup/reset has no adjacent observation. Reordered or
    # stale observations likewise cannot manufacture a forward transition.
    assert advance_curriculum_stage_numpy(
        previous, best, units, closed).tolist() == [21]
    assert advance_curriculum_stage_numpy(
        previous, best, units, closed, closed).tolist() == [21]
    assert advance_curriculum_stage_numpy(
        previous, best, units, furnace_open, closed).tolist() == [21]

    # The decoder only returns option state. It cannot mutate sampled action
    # rows, policy logits, or rewards.
    sampled = np.arange(15, dtype=np.int64).reshape(1, 15)
    logits = np.arange(37, dtype=np.float32)
    rewards = np.array([3.25], dtype=np.float32)
    before = (sampled.copy(), logits.copy(), rewards.copy())
    advance_curriculum_stage_numpy(
        previous, best, units, closed, furnace_open)
    assert np.array_equal(sampled, before[0])
    assert np.array_equal(logits, before[1])
    assert np.array_equal(rewards, before[2])

    # Trainer, CPU/Metal evaluator, real-magma evaluator, deterministic
    # replay, and video labeling all call this same decoder with the adjacent
    # prior public status as the fifth positional argument.
    rl = Path(__file__).resolve().parents[1]
    callers = (
        rl / "blaze" / "ppo_chain_cu.py",
        rl / "blaze" / "eval_diamond_batched.py",
        rl / "eval_diamond_rl.py",
        rl / "verify_learned_diamond_replay.py",
        rl / "make_learned_diamond_video.py",
    )
    for path in callers:
        tree = ast.parse(path.read_text())
        calls = [node for node in ast.walk(tree)
                 if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name)
                 and node.func.id in (
                     "advance_curriculum_stage_numpy",
                     "diamond_advance_curriculum_stage_numpy")]
        assert calls, path
        assert all(len(call.args) >= 5 for call in calls), path


def test_shifted_coal_options_preserve_torch_fuel_budget():
    """Coal contact, second coal, and torch remain three ordered options."""
    import numpy as np
    assert len(CURRICULUM_NAMES) == 42
    assert CURRICULUM_NAMES[15:19] == (
        "stone_pick_held", "coal1", "coal2", "torch")
    best = np.zeros((1, 23), dtype=np.int32)
    best[0, [0, 1, 2, 3, 4, 5, 6, 7]] = \
        [10, 40, 16, 11, 6, 1, 1, 1]
    best[0, 11] = 1
    current = best.copy()
    current[0, 11] = 0
    current[0, IX_HELD] = 274

    # A simultaneous sampled torch craft can consume the first coal on the
    # same observation. Historical coal alone must not capture coal1.
    best[0, 8] = 1
    current[0, 7] = 0
    current[0, 8] = 1
    stage = advance_curriculum_stage_numpy(
        np.array([15], np.int64), best, np.zeros(1, np.int32), current)
    assert stage.tolist() == [15]

    # The coal1 frontier retains its one current fuel item.
    current[0, 7] = 1
    stage = advance_curriculum_stage_numpy(
        np.array([15], np.int64), best, np.zeros(1, np.int32), current)
    assert stage.tolist() == [16]

    # One coal followed by an out-of-order torch cannot enter the torch cell.
    current[0, 8] = 1
    stage = advance_curriculum_stage_numpy(
        np.array([16], np.int64), best, np.zeros(1, np.int32), current)
    assert stage.tolist() == [16]

    # Even a historical high of two cannot capture coal2 if a simultaneous
    # craft already consumed one of the two current fuel items.
    best[0, 7] = 2
    current[0, 7] = 1
    stage = advance_curriculum_stage_numpy(
        np.array([16], np.int64), best, np.zeros(1, np.int32), current)
    assert stage.tolist() == [16]

    # The second natural coal is its own closed navigation frontier.
    current[0, 7] = 2
    stage = advance_curriculum_stage_numpy(
        stage, best, np.zeros(1, np.int32), current)
    assert stage.tolist() == [17]

    # Legal torch crafting consumes one coal, leaving one for smelting, while
    # the historical high-water count certifies the two-coal acquisition.
    best[0, 8] = 1
    current[0, 7] = 1
    current[0, 8] = 1
    stage = advance_curriculum_stage_numpy(
        stage, best, np.zeros(1, np.int32), current)
    assert stage.tolist() == [18]
    assert int(current[0, 7]) == 1


def test_every_material_frontier_rejects_same_decision_consumption():
    """Each restorable boundary retains its next option's public budget."""
    import numpy as np

    wood_best = np.zeros((1, 23), dtype=np.int32)
    wood_best[0, 0] = 10
    wood_current = wood_best.copy()
    assert frontier_retains_material_numpy(
        np.array([4]), wood_current, wood_best).tolist() == [True]
    wood_current[0, 0] = 9
    assert frontier_retains_material_numpy(
        np.array([4]), wood_current, wood_best).tolist() == [False]

    # Each case is (captured frontier, legal current inventory, mutations that
    # model a simultaneous craft/smelt consuming one required budget).
    cases = (
        (5, {2: 16}, ((2, 15),)),
        (6, {4: 6}, ((4, 5),)),
        (7, {IX_PLANK: 3, IX_STICK: 2, IX_TABLE: 5, IX_CONTAINER: 1},
         ((IX_PLANK, 2), (IX_STICK, 1), (IX_TABLE, 4),
          (IX_CONTAINER, 0))),
        (8, {IX_WPICK: 1}, ((IX_WPICK, 0),)),
        (9, {IX_WPICK: 1}, ((IX_WPICK, 0),)),
        (10, {5: 1, IX_COBBLE: 1}, ((IX_COBBLE, 0),)),
        (11, {5: 1, IX_COBBLE: 3}, ((IX_COBBLE, 2),)),
        (12, {5: 1, IX_COBBLE: 11}, ((IX_COBBLE, 10),)),
        (13, {IX_WPICK: 1, IX_COBBLE: 11, IX_STICK: 2,
              IX_CONTAINER: 1},
         ((IX_COBBLE, 8), (IX_STICK, 1), (IX_CONTAINER, 0))),
        (14, {6: 1, IX_COBBLE: 8}, ((IX_COBBLE, 7), (6, 0))),
        (15, {6: 1, IX_COBBLE: 8}, ((IX_COBBLE, 7), (6, 0))),
        (16, {6: 1, IX_COBBLE: 8, IX_COAL: 1, IX_HELD: 274},
         ((IX_COAL, 0), (IX_HELD, 270))),
        (17, {6: 1, IX_COBBLE: 8, IX_COAL: 2}, ((IX_COAL, 1),)),
        (18, {6: 1, IX_COBBLE: 8, IX_COAL: 1, IX_TORCH: 4},
         ((IX_COAL, 0), (IX_COBBLE, 7))),
        (19, {6: 1, IX_COBBLE: 8, IX_COAL: 1, IX_TORCH: 4,
              IX_CONTAINER: 1},
         ((IX_COAL, 0), (IX_COBBLE, 7), (IX_CONTAINER, 0))),
        (20, {6: 1, IX_FURN: 1, IX_COAL: 1},
         ((IX_FURN, 0), (IX_COAL, 0))),
        (21, {6: 1, IX_COAL: 1}, ((IX_COAL, 0),)),
        (22, {6: 1, IX_COAL: 1}, ((IX_COAL, 0),)),
        (23, {6: 1, IX_COAL: 1, IX_IRONORE: 1},
         ((IX_COAL, 0), (IX_IRONORE, 0))),
        (24, {6: 1, IX_COAL: 1, IX_IRONORE: 6, IX_TABLE: 1},
         ((IX_COAL, 0), (IX_IRONORE, 5), (IX_TABLE, 0))),
        (25, {IX_INGOT: 6, IX_TABLE: 1},
         ((IX_INGOT, 5), (IX_TABLE, 0))),
        (26, {IX_INGOT: 6, IX_TABLE: 1},
         ((IX_INGOT, 5), (IX_TABLE, 0))),
        (27, {IX_INGOT: 6, IX_TABLE: 1},
         ((IX_INGOT, 5), (IX_TABLE, 0))),
        (28, {IX_INGOT: 6, IX_STICK: 2, IX_TABLE: 1,
              IX_CONTAINER: 1},
         ((IX_INGOT, 5), (IX_STICK, 1), (IX_TABLE, 0),
          (IX_CONTAINER, 0))),
        (29, {IX_IPICK: 1, IX_INGOT: 3, IX_TABLE: 1},
         ((IX_IPICK, 0), (IX_INGOT, 2), (IX_TABLE, 0))),
        (30, {IX_IPICK: 2, IX_TABLE: 1},
         ((IX_IPICK, 1), (IX_TABLE, 0))),
        (31, {IX_IPICK: 2, IX_DIAMOND: 1, IX_TABLE: 1},
         ((IX_IPICK, 1), (IX_DIAMOND, 0), (IX_TABLE, 0))),
        (32, {IX_IPICK: 2, IX_DIAMOND: 3, IX_TABLE: 1},
         ((IX_IPICK, 1), (IX_DIAMOND, 2), (IX_TABLE, 0))),
        (33, {IX_IPICK: 1, IX_DIAMOND: 3, IX_STICK: 2,
              IX_CONTAINER: 1},
         ((IX_DIAMOND, 2), (IX_STICK, 1), (IX_CONTAINER, 0))),
        (34, {IX_DPICK: 1}, ((IX_DPICK, 0),)),
        (35, {IX_DPICK: 1}, ((IX_DPICK, 0),)),
        (36, {IX_DPICK: 1, IX_DIAMOND: 8}, ((IX_DIAMOND, 7),)),
        (37, {IX_DPICK: 1, IX_DIAMOND: 8, IX_STICK: 7,
              IX_CONTAINER: 1},
         ((IX_DIAMOND, 7), (IX_STICK, 6), (IX_CONTAINER, 0))),
        (38, {IX_DPICK: 1, IX_DSHOVEL: 1, IX_DIAMOND: 7, IX_STICK: 5,
              IX_CONTAINER: 1},
         ((IX_DSHOVEL, 0), (IX_DIAMOND, 6), (IX_STICK, 4),
          (IX_CONTAINER, 0))),
        (39, {IX_DPICK: 1, IX_DSHOVEL: 1, IX_DAXE: 1, IX_DIAMOND: 4,
              IX_STICK: 3, IX_CONTAINER: 1},
         ((IX_DAXE, 0), (IX_DIAMOND, 3), (IX_STICK, 2),
          (IX_CONTAINER, 0))),
        (40, {IX_DPICK: 1, IX_DSHOVEL: 1, IX_DAXE: 1, IX_DHOE: 1,
              IX_DIAMOND: 2, IX_STICK: 1, IX_CONTAINER: 1},
         ((IX_DHOE, 0), (IX_DIAMOND, 1), (IX_STICK, 0),
          (IX_CONTAINER, 0))),
        (41, {IX_DPICK: 1, IX_DSHOVEL: 1, IX_DAXE: 1, IX_DHOE: 1,
              IX_DSWORD: 1}, ((IX_DSWORD, 0),)),
    )
    for frontier, legal, consumed in cases:
        current = np.zeros((1, 23), dtype=np.int32)
        for column, count in legal.items():
            current[0, column] = count
        stage = np.array([frontier], dtype=np.int64)
        assert frontier_retains_material_numpy(stage, current).tolist() == [True], \
            (frontier, legal)
        for column, count in consumed:
            invalid = current.copy()
            invalid[0, column] = count
            assert frontier_retains_material_numpy(stage, invalid).tolist() == [False], \
                (frontier, column, count, invalid.tolist())

    # A policy-earned stage-24 world remains restartable after the stone pick
    # breaks only when the current held wooden pick and complete public
    # table/stick/cobble recraft budget survive. This is the same fallback the
    # deployed online controller observes; no tool is restored on reset.
    fallback = np.zeros((1, 23), dtype=np.int32)
    fallback[0, [IX_WPICK, IX_HELD, IX_COBBLE, IX_STICK, IX_TABLE,
                 IX_COAL, IX_IRONORE]] = [1, 270, 3, 2, 1, 1, 6]
    assert frontier_retains_material_numpy(
        np.asarray([24]), fallback).tolist() == [True]
    for column in (IX_WPICK, IX_COBBLE, IX_STICK, IX_TABLE):
        invalid = fallback.copy()
        invalid[0, column] = 0
        assert frontier_retains_material_numpy(
            np.asarray([24]), invalid).tolist() == [False]

    # The two ingot cells are sequential observations of one fully collected,
    # restorable batch, never a capture with five items hidden in the furnace.
    best = np.zeros((1, 23), dtype=np.int32)
    best[0, [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 13, 14, 15]] = \
        [10, 40, 16, 11, 6, 1, 1, 2, 4, 2, 1, 6, 6]
    current = np.zeros((1, 23), dtype=np.int32)
    current[0, IX_INGOT] = 5
    current[0, IX_TABLE] = 1
    previous = np.array([24], dtype=np.int64)
    assert advance_curriculum_stage_numpy(
        previous, best, np.zeros(1, np.int32), current).tolist() == [24]
    current[0, IX_INGOT] = 6
    first = advance_curriculum_stage_numpy(
        previous, best, np.zeros(1, np.int32), current)
    assert first.tolist() == [25]
    second = advance_curriculum_stage_numpy(
        first, best, np.zeros(1, np.int32), current)
    assert second.tolist() == [26]


def test_wood_budget_frontier_survives_policy_conversions():
    """Converted wood remains usable without inventory/history double-pay."""
    import numpy as np
    best = np.zeros((3, 23), dtype=np.int32)
    current = np.zeros((3, 23), dtype=np.int32)
    # These are three actual policy-earned early wood frontier shapes from
    # hier27: logs/planks/sticks/tables/container. None can ever hold 40 raw
    # planks, but every lane owns at least 40 plank-equivalent useful material.
    current[:, [0, 1, 2, 4, 11]] = np.array([
        [3, 20, 0, 3, 0], [2, 20, 8, 4, 0], [1, 20, 8, 2, 1]])
    best[:] = current
    best[:, 0] = [10, 11, 10]
    best[:, 1] = 20
    best[:, 11] = [0, 0, 1]
    previous = np.full(3, 3, dtype=np.int64)
    advanced = advance_curriculum_stage_numpy(
        previous, best, np.zeros(3, np.int32), current)
    assert advanced.tolist() == [4, 4, 4]

    # Restart conditioning is recomputed from public history/current state,
    # not supplied with a slot or requested-stage id.
    restarted = advance_curriculum_stage_numpy(
        np.full(3, -1, dtype=np.int64), best,
        np.zeros(3, np.int32), current)
    assert restarted.tolist() == [4, 4, 4]


def test_out_of_order_crafts_do_not_forge_early_cells():
    import numpy as np
    best = np.zeros((1, 23), dtype=np.int32)
    current = best.copy()
    best[0, [0, 2, 4]] = [7, 16, 6]
    current[:] = best
    # Later recipe outputs cannot stand in for logs10.
    out = advance_curriculum_stage_numpy(
        np.array([1], np.int64), best, np.zeros(1, np.int32), current)
    assert out.tolist() == [1]
    best[0, 0] = 10
    out = advance_curriculum_stage_numpy(
        np.array([1], np.int64), best, np.zeros(1, np.int32), current)
    assert out.tolist() == [2]
    # Sticks/tables can conserve later wood budgets, but cannot certify the
    # first-plank conversion itself.
    out = advance_curriculum_stage_numpy(
        np.array([2], np.int64), best, np.zeros(1, np.int32), current)
    assert out.tolist() == [2]
    best[0, 1] = 4
    out = advance_curriculum_stage_numpy(
        np.array([2], np.int64), best, np.zeros(1, np.int32), current)
    assert out.tolist() == [3]


def test_resource_rewards_are_cumulatively_capped():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_cobble_per=1.0, cobble_clamp=3,
        visible_attack=0.0, visible_center=0.0, visible_approach=0.0,
        digprog_coef=0.0, descend_coef=0.0, diamond_depth_coef=0.0,
        hold_tool=0.0)
    rew = DiamondReward(1, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank()
    rew.reset(torch.tensor([0]))
    fine = torch.tensor([11], dtype=torch.int64)
    status[0, 3] = 2
    first = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    assert float(first[0]) == 2.0, first
    status[0, 3] = 20
    capped = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    assert float(capped[0]) == 1.0, capped
    status[0, 3] = 21
    excess = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    assert float(excess[0]) == 0.0, excess


def test_wood_budget_options_reward_only_bounded_new_logs():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_log_per=1.0, log_clamp=20,
        visible_attack=0.0, visible_center=0.0, visible_approach=0.0,
        digprog_coef=0.0, descend_coef=0.0, diamond_depth_coef=0.0,
        hold_tool=0.0)
    rew = DiamondReward(1, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank()
    history = status.clone()
    history[0, 0] = 10
    rew.reset(torch.tensor([0]), history)
    fine = torch.tensor([3], dtype=torch.int64)
    status[0, 0] = 14
    acquired = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    assert float(acquired[0]) == 4.0, acquired
    status[0, 0] = 25
    capped = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    assert float(capped[0]) == 6.0, capped
    status[0, 0] = 26
    excess = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    assert float(excess[0]) == 0.0, excess


def test_out_of_order_furnace_cannot_outbid_stone_pick():
    spec = DiamondRewardSpec(
        time_cost=0.0, visible_attack=0.0, visible_center=0.0,
        visible_approach=0.0, digprog_coef=0.0, descend_coef=0.0,
        diamond_depth_coef=0.0, hold_tool=0.0)
    status, cam, depth, acts, pose, scal, done = blank(2)
    history = status.clone()
    history[:, [0, 1, 2, 3, 4, 5, 11]] = torch.tensor(
        [10, 40, 16, 11, 6, 1, 1], dtype=torch.int32)
    rew = DiamondReward(2, torch.device("cpu"), spec)
    rew.reset(torch.tensor([0, 1]), history)
    # Both are legal at an open-table stone-pick frontier. Only the intended
    # stone-pick transition earns a milestone reward.
    status[0, 13] = 1
    status[1, 6] = 1
    fine = torch.tensor([13, 13], dtype=torch.int64)
    out = rew.step(status, cam, depth, acts, pose, scal, done, fine)
    assert float(out[0]) == 0.0, out
    assert float(out[1]) == spec.w_spick_first, out


def test_navigation_target_shaping_uses_pre_open_options_once():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_tool_select=0.0, hold_tool=0.0,
        visible_attack=0.0, visible_center=0.0, visible_approach=1.0,
        digprog_coef=0.0, descend_coef=0.0, diamond_depth_coef=0.0,
        wrong_craft_penalty=0.0, wrong_tool_select_penalty=0.0)
    stages = torch.tensor([6, 12, 18, 27, 32, 36, 20, 13, 37],
                          dtype=torch.int64)
    status, cam, depth, acts, pose, scal, done = blank(len(stages))
    cam[:6, 18, 32] = 58
    cam[6, 18, 32] = 61
    cam[7:, 18, 32] = 58
    depth[:, 18, 32] = 100
    rew = DiamondReward(len(stages), torch.device("cpu"), spec)
    rew.reset(torch.arange(len(stages)))

    first = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    expected = (255.0 - 100.0) / 255.0
    assert torch.allclose(first[:7], torch.full((7,), expected)), first
    # Stage 13 is already inside the table GUI and stage 37 has already
    # opened the final table. Neither navigation option may be shaped there.
    assert first[7:].tolist() == [0.0, 0.0], first
    repeated = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert repeated.tolist() == [0.0] * len(stages), repeated


def test_public_homing_progress_is_scoped_bounded_and_reset_safe():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_tool_select=0.0, hold_tool=0.0,
        visible_attack=0.0, visible_center=0.0, visible_approach=0.0,
        digprog_coef=0.0, descend_coef=0.0, diamond_depth_coef=0.0,
        wrong_craft_penalty=0.0, wrong_tool_select_penalty=0.0,
        wrong_attack_penalty=0.0, homing_progress_coef=1.0,
        homing_progress_clamp=1.0)
    n = 6
    status, cam, depth, acts, pose, scal, done = blank(n)
    stages = torch.tensor([18, 18, 18, 17, 18, 32], dtype=torch.int64)
    features = torch.zeros((n, 12), dtype=torch.float32)
    features[:, 0] = 1.0
    features[:, 4] = 0.5
    features[2, 0] = 0.0
    homing = torch.zeros((n, 8), dtype=torch.float32)
    homing[:, 0] = 1.0
    homing[:, 1] = 40.0
    homing[:, 2] = 40.0
    homing[2, 0] = 0.0
    rew = DiamondReward(n, torch.device("cpu"), spec)
    rew.reset(torch.arange(n), workstation_features=features,
              workstation_homing_state=homing)

    # Snapshot distance is the no-pay baseline.
    baseline = rew.step(
        status, cam, depth, acts, pose, scal, done, stages, features, homing)
    assert baseline.tolist() == [0.0] * n, baseline

    moved = features.clone()
    moved[0, 4] = 0.4       # closer, stage 18
    moved[1, 4] = 0.6       # farther
    moved[2, 4] = 0.1       # invalid
    moved[3, 4] = 0.4       # closer, wrong stage
    moved[4, 4] = 0.45      # closer, capped to 0.5 reward
    moved_homing = homing.clone()
    moved_homing[0, 2] = 38.0   # closer while bounded vertical stays clipped
    moved_homing[1, 2] = 41.0   # farther
    moved_homing[2, 2] = 30.0   # invalid
    moved_homing[3, 2] = 39.0   # closer, wrong stage
    moved_homing[4, 2] = 39.5   # closer by roughly 0.35 blocks
    moved_homing[5, 2] = 38.0   # measured stage-32 table return
    reward = rew.step(
        status, cam, depth, acts, pose, scal, done, stages, moved,
        moved_homing)
    assert torch.allclose(
        reward, torch.tensor([1.0, 0.0, 0.0, 0.0, 0.3524, 1.0]),
        atol=1e-3), \
        reward

    # Lane 0 has exhausted its option cap; further approach cannot pay.
    moved[0, 4] = 0.1
    moved_homing[0, 2] = 20.0
    capped = rew.step(
        status, cam, depth, acts, pose, scal, done, stages, moved,
        moved_homing)
    assert torch.isclose(capped[0], torch.tensor(0.0), atol=1e-6), capped

    # A frontier reset establishes the restored current distance as a fresh
    # no-pay baseline, then allows only subsequent new approach progress.
    reset_features = moved[4:5].clone()
    reset_homing = moved_homing[4:5].clone()
    rew.reset(torch.tensor([4]), workstation_features=reset_features,
              workstation_homing_state=reset_homing)
    reset_all = moved.clone()
    reset_all[4] = reset_features[0]
    same = rew.step(
        status, cam, depth, acts, pose, scal, done, stages, reset_all,
        moved_homing)
    assert float(same[4]) == 0.0, same
    reset_all[4, 4] -= 0.05
    moved_homing[4, 2] -= 1.0
    after_reset = rew.step(
        status, cam, depth, acts, pose, scal, done, stages, reset_all,
        moved_homing)
    assert after_reset[4] > 0.69, after_reset


def test_stage24_furnace_homing_uses_public_furnace_anchor():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_tool_select=0.0, hold_tool=0.0,
        visible_attack=0.0, visible_center=0.0, visible_approach=0.0,
        digprog_coef=0.0, descend_coef=0.0, diamond_depth_coef=0.0,
        wrong_craft_penalty=0.0, wrong_tool_select_penalty=0.0,
        wrong_attack_penalty=0.0, homing_progress_coef=1.0,
        homing_progress_clamp=1.0)
    n = 5
    status, cam, depth, acts, pose, scal, done = blank(n)
    stages = torch.tensor([24, 24, 24, 23, 24], dtype=torch.int64)
    homing = torch.zeros((n, 8), dtype=torch.float32)
    homing[:, 3] = 1.0
    homing[:, 4] = 3.0
    homing[:, 5] = 20.0
    homing[2, 3] = 0.0
    # A nearer unrelated table anchor must not influence the furnace return.
    homing[:, 0] = 1.0
    homing[:, 1] = 0.1
    homing[:, 2] = 0.1
    rew = DiamondReward(n, torch.device("cpu"), spec)
    rew.reset(torch.arange(n), workstation_homing_state=homing)

    baseline = rew.step(
        status, cam, depth, acts, pose, scal, done, stages,
        workstation_homing_state=homing)
    assert baseline.tolist() == [0.0] * n, baseline
    moved = homing.clone()
    moved[0, 5] = 19.0      # closer to furnace
    moved[1, 5] = 21.0      # farther
    moved[2, 5] = 10.0      # invalid furnace anchor
    moved[3, 5] = 19.0      # wrong option
    moved[4, 5] = 1.0       # large gain, capped
    reward = rew.step(
        status, cam, depth, acts, pose, scal, done, stages,
        workstation_homing_state=moved)
    assert torch.allclose(reward, torch.tensor([0.9882, 0., 0., 0., 1.]),
                          atol=1e-3), reward
    repeated = rew.step(
        status, cam, depth, acts, pose, scal, done, stages,
        workstation_homing_state=moved)
    assert repeated.tolist() == [0.0] * n, repeated

    rew.reset(torch.tensor([1]), workstation_homing_state=moved[1:2])
    same = rew.step(
        status, cam, depth, acts, pose, scal, done, stages,
        workstation_homing_state=moved)
    assert float(same[1]) == 0.0, same
    moved[1, 5] = 20.0
    after_reset = rew.step(
        status, cam, depth, acts, pose, scal, done, stages,
        workstation_homing_state=moved)
    assert after_reset[1] > 0.98, after_reset


def test_stage24_upward_cobble_bridge_is_public_bounded_and_replay_safe():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_tool_select=0.0, hold_tool=0.0,
        visible_attack=0.0, visible_center=0.0, visible_approach=0.0,
        digprog_coef=0.0, descend_coef=0.0, diamond_depth_coef=0.0,
        wrong_craft_penalty=0.0, wrong_tool_select_penalty=0.0,
        wrong_attack_penalty=0.0, homing_progress_coef=0.0,
        disengage_progress_coef=0.0,
        iron_tunnel_cobble_per=0.0,
        furnace_return_cobble_per=0.25,
        furnace_return_cobble_clamp=32.0)
    n = 7
    status, cam, depth, acts, pose, scal, done = blank(n)
    status[:, IX_COBBLE] = 10
    pose[:, 4] = -45.0
    stages = torch.tensor([24, 23, 24, 24, 24, 24, 24])
    features = torch.zeros((n, 12), dtype=torch.float32)
    features[:, 5] = 1.0
    features[:, 8] = 0.5
    features[3, 8] = -0.5
    pose[4, 4] = 10.0
    homing = torch.zeros((n, 8), dtype=torch.float32)
    homing[:, 3] = 1.0
    homing[:, 4] = 1.0
    homing[:, 5] = 20.0
    homing[2, 3] = 0.0
    cam[5, 0, 0] = 61
    rew = DiamondReward(n, torch.device("cpu"), spec)
    rew.reset(torch.arange(n), workstation_features=features,
              workstation_homing_state=homing)
    baseline = rew.step(
        status, cam, depth, acts, pose, scal, done, stages, features, homing)
    assert baseline.tolist() == [0.0] * n, baseline

    status[:6, IX_COBBLE] = 11
    status[6, IX_COBBLE] = 50
    reward = rew.step(
        status, cam, depth, acts, pose, scal, done, stages, features, homing)
    assert reward.tolist() == [0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 8.0], reward
    # Scale is local but learnable: one block equals homing's per-block
    # coefficient and dominates only 250 time-cost decisions.
    assert spec.furnace_return_cobble_per == \
        DiamondRewardSpec().homing_progress_coef
    assert spec.furnace_return_cobble_per / 0.001 == 250.0
    assert spec.furnace_return_cobble_per < spec.w_ironore_per * 0.03

    status[0, IX_COBBLE] = 9
    dropped = rew.step(
        status, cam, depth, acts, pose, scal, done, stages, features, homing)
    assert float(dropped[0]) == 0.0, dropped
    status[0, IX_COBBLE] = 11
    replay = rew.step(
        status, cam, depth, acts, pose, scal, done, stages, features, homing)
    assert float(replay[0]) == 0.0, replay
    status[6, IX_COBBLE] = 60
    capped = rew.step(
        status, cam, depth, acts, pose, scal, done, stages, features, homing)
    assert float(capped[6]) == 0.0, capped

    # Sampled actions are irrelevant; only public status/pose/memory/camera
    # certify the productive upward block high-water.
    acts[0] = torch.tensor([2, 2, 2, 1, 0, 1, 13, 1, 9, 1, 27, 8])
    status[0, IX_COBBLE] = 12
    independent = rew.step(
        status, cam, depth, acts, pose, scal, done, stages, features, homing)
    assert float(independent[0]) == 0.25, independent

    rew.reset(torch.tensor([0]), workstation_features=features[0:1],
              workstation_homing_state=homing[0:1])
    same = rew.step(
        status, cam, depth, acts, pose, scal, done, stages, features, homing)
    assert float(same[0]) == 0.0, same
    status[0, IX_COBBLE] = 13
    after_reset = rew.step(
        status, cam, depth, acts, pose, scal, done, stages, features, homing)
    assert float(after_reset[0]) == 0.25, after_reset


def test_table_disengage_progress_is_high_water_capped_closed_and_reset_safe():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_table_open=0.0, w_furnace_first=0.0,
        w_furnace_place=0.0, w_furnace_open=0.0,
        w_container_close=0.0, w_tool_select=0.0, hold_tool=0.0,
        visible_attack=0.0, visible_center=0.0, visible_approach=0.0,
        digprog_coef=0.0, descend_coef=0.0, diamond_depth_coef=0.0,
        wrong_craft_penalty=0.0, wrong_tool_select_penalty=0.0,
        wrong_attack_penalty=0.0, homing_progress_coef=0.0,
        disengage_progress_coef=0.5, disengage_progress_clamp=1.0)
    n = 6
    status, cam, depth, acts, pose, scal, done = blank(n)
    status[:, IX_CONTAINER] = 1
    history = status.clone()
    stages = torch.tensor([20, 20, 20, 19, 20, 34], dtype=torch.int64)
    homing = torch.zeros((n, 8), dtype=torch.float32)
    homing[:, 0] = 1.0
    homing[:, 1] = 2.0
    homing[2, 0] = 0.0
    rew = DiamondReward(n, torch.device("cpu"), spec)
    rew.reset(torch.arange(n), history,
              workstation_homing_state=homing)

    # Restored/current distance is a no-pay baseline.
    baseline = rew.step(
        status, cam, depth, acts, pose, scal, done, stages,
        workstation_homing_state=homing)
    assert baseline.tolist() == [0.0] * n, baseline

    moved = homing.clone()
    moved[0, 1] = 3.0       # farther while table GUI is open
    moved[1, 1] = 1.0       # nearer cannot pay
    moved[2, 1] = 4.0       # invalid public anchor
    moved[3, 1] = 4.0       # wrong stage
    moved[4, 1] = 8.0       # capped despite a large jump
    moved[5, 1] = 3.0       # measured post-diamond-pick table closure
    reward = rew.step(
        status, cam, depth, acts, pose, scal, done, stages,
        workstation_homing_state=moved)
    assert reward.tolist() == [0.5, 0.0, 0.0, 0.0, 1.0, 0.5], reward

    # Repeating a distance never pays, and the exhausted lane stays capped.
    repeated = rew.step(
        status, cam, depth, acts, pose, scal, done, stages,
        workstation_homing_state=moved)
    assert repeated.tolist() == [0.0] * n, repeated
    moved[4, 1] = 12.0
    capped = rew.step(
        status, cam, depth, acts, pose, scal, done, stages,
        workstation_homing_state=moved)
    assert float(capped[4]) == 0.0, capped

    # Once public container state is closed, additional distance is not a
    # disengagement lesson. Destroying or leaving the workstation cannot pay.
    status[0, IX_CONTAINER] = 0
    moved[0, 1] = 6.0
    closed = rew.step(
        status, cam, depth, acts, pose, scal, done, stages,
        workstation_homing_state=moved)
    assert float(closed[0]) == 0.0, closed

    # A policy-earned frontier reset establishes its current public distance
    # as a new no-pay baseline and only later outward progress can pay.
    rew.reset(torch.tensor([1]), history[1:2],
              workstation_homing_state=moved[1:2])
    same = rew.step(
        status, cam, depth, acts, pose, scal, done, stages,
        workstation_homing_state=moved)
    assert float(same[1]) == 0.0, same
    moved[1, 1] = 2.0
    after_reset = rew.step(
        status, cam, depth, acts, pose, scal, done, stages,
        workstation_homing_state=moved)
    assert float(after_reset[1]) == 0.5, after_reset

    # The measured stone-pick closure option uses the same public table
    # anchor semantics, without enabling any later unmeasured tool options.
    status[2, IX_CONTAINER] = 1
    stages14 = stages.clone()
    stages14[2] = 14
    moved14 = homing.clone()
    moved14[2, 0] = 1.0
    moved14[2, 1] = 2.0
    rew.reset(torch.tensor([2]), history[2:3],
              workstation_homing_state=moved14[2:3])
    baseline14 = rew.step(
        status, cam, depth, acts, pose, scal, done, stages14,
        workstation_homing_state=moved14)
    assert float(baseline14[2]) == 0.0, baseline14
    moved14[2, 1] = 3.0
    progress14 = rew.step(
        status, cam, depth, acts, pose, scal, done, stages14,
        workstation_homing_state=moved14)
    assert float(progress14[2]) == 0.5, progress14


def test_furnace_disengage_progress_uses_public_furnace_anchor_only():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_table_open=0.0, w_furnace_first=0.0,
        w_furnace_place=0.0, w_furnace_open=0.0,
        w_container_close=0.0, w_tool_select=0.0, hold_tool=0.0,
        visible_attack=0.0, visible_center=0.0, visible_approach=0.0,
        digprog_coef=0.0, descend_coef=0.0, diamond_depth_coef=0.0,
        wrong_craft_penalty=0.0, wrong_tool_select_penalty=0.0,
        wrong_attack_penalty=0.0, homing_progress_coef=0.0,
        disengage_progress_coef=0.5, disengage_progress_clamp=1.0)
    n = 6
    status, cam, depth, acts, pose, scal, done = blank(n)
    status[:, IX_CONTAINER] = 2
    history = status.clone()
    stages = torch.tensor([21, 26, 21, 20, 21, 26], dtype=torch.int64)
    homing = torch.zeros((n, 8), dtype=torch.float32)
    homing[:, 3] = 1.0
    homing[:, 4] = 2.0
    homing[:, 7] = 0.0
    homing[2, 3] = 0.0
    # A deliberately unrelated table anchor must not affect either furnace
    # closure option.
    homing[:, 0] = 1.0
    homing[:, 1] = 50.0
    rew = DiamondReward(n, torch.device("cpu"), spec)
    rew.reset(torch.arange(n), history,
              workstation_homing_state=homing)

    baseline = rew.step(
        status, cam, depth, acts, pose, scal, done, stages,
        workstation_homing_state=homing)
    assert baseline.tolist() == [0.0] * n, baseline

    moved = homing.clone()
    moved[0, 7] = 1.0       # stage 21: backward from public opening yaw
    moved[1, 7] = 1.0       # stage 26: same public-only lesson after smelting
    moved[2, 7] = 4.0       # invalid furnace anchor
    moved[3, 7] = 4.0       # wrong stage/container pairing
    moved[4, 7] = 8.0       # capped
    moved[5, 7] = -1.0      # forward displacement cannot pay
    reward = rew.step(
        status, cam, depth, acts, pose, scal, done, stages,
        workstation_homing_state=moved)
    assert reward.tolist() == [0.5, 0.5, 0.0, 0.0, 1.0, 0.0], reward

    repeated = rew.step(
        status, cam, depth, acts, pose, scal, done, stages,
        workstation_homing_state=moved)
    assert repeated.tolist() == [0.0] * n, repeated
    moved[4, 7] = 12.0
    capped = rew.step(
        status, cam, depth, acts, pose, scal, done, stages,
        workstation_homing_state=moved)
    assert float(capped[4]) == 0.0, capped

    status[0, IX_CONTAINER] = 0
    moved[0, 7] = 6.0
    closed = rew.step(
        status, cam, depth, acts, pose, scal, done, stages,
        workstation_homing_state=moved)
    assert float(closed[0]) == 0.0, closed

    rew.reset(torch.tensor([5]), history[5:6],
              workstation_homing_state=moved[5:6])
    same = rew.step(
        status, cam, depth, acts, pose, scal, done, stages,
        workstation_homing_state=moved)
    assert float(same[5]) == 0.0, same
    moved[5, 7] = 1.0
    after_reset = rew.step(
        status, cam, depth, acts, pose, scal, done, stages,
        workstation_homing_state=moved)
    assert float(after_reset[5]) == 0.5, after_reset


def test_coal2_search_cobble_is_productive_scoped_bounded_and_reset_safe():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_tool_select=0.0, hold_tool=0.0,
        visible_attack=0.0, visible_center=0.0, visible_approach=0.0,
        digprog_coef=0.0, descend_coef=0.0, diamond_depth_coef=0.0,
        wrong_craft_penalty=0.0, wrong_tool_select_penalty=0.0,
        wrong_attack_penalty=0.0, coal2_search_cobble_per=0.5,
        coal2_search_cobble_clamp=2.0)
    status, cam, depth, acts, pose, scal, done = blank(2)
    status[:, IX_COBBLE] = 8
    status[:, IX_COAL] = 1
    history = status.clone()
    stages = torch.tensor([16, 15], dtype=torch.int64)
    rew = DiamondReward(2, torch.device("cpu"), spec)
    rew.reset(torch.arange(2), history)

    # Entry/restored state is a no-pay baseline.
    baseline = rew.step(
        status, cam, depth, acts, pose, scal, done, stages)
    assert baseline.tolist() == [0.0, 0.0], baseline
    status[:, IX_COBBLE] = 9
    first = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert first.tolist() == [0.5, 0.0], first

    # Three more blocks can pay only the one remaining bounded unit.
    status[:, IX_COBBLE] = 12
    capped = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert capped.tolist() == [0.5, 0.0], capped
    repeated = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert repeated.tolist() == [0.0, 0.0], repeated

    # A policy-earned snapshot reset at the current public count never
    # manufactures progress, but the next genuine inventory gain can pay.
    rew.reset(torch.tensor([0]), status[0:1])
    same = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert float(same[0]) == 0.0, same
    status[0, IX_COBBLE] = 13
    after_reset = rew.step(
        status, cam, depth, acts, pose, scal, done, stages)
    assert float(after_reset[0]) == 0.5, after_reset


def test_iron_centering_progress_is_semantic_capped_reset_safe_and_action_free():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_tool_select=0.0, hold_tool=0.0,
        visible_attack=0.0, visible_center=0.0, visible_approach=0.0,
        digprog_coef=0.0, descend_coef=0.0, diamond_depth_coef=0.0,
        wrong_craft_penalty=0.0, wrong_tool_select_penalty=0.0,
        wrong_attack_penalty=0.0, iron_centering_progress_coef=4.0,
        iron_centering_progress_clamp=0.5, iron_center_streak_coef=0.0)
    rew = DiamondReward(2, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank(2)
    stages = torch.tensor([23, 23], dtype=torch.int64)
    rew.reset(torch.arange(2), status.clone())

    # The first correct semantic observation establishes a no-pay baseline.
    # A wrong semantic class at the same pixel is not an iron target.
    cam[0, 18, 48] = 15
    cam[1, 18, 48] = 16
    baseline = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert baseline.tolist() == [0.0, 0.0], baseline

    # The correct iron pixel moving toward the crosshair pays. The second
    # lane's first correct observation remains its no-pay baseline.
    cam.zero_()
    cam[:, 18, 42] = 15
    closer = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert 0.0 < float(closer[0]) <= 0.5, closer
    assert float(closer[1]) == 0.0, closer

    # Moving farther and repeating the prior best cannot farm reward.
    cam.zero_()
    cam[:, 18, 46] = 15
    farther = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert farther.tolist() == [0.0, 0.0], farther
    cam.zero_()
    cam[:, 18, 42] = 15
    repeated = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert repeated.tolist() == [0.0, 0.0], repeated

    # Reset both lanes onto the same public baseline. Different sampled
    # actions then produce exactly the same public-image pay.
    rew.reset(torch.arange(2), status.clone())
    cam.zero_()
    cam[:, 18, 42] = 15
    action_baseline = rew.step(
        status, cam, depth, acts, pose, scal, done, stages)
    assert action_baseline.tolist() == [0.0, 0.0], action_baseline
    acts[1] = torch.tensor([2, 2, 1, 1, 1, 1, 12, 3, 9, 1, 36, 8])
    cam.zero_()
    cam[:, 18, 32] = 15
    centered = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert float(centered[0]) == float(centered[1]), centered
    assert float(rew.iron_centering_reward_paid.max()) <= 0.5, \
        rew.iron_centering_reward_paid
    assert centered.tolist() == [0.5, 0.5], centered

    # A stage change resets the cap but never pays its entry observation.
    stages[:] = 22
    cam.zero_()
    cam[:, 18, 42] = 15
    stage_entry = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert stage_entry.tolist() == [0.0, 0.0], stage_entry
    cam.zero_()
    cam[:, 18, 32] = 15
    post_change = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert bool((post_change > 0).all()), post_change

    # Reset likewise establishes a fresh no-pay baseline, and non-iron
    # options stay out of scope even when semantic iron is visible.
    rew.reset(torch.arange(2), status.clone())
    reset_entry = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert reset_entry.tolist() == [0.0, 0.0], reset_entry
    stages[:] = 30
    cam.zero_()
    cam[:, 18, 32] = 15
    wrong_stage = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert wrong_stage.tolist() == [0.0, 0.0], wrong_stage


def test_coal_centering_progress_is_semantic_capped_reset_safe_and_action_free():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_tool_select=0.0, hold_tool=0.0,
        visible_attack=0.0, visible_center=0.0, visible_approach=0.0,
        digprog_coef=0.0, descend_coef=0.0, diamond_depth_coef=0.0,
        wrong_craft_penalty=0.0, wrong_tool_select_penalty=0.0,
        wrong_attack_penalty=0.0, coal_centering_progress_coef=4.0,
        coal_centering_progress_clamp=0.5,
        iron_centering_progress_coef=0.0, iron_center_streak_coef=0.0,
        diamond_centering_progress_coef=0.0)
    rew = DiamondReward(3, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank(3)
    stages = torch.tensor([15, 16, 14], dtype=torch.int64)
    rew.reset(torch.arange(3), status.clone())

    # First visibility is a no-pay baseline; iron is the wrong semantic class
    # and stage 14 is outside the two coal-mining options.
    cam[0, 18, 48] = 16
    cam[1, 18, 48] = 15
    cam[2, 18, 48] = 16
    baseline = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert baseline.tolist() == [0.0, 0.0, 0.0], baseline

    # A closer coal pixel pays only for the correctly scoped lane. The first
    # correct observation on lane 1 remains its baseline.
    cam.zero_()
    cam[:2, 18, 42] = 16
    cam[2, 18, 42] = 16
    closer = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert 0.0 < float(closer[0]) <= 0.5, closer
    assert closer[1:].tolist() == [0.0, 0.0], closer

    # Farther, repeated-best, and missing-target observations cannot farm.
    cam.zero_()
    cam[:2, 18, 46] = 16
    farther = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert farther.tolist() == [0.0, 0.0, 0.0], farther
    cam.zero_()
    cam[:2, 18, 42] = 16
    repeated = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert repeated.tolist() == [0.0, 0.0, 0.0], repeated

    # Different sampled actions do not enter this public-camera reward, and
    # the fixed cumulative cap is exact.
    rew.reset(torch.arange(3), status.clone())
    cam.zero_()
    cam[:2, 18, 42] = 16
    action_baseline = rew.step(
        status, cam, depth, acts, pose, scal, done, stages)
    assert action_baseline.tolist() == [0.0, 0.0, 0.0], action_baseline
    acts[1] = torch.tensor([2, 2, 1, 1, 1, 1, 12, 3, 9, 1, 36, 8])
    cam.zero_()
    cam[:2, 18, 32] = 16
    centered = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert centered[:2].tolist() == [0.5, 0.5], centered
    assert float(rew.coal_centering_reward_paid.max()) == 0.5

    # A stage change and an explicit reset both establish fresh no-pay
    # baselines before allowing another bounded lesson.
    stages[:2] = torch.tensor([16, 15])
    cam.zero_()
    cam[:2, 18, 42] = 16
    stage_entry = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert stage_entry.tolist() == [0.0, 0.0, 0.0], stage_entry
    cam.zero_()
    cam[:2, 18, 32] = 16
    post_change = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert bool((post_change[:2] > 0).all()), post_change
    rew.reset(torch.arange(2), status[:2].clone())
    reset_entry = rew.step(
        status, cam, depth, acts, pose, scal, done, stages)
    assert reset_entry[:2].tolist() == [0.0, 0.0], reset_entry


def test_iron_center_streak_rewards_only_new_public_temporal_records():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_tool_select=0.0, hold_tool=0.0,
        visible_attack=0.0, visible_center=0.0, visible_approach=0.0,
        iron_centering_progress_coef=0.0, iron_center_streak_coef=0.25,
        iron_center_streak_clamp=1.0, digprog_coef=0.0,
        descend_coef=0.0, diamond_depth_coef=0.0,
        wrong_craft_penalty=0.0, wrong_tool_select_penalty=0.0,
        wrong_attack_penalty=0.0)
    rew = DiamondReward(2, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank(2)
    stages = torch.tensor([23, 23], dtype=torch.int64)
    rew.reset(torch.arange(2), status.clone())
    cam[:, 18, 32] = 15

    # Entry is a no-pay baseline. Different sampled actions are irrelevant.
    acts[1] = torch.tensor([2, 2, 1, 1, 1, 1, 12, 3, 9, 1, 36, 8])
    entry = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert entry.tolist() == [0.0, 0.0], entry
    second = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert second.tolist() == [0.25, 0.25], second
    third = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert third.tolist() == [0.25, 0.25], third

    # Losing the correct class resets the live streak. Returning to a shorter
    # streak cannot replay either record, so oscillation cannot farm reward.
    cam.zero_()
    cam[:, 18, 32] = 16
    wrong_class = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert wrong_class.tolist() == [0.0, 0.0], wrong_class
    cam.zero_()
    cam[:, 18, 32] = 15
    repeat_one = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    repeat_two = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert repeat_one.tolist() == [0.0, 0.0], repeat_one
    assert repeat_two.tolist() == [0.0, 0.0], repeat_two
    new_record = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert new_record.tolist() == [0.0, 0.0], new_record
    fourth = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert fourth.tolist() == [0.25, 0.25], fourth
    fifth = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert fifth.tolist() == [0.25, 0.25], fifth
    capped = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert capped.tolist() == [0.0, 0.0], capped
    assert rew.iron_center_streak_reward_paid.tolist() == [1.0, 1.0]

    # A stage transition and explicit reset both clear history without paying
    # the current observation. Non-iron options remain entirely out of scope.
    stages[:] = 22
    stage_entry = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert stage_entry.tolist() == [0.0, 0.0], stage_entry
    rew.reset(torch.arange(2), status.clone())
    reset_entry = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert reset_entry.tolist() == [0.0, 0.0], reset_entry
    stages[:] = 30
    wrong_stage = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert wrong_stage.tolist() == [0.0, 0.0], wrong_stage


def test_diamond_centering_progress_is_public_bounded_and_action_free():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_tool_select=0.0, hold_tool=0.0,
        visible_attack=0.0, visible_center=0.0, visible_approach=0.0,
        digprog_coef=0.0, descend_coef=0.0, diamond_depth_coef=0.0,
        wrong_craft_penalty=0.0, wrong_tool_select_penalty=0.0,
        wrong_attack_penalty=0.0, iron_centering_progress_coef=0.0,
        iron_center_streak_coef=0.0,
        diamond_centering_progress_coef=4.0,
        diamond_centering_progress_clamp=0.5)
    rew = DiamondReward(3, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank(3)
    status[:, IX_HELD] = 257
    stages = torch.tensor([30, 30, 31], dtype=torch.int64)
    rew.reset(torch.arange(3), status.clone())

    # Only the correct class, option, and publicly held iron pick establish a
    # stage-30 baseline. Entry never pays.
    cam[0, 18, 48] = 56
    cam[1, 18, 48] = 15
    cam[2, 18, 48] = 56
    baseline = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert baseline.tolist() == [0.0, 0.0, 0.0], baseline

    cam.zero_()
    cam[:, 18, 42] = 56
    closer = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert 0.0 < float(closer[0]) <= 0.5, closer
    assert closer[1:].tolist() == [0.0, 0.0], closer

    # Farther, repeated, wrong-held, and wrong-stage observations cannot pay
    # or replay an earlier low-water mark.
    cam.zero_()
    cam[:, 18, 46] = 56
    assert rew.step(status, cam, depth, acts, pose, scal, done, stages) \
        .tolist() == [0.0, 0.0, 0.0]
    cam.zero_()
    cam[:, 18, 42] = 56
    assert rew.step(status, cam, depth, acts, pose, scal, done, stages) \
        .tolist() == [0.0, 0.0, 0.0]
    status[0, IX_HELD] = 274
    cam[0, 18, 32] = 56
    assert float(rew.step(
        status, cam, depth, acts, pose, scal, done, stages)[0]) == 0.0

    # A reset creates a fresh no-pay baseline. Different sampled actions then
    # receive identical image-derived progress, capped below one diamond.
    status[:2, IX_HELD] = 257
    rew.reset(torch.tensor([0, 1]), status[:2].clone())
    cam.zero_()
    cam[:2, 18, 42] = 56
    assert rew.step(status, cam, depth, acts, pose, scal, done, stages)[:2] \
        .tolist() == [0.0, 0.0]
    acts[1] = torch.tensor([2, 2, 1, 1, 1, 1, 12, 3, 9, 1, 36, 8])
    cam.zero_()
    cam[:2, 18, 32] = 56
    centered = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert centered[:2].tolist() == [0.5, 0.5], centered
    assert float(rew.diamond_centering_reward_paid.max()) <= 0.5

    stages[:2] = 31
    stage_entry = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert stage_entry[:2].tolist() == [0.0, 0.0], stage_entry


def test_diamond11_public_center_and_tunnel_lessons_require_diamond_pick():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_tool_select=0.0, hold_tool=0.0,
        visible_attack=0.0, visible_center=0.0, visible_approach=0.0,
        digprog_coef=0.0, descend_coef=0.0, diamond_depth_coef=0.0,
        wrong_craft_penalty=0.0, wrong_tool_select_penalty=0.0,
        wrong_attack_penalty=0.0, iron_centering_progress_coef=0.0,
        iron_center_streak_coef=0.0,
        diamond_centering_progress_coef=4.0,
        diamond_centering_progress_clamp=0.5,
        diamond_search_cobble_per=0.25,
        diamond_search_cobble_clamp=2)
    rew = DiamondReward(2, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank(2)
    status[:, IX_HELD] = torch.tensor([278, 257])
    stages = torch.tensor([35, 35], dtype=torch.int64)
    pose[:, 1] = 8.0
    rew.reset(torch.arange(2), status.clone())

    cam[:, 18, 48] = 56
    assert rew.step(status, cam, depth, acts, pose, scal, done, stages) \
        .tolist() == [0.0, 0.0]
    cam.zero_()
    cam[:, 18, 42] = 56
    centered = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert 0.0 < float(centered[0]) <= 0.5
    assert float(centered[1]) == 0.0

    # The first no-diamond observation only establishes the public cobble
    # baseline. A later current cobble high pays only with the public diamond
    # pick held, and sampled actions are not consulted.
    cam.zero_()
    baseline = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert baseline.tolist() == [0.0, 0.0]
    acts[0] = torch.tensor([2, 2, 2, 1, 1, 1, 12, 3, 8, 1, 36, 8])
    status[:, IX_COBBLE] = 1
    tunneled = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert tunneled.tolist() == [0.25, 0.0], tunneled


def test_diamond_tunnel_default_span_preserves_fixed_pool_and_replay_safety():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_cobble_per=0.0, w_tool_select=0.0,
        hold_tool=0.0, visible_attack=0.0, visible_center=0.0,
        visible_approach=0.0, digprog_coef=0.0, descend_coef=0.0,
        diamond_depth_coef=0.0, wrong_craft_penalty=0.0,
        wrong_tool_select_penalty=0.0, wrong_attack_penalty=0.0,
        iron_centering_progress_coef=0.0, iron_center_streak_coef=0.0,
        diamond_centering_progress_coef=0.0)
    assert spec.diamond_search_cobble_per == 0.125
    assert spec.diamond_search_cobble_clamp == 64.0
    rew = DiamondReward(3, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank(3)
    status[:, IX_HELD] = torch.tensor([257, 278, 278])
    stages = torch.tensor([30, 35, 34], dtype=torch.int64)
    pose[:, 1] = 8.0
    rew.reset(torch.arange(3), status.clone())

    # Entry is a no-pay baseline. Different sampled rows do not affect the
    # same public current-cobblestone increment.
    assert rew.step(status, cam, depth, acts, pose, scal, done, stages) \
        .tolist() == [0.0, 0.0, 0.0]
    acts[1] = torch.tensor([2, 2, 2, 1, 1, 1, 12, 3, 8, 1, 36, 8])
    status[:, IX_COBBLE] = 1
    first = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert first.tolist() == [0.125, 0.125, 0.0], first

    # The remaining 63 blocks consume exactly the same eight-point total as
    # the former 32 x 0.25 lesson. Later highs and drop/return replays pay 0.
    status[:, IX_COBBLE] = 64
    rest = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert rest.tolist() == [7.875, 7.875, 0.0], rest
    assert rew.diamond_search_cobble_paid[:2].tolist() == [64, 64]
    status[:, IX_COBBLE] = 65
    assert rew.step(status, cam, depth, acts, pose, scal, done, stages) \
        .tolist() == [0.0, 0.0, 0.0]
    status[:, IX_COBBLE] = 1
    rew.step(status, cam, depth, acts, pose, scal, done, stages)
    status[:, IX_COBBLE] = 64
    assert rew.step(status, cam, depth, acts, pose, scal, done, stages) \
        .tolist() == [0.0, 0.0, 0.0]


def test_iron_camera_lesson_reopens_only_on_new_current_material():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_ironore_per=0.0, w_tool_select=0.0,
        hold_tool=0.0, visible_attack=0.0, visible_center=0.0,
        visible_approach=0.0, digprog_coef=0.0, descend_coef=0.0,
        diamond_depth_coef=0.0, wrong_craft_penalty=0.0,
        wrong_tool_select_penalty=0.0, wrong_attack_penalty=0.0,
        iron_centering_progress_coef=8.0,
        iron_centering_progress_clamp=0.5,
        iron_center_streak_coef=0.25,
        iron_center_streak_clamp=0.5)
    rew = DiamondReward(1, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank()
    status[0, IX_IRONORE] = 1
    stage = torch.tensor([23], dtype=torch.int64)
    rew.reset(torch.tensor([0]), status.clone())

    # The restored current material and first view are no-pay baselines.
    cam[0, 18, 48] = 15
    rew.step(status, cam, depth, acts, pose, scal, done, stage)
    assert int(rew.best_current_iron_ore[0]) == 1
    assert float(rew.last_iron_centering_pay[0]) == 0.0

    # Consume the complete bounded lesson at material level one.
    cam.zero_()
    cam[0, 18, 32] = 15
    rew.step(status, cam, depth, acts, pose, scal, done, stage)
    rew.step(status, cam, depth, acts, pose, scal, done, stage)
    assert float(rew.iron_centering_reward_paid[0]) == 0.5
    assert float(rew.iron_center_streak_reward_paid[0]) == 0.5

    # A genuine current inventory high opens exactly one fresh window. The
    # acquisition observation is itself only the new no-pay baseline.
    status[0, IX_IRONORE] = 2
    cam.zero_()
    cam[0, 18, 48] = 15
    rew.step(status, cam, depth, acts, pose, scal, done, stage)
    assert int(rew.best_current_iron_ore[0]) == 2
    assert float(rew.iron_centering_reward_paid[0]) == 0.0
    assert float(rew.iron_center_streak_reward_paid[0]) == 0.0
    cam.zero_()
    cam[0, 18, 32] = 15
    rew.step(status, cam, depth, acts, pose, scal, done, stage)
    assert float(rew.last_iron_centering_pay[0]) == 0.5
    assert float(rew.last_iron_center_streak_pay[0]) == 0.25
    rew.step(status, cam, depth, acts, pose, scal, done, stage)
    assert float(rew.iron_center_streak_reward_paid[0]) == 0.5

    # Spending/dropping and returning to an already certified count cannot
    # reopen or replay the material-two lesson.
    paid_before = (rew.iron_centering_reward_paid.clone(),
                   rew.iron_center_streak_reward_paid.clone())
    status[0, IX_IRONORE] = 1
    rew.step(status, cam, depth, acts, pose, scal, done, stage)
    status[0, IX_IRONORE] = 2
    rew.step(status, cam, depth, acts, pose, scal, done, stage)
    assert torch.equal(rew.iron_centering_reward_paid, paid_before[0])
    assert torch.equal(rew.iron_center_streak_reward_paid, paid_before[1])

    # The next new material level reopens another independently capped window.
    status[0, IX_IRONORE] = 3
    rew.step(status, cam, depth, acts, pose, scal, done, stage)
    assert float(rew.iron_centering_reward_paid[0]) == 0.0
    assert float(rew.iron_center_streak_reward_paid[0]) == 0.0
    for _ in range(8):
        rew.step(status, cam, depth, acts, pose, scal, done, stage)
    assert float(rew.iron_centering_reward_paid[0]) <= 0.5
    assert float(rew.iron_center_streak_reward_paid[0]) <= 0.5


def test_iron_public_approach_high_water_reopens_per_new_material():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_ironore_per=0.0, w_tool_select=0.0,
        hold_tool=0.0, visible_attack=0.0, visible_center=0.0,
        visible_approach=4.0, digprog_coef=0.0, descend_coef=0.0,
        diamond_depth_coef=0.0, wrong_craft_penalty=0.0,
        wrong_tool_select_penalty=0.0, wrong_attack_penalty=0.0,
        iron_centering_progress_coef=0.0, iron_center_streak_coef=0.0)
    rew = DiamondReward(1, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank()
    status[0, IX_IRONORE] = 1
    stage = torch.tensor([23], dtype=torch.int64)
    rew.reset(torch.tensor([0]), status.clone())

    # Establish an empty public-camera baseline, then approach one target.
    rew.step(status, cam, depth, acts, pose, scal, done, stage)
    cam[0, 18, 32] = 15
    depth[0, 18, 32] = 120
    first_visible = rew.step(
        status, cam, depth, acts, pose, scal, done, stage)
    assert 0.0 < float(first_visible[0]) <= 4.0
    depth[0, 18, 32] = 80
    closer = rew.step(status, cam, depth, acts, pose, scal, done, stage)
    assert float(closer[0]) > 0.0
    assert float(rew.step(
        status, cam, depth, acts, pose, scal, done, stage)[0]) == 0.0

    # A genuine current ore high resets target depth. The next, even farther,
    # natural iron contact can teach reacquisition once in this material
    # window; an inventory drop/return cannot replay it.
    status[0, IX_IRONORE] = 2
    cam.zero_()
    rew.step(status, cam, depth, acts, pose, scal, done, stage)
    cam[0, 18, 32] = 15
    depth[0, 18, 32] = 180
    reacquired = rew.step(
        status, cam, depth, acts, pose, scal, done, stage)
    assert 0.0 < float(reacquired[0]) <= 4.0
    status[0, IX_IRONORE] = 1
    rew.step(status, cam, depth, acts, pose, scal, done, stage)
    status[0, IX_IRONORE] = 2
    depth[0, 18, 32] = 200
    assert float(rew.step(
        status, cam, depth, acts, pose, scal, done, stage)[0]) == 0.0


def test_iron_public_pose_search_is_bounded_and_material_scoped():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_ironore_per=0.0, w_tool_select=0.0,
        hold_tool=0.0, visible_attack=0.0, visible_center=0.0,
        visible_approach=0.0, digprog_coef=0.0, descend_coef=0.0,
        diamond_depth_coef=0.0, wrong_craft_penalty=0.0,
        wrong_tool_select_penalty=0.0, wrong_attack_penalty=0.0,
        iron_centering_progress_coef=0.0, iron_center_streak_coef=0.0,
        iron_search_progress_coef=0.5, iron_search_progress_clamp=0.5)
    rew = DiamondReward(1, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank()
    status[0, IX_IRONORE] = 1
    stage = torch.tensor([23], dtype=torch.int64)
    rew.reset(torch.tensor([0]), status.clone())

    # Entry anchors the public pose without pay. Only a new distance high
    # while semantic iron is absent pays; repeat/return cannot farm it.
    assert float(rew.step(
        status, cam, depth, acts, pose, scal, done, stage)[0]) == 0.0
    pose[0, 0] = 0.25
    first = rew.step(status, cam, depth, acts, pose, scal, done, stage)
    assert torch.isclose(first[0], torch.tensor(0.125))
    assert float(rew.step(
        status, cam, depth, acts, pose, scal, done, stage)[0]) == 0.0
    pose[0, 0] = 0.1
    assert float(rew.step(
        status, cam, depth, acts, pose, scal, done, stage)[0]) == 0.0
    pose[0, 0] = 0.75
    assert float(rew.step(
        status, cam, depth, acts, pose, scal, done, stage)[0]) == 0.25

    # Visible iron disables exploration pay even at a new distance.
    cam[0, 18, 32] = 15
    pose[0, 0] = 1.25
    assert float(rew.step(
        status, cam, depth, acts, pose, scal, done, stage)[0]) == 0.0
    cam.zero_()
    assert float(rew.step(
        status, cam, depth, acts, pose, scal, done, stage)[0]) == 0.125
    pose[0, 0] = 4.0
    rew.step(status, cam, depth, acts, pose, scal, done, stage)
    assert float(rew.iron_search_reward_paid[0]) == 0.5

    # A genuine material increment reanchors and clears only this bounded
    # window. Dropping/returning to the old count cannot reanchor it.
    status[0, IX_IRONORE] = 2
    pose[0, 0] = 10.0
    assert float(rew.step(
        status, cam, depth, acts, pose, scal, done, stage)[0]) == 0.0
    assert float(rew.iron_search_reward_paid[0]) == 0.0
    pose[0, 0] = 10.5
    rew.step(status, cam, depth, acts, pose, scal, done, stage)
    anchor = rew.iron_search_anchor.clone()
    paid = rew.iron_search_reward_paid.clone()
    status[0, IX_IRONORE] = 1
    rew.step(status, cam, depth, acts, pose, scal, done, stage)
    status[0, IX_IRONORE] = 2
    rew.step(status, cam, depth, acts, pose, scal, done, stage)
    assert torch.equal(rew.iron_search_anchor, anchor)
    assert torch.equal(rew.iron_search_reward_paid, paid)

    # Different sampled actions are irrelevant. A wrong semantic class does
    # not masquerade as visible iron (so it behaves like target absence), and
    # the identical pose progress remains completely disabled off iron stages.
    rew2 = DiamondReward(3, torch.device("cpu"), spec)
    status2, cam2, depth2, acts2, pose2, scal2, done2 = blank(3)
    status2[:, IX_IRONORE] = 1
    stages2 = torch.tensor([23, 23, 30], dtype=torch.int64)
    cam2[:, 18, 32] = 16
    rew2.reset(torch.arange(3), status2.clone())
    rew2.step(status2, cam2, depth2, acts2, pose2, scal2, done2, stages2)
    acts2[1] = torch.tensor([2, 2, 1, 1, 1, 1, 12, 3, 9, 1, 36, 8])
    pose2[:, 0] = 0.5
    action_free = rew2.step(
        status2, cam2, depth2, acts2, pose2, scal2, done2, stages2)
    assert float(action_free[0]) == float(action_free[1]) == 0.25
    assert float(action_free[2]) == 0.0
    cam2[:2].zero_()
    cam2[:2, 18, 32] = 15
    pose2[:2, 0] = 1.0
    visible = rew2.step(
        status2, cam2, depth2, acts2, pose2, scal2, done2, stages2)
    assert visible[:2].tolist() == [0.0, 0.0], visible


def test_iron_productive_tunnel_bridge_is_public_bounded_and_replay_safe():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_ironore_per=0.0, w_tool_select=0.0,
        hold_tool=0.0, visible_attack=0.0, visible_center=0.0,
        visible_approach=0.0, digprog_coef=0.0, descend_coef=0.0,
        diamond_depth_coef=0.0, wrong_craft_penalty=0.0,
        wrong_tool_select_penalty=0.0, wrong_attack_penalty=0.0,
        iron_centering_progress_coef=0.0, iron_center_streak_coef=0.0,
        iron_search_progress_coef=0.0, iron_tunnel_cobble_per=0.0625,
        iron_tunnel_cobble_clamp=64.0)
    rew = DiamondReward(3, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank(3)
    status[:, IX_IRONORE] = 1
    status[:, IX_COBBLE] = 8
    stages = torch.tensor([23, 23, 30], dtype=torch.int64)
    cam[:, 18, 32] = 16  # wrong class is target absence, not iron contact
    rew.reset(torch.arange(3), status.clone())
    entry = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert entry.tolist() == [0.0, 0.0, 0.0], entry

    # Different sampled actions cannot affect equal public cobble progress;
    # the same transition is disabled on the wrong option.
    acts[1] = torch.tensor([2, 2, 1, 1, 1, 1, 12, 3, 9, 1, 36, 8])
    status[:, IX_COBBLE] = 9
    first = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert first.tolist() == [0.0625, 0.0625, 0.0], first
    repeat = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert repeat.tolist() == [0.0, 0.0, 0.0], repeat

    # Drop/return cannot replay the high water.
    status[:2, IX_COBBLE] = 8
    rew.step(status, cam, depth, acts, pose, scal, done, stages)
    status[:2, IX_COBBLE] = 9
    replay = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert replay[:2].tolist() == [0.0, 0.0], replay

    # Correct visible iron suppresses payment, while still consuming the
    # public inventory high so hiding it later cannot replay the increment.
    cam[:2].zero_()
    cam[:2, 18, 32] = 15
    status[:2, IX_COBBLE] = 10
    visible = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert visible[:2].tolist() == [0.0, 0.0], visible
    cam[:2].zero_()
    hidden_repeat = rew.step(
        status, cam, depth, acts, pose, scal, done, stages)
    assert hidden_repeat[:2].tolist() == [0.0, 0.0], hidden_repeat

    # One jump consumes exactly the remaining fixed 64-block span while the
    # total remains the same four units as the former eight x 0.5 bridge.
    status[:2, IX_COBBLE] = 100
    rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert rew.iron_tunnel_cobble_paid[:2].tolist() == [64, 64]
    assert torch.allclose(
        rew.iron_tunnel_cobble_paid[:2].float()
        * spec.iron_tunnel_cobble_per,
        torch.tensor([4.0, 4.0]))
    status[:2, IX_COBBLE] = 101
    capped = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert capped[:2].tolist() == [0.0, 0.0], capped

    # Only a genuine new current ore high reopens the uninterrupted option
    # window. A drop/return to the certified count leaves the cap consumed.
    status[:2, IX_IRONORE] = 2
    reset = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert reset[:2].tolist() == [0.0, 0.0], reset
    assert rew.iron_tunnel_cobble_paid[:2].tolist() == [0, 0]
    status[:2, IX_COBBLE] = 102
    assert rew.step(
        status, cam, depth, acts, pose, scal, done, stages)[:2].tolist() \
        == [0.0625, 0.0625]
    paid = rew.iron_tunnel_cobble_paid.clone()
    status[:2, IX_IRONORE] = 1
    rew.step(status, cam, depth, acts, pose, scal, done, stages)
    status[:2, IX_IRONORE] = 2
    rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert torch.equal(rew.iron_tunnel_cobble_paid, paid)


def test_diamond1_downward_productive_dig_is_public_bounded_and_replay_safe():
    spec = DiamondRewardSpec(
        time_cost=0.0, w_diamond_per=0.0, w_tool_select=0.0,
        hold_tool=0.0, visible_attack=0.0, visible_center=0.0,
        visible_approach=0.0, digprog_coef=0.0, descend_coef=0.0,
        diamond_depth_coef=0.0, wrong_craft_penalty=0.0,
        wrong_tool_select_penalty=0.0, wrong_attack_penalty=0.0,
        iron_centering_progress_coef=0.0, iron_center_streak_coef=0.0,
        iron_search_progress_coef=0.0, iron_tunnel_cobble_per=0.0,
        diamond_search_cobble_per=0.5,
        diamond_search_cobble_clamp=2.0)
    rew = DiamondReward(7, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank(7)
    status[:, IX_COBBLE] = 8
    status[:, IX_HELD] = 257
    pose[:, 1] = 17.0
    pose[:, 4] = 80.0
    pose[1, 1] = 8.0
    pose[1, 4] = -80.0            # pitch-independent inside diamond band
    stages = torch.tensor([30, 30, 29, 30, 30, 30, 30],
                          dtype=torch.int64)
    status[3, IX_HELD] = 274       # wrong held item
    pose[4, 4] = -80.0             # upward, not downward
    pose[5, 1] = 1.0               # below the productive diamond band
    cam[6, 18, 32] = 56            # public semantic diamond is visible
    rew.reset(torch.arange(7), status.clone())

    # Reset/stage entry establishes a baseline. Two different sampled action
    # rows then receive identical pay from the same public observation.
    entry = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert entry.tolist() == [0.0] * 7, entry
    acts[1] = torch.tensor([2, 2, 1, 1, 1, 1, 12, 3, 9, 1, 36, 8])
    status[:, IX_COBBLE] = 9
    first = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert first.tolist() == [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0], first
    repeat = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert repeat.tolist() == [0.0] * 7, repeat

    # An inventory drop/return cannot replay a consumed high water.
    status[:2, IX_COBBLE] = 8
    rew.step(status, cam, depth, acts, pose, scal, done, stages)
    status[:2, IX_COBBLE] = 9
    replay = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert replay[:2].tolist() == [0.0, 0.0], replay

    # A disabled transition still consumes its high: hiding the previously
    # visible diamond cannot turn old excavation into delayed reward.
    status[6, IX_COBBLE] = 10
    assert float(rew.step(
        status, cam, depth, acts, pose, scal, done, stages)[6]) == 0.0
    cam[6].zero_()
    assert float(rew.step(
        status, cam, depth, acts, pose, scal, done, stages)[6]) == 0.0

    # One large genuine high consumes only the remaining fixed two-block span.
    status[:2, IX_COBBLE] = 100
    capped_pay = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert capped_pay[:2].tolist() == [0.5, 0.5], capped_pay
    assert rew.diamond_search_cobble_paid[:2].tolist() == [2, 2]
    status[:2, IX_COBBLE] = 101
    capped = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert capped[:2].tolist() == [0.0, 0.0], capped

    # Leaving and re-entering the option resets the lesson but never pays the
    # reset observation; only a subsequent new current high can pay.
    stages[:2] = 29
    rew.step(status, cam, depth, acts, pose, scal, done, stages)
    stages[:2] = 30
    reset = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert reset[:2].tolist() == [0.0, 0.0], reset
    status[:2, IX_COBBLE] = 102
    after_reset = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert after_reset[:2].tolist() == [0.5, 0.5], after_reset


def test_diamond_pick_damage_progress_is_public_bounded_and_action_free():
    spec = DiamondRewardSpec(
        time_cost=0.0, hold_tool=0.0, visible_attack=0.0,
        visible_center=0.0, visible_approach=0.0, digprog_coef=0.0,
        descend_coef=0.0, diamond_depth_coef=0.0,
        diamond_centering_progress_coef=0.0,
        diamond_search_cobble_per=0.0,
        diamond_search_damage_per=0.5,
        diamond_search_damage_clamp=2,
        w_tool_select=0.0, wrong_craft_penalty=0.0,
        wrong_tool_select_penalty=0.0, wrong_attack_penalty=0.0)
    rew = DiamondReward(5, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank(5)
    stages = torch.tensor([35, 35, 34, 35, 35], dtype=torch.int64)
    status[:, IX_HELD] = 278
    status[3, IX_HELD] = 257
    status[4, IX_CONTAINER] = 1
    inventory = torch.zeros((5, 36, 3), dtype=torch.int32)
    inventory[:, 0] = torch.tensor([278, 1, 40])
    rew.reset(torch.arange(5), status.clone())

    # The first observed layout is a no-pay baseline. Sampled action rows are
    # deliberately different and have no effect on this public reward.
    acts[1] = torch.tensor([2, 2, 2, 1, 1, 1, 12, 1, 9, 1, 36, 8])
    first = rew.step(status, cam, depth, acts, pose, scal, done, stages,
                     inventory=inventory)
    assert first.tolist() == [0.0] * 5, first
    inventory[:, 0, 2] += 1
    paid = rew.step(status, cam, depth, acts, pose, scal, done, stages,
                    inventory=inventory)
    assert paid.tolist() == [0.5, 0.5, 0.0, 0.0, 0.0], paid
    assert float(rew.last_diamond_search_damage_pay[0]) == 0.5

    # Flat cobblestone is intentional. Repeating, dropping damage, repairing
    # back to the prior high, or reopening a GUI cannot replay the increment.
    repeat = rew.step(status, cam, depth, acts, pose, scal, done, stages,
                      inventory=inventory)
    assert repeat.tolist() == [0.0] * 5, repeat
    inventory[:2, 0, 2] = 39
    rew.step(status, cam, depth, acts, pose, scal, done, stages,
             inventory=inventory)
    inventory[:2, 0, 2] = 41
    replay = rew.step(status, cam, depth, acts, pose, scal, done, stages,
                      inventory=inventory)
    assert replay[:2].tolist() == [0.0, 0.0], replay

    # A strict new high pays only the remaining fixed cap. Further damage is
    # consumed without reward, and stage re-entry establishes a new baseline.
    inventory[:2, 0, 2] = 50
    capped = rew.step(status, cam, depth, acts, pose, scal, done, stages,
                      inventory=inventory)
    assert capped[:2].tolist() == [0.5, 0.5], capped
    inventory[:2, 0, 2] = 51
    exhausted = rew.step(status, cam, depth, acts, pose, scal, done, stages,
                         inventory=inventory)
    assert exhausted[:2].tolist() == [0.0, 0.0], exhausted
    stages[:2] = 34
    rew.step(status, cam, depth, acts, pose, scal, done, stages,
             inventory=inventory)
    stages[:2] = 35
    reset = rew.step(status, cam, depth, acts, pose, scal, done, stages,
                     inventory=inventory)
    assert reset[:2].tolist() == [0.0, 0.0], reset


def test_diamond_search_yaw_novelty_is_public_bounded_and_action_free():
    spec = DiamondRewardSpec(
        time_cost=0.0, hold_tool=0.0, visible_attack=0.0,
        visible_center=0.0, visible_approach=0.0, digprog_coef=0.0,
        descend_coef=0.0, diamond_depth_coef=0.0,
        diamond_centering_progress_coef=0.0,
        diamond_search_cobble_per=0.0,
        diamond_search_damage_per=0.0,
        diamond_search_yaw_novelty_per=0.25,
        diamond_search_yaw_novelty_clamp=7,
        w_tool_select=0.0, wrong_craft_penalty=0.0,
        wrong_tool_select_penalty=0.0, wrong_attack_penalty=0.0)
    rew = DiamondReward(6, torch.device("cpu"), spec)
    status, cam, depth, acts, pose, scal, done = blank(6)
    status[:, IX_DPICK] = 1
    status[:, IX_DIAMOND] = 4  # seven represented units
    status[:, IX_HELD] = 278
    stages = torch.full((6,), 35, dtype=torch.int64)
    stages[2] = 34
    status[3, IX_DIAMOND] = 0  # only three represented units
    status[4, IX_HELD] = 257
    status[5, IX_CONTAINER] = 1
    acts[1] = torch.tensor([2, 2, 2, 1, 1, 1, 12, 3, 8, 1, 36, 8])
    rew.reset(torch.arange(6), status.clone())

    # Reset establishes the current public yaw bin without paying it.
    baseline = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert baseline.tolist() == [0.0] * 6, baseline

    # Different sampled rows receive the same public-observation reward.
    # Wrong stage, material, held tool, and GUI state remain inactive.
    pose[:, 3] = 45.0
    first = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert first.tolist() == [0.25, 0.25, 0.0, 0.0, 0.0, 0.0], first
    repeated = rew.step(status, cam, depth, acts, pose, scal, done, stages)
    assert repeated.tolist() == [0.0] * 6, repeated

    # The remaining six novel bins consume the exact seven-bin pool. A
    # revisit, including after a tool/GUI toggle, cannot farm it.
    for yaw in (90.0, 135.0, 180.0, 225.0, 270.0, 315.0):
        pose[:, 3] = yaw
        out = rew.step(status, cam, depth, acts, pose, scal, done, stages)
        assert out[:2].tolist() == [0.25, 0.25], (yaw, out)
        assert out[2:].tolist() == [0.0] * 4, (yaw, out)
    assert rew.diamond_search_yaw_novelty_paid[:2].tolist() == [7, 7]
    pose[:, 3] = 45.0
    assert rew.step(status, cam, depth, acts, pose, scal, done, stages) \
        .tolist() == [0.0] * 6

    # A genuine reset creates a fresh no-pay baseline, never a synthetic
    # reward. Only a subsequent newly observed public heading can pay.
    rew.reset(torch.tensor([0]), status[:1].clone())
    pose[0, 3] = 0.0
    assert float(rew.step(
        status, cam, depth, acts, pose, scal, done, stages)[0]) == 0.0
    pose[0, 3] = 45.0
    assert float(rew.step(
        status, cam, depth, acts, pose, scal, done, stages)[0]) == 0.25

def main():
    test_depth_reset_sentinel()
    test_coal_search_frontier_rewards_new_depth_after_first_observation()
    test_frontier_is_not_terminal()
    test_first_frontier_is_policy_log()
    test_fine_curriculum_keeps_macro_stage_ten()
    test_tool_contact_requires_attack()
    test_tool_selection_is_explicit_and_one_time_per_option()
    test_iron_search_options_select_stone_pick_before_iron_pick_exists()
    test_stage22_novelty_only_disables_targets_but_keeps_public_progress()
    test_stage22_public_semantic_credit_is_action_symmetric_and_side_effect_free()
    test_deeper_mining_selection_follows_public_tool_craft_order()
    test_wrong_craft_penalty_correct_none_wrong_and_bounded()
    test_prerequisite_planks_are_legal_but_torch_is_not()
    test_wrong_tool_selection_penalty_correct_none_wrong_and_bounded()
    test_wrong_attack_penalty_is_scoped_bounded_and_resets_on_transition()
    test_furnace_placement_reward_requires_public_transition_and_is_once()
    test_furnace_selection_requires_public_held_transition_and_is_once()
    test_furnace_swap_uses_sampled_slots_and_public_layout_once()
    test_tool_swap_rewards_only_sampled_destination_and_required_option()
    test_default_noop_penalties_are_dense_and_bounded()
    test_container_closure_is_transition_only_and_one_time()
    test_consumed_progression_history_survives_reset()
    test_online_option_stage_numpy_torch_parity_after_consumption()
    test_furnace_close_requires_adjacent_public_2_to_0_everywhere()
    test_policy_captured_temporal_stage_survives_restart_action()
    test_shifted_coal_options_preserve_torch_fuel_budget()
    test_every_material_frontier_rejects_same_decision_consumption()
    test_wood_budget_frontier_survives_policy_conversions()
    test_out_of_order_crafts_do_not_forge_early_cells()
    test_resource_rewards_are_cumulatively_capped()
    test_wood_budget_options_reward_only_bounded_new_logs()
    test_out_of_order_furnace_cannot_outbid_stone_pick()
    test_navigation_target_shaping_uses_pre_open_options_once()
    test_public_homing_progress_is_scoped_bounded_and_reset_safe()
    test_stage24_furnace_homing_uses_public_furnace_anchor()
    test_stage24_upward_cobble_bridge_is_public_bounded_and_replay_safe()
    test_table_disengage_progress_is_high_water_capped_closed_and_reset_safe()
    test_furnace_disengage_progress_uses_public_furnace_anchor_only()
    test_coal2_search_cobble_is_productive_scoped_bounded_and_reset_safe()
    test_coal_centering_progress_is_semantic_capped_reset_safe_and_action_free()
    test_iron_centering_progress_is_semantic_capped_reset_safe_and_action_free()
    test_iron_center_streak_rewards_only_new_public_temporal_records()
    test_diamond_centering_progress_is_public_bounded_and_action_free()
    test_diamond11_public_center_and_tunnel_lessons_require_diamond_pick()
    test_diamond_tunnel_default_span_preserves_fixed_pool_and_replay_safety()
    test_iron_camera_lesson_reopens_only_on_new_current_material()
    test_iron_public_approach_high_water_reopens_per_new_material()
    test_iron_public_pose_search_is_bounded_and_material_scoped()
    test_iron_productive_tunnel_bridge_is_public_bounded_and_replay_safe()
    test_diamond1_downward_productive_dig_is_public_bounded_and_replay_safe()
    test_diamond_pick_damage_progress_is_public_bounded_and_action_free()
    test_diamond_search_yaw_novelty_is_public_bounded_and_action_free()
    print("reward_diamond PASS: depth sentinel and full-set terminal")


if __name__ == "__main__":
    main()
