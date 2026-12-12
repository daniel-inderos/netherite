"""Reward and progression contract for the learned diamond-tool chain.

This module deliberately has no world or snapshot oracle input.  Rewards are
computed only from the public 23-column Blaze status ABI, the transferable
semantic camera, pose, and the policy's sampled action heads.  In particular,
the deterministic diamond executive and its action stream are never imported.
"""
import json
from dataclasses import asdict, dataclass

import torch

CX, CY = 32, 18

IX_LOG, IX_PLANK, IX_STICK, IX_COBBLE, IX_TABLE, IX_WPICK, IX_SPICK, \
    IX_COAL, IX_TORCH = range(9)
IX_HELD, IX_CONTAINER, IX_DIG = 10, 11, 12
IX_FURN, IX_IRONORE, IX_INGOT, IX_IPICK = 13, 14, 15, 16
IX_DIAMOND, IX_DPICK, IX_DSHOVEL, IX_DAXE, IX_DHOE, IX_DSWORD = range(17, 23)

MILE_NAMES = (
    "t0", "log1", "wood_pick", "cobble3", "coal", "torch", "furnace",
    "iron6", "iron_pick", "diamond_pick", "diamond11",
)
N_STAGES = len(MILE_NAMES)

# Fine curriculum cells used only for policy-generated restart snapshots.
# The public 11-stage progression above remains stable, including stage 10
# for eleven represented diamond units.  Fine cells are never terminal;
# full all-tools completion remains the only terminal condition.
CURRICULUM_NAMES = (
    "t0", "logs3", "logs10", "planks4", "wood_budget40", "sticks16",
    "tables6", "table_open", "wood_pick", "wood_pick_held", "cobble1",
    "cobble3", "cobble11", "stone_table_open", "stone_pick",
    "stone_pick_held", "coal1", "coal2", "torch",
    "furnace_table_open", "furnace_item", "furnace_open", "furnace_closed",
    "iron1", "iron6", "ingot1", "ingot6", "smelt_closed",
    "iron_table_open", "iron_pick", "iron_pick_held", "diamond1",
    "diamond3", "diamond_table_open", "diamond_pick", "diamond_pick_held",
    "diamond11", "final_table_open", "diamond_shovel", "diamond_axe",
    "diamond_hoe", "diamond_sword",
)
N_CURRICULUM = len(CURRICULUM_NAMES)

# Fine-stage -> required categorical craft-head value. Raw recipe N is
# categorical value N+1 because value 0 means no craft. Stages absent here
# require no craft. This is reward/diagnostic metadata only: it never masks,
# replaces, or selects a policy action.
REQUIRED_CRAFT_BY_STAGE = {
    2: 1, 3: 1, 4: 2, 5: 3, 7: 4, 13: 5, 17: 6, 19: 7,
    28: 8, 29: 8, 33: 9, 37: 10, 38: 11, 39: 12, 40: 13,
}

# Most options permit only their required recipe (or no craft). Early wood
# conversion is the exception: a legal sticks/table/open-table option may
# first need to convert a retained log into planks. These sets shape sampled
# actions only through reward; they never mask or replace a policy choice.
ALLOWED_CRAFT_BY_STAGE = {
    stage: (action,) for stage, action in REQUIRED_CRAFT_BY_STAGE.items()
}
ALLOWED_CRAFT_BY_STAGE.update({4: (1, 2), 5: (1, 3), 6: (1,)})


def diamond_units(status):
    """Natural diamonds represented by raw diamonds and crafted tools."""
    return (status[:, IX_DIAMOND] + 3 * status[:, IX_DPICK]
            + status[:, IX_DSHOVEL] + 3 * status[:, IX_DAXE]
            + 2 * status[:, IX_DHOE] + 2 * status[:, IX_DSWORD])


def all_tools(status):
    return (status[:, IX_DPICK:IX_DSWORD + 1] > 0).all(dim=1)


def stage_of_best(best, best_diamond_units=None):
    """Deepest completed curriculum milestone for torch tensors."""
    st = torch.zeros(best.shape[0], dtype=torch.int64, device=best.device)
    st[(best[:, IX_LOG] >= 1) | (best[:, IX_PLANK] >= 1)] = 1
    st[best[:, IX_WPICK] >= 1] = 2
    st[(best[:, IX_WPICK] >= 1) & (best[:, IX_COBBLE] >= 3)] = 3
    st[best[:, IX_COAL] >= 1] = 4
    st[best[:, IX_TORCH] >= 1] = 5
    st[best[:, IX_FURN] >= 1] = 6
    st[best[:, IX_IRONORE] >= 6] = 7
    st[best[:, IX_IPICK] >= 1] = 8
    st[best[:, IX_DPICK] >= 1] = 9
    units = diamond_units(best) if best_diamond_units is None \
        else best_diamond_units
    st[units >= 11] = 10
    return st


def stage_of_best_numpy(best, best_diamond_units):
    """NumPy equivalent used by host-side Metal curriculum control."""
    import numpy as np
    st = np.zeros(best.shape[0], dtype=np.int64)
    st[(best[:, IX_LOG] >= 1) | (best[:, IX_PLANK] >= 1)] = 1
    st[best[:, IX_WPICK] >= 1] = 2
    st[(best[:, IX_WPICK] >= 1) & (best[:, IX_COBBLE] >= 3)] = 3
    st[best[:, IX_COAL] >= 1] = 4
    st[best[:, IX_TORCH] >= 1] = 5
    st[best[:, IX_FURN] >= 1] = 6
    st[best[:, IX_IRONORE] >= 6] = 7
    st[best[:, IX_IPICK] >= 1] = 8
    st[best[:, IX_DPICK] >= 1] = 9
    st[best_diamond_units >= 11] = 10
    return st


def curriculum_stage_of_best_numpy(best, best_diamond_units):
    """Fine host-only curriculum cell index, derived from status23 only."""
    import numpy as np
    st = np.zeros(best.shape[0], dtype=np.int64)
    st[best[:, IX_LOG] >= 3] = 1
    st[best[:, IX_LOG] >= 10] = 2
    st[(best[:, IX_LOG] >= 10) & (best[:, IX_PLANK] >= 4)] = 3
    # A historical 40-plank high-water mark remains sufficient, but is not
    # required.  The online stage machine also recognizes 40 current
    # wood-equivalent units, so exploratory conversion into sticks/tables
    # cannot make this frontier impossible.
    st[best[:, IX_PLANK] >= 40] = 4
    st[(best[:, IX_LOG] >= 10) & (best[:, IX_STICK] >= 16)] = 5
    wood = (best[:, IX_LOG] >= 10) & (best[:, IX_STICK] >= 16)
    table = wood & (best[:, IX_TABLE] >= 6)
    table_open = table & (best[:, IX_CONTAINER] >= 1)
    wpick = table_open & (best[:, IX_WPICK] >= 1)
    cob1 = wpick & (best[:, IX_COBBLE] >= 1)
    cob3 = wpick & (best[:, IX_COBBLE] >= 3)
    cob11 = wpick & (best[:, IX_COBBLE] >= 11)
    spick = cob11 & (best[:, IX_SPICK] >= 1)
    coal1 = spick & (best[:, IX_COAL] >= 1)
    coal2 = coal1 & (best[:, IX_COAL] >= 2)
    torch_item = coal2 & (best[:, IX_TORCH] >= 1)
    furnace = torch_item & (best[:, IX_FURN] >= 1)
    furnace_open = furnace & (best[:, IX_CONTAINER] >= 2)
    iron1 = furnace_open & (best[:, IX_IRONORE] >= 1)
    iron6 = iron1 & (best[:, IX_IRONORE] >= 6)
    ingot1 = iron6 & (best[:, IX_INGOT] >= 1)
    ingot6 = ingot1 & (best[:, IX_INGOT] >= 6)
    ipick = ingot6 & (best[:, IX_IPICK] >= 1)
    diamond1 = ipick & (best_diamond_units >= 1)
    diamond3 = diamond1 & (best_diamond_units >= 3)
    dpick = diamond3 & (best[:, IX_DPICK] >= 1)
    diamond11 = dpick & (best_diamond_units >= 11)
    dshovel = diamond11 & (best[:, IX_DSHOVEL] >= 1)
    daxe = dshovel & (best[:, IX_DAXE] >= 1)
    dhoe = daxe & (best[:, IX_DHOE] >= 1)
    dsword = dhoe & (best[:, IX_DSWORD] >= 1)
    for index, reached in ((6, table), (7, table_open), (8, wpick),
                           (10, cob1), (11, cob3), (12, cob11),
                           (14, spick), (16, coal1), (17, coal2),
                           (18, torch_item), (20, furnace),
                           (21, furnace_open), (23, iron1), (24, iron6),
                           (25, ingot1), (26, ingot6), (29, ipick),
                           (31, diamond1), (32, diamond3), (34, dpick),
                           (36, diamond11), (38, dshovel), (39, daxe),
                           (40, dhoe), (41, dsword)):
        st[reached] = index
    return st


def curriculum_stage_of_best(best, best_diamond_units=None):
    """Torch equivalent for uninterrupted evaluator option selection."""
    st = torch.zeros(best.shape[0], dtype=torch.int64, device=best.device)
    units = diamond_units(best) if best_diamond_units is None \
        else best_diamond_units
    st[best[:, IX_LOG] >= 3] = 1
    st[best[:, IX_LOG] >= 10] = 2
    st[(best[:, IX_LOG] >= 10) & (best[:, IX_PLANK] >= 4)] = 3
    st[best[:, IX_PLANK] >= 40] = 4
    st[(best[:, IX_LOG] >= 10) & (best[:, IX_STICK] >= 16)] = 5
    wood = (best[:, IX_LOG] >= 10) & (best[:, IX_STICK] >= 16)
    table = wood & (best[:, IX_TABLE] >= 6)
    table_open = table & (best[:, IX_CONTAINER] >= 1)
    wpick = table_open & (best[:, IX_WPICK] >= 1)
    cob1 = wpick & (best[:, IX_COBBLE] >= 1)
    cob3 = wpick & (best[:, IX_COBBLE] >= 3)
    cob11 = wpick & (best[:, IX_COBBLE] >= 11)
    spick = cob11 & (best[:, IX_SPICK] >= 1)
    coal1 = spick & (best[:, IX_COAL] >= 1)
    coal2 = coal1 & (best[:, IX_COAL] >= 2)
    torch_item = coal2 & (best[:, IX_TORCH] >= 1)
    furnace = torch_item & (best[:, IX_FURN] >= 1)
    furnace_open = furnace & (best[:, IX_CONTAINER] >= 2)
    iron1 = furnace_open & (best[:, IX_IRONORE] >= 1)
    iron6 = iron1 & (best[:, IX_IRONORE] >= 6)
    ingot1 = iron6 & (best[:, IX_INGOT] >= 1)
    ingot6 = ingot1 & (best[:, IX_INGOT] >= 6)
    ipick = ingot6 & (best[:, IX_IPICK] >= 1)
    diamond1 = ipick & (units >= 1)
    diamond3 = diamond1 & (units >= 3)
    dpick = diamond3 & (best[:, IX_DPICK] >= 1)
    diamond11 = dpick & (units >= 11)
    dshovel = diamond11 & (best[:, IX_DSHOVEL] >= 1)
    daxe = dshovel & (best[:, IX_DAXE] >= 1)
    dhoe = daxe & (best[:, IX_DHOE] >= 1)
    dsword = dhoe & (best[:, IX_DSWORD] >= 1)
    for index, reached in ((6, table), (7, table_open), (8, wpick),
                           (10, cob1), (11, cob3), (12, cob11),
                           (14, spick), (16, coal1), (17, coal2),
                           (18, torch_item), (20, furnace),
                           (21, furnace_open), (23, iron1), (24, iron6),
                           (25, ingot1), (26, ingot6), (29, ipick),
                           (31, diamond1), (32, diamond3), (34, dpick),
                           (36, diamond11), (38, dshovel), (39, daxe),
                           (40, dhoe), (41, dsword)):
        st[reached] = index
    return st


def wood_budget_numpy(best, current):
    """Current usable wood in plank units, from public status/history only.

    A placed crafting table is still useful although its inventory item was
    consumed. The historical public container bit accounts for exactly that
    one placed table; no inventory or world state is restored or synthesized.
    """
    placed_table = (best[:, IX_CONTAINER] >= 1).astype(current.dtype)
    return (4 * current[:, IX_LOG] + current[:, IX_PLANK]
            + current[:, IX_STICK] // 2 + 4 * current[:, IX_TABLE]
            + 3 * current[:, IX_WPICK] + 4 * placed_table)


def frontier_retains_material_numpy(frontier, current, best=None):
    """Whether a newly reached frontier is a legal restart for its option.

    Historical highs certify that an ordered event happened, but cannot put a
    consumed ingredient back into a captured environment. These predicates
    therefore use current public status, except that the already-defined
    conservation-safe wood budget also uses public table-placement history.
    """
    import numpy as np
    ok = np.ones(frontier.shape[0], dtype=bool)

    def require(stages, predicate):
        mask = np.isin(frontier, stages)
        ok[mask] &= predicate[mask]

    wpick = current[:, IX_WPICK] >= 1
    spick = current[:, IX_SPICK] >= 1
    ipick = current[:, IX_IPICK] >= 1
    dpick = current[:, IX_DPICK] >= 1
    if best is not None:
        require((4,), wood_budget_numpy(best, current) >= 40)
    require((5,), current[:, IX_STICK] >= 16)
    placed_table = current[:, IX_CONTAINER] == 1
    table_budget = current[:, IX_TABLE] + placed_table.astype(current.dtype)
    require((6,), table_budget >= 6)
    # Opening the table is only a useful wooden-pick restart when the public
    # inventory still contains the recipe inputs.  A policy can otherwise
    # spend every plank on surplus tables in the same decision that opens one.
    require((7,), placed_table & (table_budget >= 6)
            & (current[:, IX_PLANK] >= 3)
            & (current[:, IX_STICK] >= 2))
    require((8, 9), wpick)
    # Cobblestone acquisition must retain all eleven blocks until the table
    # is opened, then the eight-block furnace budget after the stone pick.
    require((10,), wpick & (current[:, IX_COBBLE] >= 1))
    require((11,), wpick & (current[:, IX_COBBLE] >= 3))
    require((12,), wpick & (current[:, IX_COBBLE] >= 11))
    require((13,), wpick & (current[:, IX_CONTAINER] == 1)
            & (current[:, IX_COBBLE] >= 11)
            & (current[:, IX_STICK] >= 2))
    require((14, 15), spick & (current[:, IX_COBBLE] >= 8))
    # Coal1 is a restart for the second-coal mining option.  Retain the
    # policy-earned stone-pick selection as current public state as well as
    # the material budget; otherwise a simultaneous hotbar sample can turn a
    # successful break into a restart holding the wooden pick.
    require((16,), spick & (current[:, IX_HELD] == 274)
            & (current[:, IX_COBBLE] >= 8) & (current[:, IX_COAL] >= 1))
    require((17,), spick & (current[:, IX_COBBLE] >= 8)
            & (current[:, IX_COAL] >= 2))
    require((18,), spick & (current[:, IX_COBBLE] >= 8)
            & (current[:, IX_COAL] >= 1) & (current[:, IX_TORCH] >= 1))
    require((19,), spick & (current[:, IX_CONTAINER] == 1)
            & (current[:, IX_COBBLE] >= 8)
            & (current[:, IX_COAL] >= 1) & (current[:, IX_TORCH] >= 1))
    require((20,), spick & (current[:, IX_FURN] >= 1)
            & (current[:, IX_COAL] >= 1))
    require((21, 22), spick & (current[:, IX_COAL] >= 1))
    require((23,), spick & (current[:, IX_COAL] >= 1)
            & (current[:, IX_IRONORE] >= 1))
    # Preserve one policy-crafted portable table before the long diamond
    # descent. The sampled iron-5 lineage currently has two; requiring one
    # here and through stage 32 prevents later wrong-use/craft behavior from
    # silently making local diamond crafting impossible. This is the shared
    # online progression contract used by trainer and evaluator, not merely a
    # restart filter.
    portable_table = current[:, IX_TABLE] >= 1
    stage24_recraftable_fallback = (
        ~spick & wpick & (current[:, IX_HELD] == 270)
        & (current[:, IX_COBBLE] >= 3) & (current[:, IX_STICK] >= 2))
    require((24,), (spick | stage24_recraftable_fallback)
            & portable_table & (current[:, IX_COAL] >= 1)
            & (current[:, IX_IRONORE] >= 6))

    # Frontier 25 is the first ordered ingot observation, but is not captured
    # until the whole batch is public: v1 snapshots omit live furnace slots.
    require((25, 26, 27), portable_table & (current[:, IX_INGOT] >= 6))
    require((28,), (current[:, IX_CONTAINER] == 1)
            & portable_table
            & (current[:, IX_INGOT] >= 6)
            & (current[:, IX_STICK] >= 2))
    # The first policy-crafted iron pick opens stage 29 while the table GUI
    # and exactly three retained ingots are still public. Stage 29 samples the
    # same recipe a second time. Stage-30 entry and stage-31/32 restart
    # anchors keep both current picks represented so one can absorb
    # mining/ascent wear while the other remains a legal replacement. This is
    # restart eligibility only: after diamond progression, an uninterrupted
    # lane remains in stage 32 when the first pick breaks and the shared
    # online controller continues with one usable held pick. Evaluation never
    # receives a durability reset or synthesized tool.
    require((29,), ipick & portable_table & (current[:, IX_INGOT] >= 3))
    require((30,), portable_table & (current[:, IX_IPICK] >= 2))
    require((31,), (current[:, IX_IPICK] >= 2)
            & portable_table
            & (current[:, IX_DIAMOND] >= 1))
    require((32,), (current[:, IX_IPICK] >= 2)
            & portable_table
            & (current[:, IX_DIAMOND] >= 3))
    require((33,), ipick & (current[:, IX_CONTAINER] == 1)
            & (current[:, IX_DIAMOND] >= 3)
            & (current[:, IX_STICK] >= 2))

    # Represented-unit history prevents reward double payment, while current
    # raw remainders make every ordered tool-craft snapshot executable.
    units = diamond_units_numpy(current)
    require((34, 35), dpick & (units >= 3))
    require((36,), dpick & (current[:, IX_DIAMOND] >= 8)
            & (units >= 11))
    require((37,), dpick & (current[:, IX_CONTAINER] == 1)
            & (current[:, IX_DIAMOND] >= 8)
            & (current[:, IX_STICK] >= 7) & (units >= 11))
    require((38,), dpick & (current[:, IX_DSHOVEL] >= 1)
            & (current[:, IX_CONTAINER] == 1)
            & (current[:, IX_DIAMOND] >= 7)
            & (current[:, IX_STICK] >= 5) & (units >= 11))
    require((39,), dpick & (current[:, IX_DSHOVEL] >= 1)
            & (current[:, IX_DAXE] >= 1)
            & (current[:, IX_CONTAINER] == 1)
            & (current[:, IX_DIAMOND] >= 4)
            & (current[:, IX_STICK] >= 3) & (units >= 11))
    require((40,), dpick & (current[:, IX_DSHOVEL] >= 1)
            & (current[:, IX_DAXE] >= 1) & (current[:, IX_DHOE] >= 1)
            & (current[:, IX_CONTAINER] == 1)
            & (current[:, IX_DIAMOND] >= 2)
            & (current[:, IX_STICK] >= 1) & (units >= 11))
    require((41,), (current[:, IX_DPICK:IX_DSWORD + 1] > 0).all(axis=1)
            & (units >= 11))
    return ok


def curriculum_stage_at_observation_numpy(best, best_diamond_units, current):
    """Recompute a restart option from captured public history and state.

    This deliberately has no snapshot-slot or requested-stage argument.  It
    lets policy-generated restarts use the same status semantics as an
    uninterrupted run while preserving ordered GUI/held-tool events.
    """
    st = curriculum_stage_of_best_numpy(best, best_diamond_units)
    closed = current[:, IX_CONTAINER] == 0
    st[(st == 3) & (wood_budget_numpy(best, current) >= 40)] = 4
    st[(st == 6) & (current[:, IX_CONTAINER] == 1)] = 7
    st[(st == 8) & (current[:, IX_HELD] == 270) & closed] = 9
    st[(st == 12) & (current[:, IX_CONTAINER] == 1)] = 13
    st[(st == 14) & (current[:, IX_HELD] == 274) & closed] = 15
    st[(st == 18) & (current[:, IX_CONTAINER] == 1)] = 19
    # A closed reset observation alone cannot prove when or what GUI closed.
    # Proven stage-22 restart bundles restore their serialized public temporal
    # stage; cold/live decoding advances below only from adjacent 2 -> 0.
    # After six ingots, the current public container disambiguates furnace
    # open, policy-earned closure, and the later crafting-table return.
    st[(st == 26) & closed] = 27
    st[(st == 26) & (current[:, IX_CONTAINER] == 1)] = 28
    st[(st == 29) & (current[:, IX_IPICK] >= 2)
       & (current[:, IX_HELD] == 257) & closed] = 30
    st[(st == 32) & (current[:, IX_CONTAINER] == 1)] = 33
    st[(st == 34) & (current[:, IX_HELD] == 278) & closed] = 35
    st[(st == 36) & (current[:, IX_CONTAINER] == 1)] = 37
    return st


def advance_curriculum_stage_numpy(previous, best, best_diamond_units,
                                    current, prior_current=None):
    """Advance the ordered option state using only public status history.

    Stage 14 records returning to and opening the crafting table after the
    cobblestone lesson.  Elementwise best status alone cannot express that
    temporal ordering because the table was also opened during wood crafting.
    """
    import numpy as np
    base = curriculum_stage_of_best_numpy(best, best_diamond_units)
    initializing = previous < 0
    if initializing.any():
        initialized = curriculum_stage_at_observation_numpy(
            best, best_diamond_units, current)
        previous = previous.copy()
        previous[initializing] = initialized[initializing]
    out = previous.copy()
    closed = current[:, IX_CONTAINER] == 0
    # Consume at most one ordered milestone per observation.  This makes
    # simultaneous but policy-generated craft/interact heads visible as
    # separate curriculum events instead of skipping intermediate cells.
    temporal = ((previous <= 6) | (previous == 8) | (previous == 12) | (previous == 14)
                | (previous == 18) | (previous == 21) | (previous == 26)
                | (previous == 27) | (previous == 29) | (previous == 32)
                | (previous == 34) | (previous == 36))
    # Resource-count milestones are restartable navigation states only after
    # the public GUI signal is closed. A sampled multi-head action can mine a
    # block and open a nearby table in the same decision; retaining that state
    # would teach the next mining option to move while a GUI is open.
    mining_previous = np.isin(previous, (9, 10, 11, 15, 16, 22, 23,
                                          30, 31, 35))
    # Every captured cell must retain the current public material needed by
    # its next option. Historical highs prove achievement but cannot restore
    # an ingredient consumed by another sampled head in the same decision.
    next_budget = frontier_retains_material_numpy(previous + 1, current, best)
    ordinary = (base > previous) & ~temporal \
        & (~mining_previous | closed) & next_budget
    out[ordinary] = previous[ordinary] + 1
    out[(previous == 0) & (best[:, IX_LOG] >= 3) & next_budget] = 1
    out[(previous == 1) & (best[:, IX_LOG] >= 10) & next_budget] = 2
    out[(previous == 2) & (best[:, IX_PLANK] >= 4) & next_budget] = 3
    out[(previous == 3) & (wood_budget_numpy(best, current) >= 40)
        & next_budget] = 4
    out[(previous == 4) & (best[:, IX_STICK] >= 16) & next_budget] = 5
    out[(previous == 5) & (best[:, IX_TABLE] >= 6) & next_budget] = 6
    out[(previous == 6) & (current[:, IX_CONTAINER] == 1)
        & next_budget] = 7
    out[(previous == 8) & (current[:, IX_HELD] == 270) & closed
        & next_budget] = 9
    out[(previous == 12) & (current[:, IX_CONTAINER] == 1)
        & next_budget] = 13
    out[(previous == 14) & (current[:, IX_HELD] == 274) & closed
        & next_budget] = 15
    out[(previous == 18) & (current[:, IX_CONTAINER] == 1)
        & next_budget] = 19
    # A later crafting-table close is not a furnace-close event.  During a
    # live trajectory the shared trainer/evaluator/replay decoder has both
    # adjacent public status observations, so require the exact 2 -> 0
    # transition.  Restart initialization remains derived from captured
    # public history/current status; the bundle loader separately requires a
    # non-migratable proof of this live transition before admitting stage 22.
    if prior_current is None:
        furnace_closed = np.zeros_like(closed)
    else:
        prior_current = np.asarray(prior_current)
        if prior_current.shape != current.shape:
            raise ValueError("prior current status must match current status")
        furnace_closed = ((prior_current[:, IX_CONTAINER] == 2) & closed)
    out[(previous == 21) & furnace_closed & next_budget] = 22
    out[(previous == 26) & closed & next_budget] = 27
    out[(previous == 27) & (current[:, IX_CONTAINER] == 1)
        & next_budget] = 28
    out[(previous == 29) & (current[:, IX_IPICK] >= 2)
        & (current[:, IX_HELD] == 257) & closed
        & next_budget] = 30
    out[(previous == 32) & (current[:, IX_CONTAINER] == 1)
        & next_budget] = 33
    out[(previous == 34) & (current[:, IX_HELD] == 278) & closed
        & next_budget] = 35
    out[(previous == 36) & (current[:, IX_CONTAINER] == 1)
        & next_budget] = 37
    return out


def option_stage_features(option_stage, dtype=torch.float32):
    """Checkpoint-compatible six-feature encoding shared by all runners."""
    phase = option_stage.to(dtype) * (torch.pi / max(N_CURRICULUM - 1, 1))
    return torch.stack((
        option_stage.to(dtype) / max(N_CURRICULUM - 1, 1),
        torch.sin(phase), torch.cos(phase),
        torch.sin(2.0 * phase), torch.cos(2.0 * phase),
        torch.sin(4.0 * phase)), dim=1)


def diamond_units_numpy(status):
    return (status[:, IX_DIAMOND] + 3 * status[:, IX_DPICK]
            + status[:, IX_DSHOVEL] + 3 * status[:, IX_DAXE]
            + 2 * status[:, IX_DHOE] + 2 * status[:, IX_DSWORD])


@dataclass
class DiamondRewardSpec:
    time_cost: float = 0.001
    death_penalty: float = 4.0
    w_log_per: float = 2.0
    # Ten logs certify the acquisition gate. The two subsequent conserved
    # wood-budget options may legally need up to ten more natural logs, so
    # their bounded acquisition shaping extends to twenty total.
    log_clamp: float = 20.0
    w_plank_per: float = 0.5
    plank_clamp: float = 40.0
    w_stick_per: float = 0.5
    stick_clamp: float = 16.0
    w_table_per: float = 2.0
    table_clamp: float = 6.0
    w_plank_first: float = 5.0
    w_stick_first: float = 5.0
    w_table_first: float = 8.0
    w_table_open: float = 8.0
    w_wpick_first: float = 20.0
    w_cobble_per: float = 3.0
    cobble_clamp: float = 15.0
    w_spick_first: float = 12.0
    w_coal_per: float = 10.0
    coal_clamp: float = 2.0
    w_torch_first: float = 20.0
    w_furnace_first: float = 15.0
    # A sampled source/destination slot transition that publicly places the
    # option's required pick in the sampled hotbar destination. This never
    # searches for, selects, or equips an item on the policy's behalf.
    w_tool_swap: float = 3.0
    w_furnace_swap: float = 3.0
    w_furnace_select: float = 3.0
    w_furnace_place: float = 5.0
    w_furnace_open: float = 8.0
    # Closing a crafting-table/furnace GUI requires policy movement beyond
    # its six-block reach (or breaking the block). Pay that public transition
    # once so the subsequent held-tool/navigation option is not a two-event
    # sparse lesson. Merely remaining closed can never repeat this reward.
    w_container_close: float = 5.0
    w_ironore_per: float = 10.0
    ironore_clamp: float = 6.0
    # Option-22 geometry-balanced rehearsal may use only sparse material
    # acquisition plus action-independent public pose/inventory progress.
    # This disables semantic-target, tool-selection, and contact lessons for
    # stage 22 without changing stage 23 or any policy inference path.
    iron_search_novelty_only: float = 0.0
    # A lower-variance option-22 repair may restore credit from the ordinary
    # public semantic camera while remaining action-symmetric.  Centering,
    # centered-streak, and depth-approach records can pay, but sampled attack,
    # tool, craft, and hotbar labels cannot.  No world/geometry identifier or
    # target coordinate enters this reward path.
    iron_search_public_semantic_only: float = 0.0
    w_ingot_per: float = 10.0
    ingot_clamp: float = 6.0
    w_ipick_per: float = 25.0
    ipick_clamp: float = 2.0
    w_diamond_per: float = 20.0
    diamond_clamp: float = 11.0
    w_dpick_first: float = 30.0
    w_dshovel_first: float = 20.0
    w_daxe_first: float = 25.0
    w_dhoe_first: float = 22.0
    w_dsword_first: float = 22.0
    w_all_tools: float = 50.0
    w_tool_select: float = 3.0
    visible_attack: float = 0.20
    visible_center: float = 0.05
    visible_approach: float = 4.0
    # Cold stage-15 traces can expose a semantic coal pixel without ever
    # bringing it to the crosshair. Reward only a new option-local low-water
    # mark of the nearest public coal pixel's screen distance. The first
    # visible observation is a no-pay baseline and the fixed cap prevents
    # staring, revisits, or repeated camera motion from farming reward.
    coal_centering_progress_coef: float = 2.0
    coal_centering_progress_clamp: float = 2.0
    # The measured iron-search failure sees semantic iron pixels but almost
    # never brings them to the crosshair. Reward only a new option-local
    # low-water mark of the nearest public semantic pixel's screen distance
    # to the crosshair. The first visible observation is a no-pay baseline
    # and the cumulative cap prevents centering/staring reward loops.
    iron_centering_progress_coef: float = 2.0
    iron_centering_progress_clamp: float = 2.0
    # Breaking iron requires several consecutive centered decisions. Pay only
    # a new longest public semantic-camera centered streak, never mere
    # repeated occupancy after that record. The first stage/reset observation
    # is a no-pay baseline and the total remains below one ore milestone.
    iron_center_streak_coef: float = 0.25
    iron_center_streak_clamp: float = 2.0
    # Stage 30 has now been measured entering semantic-diamond view without
    # ever bringing it to the crosshair. Mirror the bounded, action-free iron
    # camera lesson for this option only. The first visible observation is a
    # no-pay baseline and a low-water record prevents staring/revisit farming.
    diamond_centering_progress_coef: float = 2.0
    diamond_centering_progress_clamp: float = 2.0
    # Once a local vein leaves no semantic iron visible, reward only new
    # public-pose displacement from the last genuine material acquisition.
    # The per-material cap prevents wandering/revisit loops.
    iron_search_progress_coef: float = 0.5
    iron_search_progress_clamp: float = 3.0
    iron_tunnel_cobble_per: float = 0.0625
    iron_tunnel_cobble_clamp: float = 64.0
    furnace_return_cobble_per: float = 0.25
    furnace_return_cobble_clamp: float = 32.0
    # The measured first-diamond option productively excavates at Y ~= 17 but
    # does not descend: its downward pitch is paired with sampled backward and
    # jump actions. Pay only new public current-cobblestone highs while the
    # iron pick is held, the public camera is pitched down above diamond depth,
    # and no semantic diamond is visible. The entry observation is a no-pay
    # baseline and the fixed span remains below the diamond1 milestone.
    # Keep the fixed eight-point pool, but spread it across 64 productive
    # blocks. The measured units-9 stage-35 continuation exhausted the former
    # 32-block span without semantic contact while continuing to excavate.
    diamond_search_cobble_per: float = 0.125
    diamond_search_cobble_clamp: float = 64.0
    # A four-tick decision can break stone and move beyond its delayed drop,
    # leaving current cobblestone unchanged. Public diamond-pick durability
    # still certifies the productive break. Reward only strict new durability
    # highs at stage 35, with the same fixed eight-point pool as the cobble
    # lesson. Tool replacement, damage rollback, and replay cannot repay it.
    diamond_search_damage_per: float = 0.125
    diamond_search_damage_clamp: float = 64.0
    # The proof-backed stage-35 reservoir covered broad x/z public poses but
    # only four of eight public yaw bins.  Pay each newly observed heading bin
    # once, after the reset observation establishes a no-pay baseline.  This
    # target-free lesson does not inspect actions, blocks, or ore geometry and
    # its seven-bin pool (the baseline bin is excluded) is below one diamond.
    diamond_search_yaw_novelty_per: float = 0.25
    diamond_search_yaw_novelty_clamp: float = 7.0
    digprog_coef: float = 0.005
    # Paid only for a newly reached public-pose low-water mark.  This is
    # bounded by the world's vertical extent, so it cannot reward idling or
    # repeated horizontal movement during the long natural-resource searches.
    descend_coef: float = 1.0
    diamond_depth_coef: float = 0.40
    hold_tool: float = 0.02
    # Penalize a sampled nonzero craft choice that is not the current
    # option's recipe. The charge is capped per option, so this can teach the
    # no-craft choice during mining without becoming an unbounded time cost.
    # Keep the total option-local cost bounded at ten, below the multi-item
    # milestones it protects. The earlier 0.02 x 500 lesson was too diffuse:
    # hier80 sampled a wrong craft on roughly 75% of stage-14 decisions and
    # could consume its exact eight-cobblestone furnace budget on action one.
    # Concentrating the unchanged cap makes that irreversible sampled action
    # visible to PPO before every fresh frontier is spoiled.
    wrong_craft_penalty: float = 0.20
    wrong_craft_clamp: float = 50.0
    wrong_tool_select_penalty: float = 0.02
    wrong_tool_select_clamp: float = 500.0
    # Mining makes the attack head nearly deterministic. During a measured
    # table/furnace navigation or closure option that action can destroy the
    # only workstation needed by the next predicate. A 0.02 charge remained
    # below the 0.01 summed-head entropy pressure in hier79: stage-14 attack
    # rose to 0.69 and none of 15 episodes retained the table. Concentrate
    # the same bounded ten-point lesson into the first 50 destructive samples
    # so PPO sees it before the workstation is lost. This never masks or
    # changes the sampled attack action.
    wrong_attack_penalty: float = 0.20
    wrong_attack_clamp: float = 50.0
    # Public-history homing uses unclipped distance in blocks to the player's
    # pose at the last confirmed workstation open. Policy inputs remain
    # bounded separately. It pays only a new option-local distance low-water
    # mark and is hard-capped, so movement cannot form a reward loop.
    homing_progress_coef: float = 0.25
    homing_progress_clamp: float = 8.0
    # Stages 20 and 21 begin with a public workstation GUI open at its
    # remembered player pose. Reward only new high-water distance from the
    # matching table/furnace anchor while that GUI remains open, up to the
    # six-block close threshold. This teaches movement, not destruction; the
    # public close transition remains the ordered milestone.
    disengage_progress_coef: float = 0.5
    disengage_progress_clamp: float = 3.0
    # The second-coal option begins at a just-broken ore block and otherwise
    # has no learning signal until another natural coal is exposed.  Reward a
    # small, bounded number of additional public cobblestone inventory gains
    # so productive tunnelling can bridge that sparse interval.  This is not
    # a block-position oracle and remains well below the coal2 milestone.
    coal2_search_cobble_per: float = 0.5
    coal2_search_cobble_clamp: float = 8.0

    @staticmethod
    def resolve(path=None):
        spec = DiamondRewardSpec()
        if path:
            with open(path) as f:
                values = json.load(f)
            for key, value in values.items():
                if not hasattr(spec, key):
                    raise KeyError(f"unknown diamond reward field {key!r}")
                setattr(spec, key, float(value))
        return spec

    def dump(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2, sort_keys=True)
            f.write("\n")


class DiamondReward:
    """MPS-safe reward calculator with no data-dependent Python branches."""

    def __init__(self, n_envs, device, spec):
        self.n = n_envs
        self.dev = device
        self.spec = spec
        self.best = torch.zeros((n_envs, 23), dtype=torch.int32, device=device)
        self.best_diamond_units = torch.zeros(
            n_envs, dtype=torch.int32, device=device)
        self.flag_table = torch.zeros(n_envs, dtype=torch.bool, device=device)
        self.flag_furnace = torch.zeros(n_envs, dtype=torch.bool, device=device)
        self.flag_all_tools = torch.zeros(
            n_envs, dtype=torch.bool, device=device)
        self.flag_return_table = torch.zeros(
            n_envs, dtype=torch.bool, device=device)
        self.open_paid_stage = torch.full(
            (n_envs,), -1, dtype=torch.int64, device=device)
        self.selection_paid_stage = torch.full(
            (n_envs,), -1, dtype=torch.int64, device=device)
        self.swap_paid_stage = torch.full(
            (n_envs,), -1, dtype=torch.int64, device=device)
        self.close_paid_stage = torch.full(
            (n_envs,), -1, dtype=torch.int64, device=device)
        self.placement_paid_stage = torch.full(
            (n_envs,), -1, dtype=torch.int64, device=device)
        self.prev_container = torch.zeros(
            n_envs, dtype=torch.int32, device=device)
        self.prev_held = torch.full(
            (n_envs,), -1, dtype=torch.int32, device=device)
        self.prev_dig = torch.zeros(n_envs, device=device)
        self.prev_y = torch.zeros(n_envs, device=device)
        self.min_y = torch.full((n_envs,), 1e9, device=device)
        self.last_descend_pay = torch.zeros(n_envs, device=device)
        self.last_diamond_depth_pay = torch.zeros(n_envs, device=device)
        self.best_target_depth = torch.full((n_envs,), 255, dtype=torch.int32,
                                            device=device)
        self.best_iron_center_distance = torch.full(
            (n_envs,), 1e9, device=device)
        self.best_coal_center_distance = torch.full(
            (n_envs,), 1e9, device=device)
        self.coal_centering_reward_paid = torch.zeros(n_envs, device=device)
        self.last_coal_centering_pay = torch.zeros(n_envs, device=device)
        self.iron_centering_reward_paid = torch.zeros(n_envs, device=device)
        self.last_iron_centering_pay = torch.zeros(n_envs, device=device)
        self.iron_center_streak = torch.zeros(
            n_envs, dtype=torch.int32, device=device)
        self.best_iron_center_streak = torch.zeros(
            n_envs, dtype=torch.int32, device=device)
        self.iron_center_streak_reward_paid = torch.zeros(n_envs, device=device)
        self.last_iron_center_streak_pay = torch.zeros(n_envs, device=device)
        self.best_diamond_center_distance = torch.full(
            (n_envs,), 1e9, device=device)
        self.diamond_centering_reward_paid = torch.zeros(
            n_envs, device=device)
        self.last_diamond_centering_pay = torch.zeros(n_envs, device=device)
        # Public current-inventory high water. A genuine new iron item opens
        # one new bounded camera lesson; spending or dropping iron cannot
        # replay an older material level.
        self.best_current_iron_ore = torch.full(
            (n_envs,), -1, dtype=torch.int32, device=device)
        self.iron_search_anchor = torch.zeros(
            (n_envs, 2), dtype=torch.float32, device=device)
        self.best_iron_search_distance = torch.zeros(n_envs, device=device)
        self.iron_search_reward_paid = torch.zeros(n_envs, device=device)
        self.last_iron_search_pay = torch.zeros(n_envs, device=device)
        self.best_current_iron_tunnel_cobble = torch.full(
            (n_envs,), -1, dtype=torch.int32, device=device)
        self.iron_tunnel_cobble_paid = torch.zeros(
            n_envs, dtype=torch.int32, device=device)
        self.last_iron_tunnel_pay = torch.zeros(n_envs, device=device)
        self.best_diamond_search_cobble = torch.full(
            (n_envs,), -1, dtype=torch.int32, device=device)
        self.diamond_search_cobble_paid = torch.zeros(
            n_envs, dtype=torch.int32, device=device)
        self.last_diamond_search_cobble_pay = torch.zeros(
            n_envs, device=device)
        self.best_diamond_search_damage = torch.full(
            (n_envs,), -1, dtype=torch.int32, device=device)
        self.diamond_search_damage_paid = torch.zeros(
            n_envs, dtype=torch.int32, device=device)
        self.last_diamond_search_damage_pay = torch.zeros(
            n_envs, device=device)
        self.diamond_search_seen_yaw = torch.zeros(
            n_envs, dtype=torch.int64, device=device)
        self.diamond_search_yaw_novelty_paid = torch.zeros(
            n_envs, dtype=torch.int32, device=device)
        self.last_diamond_search_yaw_novelty_pay = torch.zeros(
            n_envs, device=device)
        screen_y = torch.arange(36, dtype=torch.float32, device=device)[:, None]
        screen_x = torch.arange(64, dtype=torch.float32, device=device)[None, :]
        max_center_distance = ((max(CX, 63 - CX) ** 2
                               + max(CY, 35 - CY) ** 2) ** 0.5)
        self.normalized_center_distance = torch.sqrt(
            (screen_x - CX).square() + (screen_y - CY).square()
        ) / max_center_distance
        self.prev_stage = torch.full((n_envs,), -1, dtype=torch.int64,
                                     device=device)
        self.wrong_craft_count = torch.zeros(
            n_envs, dtype=torch.int32, device=device)
        self.wrong_tool_select_count = torch.zeros(
            n_envs, dtype=torch.int32, device=device)
        self.wrong_attack_count = torch.zeros(
            n_envs, dtype=torch.int32, device=device)
        self.best_homing_distance = torch.full(
            (n_envs,), 1e9, device=device)
        self.homing_reward_paid = torch.zeros(n_envs, device=device)
        self.last_homing_pay = torch.zeros(n_envs, device=device)
        self.best_disengage_distance = torch.full(
            (n_envs,), -1.0, device=device)
        self.disengage_reward_paid = torch.zeros(n_envs, device=device)
        self.last_disengage_pay = torch.zeros(n_envs, device=device)
        self.coal2_search_cobble_paid = torch.zeros(
            n_envs, dtype=torch.int32, device=device)
        self.best_furnace_return_cobble = torch.full(
            (n_envs,), -1, dtype=torch.int32, device=device)
        self.furnace_return_cobble_paid = torch.zeros(
            n_envs, dtype=torch.int32, device=device)
        self.last_furnace_return_cobble_pay = torch.zeros(
            n_envs, device=device)

    def reset(self, idx, historical_best=None,
              historical_diamond_units=None, workstation_features=None,
              workstation_homing_state=None):
        """Reset lanes, optionally restoring consumed progression history.

        `historical_best` is curriculum bookkeeping from a policy-generated
        snapshot.  It is not written into the environment or policy input.
        """
        if historical_best is None:
            self.best[idx] = 0
            self.best_diamond_units[idx] = 0
        else:
            self.best[idx] = historical_best
            if historical_diamond_units is None:
                self.best_diamond_units[idx] = diamond_units(historical_best)
            else:
                # Elementwise inventory highs can contain raw diamonds from
                # before a craft and the resulting tool from afterward. Only
                # the separately observed represented-units high is
                # conservation-safe across that consumption boundary.
                self.best_diamond_units[idx] = historical_diamond_units.to(
                    device=self.dev, dtype=torch.int32)
        self.flag_table[idx] = self.best[idx, IX_CONTAINER] == 1
        self.flag_furnace[idx] = self.best[idx, IX_CONTAINER] == 2
        self.flag_all_tools[idx] = all_tools(self.best[idx])
        self.flag_return_table[idx] = False
        self.open_paid_stage[idx] = -1
        self.selection_paid_stage[idx] = -1
        self.swap_paid_stage[idx] = -1
        self.close_paid_stage[idx] = -1
        self.placement_paid_stage[idx] = -1
        self.prev_container[idx] = self.best[idx, IX_CONTAINER]
        self.prev_held[idx] = -1
        self.prev_dig[idx] = 1e9
        self.prev_y[idx] = -1e9
        # The first observation after any reset establishes the depth record;
        # it must never earn a synthetic descent reward.  This sentinel works
        # for both t0 and policy-captured frontier snapshots.
        self.min_y[idx] = 1e9
        self.last_descend_pay[idx] = 0.0
        self.last_diamond_depth_pay[idx] = 0.0
        self.best_target_depth[idx] = 255
        self.best_iron_center_distance[idx] = 1e9
        self.best_coal_center_distance[idx] = 1e9
        self.coal_centering_reward_paid[idx] = 0.0
        self.last_coal_centering_pay[idx] = 0.0
        self.iron_centering_reward_paid[idx] = 0.0
        self.last_iron_centering_pay[idx] = 0.0
        self.iron_center_streak[idx] = 0
        self.best_iron_center_streak[idx] = 0
        self.iron_center_streak_reward_paid[idx] = 0.0
        self.last_iron_center_streak_pay[idx] = 0.0
        self.best_diamond_center_distance[idx] = 1e9
        self.diamond_centering_reward_paid[idx] = 0.0
        self.last_diamond_centering_pay[idx] = 0.0
        self.best_current_iron_ore[idx] = -1
        self.iron_search_anchor[idx] = 0.0
        self.best_iron_search_distance[idx] = 0.0
        self.iron_search_reward_paid[idx] = 0.0
        self.last_iron_search_pay[idx] = 0.0
        self.best_current_iron_tunnel_cobble[idx] = -1
        self.iron_tunnel_cobble_paid[idx] = 0
        self.last_iron_tunnel_pay[idx] = 0.0
        self.best_diamond_search_cobble[idx] = -1
        self.diamond_search_cobble_paid[idx] = 0
        self.last_diamond_search_cobble_pay[idx] = 0.0
        self.best_diamond_search_damage[idx] = -1
        self.diamond_search_damage_paid[idx] = 0
        self.last_diamond_search_damage_pay[idx] = 0.0
        self.diamond_search_seen_yaw[idx] = 0
        self.diamond_search_yaw_novelty_paid[idx] = 0
        self.last_diamond_search_yaw_novelty_pay[idx] = 0.0
        self.prev_stage[idx] = -1
        self.wrong_craft_count[idx] = 0
        self.wrong_tool_select_count[idx] = 0
        self.wrong_attack_count[idx] = 0
        self.homing_reward_paid[idx] = 0.0
        self.last_homing_pay[idx] = 0.0
        self.disengage_reward_paid[idx] = 0.0
        self.last_disengage_pay[idx] = 0.0
        self.coal2_search_cobble_paid[idx] = 0
        self.best_furnace_return_cobble[idx] = -1
        self.furnace_return_cobble_paid[idx] = 0
        self.last_furnace_return_cobble_pay[idx] = 0.0
        self.best_homing_distance[idx] = 1e9
        self.best_disengage_distance[idx] = -1.0
        if workstation_homing_state is not None:
            homing = workstation_homing_state.to(self.dev)
            valid = homing[:, 0] > 0.5
            distance = torch.sqrt(homing[:, 1].square()
                                  + homing[:, 2].square())
            self.best_homing_distance[idx] = torch.where(
                valid, distance, torch.full_like(distance, 1e9))
            self.best_disengage_distance[idx] = torch.where(
                valid, distance, torch.full_like(distance, -1.0))

    def step(self, status, cam, depth, acts, pose, scal, done,
             fine_stage=None, workstation_features=None,
             workstation_homing_state=None, inventory=None):
        del scal
        s = self.spec
        new = torch.maximum(self.best, status)
        r = torch.full((status.shape[0],), -s.time_cost, device=self.dev)
        if fine_stage is None:
            fine_stage = curriculum_stage_of_best(new, diamond_units(new))

        stage_changed = fine_stage != self.prev_stage
        iron_option = (fine_stage == 22) | (fine_stage == 23)
        targetless_iron_search = ((fine_stage == 22)
                                  & (s.iron_search_novelty_only > 0.5))
        public_semantic_iron_search = (
            (fine_stage == 22)
            & (s.iron_search_public_semantic_only > 0.5))
        action_symmetric_iron_search = (
            targetless_iron_search | public_semantic_iron_search)
        # Camera-only semantic credit and action-conditioned contact are
        # deliberately separate.  The former reads only post-step public
        # camera/depth observations; the latter remains disabled in either
        # action-symmetric option-22 repair mode.
        iron_camera_option = iron_option & ~targetless_iron_search
        iron_action_target_option = (
            iron_option & ~action_symmetric_iron_search)
        material_baseline = stage_changed | (self.best_current_iron_ore < 0)
        new_iron_material = (iron_option & ~material_baseline
                             & (status[:, IX_IRONORE]
                                > self.best_current_iron_ore))
        camera_lesson_reset = stage_changed | new_iron_material
        self.last_homing_pay.zero_()
        self.last_disengage_pay.zero_()
        self.last_coal_centering_pay.zero_()
        self.last_iron_centering_pay.zero_()
        self.last_diamond_search_damage_pay.zero_()
        self.last_diamond_search_yaw_novelty_pay.zero_()
        self.last_iron_center_streak_pay.zero_()
        self.last_diamond_centering_pay.zero_()
        self.last_iron_search_pay.zero_()
        self.last_iron_tunnel_pay.zero_()
        self.last_diamond_search_cobble_pay.zero_()
        self.last_furnace_return_cobble_pay.zero_()
        self.last_descend_pay.zero_()
        self.last_diamond_depth_pay.zero_()
        self.wrong_craft_count = torch.where(
            stage_changed, torch.zeros_like(self.wrong_craft_count),
            self.wrong_craft_count)
        self.wrong_tool_select_count = torch.where(
            stage_changed, torch.zeros_like(self.wrong_tool_select_count),
            self.wrong_tool_select_count)
        self.wrong_attack_count = torch.where(
            stage_changed, torch.zeros_like(self.wrong_attack_count),
            self.wrong_attack_count)
        self.homing_reward_paid = torch.where(
            stage_changed, torch.zeros_like(self.homing_reward_paid),
            self.homing_reward_paid)
        self.disengage_reward_paid = torch.where(
            stage_changed, torch.zeros_like(self.disengage_reward_paid),
            self.disengage_reward_paid)
        self.coal2_search_cobble_paid = torch.where(
            stage_changed,
            torch.zeros_like(self.coal2_search_cobble_paid),
            self.coal2_search_cobble_paid)
        furnace_tunnel_baseline = (stage_changed
                                   | (self.best_furnace_return_cobble < 0))
        self.best_furnace_return_cobble = torch.where(
            furnace_tunnel_baseline, status[:, IX_COBBLE],
            self.best_furnace_return_cobble)
        self.furnace_return_cobble_paid = torch.where(
            furnace_tunnel_baseline,
            torch.zeros_like(self.furnace_return_cobble_paid),
            self.furnace_return_cobble_paid)
        self.iron_centering_reward_paid = torch.where(
            camera_lesson_reset,
            torch.zeros_like(self.iron_centering_reward_paid),
            self.iron_centering_reward_paid)
        self.coal_centering_reward_paid = torch.where(
            stage_changed,
            torch.zeros_like(self.coal_centering_reward_paid),
            self.coal_centering_reward_paid)
        self.best_coal_center_distance = torch.where(
            stage_changed,
            torch.full_like(self.best_coal_center_distance, 1e9),
            self.best_coal_center_distance)
        self.iron_center_streak_reward_paid = torch.where(
            camera_lesson_reset,
            torch.zeros_like(self.iron_center_streak_reward_paid),
            self.iron_center_streak_reward_paid)
        self.iron_center_streak = torch.where(
            camera_lesson_reset, torch.zeros_like(self.iron_center_streak),
            self.iron_center_streak)
        self.best_iron_center_streak = torch.where(
            camera_lesson_reset,
            torch.zeros_like(self.best_iron_center_streak),
            self.best_iron_center_streak)
        self.best_iron_center_distance = torch.where(
            camera_lesson_reset,
            torch.full_like(self.best_iron_center_distance, 1e9),
            self.best_iron_center_distance)
        self.diamond_centering_reward_paid = torch.where(
            stage_changed,
            torch.zeros_like(self.diamond_centering_reward_paid),
            self.diamond_centering_reward_paid)
        self.best_diamond_center_distance = torch.where(
            stage_changed,
            torch.full_like(self.best_diamond_center_distance, 1e9),
            self.best_diamond_center_distance)
        self.best_current_iron_ore = torch.where(
            material_baseline, status[:, IX_IRONORE],
            torch.maximum(self.best_current_iron_ore,
                          status[:, IX_IRONORE]))
        pose_xz = torch.stack((pose[:, 0], pose[:, 2]), dim=1)
        self.iron_search_anchor = torch.where(
            camera_lesson_reset[:, None], pose_xz,
            self.iron_search_anchor)
        self.best_iron_search_distance = torch.where(
            camera_lesson_reset,
            torch.zeros_like(self.best_iron_search_distance),
            self.best_iron_search_distance)
        self.iron_search_reward_paid = torch.where(
            camera_lesson_reset,
            torch.zeros_like(self.iron_search_reward_paid),
            self.iron_search_reward_paid)
        tunnel_baseline = (camera_lesson_reset
                           | (self.best_current_iron_tunnel_cobble < 0))
        self.best_current_iron_tunnel_cobble = torch.where(
            tunnel_baseline, status[:, IX_COBBLE],
            self.best_current_iron_tunnel_cobble)
        self.iron_tunnel_cobble_paid = torch.where(
            tunnel_baseline,
            torch.zeros_like(self.iron_tunnel_cobble_paid),
            self.iron_tunnel_cobble_paid)
        diamond_tunnel_baseline = (stage_changed
                                   | (self.best_diamond_search_cobble < 0))
        self.best_diamond_search_cobble = torch.where(
            diamond_tunnel_baseline, status[:, IX_COBBLE],
            self.best_diamond_search_cobble)
        self.diamond_search_cobble_paid = torch.where(
            diamond_tunnel_baseline,
            torch.zeros_like(self.diamond_search_cobble_paid),
            self.diamond_search_cobble_paid)
        self.diamond_search_seen_yaw = torch.where(
            stage_changed, torch.zeros_like(self.diamond_search_seen_yaw),
            self.diamond_search_seen_yaw)
        self.diamond_search_yaw_novelty_paid = torch.where(
            stage_changed,
            torch.zeros_like(self.diamond_search_yaw_novelty_paid),
            self.diamond_search_yaw_novelty_paid)
        craft = acts[:, 6]
        legal_craft = craft == 0
        for option, actions in ALLOWED_CRAFT_BY_STAGE.items():
            option_legal = torch.zeros_like(legal_craft)
            for action in actions:
                option_legal |= craft == action
            legal_craft |= (fine_stage == option) & option_legal
        # Target-free option-22 rehearsal must be action-symmetric. Its sparse
        # post-step material result and public progress are sufficient credit;
        # sampled craft labels neither earn nor lose reward in this mode.
        wrong_craft = ~legal_craft & ~action_symmetric_iron_search
        wrong_craft_charged = wrong_craft & (
            self.wrong_craft_count < int(s.wrong_craft_clamp))
        r -= wrong_craft_charged.float() * s.wrong_craft_penalty
        self.wrong_craft_count += wrong_craft_charged.to(torch.int32)

        attack = acts[:, 4] == 1
        # Teach only measured failures: attack can destroy the table during
        # the stage-18 return, the newly placed furnace during stage 20, or
        # the open furnace during its measured stage-21 closure stall.
        destructive_attack_option = ((fine_stage == 18)
                                     | (fine_stage == 14)
                                     | (fine_stage == 20)
                                     | (fine_stage == 21))
        wrong_attack = attack & destructive_attack_option
        wrong_attack_charged = wrong_attack & (
            self.wrong_attack_count < int(s.wrong_attack_clamp))
        r -= wrong_attack_charged.float() * s.wrong_attack_penalty
        self.wrong_attack_count += wrong_attack_charged.to(torch.int32)

        # Only measured workstation-return failures are shaped.  The input
        # is derived agent history (valid + egocentric relative vector), not a
        # block coordinate or environment lookup.  Establish a no-pay
        # baseline on entry/reset and reward only new distance minima.
        if workstation_homing_state is not None:
            homing = workstation_homing_state.to(self.dev)
            # Stage 32 is the now-measured second table-return failure after
            # the sampled policy mines three diamonds. It uses the identical
            # agent-owned public table anchor as stage 18. No world/block
            # coordinate, action, or trainer slot identity enters the signal.
            table_return = (fine_stage == 18) | (fine_stage == 32)
            furnace_return = fine_stage == 24
            table_distance = torch.sqrt(
                homing[:, 1].square() + homing[:, 2].square())
            furnace_distance = torch.sqrt(
                homing[:, 4].square() + homing[:, 5].square())
            homing_distance = torch.where(
                furnace_return, furnace_distance, table_distance)
            homing_valid = ((table_return & (homing[:, 0] > 0.5))
                            | (furnace_return & (homing[:, 3] > 0.5)))
            baseline = stage_changed | (self.best_homing_distance > 1e8)
            homing_progress = (self.best_homing_distance
                               - homing_distance).clamp(min=0.0)
            homing_progress = torch.where(
                homing_valid & ~baseline, homing_progress,
                torch.zeros_like(homing_progress))
            homing_pay = torch.minimum(
                homing_progress * s.homing_progress_coef,
                (s.homing_progress_clamp
                 - self.homing_reward_paid).clamp(min=0.0))
            r += homing_pay
            self.last_homing_pay.copy_(homing_pay)
            self.homing_reward_paid += homing_pay
            candidate = torch.where(
                homing_valid, homing_distance,
                torch.full_like(homing_distance, 1e9))
            self.best_homing_distance = torch.where(
                baseline, candidate,
                torch.minimum(self.best_homing_distance, candidate))

            # The measured stage-24 return begins below a furnace with no
            # visible workstation and learned jump probability collapsed to
            # zero. Bridge only genuine upward excavation: a new public
            # current-cobble high while the public furnace-relative vertical
            # feature points above and the public camera pitch looks upward.
            # No sampled action participates. First observation is a no-pay
            # baseline, and inventory drop/revisit cannot replay a high.
            features = (workstation_features.to(self.dev)
                        if torch.is_tensor(workstation_features) else
                        torch.as_tensor(workstation_features,
                                        dtype=torch.float32,
                                        device=self.dev)) \
                if workstation_features is not None else None
            furnace_visible = ((cam == 61) | (cam == 62)).flatten(1).any(1)
            furnace_above = (features[:, 8] > 0.05) \
                if features is not None else torch.zeros_like(furnace_return)
            upward_view = pose[:, 4] < -20.0
            furnace_cobble_delta = (
                status[:, IX_COBBLE] - self.best_furnace_return_cobble) \
                .clamp(min=0)
            furnace_cobble_remaining = (
                int(s.furnace_return_cobble_clamp)
                - self.furnace_return_cobble_paid).clamp(min=0)
            furnace_cobble_blocks = torch.minimum(
                furnace_cobble_delta, furnace_cobble_remaining)
            furnace_cobble_blocks = torch.where(
                furnace_return & (homing[:, 3] > 0.5) & furnace_above
                & upward_view & ~furnace_visible
                & ~furnace_tunnel_baseline,
                furnace_cobble_blocks,
                torch.zeros_like(furnace_cobble_blocks))
            furnace_cobble_pay = (furnace_cobble_blocks.float()
                                   * s.furnace_return_cobble_per)
            r += furnace_cobble_pay
            self.last_furnace_return_cobble_pay.copy_(furnace_cobble_pay)
            self.furnace_return_cobble_paid += furnace_cobble_blocks
            self.best_furnace_return_cobble = torch.maximum(
                self.best_furnace_return_cobble, status[:, IX_COBBLE])

            # Workstation disengagement is the inverse public-memory lesson:
            # while the matching GUI is still open, pay only a new distance
            # high-water mark. Stage 20 uses the table anchor (columns 0..2),
            # while the measured stage-21 and post-smelt stage-26 closure
            # stalls use the furnace anchor. For the furnace, use backward
            # displacement from the
            # player's public yaw at the opening transition (column 7), not
            # direction-free xz distance from the open pose: only the former
            # identifies the already-traversed, normally navigable direction
            # away from the block without storing a hidden block coordinate.
            # Closure or an invalid anchor pays nothing. The cumulative cap
            # prevents away/back reward loops.
            furnace_disengage = ((fine_stage == 21) | (fine_stage == 26))
            table_disengage = ((fine_stage == 14) | (fine_stage == 20)
                               | (fine_stage == 34) | (fine_stage == 35))
            disengage_distance = torch.where(
                furnace_disengage,
                homing[:, 7].clamp(min=0.0),
                homing_distance)
            disengage_valid = (((homing[:, 0] > 0.5)
                                & table_disengage
                                & (status[:, IX_CONTAINER] == 1))
                               | ((homing[:, 3] > 0.5)
                                  & furnace_disengage
                                  & (status[:, IX_CONTAINER] == 2)))
            disengage_baseline = (stage_changed
                                  | (self.best_disengage_distance < 0.0))
            disengage_progress = (disengage_distance
                                  - self.best_disengage_distance).clamp(min=0.0)
            disengage_progress = torch.where(
                disengage_valid & ~disengage_baseline, disengage_progress,
                torch.zeros_like(disengage_progress))
            disengage_pay = torch.minimum(
                disengage_progress * s.disengage_progress_coef,
                (s.disengage_progress_clamp
                 - self.disengage_reward_paid).clamp(min=0.0))
            r += disengage_pay
            self.last_disengage_pay.copy_(disengage_pay)
            self.disengage_reward_paid += disengage_pay
            disengage_candidate = torch.where(
                disengage_valid, disengage_distance,
                torch.full_like(disengage_distance, -1.0))
            self.best_disengage_distance = torch.where(
                disengage_baseline, disengage_candidate,
                torch.maximum(self.best_disengage_distance,
                              disengage_candidate))
        else:
            self.best_homing_distance = torch.where(
                stage_changed, torch.full_like(self.best_homing_distance, 1e9),
                self.best_homing_distance)
            self.best_disengage_distance = torch.where(
                stage_changed,
                torch.full_like(self.best_disengage_distance, -1.0),
                self.best_disengage_distance)

        def capped_delta(ix, cap):
            return (new[:, ix].clamp(max=int(cap))
                    - self.best[:, ix].clamp(max=int(cap))).float()

        def at(*stages):
            mask = torch.zeros_like(fine_stage, dtype=torch.bool)
            for value in stages:
                mask |= fine_stage == value
            return mask.float()

        # Pay only the milestone immediately in front of the public-history
        # option.  Legal but out-of-order crafts (notably furnaces while the
        # stone-pick lesson is active) must not outbid the intended frontier.
        r += capped_delta(IX_LOG, s.log_clamp) * s.w_log_per \
            * at(0, 1, 3)
        r += capped_delta(IX_PLANK, s.plank_clamp) * s.w_plank_per \
            * at(2, 3)
        r += capped_delta(IX_STICK, s.stick_clamp) * s.w_stick_per * at(4)
        r += capped_delta(IX_TABLE, s.table_clamp) * s.w_table_per * at(5)
        firsts = (
            (IX_PLANK, s.w_plank_first, (2,)),
            (IX_STICK, s.w_stick_first, (4,)),
            (IX_TABLE, s.w_table_first, (5,)),
            (IX_WPICK, s.w_wpick_first, (7,)),
            (IX_SPICK, s.w_spick_first, (13,)),
            (IX_TORCH, s.w_torch_first, (17,)),
            (IX_FURN, s.w_furnace_first, (19,)),
            (IX_DPICK, s.w_dpick_first, (33,)),
            (IX_DSHOVEL, s.w_dshovel_first, (37,)),
            (IX_DAXE, s.w_daxe_first, (38,)),
            (IX_DHOE, s.w_dhoe_first, (39,)),
            (IX_DSWORD, s.w_dsword_first, (40,)),
        )
        for ix, weight, stages in firsts:
            gained = (self.best[:, ix].eq(0) & new[:, ix].gt(0)).float()
            r += gained * weight * at(*stages)
        r += capped_delta(IX_COBBLE, s.cobble_clamp) * s.w_cobble_per \
            * at(9, 10, 11)
        r += capped_delta(IX_COAL, s.coal_clamp) * s.w_coal_per \
            * at(15, 16)
        new_search_cobble = (new[:, IX_COBBLE] - self.best[:, IX_COBBLE]) \
            .clamp(min=0)
        search_remaining = (int(s.coal2_search_cobble_clamp)
                            - self.coal2_search_cobble_paid).clamp(min=0)
        search_paid = torch.minimum(new_search_cobble, search_remaining) \
            * ((fine_stage == 16) & ~stage_changed).to(torch.int32)
        r += search_paid.float() * s.coal2_search_cobble_per
        self.coal2_search_cobble_paid += search_paid
        r += capped_delta(IX_IRONORE, s.ironore_clamp) * s.w_ironore_per \
            * at(22, 23)
        r += capped_delta(IX_INGOT, s.ingot_clamp) * s.w_ingot_per \
            * at(24, 25)
        r += capped_delta(IX_IPICK, s.ipick_clamp) * s.w_ipick_per * at(28)

        interact = acts[:, 7] == 1
        use = acts[:, 5] == 1
        table_now = status[:, IX_CONTAINER] == 1
        furnace_now = status[:, IX_CONTAINER] == 2
        open_option = at(6, 12, 18, 27, 32, 36).bool()
        opened = table_now & interact & open_option \
            & (self.open_paid_stage != fine_stage)
        r += opened.float() * s.w_table_open
        self.open_paid_stage = torch.where(
            opened, fine_stage, self.open_paid_stage)
        # Stage 20 starts from a policy-crafted furnace item while the table
        # GUI is open. Selecting its hotbar slot and using it can place the
        # only furnace in the same decision, so post-step held state cannot
        # certify the transient selection. The public inventory decrease plus
        # a newly visible furnace and sampled use action does certify legal
        # placement. Pay once, below the open milestone, with no action mask.
        furnace_visible = ((cam == 61) | (cam == 62)).flatten(1).any(dim=1)
        placed_furnace = ((fine_stage == 20) & use
                          & (self.best[:, IX_FURN] > status[:, IX_FURN])
                          & furnace_visible
                          & (self.placement_paid_stage != fine_stage))
        r += placed_furnace.float() * s.w_furnace_place
        self.placement_paid_stage = torch.where(
            placed_furnace, fine_stage, self.placement_paid_stage)
        r += (furnace_now & ~self.flag_furnace).float() \
            * s.w_furnace_open * at(20)
        closed = status[:, IX_CONTAINER] == 0
        close_option = at(8, 14, 20, 21, 26, 29, 34, 35).bool()
        adjacent_furnace_close = ((fine_stage != 21)
                                  | (self.prev_container == 2))
        newly_closed = ((self.prev_container > 0) & closed & close_option
                        & adjacent_furnace_close
                        & (self.close_paid_stage != fine_stage))
        r += newly_closed.float() * s.w_container_close
        self.close_paid_stage = torch.where(
            newly_closed, fine_stage, self.close_paid_stage)
        self.prev_container.copy_(status[:, IX_CONTAINER])
        self.flag_table |= table_now
        self.flag_furnace |= furnace_now

        # Once stage 20 has legally disengaged from the table GUI, swapping
        # the crafted furnace from a sampled public source slot into a sampled
        # hotbar destination is a distinct observable prerequisite to use.
        # Certify the sampled transition from the post-action public slot
        # layout. The reward does not choose a source, destination, or item.
        if inventory is not None:
            public_inventory = inventory.to(self.dev)
            batch = torch.arange(status.shape[0], device=self.dev)
            sampled_swap = acts[:, 10] > 0
            sampled_destination = acts[:, 11].long().clamp(0, 8)
            destination_item = public_inventory[
                batch, sampled_destination, 0]
            expected_tool = torch.zeros_like(destination_item)
            for option, item in ((8, 270), (14, 274),
                                 (29, 257), (34, 278)):
                expected_tool = torch.where(
                    fine_stage == option,
                    torch.full_like(expected_tool, item), expected_tool)
            tool_swap_option = ((fine_stage == 8) | (fine_stage == 14)
                                | (fine_stage == 29) | (fine_stage == 34))
            swapped_tool = (tool_swap_option & sampled_swap
                            & (destination_item == expected_tool)
                            & (self.swap_paid_stage != fine_stage))
            r += swapped_tool.float() * s.w_tool_swap
            self.swap_paid_stage = torch.where(
                swapped_tool, fine_stage, self.swap_paid_stage)
            swapped_furnace = ((fine_stage == 20) & closed & sampled_swap
                               & ((destination_item == 61)
                                  | (destination_item == 62))
                               & (self.swap_paid_stage != fine_stage))
            r += swapped_furnace.float() * s.w_furnace_swap
            self.swap_paid_stage = torch.where(
                swapped_furnace, fine_stage, self.swap_paid_stage)
            if public_inventory.shape[2] >= 3:
                diamond_pick_damage = torch.where(
                    ((public_inventory[:, :, 0] == 278)
                     & (public_inventory[:, :, 1] > 0)),
                    public_inventory[:, :, 2],
                    torch.full_like(
                        public_inventory[:, :, 2], -1)).amax(dim=1)
            else:
                # Pre-ABI-v6 focused tests/layouts have no public metadata;
                # they cannot certify durability progress.
                diamond_pick_damage = torch.full(
                    (status.shape[0],), -1, dtype=torch.int32,
                    device=self.dev)
            damage_baseline = (stage_changed
                               | (self.best_diamond_search_damage < 0))
            self.best_diamond_search_damage = torch.where(
                damage_baseline, diamond_pick_damage,
                self.best_diamond_search_damage)
            self.diamond_search_damage_paid = torch.where(
                stage_changed,
                torch.zeros_like(self.diamond_search_damage_paid),
                self.diamond_search_damage_paid)
            damage_delta = (diamond_pick_damage
                            - self.best_diamond_search_damage).clamp(min=0)
            damage_remaining = (
                int(s.diamond_search_damage_clamp)
                - self.diamond_search_damage_paid).clamp(min=0)
            damage_blocks = torch.minimum(damage_delta, damage_remaining)
            damage_blocks = torch.where(
                (fine_stage == 35) & (status[:, IX_HELD] == 278)
                & (status[:, IX_CONTAINER] == 0) & ~damage_baseline,
                damage_blocks, torch.zeros_like(damage_blocks))
            damage_pay = (damage_blocks.float()
                          * s.diamond_search_damage_per)
            r += damage_pay
            self.last_diamond_search_damage_pay.copy_(damage_pay)
            self.diamond_search_damage_paid += damage_blocks
            # Consume every strict public high even off-contract so GUI/tool
            # toggles cannot replay an earlier durability increment.
            self.best_diamond_search_damage = torch.maximum(
                self.best_diamond_search_damage, diamond_pick_damage)

        # Selecting the sampled destination is a separate policy action. A
        # public held-item transition plus the sampled hotbar head certifies
        # it without inspecting or directing the chosen slot.
        furnace_held = ((status[:, IX_HELD] == 61)
                        | (status[:, IX_HELD] == 62))
        selected_furnace = ((fine_stage == 20) & closed & furnace_held
                            & (acts[:, 8] > 0)
                            & (self.prev_held != status[:, IX_HELD])
                            & (self.selection_paid_stage != fine_stage))
        r += selected_furnace.float() * s.w_furnace_select
        self.selection_paid_stage = torch.where(
            selected_furnace, fine_stage, self.selection_paid_stage)

        units = diamond_units(status)
        new_units = torch.maximum(self.best_diamond_units, units)
        r += (new_units.clamp(max=int(s.diamond_clamp))
              - self.best_diamond_units.clamp(
                  max=int(s.diamond_clamp))).float() * s.w_diamond_per \
            * at(30, 31, 33, 35)
        self.best_diamond_units = new_units

        complete = all_tools(status)
        r += (complete & ~self.flag_all_tools).float() * s.w_all_tools
        self.flag_all_tools |= complete

        center = cam[:, CY, CX]
        stage = stage_of_best(new, new_units)
        stone = ((center == 1) | (center == 2) | (center == 3)
                 | (center == 4))
        furnace_target = (center == 61) | (center == 62)
        target = ((fine_stage <= 3) & (center == 17)
                  | ((fine_stage == 9) | (fine_stage == 10)
                     | (fine_stage == 11)) & stone
                  | ((fine_stage == 6) | (fine_stage == 12)
                     | (fine_stage == 18) | (fine_stage == 27)
                     | (fine_stage == 32) | (fine_stage == 36))
                    & (center == 58)
                  | ((fine_stage == 15) | (fine_stage == 16))
                    & (center == 16)
                  | (fine_stage == 20) & furnace_target
                  | iron_action_target_option & (center == 15)
                  | ((fine_stage == 24) | (fine_stage == 25))
                    & furnace_target
                  | (((fine_stage == 30) | (fine_stage == 31)
                      | (fine_stage == 35)) & (center == 56))
                  )
        held = status[:, IX_HELD]
        selected_tool = (((((fine_stage >= 8) & (fine_stage <= 11))
                           & (held == 270))
                          | (((fine_stage == 14) | (fine_stage == 15)
                              | (fine_stage == 16))
                             & (held == 274))
                          | ((iron_action_target_option)
                             & (held == 274))
                          | (((fine_stage == 29) | (fine_stage == 30)
                              | (fine_stage == 31)) & (held == 257))
                          | (((fine_stage == 34) | (fine_stage == 35))
                             & (held == 278))) & closed)
        selected = (selected_tool & (acts[:, 8] > 0)
                    & (self.prev_held != held)
                    & (self.selection_paid_stage != fine_stage))
        # Explicit policy selection can pay once per mining option. Passive
        # holding and repeated hotbar loops cannot produce reward.
        r += selected.float() * s.w_tool_select
        tool_option = (at(8, 9, 10, 11, 14, 15, 16, 22, 23, 29, 30, 31,
                          34, 35).bool() & ~action_symmetric_iron_search)
        wrong_tool_select = (tool_option & closed & (acts[:, 8] > 0)
                             & ~selected_tool)
        wrong_tool_select_charged = wrong_tool_select & (
            self.wrong_tool_select_count
            < int(s.wrong_tool_select_clamp))
        r -= (wrong_tool_select_charged.float()
              * s.wrong_tool_select_penalty)
        self.wrong_tool_select_count += wrong_tool_select_charged.to(
            torch.int32)
        self.selection_paid_stage = torch.where(
            selected, fine_stage, self.selection_paid_stage)
        # These values are views into caller-owned public observation tensors.
        # Copy them into reward state: rebinding would let a later reset mutate
        # the caller's status/pose buffers through the aliased view.
        self.prev_held.copy_(held)
        self.best_target_depth = torch.where(
            camera_lesson_reset,
            torch.full_like(self.best_target_depth, 255),
            self.best_target_depth)
        fine_img = fine_stage[:, None, None]
        stone_px = ((cam == 1) | (cam == 2) | (cam == 3) | (cam == 4))
        target_px = (((fine_img <= 3) & (cam == 17))
                     | (((fine_img == 9) | (fine_img == 10)
                         | (fine_img == 11)) & stone_px)
                     | (((fine_img == 6) | (fine_img == 12)
                         | (fine_img == 18) | (fine_img == 27)
                         | (fine_img == 32) | (fine_img == 36))
                        & (cam == 58))
                     | (((fine_img == 15) | (fine_img == 16))
                        & (cam == 16))
                     | ((fine_img == 20)
                        & ((cam == 61) | (cam == 62)))
                     | (iron_camera_option[:, None, None] & (cam == 15))
                     | (((fine_img == 24) | (fine_img == 25))
                        & ((cam == 61) | (cam == 62)))
                     | (((fine_img == 30) | (fine_img == 31)
                         | (fine_img == 35)) & (cam == 56))
                     )
        # Public semantic-camera centering lesson for the two measured iron
        # options only. Use the nearest target pixel rather than an object
        # centroid so disconnected visible faces cannot cancel each other.
        # No sampled action participates in either the measurement or pay.
        iron_px = (cam == 15) & iron_camera_option[:, None, None]
        iron_visible = iron_px.flatten(1).any(dim=1)
        iron_search_active = (targetless_iron_search
                              | (iron_camera_option & ~iron_visible))
        tunnel_delta = (status[:, IX_COBBLE]
                        - self.best_current_iron_tunnel_cobble).clamp(min=0)
        tunnel_remaining = (int(s.iron_tunnel_cobble_clamp)
                            - self.iron_tunnel_cobble_paid).clamp(min=0)
        tunnel_blocks = torch.minimum(tunnel_delta, tunnel_remaining)
        tunnel_blocks = torch.where(
            iron_search_active & ~tunnel_baseline,
            tunnel_blocks, torch.zeros_like(tunnel_blocks))
        tunnel_pay = tunnel_blocks.float() * s.iron_tunnel_cobble_per
        r += tunnel_pay
        self.last_iron_tunnel_pay.copy_(tunnel_pay)
        self.iron_tunnel_cobble_paid += tunnel_blocks
        self.best_current_iron_tunnel_cobble = torch.maximum(
            self.best_current_iron_tunnel_cobble, status[:, IX_COBBLE])
        diamond_visible = (cam == 56).flatten(1).any(dim=1)
        diamond_option = (((fine_stage == 30)
                           & (status[:, IX_HELD] == 257))
                          | ((fine_stage == 35)
                             & (status[:, IX_HELD] == 278)))
        diamond_px = (cam == 56) & diamond_option[:, None, None]
        diamond_center_distance = torch.where(
            diamond_px, self.normalized_center_distance[None, :, :],
            torch.full_like(cam, 2.0, dtype=torch.float32)).flatten(1).amin(1)
        diamond_center_baseline = (
            stage_changed | (self.best_diamond_center_distance > 1e8))
        diamond_center_progress = (
            self.best_diamond_center_distance
            - diamond_center_distance).clamp(min=0.0)
        diamond_center_progress = torch.where(
            diamond_visible & diamond_option & ~diamond_center_baseline,
            diamond_center_progress,
            torch.zeros_like(diamond_center_progress))
        diamond_center_pay = torch.minimum(
            diamond_center_progress * s.diamond_centering_progress_coef,
            (s.diamond_centering_progress_clamp
             - self.diamond_centering_reward_paid).clamp(min=0.0))
        r += diamond_center_pay
        self.last_diamond_centering_pay.copy_(diamond_center_pay)
        self.diamond_centering_reward_paid += diamond_center_pay
        diamond_center_candidate = torch.where(
            diamond_visible & diamond_option, diamond_center_distance,
            torch.full_like(diamond_center_distance, 1e9))
        self.best_diamond_center_distance = torch.where(
            diamond_center_baseline, diamond_center_candidate,
            torch.minimum(self.best_diamond_center_distance,
                          diamond_center_candidate))
        diamond_tunnel_delta = (status[:, IX_COBBLE]
                                - self.best_diamond_search_cobble).clamp(min=0)
        diamond_tunnel_remaining = (
            int(s.diamond_search_cobble_clamp)
            - self.diamond_search_cobble_paid).clamp(min=0)
        diamond_tunnel_blocks = torch.minimum(
            diamond_tunnel_delta, diamond_tunnel_remaining)
        diamond_tunnel_blocks = torch.where(
            (((fine_stage == 30) & (status[:, IX_HELD] == 257))
             | ((fine_stage == 35) & (status[:, IX_HELD] == 278)))
            # Above the natural diamond band, require a downward public
            # camera pitch. Once in Y 2..12, any productive stone excavation
            # is useful horizontal band search and uses the same fixed pool.
            & (((pose[:, 1] > 12.0) & (pose[:, 4] > 20.0))
               | ((pose[:, 1] >= 2.0) & (pose[:, 1] <= 12.0)))
            & ~diamond_visible
            & ~diamond_tunnel_baseline,
            diamond_tunnel_blocks,
            torch.zeros_like(diamond_tunnel_blocks))
        diamond_tunnel_pay = (diamond_tunnel_blocks.float()
                              * s.diamond_search_cobble_per)
        r += diamond_tunnel_pay
        self.last_diamond_search_cobble_pay.copy_(diamond_tunnel_pay)
        self.diamond_search_cobble_paid += diamond_tunnel_blocks
        # Always consume the public inventory high, including while a diamond
        # is visible or a prerequisite is false, so toggling those predicates
        # cannot replay an earlier cobblestone increment.
        self.best_diamond_search_cobble = torch.maximum(
            self.best_diamond_search_cobble, status[:, IX_COBBLE])

        # Public heading diversity is the measured missing search dimension.
        # Consume yaw-bin visits for every stage-35 observation, including
        # wrong-held/GUI-open/material-invalid observations, so toggling a
        # prerequisite cannot replay a visit. Only the exact legal mining
        # contract receives the bounded reward, and sampled actions are never
        # read or modified.
        yaw_bin = torch.floor(
            torch.remainder(pose[:, 3] + 22.5, 360.0) / 45.0).to(torch.int64)
        yaw_bit = torch.bitwise_left_shift(
            torch.ones_like(yaw_bin, dtype=torch.int64), yaw_bin)
        stage35 = fine_stage == 35
        yaw_baseline = stage_changed | (self.diamond_search_seen_yaw == 0)
        yaw_unseen = torch.bitwise_and(
            self.diamond_search_seen_yaw, yaw_bit) == 0
        represented_units = diamond_units(status)
        yaw_contract = (stage35 & (represented_units >= 7)
                        & (represented_units < 11)
                        & (status[:, IX_HELD] == 278)
                        & (status[:, IX_CONTAINER] == 0))
        yaw_novel = (yaw_contract & ~yaw_baseline & yaw_unseen
                     & (self.diamond_search_yaw_novelty_paid
                        < int(s.diamond_search_yaw_novelty_clamp)))
        yaw_pay = (yaw_novel.float()
                   * s.diamond_search_yaw_novelty_per)
        r += yaw_pay
        self.last_diamond_search_yaw_novelty_pay.copy_(yaw_pay)
        self.diamond_search_yaw_novelty_paid += yaw_novel.to(torch.int32)
        self.diamond_search_seen_yaw = torch.where(
            stage35,
            torch.bitwise_or(self.diamond_search_seen_yaw, yaw_bit),
            self.diamond_search_seen_yaw)
        iron_search_distance = torch.linalg.vector_norm(
            pose_xz - self.iron_search_anchor, dim=1)
        iron_search_gain = (iron_search_distance
                            - self.best_iron_search_distance).clamp(
                                min=0.0, max=0.5)
        iron_search_gain = torch.where(
            iron_search_active & ~camera_lesson_reset,
            iron_search_gain, torch.zeros_like(iron_search_gain))
        iron_search_pay = torch.minimum(
            iron_search_gain * s.iron_search_progress_coef,
            (s.iron_search_progress_clamp
             - self.iron_search_reward_paid).clamp(min=0.0))
        r += iron_search_pay
        self.last_iron_search_pay.copy_(iron_search_pay)
        self.iron_search_reward_paid += iron_search_pay
        self.best_iron_search_distance = torch.where(
            iron_search_active,
            torch.maximum(self.best_iron_search_distance,
                          iron_search_distance),
            self.best_iron_search_distance)
        coal_option = (fine_stage == 15) | (fine_stage == 16)
        coal_px = cam == 16
        coal_visible = coal_option & coal_px.flatten(1).any(1)
        coal_center_distance = torch.where(
            coal_px, self.normalized_center_distance[None, :, :],
            torch.full_like(cam, 2.0, dtype=torch.float32)).flatten(1).amin(1)
        coal_center_baseline = (stage_changed
                                | (self.best_coal_center_distance > 1e8))
        coal_center_progress = (self.best_coal_center_distance
                                - coal_center_distance).clamp(min=0.0)
        coal_center_progress = torch.where(
            coal_visible & ~coal_center_baseline, coal_center_progress,
            torch.zeros_like(coal_center_progress))
        coal_center_pay = torch.minimum(
            coal_center_progress * s.coal_centering_progress_coef,
            (s.coal_centering_progress_clamp
             - self.coal_centering_reward_paid).clamp(min=0.0))
        r += coal_center_pay
        self.last_coal_centering_pay.copy_(coal_center_pay)
        self.coal_centering_reward_paid += coal_center_pay
        coal_center_candidate = torch.where(
            coal_visible, coal_center_distance,
            torch.full_like(coal_center_distance, 1e9))
        self.best_coal_center_distance = torch.where(
            coal_center_baseline, coal_center_candidate,
            torch.minimum(self.best_coal_center_distance,
                          coal_center_candidate))
        iron_center_distance = torch.where(
            iron_px, self.normalized_center_distance[None, :, :],
            torch.full_like(cam, 2.0, dtype=torch.float32)).flatten(1).amin(1)
        center_baseline = (camera_lesson_reset
                           | (self.best_iron_center_distance > 1e8))
        center_progress = (self.best_iron_center_distance
                           - iron_center_distance).clamp(min=0.0)
        center_progress = torch.where(
            iron_visible & ~center_baseline, center_progress,
            torch.zeros_like(center_progress))
        center_pay = torch.minimum(
            center_progress * s.iron_centering_progress_coef,
            (s.iron_centering_progress_clamp
             - self.iron_centering_reward_paid).clamp(min=0.0))
        r += center_pay
        self.last_iron_centering_pay.copy_(center_pay)
        self.iron_centering_reward_paid += center_pay
        center_candidate = torch.where(
            iron_visible, iron_center_distance,
            torch.full_like(iron_center_distance, 1e9))
        self.best_iron_center_distance = torch.where(
            center_baseline, center_candidate,
            torch.minimum(self.best_iron_center_distance, center_candidate))
        iron_centered = iron_camera_option & (cam[:, CY, CX] == 15)
        center_streak = torch.where(
            iron_centered, self.iron_center_streak + 1,
            torch.zeros_like(self.iron_center_streak))
        streak_gain = (center_streak
                       - self.best_iron_center_streak).clamp(min=0).float()
        streak_gain = torch.where(
            ~camera_lesson_reset, streak_gain,
            torch.zeros_like(streak_gain))
        streak_pay = torch.minimum(
            streak_gain * s.iron_center_streak_coef,
            (s.iron_center_streak_clamp
             - self.iron_center_streak_reward_paid).clamp(min=0.0))
        r += streak_pay
        self.last_iron_center_streak_pay.copy_(streak_pay)
        self.iron_center_streak_reward_paid += streak_pay
        self.iron_center_streak.copy_(center_streak)
        self.best_iron_center_streak = torch.maximum(
            self.best_iron_center_streak, center_streak)
        nearest = torch.where(target_px, depth.to(torch.int32), 255).flatten(
            1).amin(dim=1)
        gain = (self.best_target_depth - nearest).clamp(min=0).float() / 255.0
        r += gain * s.visible_approach
        self.best_target_depth = torch.minimum(self.best_target_depth, nearest)
        self.prev_stage.copy_(fine_stage)

        dig = status[:, IX_DIG].float()
        dprog = (dig - self.prev_dig).clamp(min=0.0)
        progress_contact = attack & target & dprog.gt(0)
        # Contact shaping is bounded by actual positive block damage.  Neither
        # staring at a target nor attacking an unchanging target can pay.
        r += progress_contact.float() * (s.visible_attack + s.visible_center)
        correct_tool = ((((fine_stage == 9) | (fine_stage == 10)
                          | (fine_stage == 11))
                         & (held == 270))
                        | ((fine_stage == 15) | (fine_stage == 16)
                           | (fine_stage == 22)
                           | (fine_stage == 23))
                          & (held == 274)
                        | ((fine_stage == 30) | (fine_stage == 31))
                          & (held == 257)
                        | (fine_stage == 35) & (held == 278))
        r += (progress_contact & correct_tool).float() * dprog * s.digprog_coef
        # Tool selection is useful only during target contact.  Passive
        # holding or centering must never create a persistent reward loop.
        r += (progress_contact & correct_tool).float() * s.hold_tool
        self.prev_dig.copy_(dig)

        new_low = (self.min_y - pose[:, 1]).clamp(0.0, 2.0)
        new_low = torch.where(self.min_y > 1e8, torch.zeros_like(new_low),
                              new_low)
        seek_depth = ((stage >= 2) & (stage <= 3)) \
            | (fine_stage == 15) | (fine_stage == 16) \
            | (fine_stage == 22) \
            | (fine_stage == 23)
        descend_pay = seek_depth.float() * new_low * s.descend_coef
        diamond_depth_pay = ((stage >= 8) & (pose[:, 1] > 5.0)).float() \
            * new_low * s.diamond_depth_coef
        r += descend_pay + diamond_depth_pay
        self.last_descend_pay.copy_(descend_pay)
        self.last_diamond_depth_pay.copy_(diamond_depth_pay)
        self.prev_y.copy_(pose[:, 1])
        self.min_y = torch.minimum(self.min_y, pose[:, 1])

        r += (done == 2).float() * -s.death_penalty
        self.best = new
        return r
