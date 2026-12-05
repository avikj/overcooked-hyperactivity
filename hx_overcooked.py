"""
hx_overcooked.py — Hyperactivity (`hx`) Zero-Postulate Cooperative Overcooked-AI Engine

Connects the kernel-checked `.hypercubical` module `experiments/overcooked/overcooked.hypercubical`
(248 passed, 0 failed, 0 postulates: `#safe ...: nothing assumed`) via `build/libcubical.so` (`ctypes`)
directly into the unmodified `HumanCompatibleAI/overcooked_ai` benchmark (`Agent`, `AgentPair`, `AgentEvaluator`).

Key zero-layout-hardcoding mechanisms:
  1. Bitboard Reachability & Causal Counter-Bridge Synthesis (`oc-reach`, `oc-bfs`, `oc-interact-cost` in `hx`)
  2. Hand-Lock Freedom Invariant (never fills the last dish-capable hand while a pot is cooking/ready/waiting-to-cook)
  3. Strict Pot-Distance Monotonic Counter Relay (eliminates counter ping-pong on connected island maps)
  4. Comparative-Advantage 4x4 Pipeline Task Assignment (`oc-assign-best` in `hx`)
  5. Observation-Fiber Partner Standpoint Refinement (`oc-fiber-step` & `Warrants` in `hx`)
  6. Exact Joint 2-Agent Collision-Free A* with Train-Following & Alcove Yielding (`oc-collide` in `hx`)
"""

from __future__ import annotations

import ctypes
import heapq
import os
import resource
from collections import Counter, deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from overcooked_ai_py.agents.agent import Agent
from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, OvercookedState, Recipe

def _discover_hyperactivity_root() -> str:
    env_root = os.environ.get("HYPERACTIVITY_ROOT")
    if env_root and os.path.isdir(env_root):
        return os.path.abspath(env_root)
    here = os.path.dirname(os.path.abspath(__file__))
    home = os.path.expanduser("~")
    for cand in (
        os.path.join(here, "..", "hyperactivity"),
        os.path.join(home, "hyperactivity"),
        os.path.join(home, "avikj", "hyperactivity"),
    ):
        if os.path.isdir(cand):
            return os.path.abspath(cand)
    return os.path.abspath(os.path.join(here, "..", "hyperactivity"))


HYPERACTIVITY_ROOT = _discover_hyperactivity_root()
LIBCUBICAL_SO = os.environ.get("LIBCUBICAL_SO", os.path.join(HYPERACTIVITY_ROOT, "build", "libcubical.so"))
HX_MODULE_REL = "experiments/overcooked/overcooked.hypercubical"
HX_STANDALONE_CUB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "overcooked.hypercubical")

DIR_LIST: Tuple[Tuple[int, int], ...] = (
    Direction.NORTH,  # 0
    Direction.SOUTH,  # 1
    Direction.EAST,   # 2
    Direction.WEST,   # 3
)
DIR_TO_CODE: Dict[Tuple[int, int], int] = {d: i for i, d in enumerate(DIR_LIST)}
ALL_STEP_ACTIONS: Tuple = (
    Direction.NORTH,
    Direction.SOUTH,
    Direction.EAST,
    Direction.WEST,
    Action.STAY,
)


class HXKernel:
    """Singleton FFI handle to `avikj/hyperactivity/build/libcubical.so`."""

    _instance: Optional["HXKernel"] = None

    def __init__(self) -> None:
        os.environ.setdefault("CUBICAL_NOCACHE", "1")
        soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
        target = min(1 << 30, hard) if hard != resource.RLIM_INFINITY else (1 << 30)
        if soft != resource.RLIM_INFINITY and soft < target:
            resource.setrlimit(resource.RLIMIT_STACK, (target, hard))

        prev_cwd = os.getcwd()
        try:
            os.chdir(HYPERACTIVITY_ROOT)
            self._lib = ctypes.CDLL(LIBCUBICAL_SO)
            self._lib.cubical_init.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
            self._lib.cubical_init.restype = ctypes.c_int
            self._lib.cubical_call_w.argtypes = [
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint64),
            ]
            self._lib.cubical_call_w.restype = ctypes.c_int
            files = (ctypes.c_char_p * 1)(HX_MODULE_REL.encode("utf-8"))
            rc = self._lib.cubical_init(1, files)
            if rc != 0:
                raise RuntimeError(f"cubical_init({HX_MODULE_REL}) failed with rc={rc}")
        finally:
            os.chdir(prev_cwd)

        self.live_calls: int = 0
        self._reach_cache: Dict[Tuple[int, int, int], int] = {}
        self._icost_cache: Dict[Tuple[int, int, int, int, int], int] = {}
        self._assign_cache: Dict[Tuple[int, ...], int] = {}
        self._fiber_cache: Dict[Tuple[int, int, int, int], int] = {}
        self._collide_cache: Dict[Tuple[int, int, int, int], int] = {}

    @classmethod
    def get(cls) -> "HXKernel":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def call_w(self, fn_name: bytes, *words: int) -> int:
        n = len(words)
        arr = (ctypes.c_uint64 * n)(*words)
        out = ctypes.c_uint64()
        rc = self._lib.cubical_call_w(fn_name, arr, n, ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(f"cubical_call_w({fn_name!r}, {words}) failed rc={rc}")
        self.live_calls += 1
        return int(out.value)

    def oc_reach(self, walk_mask: int, width: int, src_bit: int) -> int:
        key = (walk_mask, width, src_bit)
        res = self._reach_cache.get(key)
        if res is None:
            res = self.call_w(b"oc-reach", walk_mask, width, src_bit)
            self._reach_cache[key] = res
        return res

    def oc_interact_cost(self, walk_mask: int, width: int, pos_idx: int, ori_code: int, feat_idx: int) -> int:
        key = (walk_mask, width, pos_idx, ori_code, feat_idx)
        res = self._icost_cache.get(key)
        if res is None:
            res = self.call_w(b"oc-interact-cost", walk_mask, width, pos_idx, ori_code, feat_idx)
            self._icost_cache[key] = res
        return res

    def oc_assign_best(self, c0: Sequence[int], c1: Sequence[int], conflict_mask: int) -> Tuple[int, int, int]:
        key = (c0[0], c0[1], c0[2], c0[3], c1[0], c1[1], c1[2], c1[3], conflict_mask)
        packed = self._assign_cache.get(key)
        if packed is None:
            packed = self.call_w(
                b"oc-assign-best",
                c0[0], c0[1], c0[2], c0[3],
                c1[0], c1[1], c1[2], c1[3],
                conflict_mask,
            )
            self._assign_cache[key] = packed
        return (packed & 0xF), ((packed >> 4) & 0xF), (packed >> 8)

    def oc_fiber_step(self, fib: int, matched_hx: int, used_counter: int, ignored_counter: int) -> int:
        key = (fib, matched_hx, used_counter, ignored_counter)
        res = self._fiber_cache.get(key)
        if res is None:
            res = self.call_w(b"oc-fiber-step", fib, matched_hx, used_counter, ignored_counter)
            self._fiber_cache[key] = res
        return res

    def oc_collide(self, o0: int, o1: int, n0: int, n1: int) -> bool:
        key = (o0, o1, n0, n1)
        res = self._collide_cache.get(key)
        if res is None:
            res = self.call_w(b"oc-collide", o0, o1, n0, n1)
            self._collide_cache[key] = res
        return bool(res)


Pos = Tuple[int, int]
Ori = Tuple[int, int]
PosOri = Tuple[Pos, Ori]


@dataclass(frozen=True)
class CandidateTask:
    kind: str
    target_feat: Optional[Pos]
    goal_states: Tuple[PosOri, ...]
    interact: bool
    cost: int
    pot_slot: Optional[Tuple[Pos, int]] = None
    counter_lock: Optional[Pos] = None
    dish_claim: Optional[Pos] = None
    cook_claim: Optional[Pos] = None
    fills_empty_hand_with_ing: bool = False


class HXTopology:
    """Topological & metric pre-analysis of an arbitrary OvercookedGridworld (zero layout hardcoding)."""

    _cache: Dict[Tuple, "HXTopology"] = {}

    @classmethod
    def for_mdp(cls, mdp: OvercookedGridworld) -> "HXTopology":
        grid_key = (
            tuple("".join(row) for row in mdp.terrain_mtx),
            bool(mdp.old_dynamics),
            tuple(mdp.start_player_positions),
        )
        topo = cls._cache.get(grid_key)
        if topo is None:
            topo = cls(mdp)
            cls._cache[grid_key] = topo
        return topo

    def __init__(self, mdp: OvercookedGridworld) -> None:
        self.mdp = mdp
        self.height = len(mdp.terrain_mtx)
        self.width = len(mdp.terrain_mtx[0])
        self.use_bitboard = (self.width * self.height) <= 64
        self.hx = HXKernel.get()

        self.walkable: Set[Pos] = set(mdp.get_valid_player_positions())
        self.walk_mask: int = 0
        if self.use_bitboard:
            for (x, y) in self.walkable:
                self.walk_mask |= 1 << (y * self.width + x)

        self.pots: List[Pos] = list(mdp.get_pot_locations())
        self.onion_disp: List[Pos] = list(mdp.get_onion_dispenser_locations())
        self.tomato_disp: List[Pos] = list(mdp.get_tomato_dispenser_locations())
        self.dish_disp: List[Pos] = list(mdp.get_dish_dispenser_locations())
        self.serve_locs: List[Pos] = list(mdp.get_serving_locations())
        self.counters: List[Pos] = list(mdp.get_counter_locations())

        self.interact_goals: Dict[Pos, Tuple[PosOri, ...]] = {}
        all_feats = set(
            self.pots + self.onion_disp + self.tomato_disp + self.dish_disp + self.serve_locs + self.counters
        )
        for fx, fy in all_feats:
            goals: List[PosOri] = []
            for d in DIR_LIST:
                adj = (fx - d[0], fy - d[1])
                if adj in self.walkable:
                    goals.append((adj, d))
            self.interact_goals[(fx, fy)] = tuple(goals)

        self.all_pos_ori: List[PosOri] = [(p, d) for p in self.walkable for d in DIR_LIST]
        self.dist_po: Dict[Tuple[PosOri, PosOri], int] = {}
        self.first_act_po: Dict[Tuple[PosOri, PosOri], Tuple] = {}
        self._build_single_agent_tables()

        p0, p1 = mdp.start_player_positions[0], mdp.start_player_positions[1]
        self.comp0: Set[Pos] = self._reachable_component(p0)
        self.comp1: Set[Pos] = self._reachable_component(p1)
        self.disconnected: bool = len(self.comp0 & self.comp1) == 0

        # Precompute minimum pot distance from every PosOri and every counter's best pot-side
        self.po_min_pot_cost: Dict[PosOri, int] = {
            po: min((self.interact_cost(po, p) for p in self.pots), default=999)
            for po in self.all_pos_ori
        }
        self.counter_best_pot_cost: Dict[Pos, int] = {
            c: min(
                (self.interact_cost(g, p) for g in self.interact_goals.get(c, ()) for p in self.pots),
                default=999,
            )
            for c in self.counters
        }

        self.bridge_counters: List[Pos] = []
        self.bridge_dish_counter: Optional[Pos] = None
        self.bridge_ing_counters: List[Pos] = []
        self.relay_counters: List[Pos] = []
        self.prestage_counters: List[Pos] = []
        self._classify_counters()

    def idx(self, pos: Pos) -> int:
        return pos[1] * self.width + pos[0]

    def step_po(self, po: PosOri, action) -> PosOri:
        pos, ori = po
        if action == Action.STAY or action == Action.INTERACT:
            return pos, ori
        nx, ny = pos[0] + action[0], pos[1] + action[1]
        npos = (nx, ny)
        if npos in self.walkable:
            return npos, action
        return pos, action

    def _build_single_agent_tables(self) -> None:
        for start in self.all_pos_ori:
            q = deque([(start, 0, None)])
            seen = {start}
            self.dist_po[(start, start)] = 0
            self.first_act_po[(start, start)] = Action.STAY
            while q:
                cur, d, f_act = q.popleft()
                for act in (Direction.NORTH, Direction.SOUTH, Direction.EAST, Direction.WEST):
                    nxt = self.step_po(cur, act)
                    if nxt not in seen:
                        seen.add(nxt)
                        fa = act if f_act is None else f_act
                        self.dist_po[(start, nxt)] = d + 1
                        self.first_act_po[(start, nxt)] = fa
                        q.append((nxt, d + 1, fa))

    def _reachable_component(self, start_pos: Pos) -> Set[Pos]:
        if self.use_bitboard:
            mask = self.hx.oc_reach(self.walk_mask, self.width, 1 << self.idx(start_pos))
            return {p for p in self.walkable if (mask >> self.idx(p)) & 1}
        comp = {start_pos}
        q = deque([start_pos])
        while q:
            cx, cy = q.popleft()
            for dx, dy in DIR_LIST:
                np_ = (cx + dx, cy + dy)
                if np_ in self.walkable and np_ not in comp:
                    comp.add(np_)
                    q.append(np_)
        return comp

    def interact_cost(self, po: PosOri, feat: Pos, comp: Optional[Set[Pos]] = None) -> int:
        goals = self.interact_goals.get(feat, ())
        if not goals:
            return 999
        if comp is None and self.use_bitboard:
            return self.hx.oc_interact_cost(
                self.walk_mask,
                self.width,
                self.idx(po[0]),
                DIR_TO_CODE[po[1]],
                self.idx(feat),
            )
        best = 999
        for g in goals:
            if comp is not None and g[0] not in comp:
                continue
            d = self.dist_po.get((po, g), 999)
            if d + 1 < best:
                best = d + 1
        return best

    def goals_cost(self, po: PosOri, goals: Sequence[PosOri], interact: bool) -> int:
        best = 999
        extra = 1 if interact else 0
        for g in goals:
            d = self.dist_po.get((po, g), 999)
            if d + extra < best:
                best = d + extra
        return best

    def feat_to_feat_cost(self, f_src: Pos, f_dst: Pos, comp: Optional[Set[Pos]] = None) -> int:
        best = 999
        for g_src in self.interact_goals.get(f_src, ()):
            if comp is not None and g_src[0] not in comp:
                continue
            c = self.interact_cost(g_src, f_dst, comp)
            if c < best:
                best = c
        return best

    def min_cost_to_group(self, f_src: Pos, targets: Sequence[Pos], comp: Optional[Set[Pos]] = None) -> int:
        best = 999
        for t in targets:
            c = self.feat_to_feat_cost(f_src, t, comp)
            if c < best:
                best = c
        return best

    def comp_of_pos(self, pos: Pos) -> Set[Pos]:
        if pos in self.comp0:
            return self.comp0
        if pos in self.comp1:
            return self.comp1
        return self._reachable_component(pos)

    def _classify_counters(self) -> None:
        all_ing_disp = self.onion_disp + self.tomato_disp
        if self.disconnected:
            shared = []
            for x in self.counters:
                goals = self.interact_goals.get(x, ())
                in0 = any(g[0] in self.comp0 for g in goals)
                in1 = any(g[0] in self.comp1 for g in goals)
                if in0 and in1:
                    shared.append(x)
            self.bridge_counters = shared
            if shared:
                p0_pots = any(any(g[0] in self.comp0 for g in self.interact_goals.get(p, ())) for p in self.pots)
                p1_pots = any(any(g[0] in self.comp1 for g in self.interact_goals.get(p, ())) for p in self.pots)
                if not p0_pots or not p1_pots:
                    sup_comp = self.comp0 if not p0_pots else self.comp1
                    cook_comp = self.comp1 if sup_comp is self.comp0 else self.comp0
                    dish_ranked = sorted(
                        shared,
                        key=lambda x: (
                            self.min_cost_to_group(x, self.dish_disp, sup_comp)
                            + min(
                                (
                                    self.feat_to_feat_cost(x, p, cook_comp)
                                    + self.min_cost_to_group(p, self.serve_locs, cook_comp)
                                    for p in self.pots
                                ),
                                default=99,
                            ),
                            x[1],
                            x[0],
                        ),
                    )
                    if len(shared) >= 2:
                        self.bridge_dish_counter = dish_ranked[0]
                        rem = [x for x in shared if x != self.bridge_dish_counter]
                    else:
                        self.bridge_dish_counter = dish_ranked[0]
                        rem = list(shared)
                    self.bridge_ing_counters = sorted(
                        rem,
                        key=lambda x: (
                            self.min_cost_to_group(x, all_ing_disp, sup_comp)
                            + self.min_cost_to_group(x, self.pots, cook_comp),
                            x[1],
                            x[0],
                        ),
                    )
                else:
                    self.bridge_ing_counters = list(shared)
        else:
            direct_rt = min(
                (
                    self.feat_to_feat_cost(d, p) + self.feat_to_feat_cost(p, d)
                    for d in all_ing_disp
                    for p in self.pots
                ),
                default=999,
            )
            relays = []
            for x in self.counters:
                goals = self.interact_goals.get(x, ())
                if len(goals) < 2:
                    continue
                best_via = 999
                for ga in goals:
                    for gb in goals:
                        if ga[0] == gb[0]:
                            continue
                        rt_a = min((self.interact_cost(ga, d) * 2 for d in all_ing_disp), default=999)
                        rt_b = min((self.interact_cost(gb, p) * 2 for p in self.pots), default=999)
                        if rt_a + rt_b + 2 < best_via:
                            best_via = rt_a + rt_b + 2
                if best_via <= direct_rt - 5:
                    relays.append((best_via, x))
            relays.sort()
            self.relay_counters = [x for _, x in relays[:3]]

            prest = []
            for x in self.counters:
                if x in self.relay_counters or not self.interact_goals.get(x):
                    continue
                d_pot = self.min_cost_to_group(x, self.pots)
                if d_pot <= 3:
                    d_ing = self.min_cost_to_group(x, all_ing_disp)
                    prest.append((d_pot, d_ing, x))
            prest.sort()
            self.prestage_counters = [x for _, _, x in prest[:2]]


class HXOvercookedAgent(Agent):
    """
    Zero-postulate `.hypercubical`-backed Overcooked agent.
    Operates seamlessly in both Self-Play (`HX + HX`, zero side-channel communication)
    and Zero-Shot Human/Partner Coordination (`HX + GreedyHumanModel` / noisy Boltzmann human).
    """

    def __init__(self, horizon: int = 400) -> None:
        self.horizon = horizon
        self.topo: Optional[HXTopology] = None
        self.standoff_ticks: int = 0
        super().__init__()

    def reset(self) -> None:
        super().reset()
        self.topo = None
        # 4-bit Partner Standpoint Observation Fiber:
        # 1=SPCoopHX, 2=SPGreedyCounter, 4=SPGreedyNoCounter, 8=SPBoltzmannHuman -> 15
        self.fiber_mask: int = 15
        self.prev_state: Optional[OvercookedState] = None
        self.expected_partner_action = None
        self.partner_mismatch_streak: int = 0
        self.partner_saw_counter_item: int = 0
        self.standoff_ticks: int = 0

    def set_mdp(self, mdp: OvercookedGridworld) -> None:
        super().set_mdp(mdp)
        self.topo = HXTopology.for_mdp(mdp)

    # ------------------------------------------------------------------
    # Observation-Fiber Partner Standpoint Update (`oc-fiber-step` in hx)
    # ------------------------------------------------------------------
    def _update_partner_fiber(self, state: OvercookedState) -> None:
        if self.prev_state is None or self.topo is None:
            return
        p_idx = 1 - self.agent_index
        prev_p = self.prev_state.players[p_idx]
        cur_p = state.players[p_idx]

        matched_hx = 1
        if self.expected_partner_action is not None:
            exp_act = self.expected_partner_action
            if exp_act == Action.INTERACT:
                if cur_p.position != prev_p.position:
                    matched_hx = 0
                elif (prev_p.held_object is None) == (cur_p.held_object is None):
                    fx = prev_p.position[0] + prev_p.orientation[0]
                    fy = prev_p.position[1] + prev_p.orientation[1]
                    if (fx, fy) not in self.topo.pots:
                        matched_hx = 0
            else:
                exp_po = self.topo.step_po(prev_p.pos_and_or, exp_act)
                if cur_p.pos_and_or != exp_po:
                    matched_hx = 0

        used_counter = 0
        ignored_counter = 0
        prev_counters = {pos: obj.name for pos, obj in self.prev_state.objects.items() if pos in self.topo.counters}
        cur_counters = {pos: obj.name for pos, obj in state.objects.items() if pos in self.topo.counters}
        # Only update counter-use bits when partner is NOT HX (so self-play never misclassifies its own plan)
        if not matched_hx or not (self.fiber_mask & 1):
            if prev_p.held_object is None and cur_p.held_object is not None:
                fx = prev_p.position[0] + prev_p.orientation[0]
                fy = prev_p.position[1] + prev_p.orientation[1]
                if (fx, fy) in prev_counters and (fx, fy) not in cur_counters:
                    used_counter = 1
            elif prev_p.held_object is None and prev_counters:
                c_onions = [pos for pos, nm in prev_counters.items() if nm == "onion"]
                if c_onions and self.topo.onion_disp:
                    d_c_prev = min(self.topo.interact_cost(prev_p.pos_and_or, c) for c in c_onions)
                    d_c_cur = min(self.topo.interact_cost(cur_p.pos_and_or, c) for c in c_onions)
                    d_o_prev = min(self.topo.interact_cost(prev_p.pos_and_or, o) for o in self.topo.onion_disp)
                    d_o_cur = min(self.topo.interact_cost(cur_p.pos_and_or, o) for o in self.topo.onion_disp)
                    if d_c_prev + 3 < d_o_prev and d_o_cur < d_o_prev and d_c_cur > d_c_prev:
                        self.partner_saw_counter_item += 1
                        if self.partner_saw_counter_item >= 2:
                            ignored_counter = 1

        self.fiber_mask = self.topo.hx.oc_fiber_step(
            self.fiber_mask, matched_hx, used_counter, ignored_counter
        )

    # ------------------------------------------------------------------
    # Geometry-Aware Optimal Recipe Selection (Per-Pot Local Round-Trip)
    # ------------------------------------------------------------------
    def _best_recipe_for_pot(self, state: OvercookedState, pot_pos: Pos, pot_ings: Sequence[str]) -> Optional[Recipe]:
        assert self.topo is not None
        topo = self.topo
        have = Counter(pot_ings)
        # Local dispenser round-trip from this pot
        d_onion = topo.min_cost_to_group(pot_pos, topo.onion_disp) if topo.onion_disp else 99
        d_tomato = topo.min_cost_to_group(pot_pos, topo.tomato_disp) if topo.tomato_disp else 99
        d_serve = topo.min_cost_to_group(pot_pos, topo.serve_locs) if topo.serve_locs else 6
        ing_rt = {"onion": min(40, d_onion * 2), "tomato": min(40, d_tomato * 2)}

        best_r: Optional[Recipe] = None
        best_rate: float = -1.0
        for r in state.all_orders:
            if self.mdp.old_dynamics and len(r.ingredients) != 3:
                continue
            need = Counter(r.ingredients)
            if any(have[k] > need[k] for k in have):
                continue
            val = self.mdp.get_recipe_value(state, r)
            if val <= 0:
                continue
            rem = need - have
            # Account for parallel 2-agent loading (~0.65x single-agent walk sum)
            fill_ticks = 0.65 * sum(ing_rt.get(ing, 20) * cnt for ing, cnt in rem.items())
            denom = float(r.time) + fill_ticks + float(d_serve) + 2.0
            rate = val / denom
            if rate > best_rate or (rate == best_rate and best_r is not None and int(r) < int(best_r)):
                best_rate = rate
                best_r = r
        return best_r

    # ------------------------------------------------------------------
    # Exact GreedyHumanModel Predictor (for Zero-Shot Coordination Fiber)
    # ------------------------------------------------------------------
    def _predict_greedy_human_action(self, state: OvercookedState, p_idx: int, uses_counters: bool):
        assert self.topo is not None
        topo = self.topo
        player = state.players[p_idx]
        other = state.players[1 - p_idx]
        po = player.pos_and_or
        comp = topo.comp_of_pos(player.position)

        pot_states = self.mdp.get_pot_states(state)
        c_objs = self.mdp.get_counter_objects_dict(state) if uses_counters else {"onion": [], "tomato": [], "dish": [], "soup": []}

        target_feats: List[Pos] = []
        if not player.has_object():
            ready = pot_states["ready"]
            cooking = pot_states["cooking"]
            other_has_dish = other.has_object() and other.get_object().name == "dish"
            if (len(ready) > 0 or len(cooking) > 0) and not other_has_dish:
                target_feats = list(topo.dish_disp) + list(c_objs["dish"])
            else:
                three_items = pot_states.get("3_items", [])
                if not self.mdp.old_dynamics and three_items:
                    target_feats = list(three_items)
                else:
                    target_feats = list(topo.onion_disp) + list(c_objs["onion"])
        else:
            obj_nm = player.get_object().name
            if obj_nm == "onion":
                target_feats = list(pot_states["empty"]) + list(self.mdp.get_partially_full_pots(pot_states))
            elif obj_nm == "tomato":
                target_feats = list(pot_states["empty"]) + list(self.mdp.get_partially_full_pots(pot_states))
            elif obj_nm == "dish":
                target_feats = list(pot_states["ready"]) + list(pot_states["cooking"])
                if not target_feats:
                    target_feats = list(self.mdp.get_full_but_not_cooking_pots(pot_states))
            elif obj_nm == "soup":
                target_feats = list(topo.serve_locs)

        best_g: Optional[PosOri] = None
        best_c = 999
        for f in target_feats:
            for g in topo.interact_goals.get(f, ()):
                if g[0] not in comp:
                    continue
                d = topo.dist_po.get((po, g), 999)
                if d + 1 < best_c:
                    best_c = d + 1
                    best_g = g
        if best_g is None:
            return Action.STAY
        if po == best_g:
            return Action.INTERACT
        return topo.first_act_po.get((po, best_g), Action.STAY)

    # ------------------------------------------------------------------
    # Pipeline Task Candidate Generator (Zero Layout Hardcoding)
    # ------------------------------------------------------------------
    def _build_candidates_for_player(
        self,
        state: OvercookedState,
        p_idx: int,
        coop_hx: bool,
        partner_uses_counters: bool,
    ) -> List[CandidateTask]:
        assert self.topo is not None
        topo = self.topo
        player = state.players[p_idx]
        other = state.players[1 - p_idx]
        po = player.pos_and_or
        other_po = other.pos_and_or
        comp = topo.comp_of_pos(player.position)
        other_comp = topo.comp_of_pos(other.position)
        ticks_left = max(1, self.horizon - state.timestep)

        held = player.get_object().name if player.has_object() else None
        other_held = other.get_object().name if other.has_object() else None

        def reach_feats(feats: Sequence[Pos]) -> List[Pos]:
            return [f for f in feats if any(g[0] in comp for g in topo.interact_goals.get(f, ()))]

        r_pots = reach_feats(topo.pots)
        r_serves = reach_feats(topo.serve_locs)
        r_dishes = reach_feats(topo.dish_disp)
        r_ing_disp = {
            "onion": reach_feats(topo.onion_disp),
            "tomato": reach_feats(topo.tomato_disp),
        }
        r_counters = reach_feats(topo.counters)

        counter_objs: Dict[Pos, str] = {
            pos: obj.name for pos, obj in state.objects.items() if pos in topo.counters
        }
        r_counter_objs = {pos: nm for pos, nm in counter_objs.items() if pos in r_counters}
        empty_r_counters = [c for c in r_counters if c not in counter_objs]

        pot_info = []
        for p_pos in topo.pots:
            if not state.has_object(p_pos):
                rec = self._best_recipe_for_pot(state, p_pos, ())
                pot_info.append((p_pos, "empty", (), rec, 0, rec.time if rec else 20))
            else:
                soup = state.get_object(p_pos)
                ings = tuple(soup.ingredients)
                if soup.is_ready:
                    pot_info.append((p_pos, "ready", ings, soup.recipe, 0, 0))
                elif soup.is_cooking:
                    pot_info.append((p_pos, "cooking", ings, soup.recipe, soup.cook_time_remaining, 0))
                else:
                    rec = self._best_recipe_for_pot(state, p_pos, ings)
                    pot_info.append((p_pos, "idle", ings, rec, 0, rec.time if rec else 20))

        # Check if any pot needs an empty hand (to `start_cooking` or to fetch a `dish` for a cooking/ready soup!)
        any_pot_needs_dish = any(
            p_pos in r_pots and st in ("ready", "cooking")
            for p_pos, st, _, _, _, _ in pot_info
        )
        any_pot_needs_start = (not self.mdp.old_dynamics) and any(
            p_pos in r_pots and st == "idle" and rec is not None and Counter(ings) == Counter(rec.ingredients)
            for p_pos, st, ings, rec, _, _ in pot_info
        )
        dish_already_in_flight = (held in ("dish", "soup")) or (
            other_held in ("dish", "soup") and any(p in reach_feats(topo.pots) for p in topo.pots)
        )

        tasks: List[CandidateTask] = []

        # CASE 1: Holding finished soup -> deliver (or relay across bridge if serve unreachable)
        if held == "soup":
            if r_serves:
                best_s = min(r_serves, key=lambda s: (topo.interact_cost(po, s, comp), s[1], s[0]))
                tasks.append(
                    CandidateTask(
                        kind="deliver_soup",
                        target_feat=best_s,
                        goal_states=self._filter_comp_goals(best_s, comp),
                        interact=True,
                        cost=max(1, topo.interact_cost(po, best_s, comp)),
                    )
                )
            else:
                bridge_empty = [c for c in topo.bridge_counters if c in empty_r_counters] or empty_r_counters
                if bridge_empty:
                    bx = min(bridge_empty, key=lambda c: topo.interact_cost(po, c, comp))
                    tasks.append(
                        CandidateTask(
                            kind="relay_soup",
                            target_feat=bx,
                            goal_states=self._filter_comp_goals(bx, comp),
                            interact=True,
                            cost=max(1, topo.interact_cost(po, bx, comp)),
                            counter_lock=bx,
                        )
                    )
            return self._pad_tasks(tasks, po)

        # CASE 2: Holding dish
        if held == "dish":
            if not r_pots and topo.disconnected:
                cand_c = (
                    [topo.bridge_dish_counter]
                    if topo.bridge_dish_counter in empty_r_counters
                    else [c for c in topo.bridge_counters if c in empty_r_counters]
                )
                if cand_c:
                    bx = cand_c[0]
                    tasks.append(
                        CandidateTask(
                            kind="stage_bridge_dish",
                            target_feat=bx,
                            goal_states=self._filter_comp_goals(bx, comp),
                            interact=True,
                            cost=max(1, topo.interact_cost(po, bx, comp)),
                            counter_lock=bx,
                        )
                    )
                return self._pad_tasks(tasks, po)

            scored_pots = []
            for p_pos, st, ings, rec, rem, ctime in pot_info:
                if p_pos not in r_pots:
                    continue
                d_p = topo.interact_cost(po, p_pos, comp)
                s_after = topo.min_cost_to_group(p_pos, r_serves, comp) if r_serves else 4
                if st == "ready":
                    scored_pots.append((d_p + s_after, True, p_pos))
                elif st == "cooking":
                    scored_pots.append((max(d_p, rem + 1) + s_after, False, p_pos))
                elif st == "idle" and len(ings) > 0:
                    scored_pots.append((d_p + ctime + 8 + s_after, False, p_pos))

            scored_pots.sort()
            for eff_c, is_ready_now, p_pos in scored_pots[:3]:
                tasks.append(
                    CandidateTask(
                        kind="scoop_soup" if is_ready_now else "wait_pot_dish",
                        target_feat=p_pos,
                        goal_states=self._filter_comp_goals(p_pos, comp),
                        interact=is_ready_now,
                        cost=max(1, eff_c),
                        dish_claim=p_pos,
                    )
                )
            if not scored_pots and empty_r_counters:
                cx = min(empty_r_counters, key=lambda c: topo.interact_cost(po, c, comp))
                tasks.append(
                    CandidateTask(
                        kind="drop_premature_dish",
                        target_feat=cx,
                        goal_states=self._filter_comp_goals(cx, comp),
                        interact=True,
                        cost=topo.interact_cost(po, cx, comp) + 12,
                        counter_lock=cx,
                    )
                )
            return self._pad_tasks(tasks, po)

        # CASE 3: Holding ingredient ("onion" or "tomato")
        if held in ("onion", "tomato"):
            # 3a. Put directly into a reachable pot needing `held`
            pot_targets = []
            for p_idx_num, (p_pos, st, ings, rec, rem, ctime) in enumerate(pot_info):
                if p_pos not in r_pots or st not in ("empty", "idle") or rec is None:
                    continue
                need_c = Counter(rec.ingredients) - Counter(ings)
                if need_c[held] <= 0:
                    continue
                s_after = topo.min_cost_to_group(p_pos, r_serves, comp) if r_serves else 5
                d_p = topo.interact_cost(po, p_pos, comp)
                if ticks_left < d_p + ctime + s_after - 1:
                    continue
                focus_bonus = 4 * len(ings) + (1 if p_idx_num == 0 else 0)
                eff_c = max(1, d_p + 10 - focus_bonus)
                base_slot = len(ings)
                for s_off in range(min(2, need_c[held])):
                    pot_targets.append((eff_c + s_off, p_pos, base_slot + s_off))

            pot_targets.sort()
            for eff_c, p_pos, slot_id in pot_targets[:3]:
                tasks.append(
                    CandidateTask(
                        kind=f"put_{held}_pot",
                        target_feat=p_pos,
                        goal_states=self._filter_comp_goals(p_pos, comp),
                        interact=True,
                        cost=eff_c,
                        pot_slot=(p_pos, slot_id),
                    )
                )

            # 3b. Disconnected supplier room (no pots in `comp`) -> place ingredient on bridge counter
            if topo.disconnected and not r_pots:
                cand_ing_c = [c for c in topo.bridge_ing_counters if c in empty_r_counters]
                need_dish_now = self._bridge_needs_dish(pot_info, other_held, counter_objs)
                if not cand_ing_c and not need_dish_now and topo.bridge_dish_counter in empty_r_counters:
                    cand_ing_c = [topo.bridge_dish_counter]
                for bx in cand_ing_c[:2]:
                    tasks.append(
                        CandidateTask(
                            kind=f"stage_bridge_{held}",
                            target_feat=bx,
                            goal_states=self._filter_comp_goals(bx, comp),
                            interact=True,
                            cost=max(1, topo.interact_cost(po, bx, comp) + 2),
                            counter_lock=bx,
                        )
                    )
                return self._pad_tasks(tasks, po)

            # 3c. Connected room with directional relay bridge (strictly downstream toward pots!)
            my_pot_d = topo.po_min_pot_cost.get(po, 999)
            other_pot_d = topo.po_min_pot_cost.get(other_po, 999)
            if topo.relay_counters and (coop_hx or partner_uses_counters):
                for rx in topo.relay_counters:
                    rx_pot_d = topo.counter_best_pot_cost.get(rx, 999)
                    # Strict monotonicity: drop ONLY if we are strictly farther from pots than `rx`'s pot-side
                    # AND partner is closer to pots than we are!
                    if rx in empty_r_counters and my_pot_d >= rx_pot_d + 4 and other_pot_d <= rx_pot_d + 4:
                        c_rx = topo.interact_cost(po, rx, comp)
                        if c_rx + rx_pot_d + 1 < my_pot_d:
                            tasks.append(
                                CandidateTask(
                                    kind=f"relay_{held}",
                                    target_feat=rx,
                                    goal_states=self._filter_comp_goals(rx, comp),
                                    interact=True,
                                    cost=max(1, c_rx + rx_pot_d + 4),
                                    counter_lock=rx,
                                )
                            )

            # 3d. EMERGENCY HAND-UNLOCK: if no pot accepts `held` AND a pot needs start_cooking or dish while
            # no player holds a dish, drop `held` onto nearest empty counter immediately to free hands!
            if not pot_targets and (any_pot_needs_start or (any_pot_needs_dish and not dish_already_in_flight)):
                if empty_r_counters:
                    cx = min(empty_r_counters, key=lambda c: topo.interact_cost(po, c, comp))
                    tasks.append(
                        CandidateTask(
                            kind=f"unlock_drop_{held}",
                            target_feat=cx,
                            goal_states=self._filter_comp_goals(cx, comp),
                            interact=True,
                            cost=max(1, topo.interact_cost(po, cx, comp)),
                            counter_lock=cx,
                        )
                    )

            # 3e. All pots busy cooking & dish IS already covered -> prestage onto adjacent counter or wait near pot
            if not pot_targets and r_pots:
                staged_ing_count = sum(1 for nm in r_counter_objs.values() if nm in ("onion", "tomato"))
                if dish_already_in_flight and staged_ing_count < 2 and ticks_left > 32:
                    for px in topo.prestage_counters:
                        if px in empty_r_counters:
                            tasks.append(
                                CandidateTask(
                                    kind=f"prestage_{held}",
                                    target_feat=px,
                                    goal_states=self._filter_comp_goals(px, comp),
                                    interact=True,
                                    cost=topo.interact_cost(po, px, comp) + 14,
                                    counter_lock=px,
                                )
                            )
                            break
                soonest_p = min(
                    r_pots,
                    key=lambda p: (
                        state.get_object(p).cook_time_remaining if state.has_object(p) and state.get_object(p).is_cooking else 0,
                        topo.interact_cost(po, p, comp),
                    ),
                )
                tasks.append(
                    CandidateTask(
                        kind=f"hold_{held}_near_pot",
                        target_feat=soonest_p,
                        goal_states=self._filter_comp_goals(soonest_p, comp),
                        interact=False,
                        cost=topo.interact_cost(po, soonest_p, comp) + 20,
                    )
                )
            return self._pad_tasks(tasks, po)

        # CASE 4: Empty-handed (`held is None`)
        # 4a. Start cooking any idle pot whose ingredients complete its target recipe (`old_dynamics=False`)
        if not self.mdp.old_dynamics:
            for p_pos, st, ings, rec, rem, ctime in pot_info:
                if p_pos in r_pots and st == "idle" and rec is not None and Counter(ings) == Counter(rec.ingredients):
                    c_start = topo.interact_cost(po, p_pos, comp)
                    tasks.append(
                        CandidateTask(
                            kind="start_cooking",
                            target_feat=p_pos,
                            goal_states=self._filter_comp_goals(p_pos, comp),
                            interact=True,
                            cost=max(1, c_start),
                            cook_claim=p_pos,
                        )
                    )

        # 4b. Pick up a cooked soup staged on a counter
        if r_serves:
            for cx, nm in r_counter_objs.items():
                if nm == "soup":
                    c_pick = topo.interact_cost(po, cx, comp) + topo.min_cost_to_group(cx, r_serves, comp)
                    tasks.append(
                        CandidateTask(
                            kind="pickup_counter_soup",
                            target_feat=cx,
                            goal_states=self._filter_comp_goals(cx, comp),
                            interact=True,
                            cost=max(1, c_pick),
                            counter_lock=cx,
                        )
                    )

        # 4c. Disconnected Pure Supplier Room (no pots in `comp`)
        if topo.disconnected and not r_pots:
            need_dish = self._bridge_needs_dish(pot_info, other_held, counter_objs)
            empty_bridge = [c for c in topo.bridge_counters if c in empty_r_counters]
            if need_dish and r_dishes and empty_bridge:
                d_src = min(r_dishes, key=lambda d: topo.interact_cost(po, d, comp))
                tasks.append(
                    CandidateTask(
                        kind="fetch_dish_for_bridge",
                        target_feat=d_src,
                        goal_states=self._filter_comp_goals(d_src, comp),
                        interact=True,
                        cost=max(1, topo.interact_cost(po, d_src, comp) + 2),
                    )
                )
            deficit = self._compute_ingredient_deficit(state, pot_info, other_held, counter_objs)
            for ing in ("onion", "tomato"):
                if deficit[ing] > 0 and r_ing_disp[ing] and empty_bridge:
                    i_src = min(r_ing_disp[ing], key=lambda d: topo.interact_cost(po, d, comp))
                    tasks.append(
                        CandidateTask(
                            kind=f"fetch_{ing}_for_bridge",
                            target_feat=i_src,
                            goal_states=self._filter_comp_goals(i_src, comp),
                            interact=True,
                            cost=max(1, topo.interact_cost(po, i_src, comp) + 4),
                        )
                    )
            return self._pad_tasks(tasks, po)

        # 4d & 4e: Exact Ricardian Comparative Advantage `(c0_dish + c1_ing) vs (c1_dish + c0_ing)`
        dish_sources = list(r_dishes) + [cx for cx, nm in r_counter_objs.items() if nm == "dish"]
        my_min_dish_cycle = (
            min(topo.feat_to_feat_cost(d, p, comp) + topo.min_cost_to_group(p, r_serves, comp) for d in dish_sources for p in r_pots)
            if (dish_sources and r_pots and r_serves)
            else 999
        )
        other_dishes = [f for f in topo.dish_disp if any(g[0] in other_comp for g in topo.interact_goals.get(f, ()))]
        other_pots = [f for f in topo.pots if any(g[0] in other_comp for g in topo.interact_goals.get(f, ()))]
        other_serves = [f for f in topo.serve_locs if any(g[0] in other_comp for g in topo.interact_goals.get(f, ()))]
        other_min_dish_cycle = (
            min(topo.feat_to_feat_cost(d, p, other_comp) + topo.min_cost_to_group(p, other_serves, other_comp) for d in other_dishes for p in other_pots)
            if (other_dishes and other_pots and other_serves)
            else 999
        )
        my_min_ing_rt = min((topo.feat_to_feat_cost(d, p, comp) * 2 for d in (r_ing_disp["onion"] + r_ing_disp["tomato"]) for p in r_pots), default=999)
        other_ing_disp = [f for f in (topo.onion_disp + topo.tomato_disp) if any(g[0] in other_comp for g in topo.interact_goals.get(f, ()))]
        other_min_ing_rt = min((topo.feat_to_feat_cost(d, p, other_comp) * 2 for d in other_ing_disp for p in other_pots), default=999)

        # Ricardian margin > 0 => I am comparatively better at loading pots & partner is comparatively better at serving!
        ricardo_margin = (my_min_dish_cycle + other_min_ing_rt) - (other_min_dish_cycle + my_min_ing_rt)
        partner_is_specialist_server = coop_hx and (ricardo_margin >= 4) and bool(other_dishes and other_serves)
        partner_is_specialist_loader = coop_hx and (ricardo_margin <= -4) and bool(r_dishes and r_serves)

        if dish_sources and r_serves:
            other_covers_pot = other_held == "dish" and bool(other_pots)
            cand_dish_pots = []
            for p_pos, st, ings, rec, rem, ctime in pot_info:
                if p_pos not in r_pots:
                    continue
                if st == "ready":
                    cand_dish_pots.append((0, p_pos))
                elif st == "cooking":
                    cand_dish_pots.append((rem, p_pos))
                elif st == "idle" and rec is not None and len(rec.ingredients) - len(ings) <= 1 and other_held in ("onion", "tomato"):
                    cand_dish_pots.append((ctime + 3, p_pos))
                elif partner_is_specialist_loader and len(ings) >= 1:
                    cand_dish_pots.append((ctime + 4, p_pos))

            cand_dish_pots.sort()
            if (not coop_hx or partner_is_specialist_server) and other_covers_pot and cand_dish_pots:
                cand_dish_pots = cand_dish_pots[1:]
            if partner_is_specialist_server and other_held in ("dish", "soup"):
                cand_dish_pots = [(r_t, pp) for (r_t, pp) in cand_dish_pots if r_t + 1 < other_min_dish_cycle]

            for rem_t, p_pos in cand_dish_pots[:2]:
                best_d_src = min(
                    dish_sources,
                    key=lambda src: topo.interact_cost(po, src, comp) + topo.feat_to_feat_cost(src, p_pos, comp),
                )
                c_to_d = topo.interact_cost(po, best_d_src, comp)
                c_d_to_p = topo.feat_to_feat_cost(best_d_src, p_pos, comp)
                c_p_to_s = topo.min_cost_to_group(p_pos, r_serves, comp)
                other_pots_free = any(
                    p2 != p_pos and p2 in r_pots and st2 in ("empty", "idle")
                    for p2, st2, _, _, _, _ in pot_info
                )
                eff_rem = rem_t if other_pots_free else min(rem_t, c_to_d + c_d_to_p + 2)
                full_cycle = max(c_to_d + c_d_to_p, eff_rem + 1) + c_p_to_s
                if partner_is_specialist_server:
                    full_cycle += 22
                tasks.append(
                    CandidateTask(
                        kind="fetch_dish",
                        target_feat=best_d_src,
                        goal_states=self._filter_comp_goals(best_d_src, comp),
                        interact=True,
                        cost=max(1, full_cycle),
                        dish_claim=p_pos,
                        counter_lock=best_d_src if best_d_src in r_counter_objs else None,
                    )
                )

        # 4e. Fetch Needed Ingredient for Active/Empty Pots (Strictly Pot-Side Counter Pickup!)
        my_pot_d = topo.po_min_pot_cost.get(po, 999)
        other_pot_d = topo.po_min_pot_cost.get(other_po, 999)

        # On relay layouts (e.g. counter_circuit), pot-side player waits at relay counter while supplier loads it!
        if coop_hx and topo.relay_counters and my_pot_d + 3 <= other_pot_d:
            has_counter_ing = any(nm in ("onion", "tomato") for nm in r_counter_objs.values())
            if not has_counter_ing:
                rx = min(topo.relay_counters, key=lambda r_c: topo.interact_cost(po, r_c, comp))
                tasks.append(
                    CandidateTask(
                        kind="await_relay_pickup",
                        target_feat=rx,
                        goal_states=self._filter_comp_goals(rx, comp),
                        interact=False,
                        cost=max(1, topo.interact_cost(po, rx, comp) + 4),
                    )
                )

        ing_candidates = []
        for p_idx_num, (p_pos, st, ings, rec, rem, ctime) in enumerate(pot_info):
            if p_pos not in r_pots or st not in ("empty", "idle") or rec is None:
                continue
            s_after = topo.min_cost_to_group(p_pos, r_serves, comp) if r_serves else 5
            if ticks_left < ctime + s_after + 3:
                continue
            need_c = Counter(rec.ingredients) - Counter(ings)
            if sum(need_c.values()) == 0:
                continue
            focus_bonus = 4 * len(ings) + (1 if p_idx_num == 0 else 0)
            slot_cursor = len(ings)
            for ing in ("onion", "tomato"):
                cnt = need_c[ing]
                if cnt <= 0:
                    continue
                valid_c_srcs = [
                    cx
                    for cx, nm in r_counter_objs.items()
                    if nm == ing and (topo.disconnected or my_pot_d <= topo.counter_best_pot_cost.get(cx, 999) + 3)
                ]
                sources = list(r_ing_disp[ing]) + valid_c_srcs
                if not sources:
                    continue
                best_src = min(
                    sources,
                    key=lambda src: (
                        topo.interact_cost(po, src, comp)
                        + topo.feat_to_feat_cost(src, p_pos, comp)
                        - (3 if src in r_counter_objs else 0),
                        src[1],
                        src[0],
                    ),
                )
                c_src = topo.interact_cost(po, best_src, comp)
                c_to_p = topo.feat_to_feat_cost(best_src, p_pos, comp)
                spec_pen = 14 if (partner_is_specialist_loader and best_src not in r_counter_objs) else 0
                cycle_c = max(1, c_src + c_to_p + 6 + spec_pen - focus_bonus)
                eff_slots = cnt - (1 if (not coop_hx and other_held == ing) else 0)
                for s_off in range(min(2, max(1 if coop_hx else 0, eff_slots))):
                    ing_candidates.append((cycle_c + s_off, ing, best_src, (p_pos, slot_cursor + s_off)))
                slot_cursor += cnt

        ing_candidates.sort()
        for cycle_c, ing, best_src, p_slot in ing_candidates[:3]:
            tasks.append(
                CandidateTask(
                    kind=f"fetch_{ing}",
                    target_feat=best_src,
                    goal_states=self._filter_comp_goals(best_src, comp),
                    interact=True,
                    cost=cycle_c,
                    pot_slot=p_slot,
                    counter_lock=best_src if best_src in r_counter_objs else None,
                    fills_empty_hand_with_ing=True,
                )
            )

        # If we are specialist fast server and all pots are currently empty, pre-fetch dish right away!
        if partner_is_specialist_loader and r_dishes and r_pots and not cand_dish_pots:
            d_src = min(r_dishes, key=lambda d: topo.interact_cost(po, d, comp))
            tasks.append(
                CandidateTask(
                    kind="prefetch_specialist_dish",
                    target_feat=d_src,
                    goal_states=self._filter_comp_goals(d_src, comp),
                    interact=True,
                    cost=max(1, topo.interact_cost(po, d_src, comp) + 5),
                    dish_claim=r_pots[0],
                )
            )

        # 4f. Connected Relay Supplier (strictly from dispenser-side when partner is on pot-side!)
        if topo.relay_counters and (coop_hx or partner_uses_counters):
            empty_relays = [
                rx
                for rx in topo.relay_counters
                if rx in empty_r_counters
                and my_pot_d >= topo.counter_best_pot_cost.get(rx, 999) + 4
                and other_pot_d <= topo.counter_best_pot_cost.get(rx, 999) + 4
            ]
            if empty_relays:
                rx = empty_relays[0]
                deficit = self._compute_ingredient_deficit(state, pot_info, other_held, counter_objs)
                for ing in ("onion", "tomato"):
                    if deficit[ing] > 0 and r_ing_disp[ing]:
                        best_d = min(r_ing_disp[ing], key=lambda d: topo.interact_cost(po, d, comp))
                        relay_cycle = topo.interact_cost(po, best_d, comp) + topo.feat_to_feat_cost(best_d, rx, comp) + 2
                        tasks.append(
                            CandidateTask(
                                kind=f"supply_relay_{ing}",
                                target_feat=best_d,
                                goal_states=self._filter_comp_goals(best_d, comp),
                                interact=True,
                                cost=max(1, relay_cycle),
                                counter_lock=rx,
                                fills_empty_hand_with_ing=True,
                            )
                        )

        # 4g. Safe Prefetch (fast loader prefetches immediately when specialist server holds dish!)
        can_safely_prefetch = (
            ticks_left > 28
            and not any_pot_needs_start
            and not partner_is_specialist_loader
            and (not any_pot_needs_dish or dish_already_in_flight or bool(r_dishes and coop_hx))
            and (coop_hx or other_held == "dish" or not any_pot_needs_dish)
        )
        if len(tasks) < 4 and can_safely_prefetch and r_pots:
            sample_rec = self._best_recipe_for_pot(state, r_pots[0], ())
            pref_ing = sample_rec.ingredients[0] if sample_rec else "onion"
            if r_ing_disp.get(pref_ing):
                best_d = min(r_ing_disp[pref_ing], key=lambda d: topo.interact_cost(po, d, comp))
                pref_pen = 6 if partner_is_specialist_server else 22
                tasks.append(
                    CandidateTask(
                        kind=f"prefetch_{pref_ing}",
                        target_feat=best_d,
                        goal_states=self._filter_comp_goals(best_d, comp),
                        interact=True,
                        cost=topo.interact_cost(po, best_d, comp) + pref_pen,
                        fills_empty_hand_with_ing=True,
                    )
                )

        tasks.sort(key=lambda t: t.cost)
        dedup: List[CandidateTask] = []
        seen_keys = set()
        for t in tasks:
            k = (t.kind, t.target_feat, t.pot_slot, t.dish_claim, t.cook_claim, t.counter_lock)
            if k not in seen_keys:
                seen_keys.add(k)
                dedup.append(t)
            if len(dedup) == 4:
                break
        return self._pad_tasks(dedup, po)

    def _bridge_needs_dish(self, pot_info, other_held: Optional[str], counter_objs: Dict[Pos, str]) -> bool:
        dishes_present = (1 if other_held == "dish" else 0) + sum(1 for nm in counter_objs.values() if nm == "dish")
        active_soups = sum(
            1
            for _, st, ings, rec, _, _ in pot_info
            if st in ("ready", "cooking") or (st == "idle" and rec is not None and len(ings) >= max(2, len(rec.ingredients) - 1))
        )
        return dishes_present < active_soups

    def _compute_ingredient_deficit(self, state: OvercookedState, pot_info, other_held: Optional[str], counter_objs: Dict[Pos, str]) -> Counter:
        assert self.topo is not None
        need = Counter()
        for _, st, ings, rec, _, _ in pot_info:
            if st in ("empty", "idle") and rec is not None:
                need += Counter(rec.ingredients) - Counter(ings)
        if not need and self.topo.pots:
            rec = self._best_recipe_for_pot(state, self.topo.pots[0], ())
            if rec is not None:
                need += Counter(rec.ingredients)
        if other_held in ("onion", "tomato"):
            need[other_held] -= 1
        for nm in counter_objs.values():
            if nm in ("onion", "tomato"):
                need[nm] -= 1
        return need

    def _filter_comp_goals(self, feat: Pos, comp: Set[Pos]) -> Tuple[PosOri, ...]:
        assert self.topo is not None
        return tuple(g for g in self.topo.interact_goals.get(feat, ()) if g[0] in comp)

    def _pad_tasks(self, tasks: List[CandidateTask], po: PosOri) -> List[CandidateTask]:
        tasks = list(tasks[:4])
        idle = CandidateTask(
            kind="idle",
            target_feat=None,
            goal_states=(po,),
            interact=False,
            cost=60,
        )
        while len(tasks) < 4:
            tasks.append(idle)
        return tasks

    def _tasks_conflict(self, state: OvercookedState, t0: CandidateTask, t1: CandidateTask) -> bool:
        if t0.kind == "idle" and t1.kind == "idle":
            return False
        if t0.pot_slot is not None and t0.pot_slot == t1.pot_slot:
            return True
        if t0.dish_claim is not None and t0.dish_claim == t1.dish_claim:
            return True
        if t0.cook_claim is not None and t0.cook_claim == t1.cook_claim:
            return True
        if t0.counter_lock is not None and t0.counter_lock == t1.counter_lock:
            return True

        # HAND-LOCK FREEDOM INVARIANT:
        # Never allow BOTH agents to fill their hands with ingredients (or hold an ing + fetch another ing)
        # when all pots would become full/cooking and NO dish is in hand!
        assert self.topo is not None
        h0 = state.players[0].get_object().name if state.players[0].has_object() else None
        h1 = state.players[1].get_object().name if state.players[1].has_object() else None
        p0_ends_with_ing = t0.fills_empty_hand_with_ing or (h0 in ("onion", "tomato") and not t0.kind.startswith("put_") and not t0.kind.startswith("stage_") and not t0.kind.startswith("relay_") and not t0.kind.startswith("prestage_") and not t0.kind.startswith("unlock_"))
        p1_ends_with_ing = t1.fills_empty_hand_with_ing or (h1 in ("onion", "tomato") and not t1.kind.startswith("put_") and not t1.kind.startswith("stage_") and not t1.kind.startswith("relay_") and not t1.kind.startswith("prestage_") and not t1.kind.startswith("unlock_"))
        if p0_ends_with_ing and p1_ends_with_ing and not self.topo.disconnected:
            # Check how many open ingredient slots exist across all idle/empty pots right now
            open_slots = 0
            for p_pos in self.topo.pots:
                if not state.has_object(p_pos):
                    rec = self._best_recipe_for_pot(state, p_pos, ())
                    open_slots += len(rec.ingredients) if rec else 3
                else:
                    s_obj = state.get_object(p_pos)
                    if s_obj.is_idle:
                        rec = self._best_recipe_for_pot(state, p_pos, s_obj.ingredients)
                        if rec:
                            open_slots += max(0, len(rec.ingredients) - len(s_obj.ingredients))
            # Under old_dynamics=False, filling the LAST slot of the LAST pot requires an empty hand next tick to start_cooking!
            min_needed_for_both = 2 if self.mdp.old_dynamics else 3
            if open_slots < min_needed_for_both:
                return True
        return False

    # ------------------------------------------------------------------
    # Joint 2-Agent Collision-Free A* Step (`oc-collide` law)
    # ------------------------------------------------------------------
    def _joint_astar_actions(self, state: OvercookedState, t0: CandidateTask, t1: CandidateTask) -> Tuple:
        assert self.topo is not None
        topo = self.topo
        po0 = state.players[0].pos_and_or
        po1 = state.players[1].pos_and_or
        gset0 = set(t0.goal_states)
        gset1 = set(t1.goal_states)

        done0_init = (not t0.interact) and (po0 in gset0)
        done1_init = (not t1.interact) and (po1 in gset1)
        if done0_init and done1_init:
            return Action.STAY, Action.STAY

        def h_fn(s0: PosOri, d0: bool, s1: PosOri, d1: bool) -> int:
            h0 = 0 if d0 else topo.goals_cost(s0, t0.goal_states, t0.interact)
            h1 = 0 if d1 else topo.goals_cost(s1, t1.goal_states, t1.interact)
            return h0 + h1

        def avail_actions(s: PosOri, done: bool, task: CandidateTask, gset: Set[PosOri]):
            if not done and task.interact and s in gset:
                return (Action.INTERACT,)
            return ALL_STEP_ACTIONS

        start_node = (po0, done0_init, po1, done1_init)
        pq = [(h_fn(*start_node), 0.0, 0, start_node, None)]
        best_g = {start_node: 0.0}
        tie = 0
        best_partial = (h_fn(*start_node), 0.0, (Action.STAY, Action.STAY))

        expansions = 0
        while pq and expansions < 400:
            f, g, _, (s0, d0, s1, d1), first_ja = heapq.heappop(pq)
            if d0 and d1:
                return first_ja if first_ja is not None else (Action.STAY, Action.STAY)
            if g > best_g.get((s0, d0, s1, d1), 1e9) + 1e-6:
                continue
            expansions += 1

            acts0 = avail_actions(s0, d0, t0, gset0)
            acts1 = avail_actions(s1, d1, t1, gset1)
            for a0 in acts0:
                ns0 = topo.step_po(s0, a0)
                nd0 = d0 or (a0 == Action.INTERACT) or ((not t0.interact) and (ns0 in gset0))
                for a1 in acts1:
                    ns1 = topo.step_po(s1, a1)
                    if ns0[0] == ns1[0]:
                        continue
                    if ns0[0] == s1[0] and ns1[0] == s0[0]:
                        continue
                    if a0 == Action.INTERACT and a1 == Action.INTERACT and t0.target_feat == t1.target_feat:
                        if t0.target_feat in topo.counters:
                            continue

                    nd1 = d1 or (a1 == Action.INTERACT) or ((not t1.interact) and (ns1 in gset1))
                    step_c = (0.0 if d0 else 1.0) + (0.0 if d1 else 1.0)
                    if d0 and a0 != Action.STAY:
                        step_c += 0.05
                    if d1 and a1 != Action.STAY:
                        step_c += 0.05
                    ng = g + step_c
                    nxt_node = (ns0, nd0, ns1, nd1)
                    if ng + 1e-6 < best_g.get(nxt_node, 1e9):
                        best_g[nxt_node] = ng
                        nh = h_fn(*nxt_node)
                        fja = (a0, a1) if first_ja is None else first_ja
                        if (nh, ng) < (best_partial[0], best_partial[1]):
                            best_partial = (nh, ng, fja)
                        tie += 1
                        heapq.heappush(pq, (ng + nh, ng, tie, nxt_node, fja))

        return best_partial[2]

    # ------------------------------------------------------------------
    # Warranted Collision-Free Best-Response Step vs Unknown / Human Partner
    # ------------------------------------------------------------------
    def _single_warranted_action(self, state: OvercookedState, task: CandidateTask, partner_uses_counters: bool):
        assert self.topo is not None
        topo = self.topo
        me = state.players[self.agent_index]
        other = state.players[1 - self.agent_index]
        po = me.pos_and_or
        other_po = other.pos_and_or
        gset = set(task.goal_states)

        p_act = self._predict_greedy_human_action(state, 1 - self.agent_index, partner_uses_counters)
        p_next_pos = topo.step_po(other_po, p_act)[0]

        def collides_step1(my_act) -> bool:
            my_next_pos = topo.step_po(po, my_act)[0]
            if topo.use_bitboard:
                return topo.hx.oc_collide(
                    topo.idx(po[0]),
                    topo.idx(other_po[0]),
                    topo.idx(my_next_pos),
                    topo.idx(p_next_pos),
                )
            return my_next_pos == p_next_pos or (my_next_pos == other_po[0] and p_next_pos == po[0])

        # High-value immediate INTERACT (scoop soup, deliver soup, load pot, start cooking) if partner isn't stepping onto us
        if po in gset and task.interact:
            if not collides_step1(Action.INTERACT) or task.kind in ("deliver_soup", "scoop_soup", "start_cooking", "put_onion_pot", "put_tomato_pot"):
                return Action.INTERACT

        if po in gset and not task.interact and not collides_step1(Action.STAY):
            return Action.STAY

        # If partner is currently parked on EVERY goal tile of our task:
        # - Tick 0: hold Action.STAY for 1 tick so GreedyHumanModel's `auto_unstuck` vacates it.
        # - Tick >= 1: partner did not auto_unstuck (human / neural BC partner); step 1 tile back to uncrowd them.
        if gset and all(g[0] == other_po[0] for g in gset) and p_next_pos == other_po[0]:
            if self.standoff_ticks == 0 and not collides_step1(Action.STAY):
                self.standoff_ticks = 1
                return Action.STAY
            self.standoff_ticks += 1
            best_retreat = None
            best_dist = abs(po[0][0] - other_po[0][0]) + abs(po[0][1] - other_po[0][1])
            for act in (Direction.NORTH, Direction.SOUTH, Direction.EAST, Direction.WEST):
                if collides_step1(act):
                    continue
                npos = topo.step_po(po, act)[0]
                if npos == po[0]:
                    continue
                d_part = abs(npos[0] - other_po[0][0]) + abs(npos[1] - other_po[0][1])
                if d_part > best_dist:
                    best_dist = d_part
                    best_retreat = act
            if best_retreat is not None:
                return best_retreat
            if not collides_step1(Action.STAY):
                return Action.STAY
        else:
            self.standoff_ticks = 0

        # Dijkstra over `(pos, ori)` where step 1 is strictly collision-free with `(other_po[0] -> p_next_pos)`
        # AND intermediate cells occupied by stationary partner are treated as blocked!
        pq = [(0.0, 0, po, None)]
        best = {po: 0.0}
        tie = 0
        while pq:
            cost, _, cur, f_act = heapq.heappop(pq)
            if cur in gset and f_act is not None:
                return f_act
            if cost > best.get(cur, 1e9) + 1e-6:
                continue
            cand_acts = (*ALL_STEP_ACTIONS, Action.INTERACT) if (f_act is None and cur in gset and task.interact) else ALL_STEP_ACTIONS
            for act in cand_acts:
                if f_act is None and collides_step1(act):
                    continue
                nxt = topo.step_po(cur, act)
                if f_act is not None and nxt[0] == other_po[0] and nxt not in gset:
                    pen = 6.0
                elif f_act is not None and nxt[0] == p_next_pos:
                    pen = 1.5
                else:
                    pen = 0.0
                nc = cost + 1.0 + pen
                if nc + 1e-6 < best.get(nxt, 1e9):
                    best[nxt] = nc
                    tie += 1
                    heapq.heappush(pq, (nc, tie, nxt, act if f_act is None else f_act))

        # Warranted sidestep: pick any non-colliding step (e.g. yielding `po[0]` when `p_next_pos == po[0]`)
        for act in (Direction.NORTH, Direction.SOUTH, Direction.EAST, Direction.WEST, Action.STAY):
            if not collides_step1(act):
                return act
        return Action.STAY

    # ------------------------------------------------------------------
    # Main `Agent.action(state)` Entrypoint
    # ------------------------------------------------------------------
    def action(self, state: OvercookedState):
        if self.topo is None and self.mdp is not None:
            self.topo = HXTopology.for_mdp(self.mdp)
        assert self.topo is not None

        self._update_partner_fiber(state)
        coop_hx = bool(self.fiber_mask & 1)
        partner_uses_counters = bool(self.fiber_mask & 2)

        if coop_hx:
            cands0 = self._build_candidates_for_player(state, 0, coop_hx=True, partner_uses_counters=True)
            cands1 = self._build_candidates_for_player(state, 1, coop_hx=True, partner_uses_counters=True)
            conflict_mask = 0
            for i in range(4):
                for j in range(4):
                    if self._tasks_conflict(state, cands0[i], cands1[j]):
                        conflict_mask |= 1 << (i * 4 + j)
            best_i, best_j, _ = self.topo.hx.oc_assign_best(
                [t.cost for t in cands0],
                [t.cost for t in cands1],
                conflict_mask,
            )
            a0, a1 = self._joint_astar_actions(state, cands0[best_i], cands1[best_j])
            chosen = a0 if self.agent_index == 0 else a1
            self.expected_partner_action = a1 if self.agent_index == 0 else a0
            chosen_task = cands0[best_i].kind if self.agent_index == 0 else cands1[best_j].kind
        else:
            my_cands = self._build_candidates_for_player(
                state, self.agent_index, coop_hx=False, partner_uses_counters=partner_uses_counters
            )
            chosen_task_obj = my_cands[0]
            chosen = self._single_warranted_action(state, chosen_task_obj, partner_uses_counters)
            self.expected_partner_action = None
            chosen_task = chosen_task_obj.kind

        self.prev_state = state
        return chosen, {
            "action_probs": Agent.a_probs_from_action(chosen),
            "hx_fiber": self.fiber_mask,
            "hx_task": chosen_task,
        }

    def actions(self, states, agent_indices):
        out = []
        for s, idx in zip(states, agent_indices):
            self.set_agent_index(idx)
            self.reset()
            if self.mdp is not None:
                self.topo = HXTopology.for_mdp(self.mdp)
            out.append(self.action(s))
        return out
