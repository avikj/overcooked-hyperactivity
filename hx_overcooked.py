"""
hx_overcooked.py — Thin Zero-Logic State Marshaler for the Checked `.hypercubical` Overcooked-AI Engine

100% of the Overcooked-AI algorithm — 128-bit twin-word bitboard wavefront reachability (`oce-reach`),
orientation-aware interaction cost (`oce-icost`), causal bridge & island relay classification
(`oce-shared-bridges`, `oce-relay-counters`), geometry-aware multi-recipe value-rate optimization
(`oce-best-recipe`), exact partner observation-fiber contraction (`oce-update-fiber`, eq. 10.12
`knowledge-after` with zero prior distribution), exact `GreedyHumanModel` policy prediction
(`oce-ghm-act`), zero-hardcoding pipeline task synthesis (`oce-build-cands`), Hand-Lock Freedom
conflict masking (`oce-conflict-mask`), Ricardian comparative-advantage 4x4 assignment (`oc-assign-best`),
coupled 2-agent collision-free Bellman lookahead (`oce-joint-plan`), and warranted collision-free
best-response (`oce-warranted-plan`, eq. 1.3 `Warrants`) — lives inside checked
`experiments/overcooked/overcooked-engine.hypercubical` (0 postulates) and is emitted directly by
`lib/emit-c.hypercubical` (`emit-c-lib`) into ISO C11 (`oce_engine_emitted.c` -> `libhx_overcooked.so`).

This Python file performs ZERO planning, ZERO BFS, ZERO task scoring, and ZERO heuristic logic:
it packs the raw `OvercookedGridworld` + `OvercookedState` into the 46-word (368-byte) array
expected by `oce-step-proc` and decodes the returned 4-bit action index.
"""

from __future__ import annotations

import ctypes
import os
from typing import Dict, Optional, Sequence, Tuple

from overcooked_ai_py.agents.agent import Agent
from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, OvercookedState

HERE = os.path.dirname(os.path.abspath(__file__))
LIBHX_OVERCOOKED_SO = os.environ.get("LIBHX_OVERCOOKED_SO", os.path.join(HERE, "libhx_overcooked.so"))

DIR_LIST: Tuple[Tuple[int, int], ...] = (
    Direction.NORTH,  # 0
    Direction.SOUTH,  # 1
    Direction.EAST,   # 2
    Direction.WEST,   # 3
)
DIR_TO_CODE: Dict[Tuple[int, int], int] = {d: i for i, d in enumerate(DIR_LIST)}
CODE_TO_ACTION: Tuple = (
    Direction.NORTH,  # 0
    Direction.SOUTH,  # 1
    Direction.EAST,   # 2
    Direction.WEST,   # 3
    Action.STAY,      # 4
    Action.INTERACT,  # 5
)
OBJ_TO_CODE: Dict[Optional[str], int] = {
    None: 0,
    "onion": 1,
    "tomato": 2,
    "dish": 3,
    "soup": 4,
}
TASK_KIND_NAMES: Tuple[str, ...] = (
    "idle",
    "deliver_soup",
    "scoop_soup",
    "start_cooking",
    "put_ing_pot",
    "pipeline_step",
)


def _pack_mask128(cells: Sequence[Tuple[int, int]], width: int) -> Tuple[int, int]:
    lo = 0
    hi = 0
    for x, y in cells:
        idx = y * width + x
        if idx < 64:
            lo |= 1 << idx
        elif idx < 128:
            hi |= 1 << (idx - 64)
    return lo, hi


class HXKernel:
    """FFI handle to `libhx_overcooked.so` emitted by `lib/emit-c.hypercubical` from `overcooked-engine.hypercubical`."""

    _instance: Optional["HXKernel"] = None

    def __init__(self, so_path: str = LIBHX_OVERCOOKED_SO) -> None:
        self._lib = ctypes.CDLL(so_path)
        self._lib.hy_call_proc.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        self._lib.hy_call_proc.restype = ctypes.c_uint64
        self.live_calls: int = 0

    @classmethod
    def get(cls) -> "HXKernel":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def step_buf(self, buf46: ctypes.Array) -> int:
        ptr = ctypes.cast(buf46, ctypes.c_void_p).value
        assert ptr is not None
        arg = (ctypes.c_uint64 * 1)(ptr)
        self.live_calls += 1
        return int(self._lib.hy_call_proc(arg))


class _StaticGridBits:
    """Caches immutable 128-bit terrain bitmasks for an `OvercookedGridworld`."""

    _cache: Dict[Tuple, "_StaticGridBits"] = {}

    @classmethod
    def for_mdp(cls, mdp: OvercookedGridworld) -> "_StaticGridBits":
        key = (tuple("".join(r) for r in mdp.terrain_mtx), bool(mdp.old_dynamics))
        hit = cls._cache.get(key)
        if hit is None:
            hit = cls(mdp)
            cls._cache[key] = hit
        return hit

    def __init__(self, mdp: OvercookedGridworld) -> None:
        self.height = len(mdp.terrain_mtx)
        self.width = len(mdp.terrain_mtx[0])
        self.old_dynamics = 1 if mdp.old_dynamics else 0
        self.pots = list(mdp.get_pot_locations())
        self.counters_set = set(mdp.get_counter_locations())
        self.walk_lo, self.walk_hi = _pack_mask128(mdp.get_valid_player_positions(), self.width)
        self.pots_lo, self.pots_hi = _pack_mask128(self.pots, self.width)
        self.onion_lo, self.onion_hi = _pack_mask128(mdp.get_onion_dispenser_locations(), self.width)
        self.tomato_lo, self.tomato_hi = _pack_mask128(mdp.get_tomato_dispenser_locations(), self.width)
        self.dish_lo, self.dish_hi = _pack_mask128(mdp.get_dish_dispenser_locations(), self.width)
        self.serve_lo, self.serve_hi = _pack_mask128(mdp.get_serving_locations(), self.width)
        self.cnt_lo, self.cnt_hi = _pack_mask128(list(self.counters_set), self.width)


class HXOvercookedAgent(Agent):
    """
    Thin Overcooked-AI `Agent` adapter marshaling raw `OvercookedState` into the checked
    `.hypercubical` -> C11 engine `oce-step-proc` (`libhx_overcooked.so`).
    """

    def __init__(self, horizon: int = 400) -> None:
        self.horizon = horizon
        self._grid: Optional[_StaticGridBits] = None
        self._meta: int = 15  # 4-bit full PartnerStandpoint fiber (SPCoopHX | SPGreedyCounter | SPGreedyNoCounter | SPBoltzmannHuman)
        self._prev_cnt_onion: Tuple[int, int] = (0, 0)
        self._buf = (ctypes.c_uint64 * 46)()
        super().__init__()

    def reset(self) -> None:
        super().reset()
        self._grid = None
        self._meta = 15
        self._prev_cnt_onion = (0, 0)

    def set_mdp(self, mdp: OvercookedGridworld) -> None:
        super().set_mdp(mdp)
        self._grid = _StaticGridBits.for_mdp(mdp)

    @property
    def fiber_mask(self) -> int:
        return self._meta & 0xF

    def action(self, state: OvercookedState):
        if self._grid is None and self.mdp is not None:
            self._grid = _StaticGridBits.for_mdp(self.mdp)
        assert self._grid is not None and self.mdp is not None
        g = self._grid
        w = g.width
        b = self._buf

        b[0] = w
        b[1] = g.height
        b[2] = g.old_dynamics
        b[3] = max(1, self.horizon - int(state.timestep))
        b[4] = int(self.agent_index)
        b[5] = self._meta
        b[6], b[7] = g.walk_lo, g.walk_hi
        b[8], b[9] = g.pots_lo, g.pots_hi
        b[10], b[11] = g.onion_lo, g.onion_hi
        b[12], b[13] = g.tomato_lo, g.tomato_hi
        b[14], b[15] = g.dish_lo, g.dish_hi
        b[16], b[17] = g.serve_lo, g.serve_hi

        n_pots = min(4, len(g.pots))
        for k in range(4):
            if k < n_pots:
                px, py = g.pots[k]
                pidx = py * w + px
                if not state.has_object((px, py)):
                    b[18 + k] = pidx  # status=0 (empty)
                else:
                    soup = state.get_object((px, py))
                    n_o = sum(1 for ing in soup.ingredients if ing == "onion")
                    n_t = sum(1 for ing in soup.ingredients if ing == "tomato")
                    if soup.is_ready:
                        st, rem, ct = 3, 0, 0
                    elif soup.is_cooking:
                        st = 2
                        rem = max(0, int(soup.cook_time_remaining))
                        ct = int(soup.cook_time)
                    else:
                        st, rem, ct = 1, 0, 20
                    b[18 + k] = (
                        (pidx & 0xFF)
                        | ((st & 0xF) << 8)
                        | ((n_o & 0xF) << 12)
                        | ((n_t & 0xF) << 16)
                        | ((rem & 0xFFF) << 20)
                        | ((ct & 0xFFF) << 32)
                    )
            else:
                b[18 + k] = 0

        orders = list(state.all_orders)[:8]
        b[22] = n_pots
        b[23] = len(orders)
        b[24], b[25] = g.cnt_lo, g.cnt_hi

        for r_i in range(8):
            if r_i < len(orders):
                r = orders[r_i]
                ro = sum(1 for ing in r.ingredients if ing == "onion")
                rt = sum(1 for ing in r.ingredients if ing == "tomato")
                rtime = max(1, int(r.time))
                rval = max(0, int(self.mdp.get_recipe_value(state, r)))
                b[26 + r_i] = (ro & 0xF) | ((rt & 0xF) << 4) | ((rtime & 0xFFF) << 8) | ((rval & 0xFFFF) << 20)
            else:
                b[26 + r_i] = 0

        co_lo = co_hi = ct_lo = ct_hi = cd_lo = cd_hi = cs_lo = cs_hi = 0
        for pos, obj in state.objects.items():
            if pos not in g.counters_set:
                continue
            cidx = pos[1] * w + pos[0]
            nm = obj.name
            if cidx < 64:
                bit = 1 << cidx
                if nm == "onion":
                    co_lo |= bit
                elif nm == "tomato":
                    ct_lo |= bit
                elif nm == "dish":
                    cd_lo |= bit
                elif nm == "soup":
                    cs_lo |= bit
            elif cidx < 128:
                bit = 1 << (cidx - 64)
                if nm == "onion":
                    co_hi |= bit
                elif nm == "tomato":
                    ct_hi |= bit
                elif nm == "dish":
                    cd_hi |= bit
                elif nm == "soup":
                    cs_hi |= bit

        b[34], b[35] = co_lo, co_hi
        b[36], b[37] = ct_lo, ct_hi
        b[38], b[39] = cd_lo, cd_hi
        b[40], b[41] = cs_lo, cs_hi
        b[42], b[43] = self._prev_cnt_onion

        for p_i in (0, 1):
            pl = state.players[p_i]
            p_cell = pl.position[1] * w + pl.position[0]
            p_ori = DIR_TO_CODE[pl.orientation]
            p_held = OBJ_TO_CODE.get(pl.get_object().name if pl.has_object() else None, 0)
            b[44 + p_i] = (p_cell & 0xFF) | ((p_ori & 0xF) << 8) | ((p_held & 0xF) << 12)

        out_word = HXKernel.get().step_buf(b)
        self._meta = out_word & ((1 << 48) - 1)
        self._prev_cnt_onion = (co_lo, co_hi)

        act_code = (out_word >> 48) & 0xF
        kind_code = (out_word >> 52) & 0x1F
        chosen = CODE_TO_ACTION[act_code] if act_code < 6 else Action.STAY
        task_name = TASK_KIND_NAMES[kind_code] if kind_code < len(TASK_KIND_NAMES) else "pipeline_step"

        return chosen, {
            "action_probs": Agent.a_probs_from_action(chosen),
            "hx_fiber": self.fiber_mask,
            "hx_task": task_name,
        }

    def actions(self, states, agent_indices):
        out = []
        for s, idx in zip(states, agent_indices):
            self.set_agent_index(idx)
            self.reset()
            if self.mdp is not None:
                self._grid = _StaticGridBits.for_mdp(self.mdp)
            out.append(self.action(s))
        return out
