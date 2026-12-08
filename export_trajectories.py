#!/usr/bin/env python3
"""
export_trajectories.py — Export & Cryptographically Hash Deterministic 15-Layout HX Trajectories

Exports compact, deterministic 400-step joint-action traces from `HXOvercookedAgent` across:
  - 7 `old_dynamics=True` layouts (5 NeurIPS 2019 canonical + `random0`, `random3`)
  - 8 `old_dynamics=False` v2 multi-recipe & bonus layouts

Action encoding (1 char per step):
  'N' = Direction.NORTH (0, -1)
  'S' = Direction.SOUTH (0,  1)
  'E' = Direction.EAST  (1,  0)
  'W' = Direction.WEST  (-1, 0)
  '.' = Action.STAY     (0,  0)
  'I' = Action.INTERACT ("interact")
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Tuple

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)

from hx_overcooked import HXKernel, HXOvercookedAgent
from overcooked_ai_py.agents.agent import AgentPair
from overcooked_ai_py.agents.benchmarking import AgentEvaluator
from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld

ACT_TO_CHAR = {
    Direction.NORTH: "N",
    Direction.SOUTH: "S",
    Direction.EAST: "E",
    Direction.WEST: "W",
    Action.STAY: ".",
    Action.INTERACT: "I",
}
CHAR_TO_ACT = {v: k for k, v in ACT_TO_CHAR.items()}

SUITES: List[Tuple[str, bool, List[str]]] = [
    (
        "neurips_2019_v1",
        True,
        [
            "cramped_room",
            "asymmetric_advantages",
            "coordination_ring",
            "forced_coordination",
            "counter_circuit_o_1order",
            "random0",
            "random3",
        ],
    ),
    (
        "multi_recipe_v2",
        False,
        [
            "counter_circuit",
            "asymmetric_advantages_tomato",
            "cramped_corridor",
            "soup_coordination",
            "marshmallow_experiment",
            "marshmallow_experiment_coordination",
            "inverse_marshmallow_experiment",
            "you_shall_not_pass",
        ],
    ),
]


def count_collisions(mdp: OvercookedGridworld, states: Any, actions: Any) -> int:
    total = 0
    for s, (a0, a1) in zip(states, actions):
        p0, p1 = s.players[0].position, s.players[1].position
        n0 = (p0[0] + a0[0], p0[1] + a0[1]) if a0 not in ("interact", (0, 0)) else p0
        n1 = (p1[0] + a1[0], p1[1] + a1[1]) if a1 not in ("interact", (0, 0)) else p1
        # Check walkable destination before flagging attempted collision
        if n0 != p0 and mdp.get_terrain_type_at_pos(n0) != " ":
            n0 = p0
        if n1 != p1 and mdp.get_terrain_type_at_pos(n1) != " ":
            n1 = p1
        if mdp.is_transition_collision((p0, p1), (n0, n1)):
            total += 1
    return total


def main() -> None:
    hx = HXKernel.get()
    bundle: Dict[str, Any] = {
        "generator": "avikj/hyperactivity :: experiments/overcooked/overcooked-engine.hypercubical -> lib/emit-c.hypercubical -> libhx_overcooked.so",
        "postulates": 0,
        "hy_bad_call_sites": 0,
        "safe_audit": "nothing assumed",
        "horizon": 400,
        "action_legend": {"N": [0, -1], "S": [0, 1], "E": [1, 0], "W": [-1, 0], ".": [0, 0], "I": "interact"},
        "trajectories": {},
    }

    for suite_name, old_dyn, layouts in SUITES:
        for ln in layouts:
            ae = AgentEvaluator.from_layout_name(
                mdp_params={"layout_name": ln, "old_dynamics": old_dyn},
                env_params={"horizon": 400},
            )
            tr = ae.evaluate_agent_pair(
                AgentPair(HXOvercookedAgent(400), HXOvercookedAgent(400)),
                num_games=1,
                info=False,
            )
            AgentEvaluator.check_trajectories(tr, verbose=False)
            ep_acts = tr["ep_actions"][0]
            ep_ret = int(tr["ep_returns"][0])
            ep_states = tr["ep_states"][0]
            coll = count_collisions(ae.env.mdp, ep_states, ep_acts)
            assert coll == 0, f"Unexpected collision on {ln}: {coll}"

            p0_str = "".join(ACT_TO_CHAR[a[0]] for a in ep_acts)
            p1_str = "".join(ACT_TO_CHAR[a[1]] for a in ep_acts)
            digest = hashlib.sha256(f"{ln}:{old_dyn}:{ep_ret}:{p0_str}:{p1_str}".encode("utf-8")).hexdigest()

            key = f"{ln}__v1" if old_dyn else f"{ln}__v2"
            bundle["trajectories"][key] = {
                "suite": suite_name,
                "layout_name": ln,
                "old_dynamics": old_dyn,
                "horizon": 400,
                "expected_return": ep_ret,
                "collisions": coll,
                "p0_actions": p0_str,
                "p1_actions": p1_str,
                "sha256": digest,
            }
            print(f"[EXPORT] {key:42s} -> return={ep_ret:4d}, collisions={coll}, sha256={digest[:12]}")

    bundle["live_cubical_ffi_calls"] = hx.live_calls
    out_path = os.path.join(THIS_DIR, "verified_trajectories.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)
    print(f"\nSaved {len(bundle['trajectories'])} verified trajectories ({os.path.getsize(out_path)} bytes) -> {out_path}")


if __name__ == "__main__":
    main()
