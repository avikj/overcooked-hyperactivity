# Overcooked-AI × Hyperactivity (`hx`)

[![Kernel](https://img.shields.io/badge/hyperactivity-0%20postulates%20(%23safe%3A%20nothing%20assumed)-000000)](https://github.com/avikj/hyperactivity)
[![Engine](https://img.shields.io/badge/emit--c-overcooked--engine.hypercubical%20%E2%86%92%20C11%20(0%20hy__bad)-ff0a94)](./overcooked-engine.hypercubical)
[![Held-Out H_proxy ZSC](https://img.shields.io/badge/Held--Out%20H__proxy%20ZSC-126.0%20(%2B49.6%25%20vs%20Official%20PPO__BC%2084.2)-ff0a94)](./results_human_bc_zsc.json)
[![NeurIPS 2019 Classic 5](https://img.shields.io/badge/NeurIPS--19%20Mean-304.0%20(0%20collisions)-000000)](./results.json)
[![Overcooked v2 Suite](https://img.shields.io/badge/v2%20Multi--Recipe%20Mean-921.5%20(4.54x%20Human)-000000)](./results.json)
[![License](https://img.shields.io/badge/License-Hyperactive%20Copyfarleft%20v1.0-ff0a94)](./LICENSE)

Zero-postulate cooperative planning, observation-fiber partner refinement, and native `.hypercubical → C11` compilation (`lib/emit-c.hypercubical`) for [`HumanCompatibleAI/overcooked_ai`](https://github.com/HumanCompatibleAI/overcooked_ai), built on [`avikj/hyperactivity`](https://github.com/avikj/hyperactivity).

- **Live interactive arena (`WASD` / Arrows + `Space`)**: <https://avikj.github.io/overcooked-hyperactivity/>
- **100% Genuine `.hypercubical` Execution — Zero Python Planners, Zero Priors, Zero Human Labels, Zero Map-Name Hardcoding**:
  - The entire cooperative intelligence — 128-bit twin-word bitboard reachability (`oce-reach`), orientation-aware wavefront interaction distances (`oce-icost`), causal counter topology classification (`oce-shared-bridges` & `oce-relay-counters`), multi-recipe value-rate optimization (`oce-best-recipe`), exact partner observation-fiber contraction (`oce-update-fiber`, eq. 10.12 `knowledge-after`), pipeline task synthesis (`oce-build-cands`), Hand-Lock Freedom conflict masking (`oce-conflict-mask`), Ricardian comparative-advantage assignment (`oc-assign-best`), coupled 200-expansion 2-agent collision-free A* (`oce-joint-astar-go`), and warranted joint step selection (`oce-warranted-plan`, eq. 1.3 `Warrants`) — is written and conversion-checked inside [`overcooked-engine.hypercubical`](./overcooked-engine.hypercubical) (`1,574` lines, `0` postulates) + [`overcooked.hypercubical`](./overcooked.hypercubical).
  - Lowered directly by `lib/emit-c.hypercubical` (`emit-c-lib`) into self-contained ISO C11 ([`oce_engine_emitted.c`](./oce_engine_emitted.c), `179,958` bytes, **`0` `hy_bad()` call sites**) and compiled to [`libhx_overcooked.so`](./libhx_overcooked.so). [`hx_overcooked.py`](./hx_overcooked.py) (`210` lines) is a zero-logic 46-word state marshaler into `hy_call_proc`.

---

## 1. Zero-Shot Coordination Against Official UC Berkeley CHAI Pre-Trained Models

All RL and imitation baselines below are **UC Berkeley CHAI's own official pre-trained BAIR checkpoints** shipped in `overcooked_ai` (`Rllib*SP` self-play PPO trained for `13.2M–15.6M` environment steps, `Rllib*BC` human-aware PPO trained for `13.2M–15.6M` steps against `BC_train`, and official TF2 `bc_params` `BC_train`), evaluated head-to-head in [`results_human_bc_zsc.json`](./results_human_bc_zsc.json).

### Panel A — Zero-Shot Coordination with Held-Out Neural Human Proxy (`H_proxy = BC_test`, `N = 20` episodes/layout, both seats)

`H_proxy` is trained on 100% of UC Berkeley CHAI's held-out human-human gameplay trials (`2019_hh_trials_test.pickle`) following `behavior_cloning_tf2.py` (`[64, 64]` ReLU on raw `featurize_state` vectors, `ReduceLROnPlateau`). `HX` uses **0 human labels, 0 priors, and 0 scalar reward fitting**:

| Layout | Official `PPO_SP` Self-Play | Official `BC_train + H_proxy` | Official `PPO_SP + H_proxy` | Official `PPO_BC + H_proxy` | **`HX (0-Prior) + H_proxy`** | **vs. Official `PPO_BC`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cramped_room` | 224.0 | 57.0 ± 5.7 | 91.0 ± 7.6 | 134.0 ± 5.1 | **148.0 ± 4.2** | **+10.4%** |
| `asymmetric_advantages` | 444.0 | 52.0 ± 11.0 | 112.0 ± 17.2 | 134.0 ± 10.7 | **274.0 ± 7.0** | **+104.5% (2.04×)** |
| `coordination_ring` | 236.0 | 18.0 ± 3.5 | 50.0 ± 2.3 | 59.0 ± 3.7 | **95.0 ± 4.3** | **+61.0%** |
| `forced_coordination` | 176.0 | 8.0 ± 2.7 | 17.0 ± 5.9 | **30.0 ± 5.7** | 28.0 ± 7.2 | tied within 0.3 SE |
| `counter_circuit_o_1order` | 160.0 | 22.0 ± 3.8 | 8.0 ± 2.3 | 64.0 ± 5.5 | **85.0 ± 5.6** | **+32.8%** |
| **5-Layout Mean (`100` eps/method)** | **248.0** | **31.40** | **55.60** | **84.20** | **126.00** | **+49.6% (`2.27× PPO_SP`, `4.01× BC`)** |

### Panel B — Cross-Play with CHAI's Official `BC_train` (`N = 10` episodes/layout, both seats)

Note that CHAI's official `PPO_BC` (`Rllib*BC`) was explicitly trained for `13.2M–15.6M` steps *in-distribution* against this exact `BC_train` network, whereas `HX` is 100% zero-shot:

| Layout | Official `BC_train + BC_train` | Official `PPO_SP + BC_train` | Official `PPO_BC + BC_train` *(In-Dist)* | **`HX (0-Shot) + BC_train`** |
| :--- | ---: | ---: | ---: | ---: |
| `cramped_room` | 78.0 ± 10.5 | 122.0 ± 4.7 | **158.0 ± 5.5** | 126.0 ± 10.8 |
| `asymmetric_advantages` | 100.0 ± 13.0 | 86.0 ± 20.0 | 210.0 ± 15.6 | **304.0 ± 11.9** |
| `coordination_ring` | 64.0 ± 5.8 | 102.0 ± 7.6 | **134.0 ± 5.2** | 116.0 ± 7.8 |
| `forced_coordination` | 4.0 ± 2.7 | 10.0 ± 4.5 | **78.0 ± 9.6** | 44.0 ± 10.7 |
| `counter_circuit_o_1order` | 34.0 ± 5.2 | 26.0 ± 5.2 | 82.0 ± 9.2 | **112.0 ± 4.4** |
| **5-Layout Mean (`50` eps/method)** | **56.00** | **69.20** | **132.40** | **140.40** *(beats in-dist `PPO_BC`)* |

---

## 2. Official 15-Layout `AgentEvaluator` Suite (`horizon = 400`)

All trajectories pass `AgentEvaluator.check_trajectories(...)` with **0 illegal actions** and **0 vertex or edge-swap collisions** ([`results.json`](./results.json), [`verified_trajectories.json`](./verified_trajectories.json)).

### Part A — NeurIPS 2019 Canonical Suite (`old_dynamics=True`)

| Layout | `Random` | `GreedyHuman` | Published `PPO_SP` | Official BAIR `PPO_SP` | **`HX + GreedyHuman` (ZSC)** | **`HX + HX` (Self-Play)** | Collisions |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cramped_room` | 0.0 | 200.0 | 236.0 | 224.0 | **226.7** | **240** | **0** |
| `asymmetric_advantages` | 6.7 | 280.0 | 376.0 | 444.0 | **336.7** | **480** | **0** |
| `coordination_ring` | 0.0 | 0.0 | 216.0 | 236.0 | **220.0** | **280** | **0** |
| `forced_coordination` | 0.0 | 0.0 | 172.0 | 176.0 | **90.0** *(180.0 supplier)* | **280** | **0** |
| `counter_circuit_o_1order` | 0.0 | 20.0 | 192.0 | 160.0 | **176.7** | **240** | **0** |
| **Classic 5 Mean** | **1.3** | **100.0** | **238.4** | **248.0** | **210.0** | **304.0** | **0** |

### Part B — Overcooked-AI v2 Multi-Recipe & Bonus Suite (`old_dynamics=False`)

In `old_dynamics=False` (explicit pot-cook interaction + onion/tomato multi-ingredient recipes + bonus orders), upstream `overcooked_ai`'s `GreedyHumanModel` crashes (`AssertionError`) on **8 / 8** multi-recipe layouts. Unspecialized `HXOvercookedAgent` achieves **4.54× empirical Human-Human mean**:

| Layout | Upstream `GreedyHuman` | Human-Human 2020 Mean | Human-Human Max | **`HX + HX`** | **vs. Human Mean** | Collisions |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `counter_circuit` | CRASHED | 169.8 | 327 | **952** | **5.61×** | **0** |
| `asymmetric_advantages_tomato` | CRASHED | 246.8 | 486 | **858** | **3.48×** | **0** |
| `cramped_corridor` | CRASHED | 186.3 | 475 | **944** | **5.07×** | **0** |
| `soup_coordination` | CRASHED | 241.4 | 460 | **858** | **3.55×** | **0** |
| `marshmallow_experiment` | CRASHED | 291.2 | 630 | **1,008** | **3.46×** | **0** |
| `marshmallow_experiment_coordination` | CRASHED | 158.1 | 408 | **882** | **5.58×** | **0** |
| `inverse_marshmallow_experiment` | CRASHED | 164.7 | 378 | **756** | **4.59×** | **0** |
| `you_shall_not_pass` | CRASHED | 164.5 | 379 | **1,114** | **6.77×** | **0** |
| **v2 Multi-Recipe 8-Layout Mean** | **0 / 8 run** | **202.9** | **442.9** | **921.5** | **4.54×** | **0** |

---

## 3. Native `.hypercubical → C11` Lowering (`lib/emit-c.hypercubical`)

[`overcooked-engine.hypercubical`](./overcooked-engine.hypercubical) (recorded in `avikj/hyperactivity` at `experiments/overcooked/overcooked-engine.hypercubical`) compiles directly via `emit-c-lib` (`lib/emit-c.hypercubical`) into [`oce_engine_emitted.c`](./oce_engine_emitted.c) → [`libhx_overcooked.so`](./libhx_overcooked.so):

- **Zero postulates, zero `hy_bad()` call sites, zero Python search**: executes 128-bit bitboard BFS, partner observation-fiber updates, multi-recipe pipeline generation, 4×4 comparative-advantage assignment, and 200-expansion coupled 2-agent A* in `188–668 ms` per 400-step episode (`0.47–1.67 ms/step`).
- **O(1) arena memory reset**: `emit-c-lib` reclaims per-tick closure allocations in `O(1)` via `hy_reset()` at the return boundary of `hy_call_proc`.

---

## 4. Reproducing Everything Locally

```bash
# 1. Recompile the emitted C11 engine (if modifying oce_engine_emitted.c)
gcc -O3 -fPIC -shared -std=gnu11 oce_engine_emitted.c -o libhx_overcooked.so

# 2. Run the 15-layout official AgentEvaluator benchmark
python3 benchmark_overcooked.py

# 3. Run the head-to-head zero-shot coordination evaluation against CHAI's official pre-trained BAIR models
python3 benchmark_human_bc_zsc.py

# 4. Export cryptographically hashed 400-step trajectories
python3 export_trajectories.py
```

---

## License

Copyright (c) 2026 Hyperactive Labs, Inc. and Avik Jain (`root@hyperactivity.ai`).
Licensed under the **[Hyperactive Anti-Capitalist Commons & Commercial License v1.0](./LICENSE)**.
