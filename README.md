# Overcooked-AI × Hyperactivity (`hx`)

- **Interactive Monograph & Playable Arena (`WASD` / Arrows + `Space`)**: <https://avikj.github.io/overcooked-hyperactivity/>
- **Core Repository & Compiler (`lib/emit-c.hypercubical`)**: [`avikj/hyperactivity`](https://github.com/avikj/hyperactivity)
- **License**: [Hyperactive Anti-Capitalist Commons & Commercial License v1.0](./LICENSE)

State-space factorization (`fiberEquiv`, `in-fiber`) and universal observation-fiber partner safety (`Warrants`, `SafeAt`) for [`HumanCompatibleAI/overcooked_ai`](https://github.com/HumanCompatibleAI/overcooked_ai) (Carroll et al., NeurIPS 2019), written in De Morgan cubical type theory ([`overcooked.hypercubical`](./overcooked.hypercubical) and [`overcooked-engine.hypercubical`](./overcooked-engine.hypercubical)) and lowered directly via `lib/emit-c.hypercubical` (`emit-c-lib`) into standalone ISO C11 ([`oce_engine_emitted.c`](./oce_engine_emitted.c) → [`libhx_overcooked.so`](./libhx_overcooked.so)).

### Mathematical Architecture

1. **Macro/Spatial State-Space Factorization (`oc-state-factor-equiv`, `oc-thm-motion-preserves-macro`)**:
   - Factors the composite kitchen state $M \times \mathrm{Sp}$ via `fiberEquiv oc-macro-proj` into discrete macro-states $M = (\mathrm{Held}_0, \mathrm{Held}_1, \mathrm{Pots}, \mathrm{Counters})$ — with commutative bit-packed pot multisets (`oc-pot-bag-add`, `oc-thm-pot-bag-comm`) — and spatial fibers $\mathrm{fiber}(\pi_M, b)$ over each fixed macro-state $b \in M$. Pure spatial transitions act inside each fiber (`in-fiber`) and leave $M$ invariant (`in-fiber-key`).
   - Synthesizes quotient macro-subgoals (`oce-build-cands`), enforces hand-lock conflict masking (`oce-conflict-mask`), and solves exact $4 \times 4$ comparative-advantage makespan assignment (`oc-assign-best`).
2. **Spatial Coupling-Zone Partition (`oc-spatial-zone-partition`, `oce-factorized-joint-plan`)**:
   - Partitions 2-agent spatial coordinates by 2-step neighborhood overlap on 128-bit twin-word bitboards (`Word × Word`). Whenever 2-step balls are disjoint and obstacle-free wavefronts achieve the unconstrained geodesic lower bound, joint routing reduces to two independent $O(1)$ bitboard wavefront lookups; coupled collision-free search executes only inside intersecting corridor fibers.
3. **Online Observation-Fiber Contraction & Universal 128-Bit `SafeAt` (`oce-update-fiber`, `oce-partner-next-fiber`, `oce-safe-over-fiber`)**:
   - Retains unfalsified partner conventions in an online policy fiber (`oce-update-fiber`, `oc-thm-warrants-refine`) without offline human training trajectories, learned priors, or layout-name checks.
   - Projects the live policy fiber onto a 128-bit compatible partner next-position fiber `pFullFiber` (`oce-partner-next-fiber`) and evaluates universal vertex and edge-swap collision freedom (`oce-safe-over-fiber`) in three register operations, deriving orthogonal spatial deference automatically whenever the agent's current cell lies inside `pFullFiber` (`oc-thm-fiber-derives-spatial-deference`).

---

## 1. Zero-Shot Coordination Against Official UC Berkeley CHAI Pre-Trained Models

All RL and imitation baselines below are **UC Berkeley CHAI's official pre-trained BAIR checkpoints** bundled in `overcooked_ai` (`Rllib*SP` self-play PPO trained for `13.2M–15.6M` environment steps, `Rllib*BC` human-aware PPO trained for `13.2M–15.6M` steps against `BC_train`, and official TF2 `bc_params` `BC_train`), evaluated head-to-head in [`results_human_bc_zsc.json`](./results_human_bc_zsc.json).

### Panel A — Zero-Shot Coordination with Held-Out Neural Human Proxy (`H_proxy = BC_test`, `N = 20` episodes/layout, both seats)

`H_proxy` is trained on 100% of UC Berkeley CHAI's held-out human-human gameplay trials (`2019_hh_trials_test.pickle`) following `behavior_cloning_tf2.py` (`[64, 64]` ReLU on raw `featurize_state` vectors, `ReduceLROnPlateau`). `HX` uses no human training labels, no priors, and no scalar reward fitting:

| Layout | Official `PPO_SP` Self-Play | Official `BC_train + H_proxy` | Official `PPO_SP + H_proxy` | Official `PPO_BC + H_proxy` | **`HX (0-Prior) + H_proxy`** | **vs. Official `PPO_BC`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cramped_room` | 224.0 | 57.0 ± 5.7 | 91.0 ± 7.6 | 134.0 ± 5.1 | **143.0 ± 3.9** | **+6.7%** |
| `asymmetric_advantages` | 444.0 | 52.0 ± 11.0 | 112.0 ± 17.2 | 134.0 ± 10.7 | **275.0 ± 7.7** | **+105.2% (2.05×)** |
| `coordination_ring` | 236.0 | 18.0 ± 3.5 | 50.0 ± 2.3 | 59.0 ± 3.7 | **90.0 ± 4.0** | **+52.5%** |
| `forced_coordination` | 176.0 | 8.0 ± 2.7 | 17.0 ± 5.9 | **30.0 ± 5.7** | 24.0 ± 6.7 | within 0.9 SE |
| `counter_circuit_o_1order` | 160.0 | 22.0 ± 3.8 | 8.0 ± 2.3 | 64.0 ± 5.5 | **91.0 ± 4.2** | **+42.2%** |
| **5-Layout Mean (`100` eps/method)** | **248.0** | **31.40** | **55.60** | **84.20** | **124.60** | **+48.0% (`2.24× PPO_SP`, `3.97× BC`)** |

### Panel B — Cross-Play with CHAI's Official `BC_train` (`N = 10` episodes/layout, both seats)

CHAI's official `PPO_BC` (`Rllib*BC`) was trained for `13.2M–15.6M` steps *in-distribution* against this exact `BC_train` network, whereas `HX` is zero-shot:

| Layout | Official `BC_train + BC_train` | Official `PPO_SP + BC_train` | Official `PPO_BC + BC_train` *(In-Dist)* | **`HX (0-Shot) + BC_train`** |
| :--- | ---: | ---: | ---: | ---: |
| `cramped_room` | 78.0 ± 10.5 | 122.0 ± 4.7 | **158.0 ± 5.5** | 138.0 ± 7.6 |
| `asymmetric_advantages` | 100.0 ± 13.0 | 86.0 ± 20.0 | 210.0 ± 15.6 | **292.0 ± 15.6** |
| `coordination_ring` | 64.0 ± 5.8 | 102.0 ± 7.6 | **134.0 ± 5.2** | 120.0 ± 6.7 |
| `forced_coordination` | 4.0 ± 2.7 | 10.0 ± 4.5 | **78.0 ± 9.6** | 48.0 ± 10.0 |
| `counter_circuit_o_1order` | 34.0 ± 5.2 | 26.0 ± 5.2 | 82.0 ± 9.2 | **114.0 ± 4.3** |
| **5-Layout Mean (`50` eps/method)** | **56.00** | **69.20** | **132.40** | **142.40 (+7.6%)** |

---

## 2. Official 15-Layout `AgentEvaluator` Suite (`horizon = 400`)

All trajectories pass `AgentEvaluator.check_trajectories(...)` with **0 illegal actions** and **0 vertex or edge-swap collisions** ([`results.json`](./results.json), [`verified_trajectories.json`](./verified_trajectories.json)).

### Part A — NeurIPS 2019 Canonical Suite (`old_dynamics=True`)

| Layout | `Random` | `GreedyHuman` | Published `PPO_SP` | Official BAIR `PPO_SP` | **`HX + GreedyHuman` (ZSC)** | **`HX + HX` (Self-Play)** | Collisions |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cramped_room` | 0.0 | 200.0 | 236.0 | 224.0 | **210.0** | **220** | **0** |
| `asymmetric_advantages` | 6.7 | 280.0 | 376.0 | 444.0 | **336.7** | **480** | **0** |
| `coordination_ring` | 0.0 | 0.0 | 216.0 | 236.0 | **223.3** | **320** | **0** |
| `forced_coordination` | 0.0 | 0.0 | 172.0 | 176.0 | **90.0** *(180.0 supplier)* | **300** | **0** |
| `counter_circuit_o_1order` | 0.0 | 20.0 | 192.0 | 160.0 | **170.0** | **220** | **0** |
| **Classic 5 Mean** | **1.3** | **100.0** | **238.4** | **248.0** | **206.0** | **308.0** | **0** |

*(Additional NeurIPS 2019 procedural layouts in `results.json`: `random0 = 300`, `random3 = 220`, `0` collisions.)*

### Part B — Overcooked-AI v2 Multi-Recipe & Bonus Suite (`old_dynamics=False`)

In `old_dynamics=False` (explicit pot-cook interaction + onion/tomato multi-ingredient recipes + bonus orders), upstream `overcooked_ai`'s `GreedyHumanModel` raises `AssertionError` on **8 / 8** multi-recipe layouts. Unspecialized `HXOvercookedAgent` averages **817.0** (**4.03×** empirical Human-Human mean `202.9`, `0` collisions):

| Layout | Upstream `GreedyHuman` | Human-Human 2020 Mean | Human-Human Max | **`HX + HX`** | **vs. Human Mean** | Collisions |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `counter_circuit` | CRASHED | 169.8 | 327 | **816** | **4.80×** | **0** |
| `asymmetric_advantages_tomato` | CRASHED | 246.8 | 486 | **936** | **3.79×** | **0** |
| `cramped_corridor` | CRASHED | 186.3 | 475 | **292** | **1.57×** | **0** |
| `soup_coordination` | CRASHED | 241.4 | 460 | **858** | **3.55×** | **0** |
| `marshmallow_experiment` | CRASHED | 291.2 | 630 | **1,008** | **3.46×** | **0** |
| `marshmallow_experiment_coordination` | CRASHED | 158.1 | 408 | **882** | **5.58×** | **0** |
| `inverse_marshmallow_experiment` | CRASHED | 164.7 | 378 | **630** | **3.82×** | **0** |
| `you_shall_not_pass` | CRASHED | 164.5 | 379 | **1,114** | **6.77×** | **0** |
| **v2 Multi-Recipe 8-Layout Mean** | **0 / 8 run** | **202.9** | **442.9** | **817.0** | **4.03×** | **0** |

---

## 3. Native `.hypercubical → C11` Lowering (`lib/emit-c.hypercubical`)

[`overcooked-engine.hypercubical`](./overcooked-engine.hypercubical) (recorded in `avikj/hyperactivity` at `experiments/overcooked/overcooked-engine.hypercubical`) compiles directly via `emit-c-lib` (`lib/emit-c.hypercubical`) into [`oce_engine_emitted.c`](./oce_engine_emitted.c) (`195,535` bytes) → [`libhx_overcooked.so`](./libhx_overcooked.so), reclaiming per-tick bump-arena allocations in $O(1)$ via `hy_reset()` at the return boundary of `hy_call_proc`. [`hx_overcooked.py`](./hx_overcooked.py) is a stateless 46-word marshaler into `hy_call_proc`.

---

## 4. Local Reproduction

```bash
# 1. Compile the emitted ISO C11 engine
gcc -O3 -fPIC -shared -std=gnu11 oce_engine_emitted.c -o libhx_overcooked.so

# 2. Run the 15-layout official AgentEvaluator benchmark
python3 benchmark_overcooked.py

# 3. Run the head-to-head zero-shot coordination evaluation against CHAI's official pre-trained BAIR models
python3 benchmark_human_bc_zsc.py

# 4. Export SHA-256 hashed 400-step trajectories
python3 export_trajectories.py
```

---

## License

Copyright (c) 2026 Hyperactive Labs, Inc. and Avik Jain (`root@hyperactivity.ai`).
Licensed under the **[Hyperactive Anti-Capitalist Commons & Commercial License v1.0](./LICENSE)**.
