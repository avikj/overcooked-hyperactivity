# Overcooked-AI × Hyperactivity (`hx`)

[![Kernel](https://img.shields.io/badge/hyperactivity-0%20postulates%20(%23safe%3A%20nothing%20assumed)-10b981)](https://github.com/avikj/hyperactivity)
[![ELF64](https://img.shields.io/badge/%23build--loop-zero--libc%20ELF64%20(6%2C368%20ticks%2Fs)-8b5cf6)](./overcooked-loop.hypercubical)
[![Human BC_test ZSC](https://img.shields.io/badge/Human%20BC__test%20ZSC-122.0%20(4.69x%20BC%2C%209.15x%20PPO__BC)-ec4899)](./results_human_bc_zsc.json)
[![NeurIPS 2019 Classic 5](https://img.shields.io/badge/NeurIPS--19%20Mean-308.0%20(0%20collisions)-3b82f6)](./results.json)
[![Overcooked v2 Suite](https://img.shields.io/badge/v2%20Multi--Recipe%20Mean-913.0%20(4.50x%20Human)-f59e0b)](./results.json)
[![License](https://img.shields.io/badge/License-Hyperactive%20Copyfarleft%20v1.0-ef4444)](./LICENSE)

**Zero-postulate cooperative planning, standalone zero-libc ELF64 hardware synthesis (`#build-loop`), and observation-fiber partner refinement for [`HumanCompatibleAI/overcooked_ai`](https://github.com/HumanCompatibleAI/overcooked_ai), powered by [`avikj/hyperactivity`](https://github.com/avikj/hyperactivity).**

Zero neural network training, zero prior fitting over human trajectories, and zero map-name hardcoding. Every core combinatorial and epistemic primitive is proved constructive in De Morgan cubical type theory (`overcooked.hypercubical` & `overcooked-loop.hypercubical`), checked by conversion across **1.336 billion interaction steps**, and compiled directly into both `libcubical.so` (`ctypes` FFI) and a standalone **995 KB zero-gcc, zero-libc static Linux x86-64 ELF64 binary (`overcooked-hx`)**.

---

## 1. Zero-Shot Coordination with Held-Out Neural Human Proxy (`BC_test`, Berkeley 2019 Human Trials)

Using the native PyTorch Behavioral Cloning (`BC_train`, `BC_test`) and Human-Aware PPO (`PPO_SP`, `PPO_BC`) stack trained directly on UC Berkeley CHAI's 2019 human-human gameplay trials (`2019_hh_trials_train.pickle` & `2019_hh_trials_test.pickle`), `HXOvercookedAgent` (0 human labels, 0 priors, 0 scalar reward fitting) wins **5 out of 5** canonical NeurIPS 2019 layouts when paired zero-shot across both seats with the held-out neural human proxy `BC_test` ([`results_human_bc_zsc.json`](./results_human_bc_zsc.json)):

| Layout | `BC_test` Val Acc | `PPO_SP + BC_test` | `PPO_BC + BC_test` | `BC_train + BC_test` | **`HX + BC_test` (0-Label ZSC)** | **Gain vs. `BC`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cramped_room` | 74.7% | 10.00 | 13.33 | 23.33 | **126.67** | **5.43×** |
| `asymmetric_advantages` | 61.8% | 20.00 | 40.00 | 26.67 | **273.33** | **10.25×** *(6.83× `PPO_BC`)* |
| `coordination_ring` | 56.9% | 16.67 | 10.00 | 46.67 | **106.67** | **2.29×** |
| `forced_coordination` | 58.5% | 0.00 | 3.33 | 13.33 | **23.33** *(40.0 seat 1)* | **1.75×** *(7.00× `PPO_BC`)* |
| `counter_circuit_o_1order` | 63.5% | 0.00 | 0.00 | 20.00 | **80.00** | **4.00×** |
| **5-Layout Overall Mean** | **63.1%** | **9.33** | **13.33** | **26.00** | **122.00** | **4.69× `BC` / 9.15× `PPO_BC`** |

---

## 2. Official `AgentEvaluator` Results (`horizon = 400`)

All trajectories pass `AgentEvaluator.check_trajectories(...)` with **0 illegal actions** and **0 vertex or edge-swap collisions**.

### Part A — NeurIPS 2019 Canonical Suite (`old_dynamics=True`)

| Layout | `Random` | `GreedyHuman` | Carroll `PPO_SP` | Carroll `CP_SP` | **`HX + GreedyHuman` (ZSC)** | **`HX + Boltzmann` (ZSC)** | **`HX + HX` (Self-Play)** | Collisions |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cramped_room` | 0.0 | 200.0 | 236.0 | 220.0 | **230.0** | **130.0** | **260** | **0** |
| `asymmetric_advantages` | 6.7 | 280.0 | 376.0 | 360.0 | **336.7** | **260.0** | **480** | **0** |
| `coordination_ring` | 0.0 | 0.0 | 216.0 | 220.0 | **210.0** | **123.3** | **280** | **0** |
| `forced_coordination` | 0.0 | 0.0 | 172.0 | 200.0 | **96.7** *(193.3 supplier)* | **13.3** | **280** | **0** |
| `counter_circuit_o_1order` | 0.0 | 20.0 | 192.0 | 200.0 | **180.0** | **86.7** | **240** | **0** |
| **Classic 5 Mean** | **1.3** | **100.0** | **238.4** | **240.0** | **210.7** | **122.7** | **308.0** | **0** |

### Part B — Overcooked-AI v2 Multi-Recipe & Bonus Suite (`old_dynamics=False`)

In `old_dynamics=False` (explicit pot-cook interaction + onion/tomato multi-ingredient recipes + bonus orders), upstream `overcooked_ai`'s `GreedyHumanModel` crashes (`AssertionError`) on **8 / 8** multi-recipe layouts (fixed in our PR to `HumanCompatibleAI/overcooked_ai`). Unspecialized `HXOvercookedAgent` achieves **4.50× empirical Human-Human mean**:

| Layout | Upstream `GreedyHuman` | Human-Human 2020 Mean | Human-Human Max | **`HX + HX`** | **vs. Human Mean** | Collisions |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `counter_circuit` | CRASHED | 169.8 | 327 | **884** | **5.20×** | **0** |
| `asymmetric_advantages_tomato` | CRASHED | 246.8 | 486 | **858** | **3.48×** | **0** |
| `cramped_corridor` | CRASHED | 186.3 | 475 | **944** | **5.07×** | **0** |
| `soup_coordination` | CRASHED | 241.4 | 460 | **858** | **3.55×** | **0** |
| `marshmallow_experiment` | CRASHED | 291.2 | 630 | **1,008** | **3.46×** | **0** |
| `marshmallow_experiment_coordination` | CRASHED | 158.1 | 408 | **882** | **5.58×** | **0** |
| `inverse_marshmallow_experiment` | CRASHED | 164.7 | 378 | **756** | **4.59×** | **0** |
| `you_shall_not_pass` | CRASHED | 164.5 | 379 | **1,114** | **6.77×** | **0** |
| **v2 Multi-Recipe 8-Layout Mean** | **0 / 8 run** | **202.9** | **442.9** | **913.0** | **4.50×** | **0** |

---

## 3. Standalone Zero-GCC, Zero-Libc Linux x86-64 ELF64 Binary (`#build-loop`)

[`overcooked-loop.hypercubical`](./overcooked-loop.hypercubical) (recorded in `avikj/hyperactivity` at `experiments/overcooked/overcooked-loop.hypercubical`) compiles directly via `build-loop-plan` (`lib/elf.hypercubical`) into a **995,872-byte standalone static ELF64 binary** ([`overcooked-hx`](./overcooked-hx)):

- **Zero C compiler, zero `libc`, zero dynamic linker**: emits raw x86-64 machine instructions + Linux `read`/`write`/`exit` syscalls directly from cubical type theory after conversion checking (`1,336,236,506` interaction steps, `3,335 passed, 0 failed`).
- **Branchless 64-bit hardware kernel**: executes monotone 4-bit `PartnerStandpoint` fiber refinement (`oc-i64-fiber-step`), Top-2×2 conflict-masked comparative-advantage assignment (`oc-i64-assign-best`), and 3×3 vertex/edge-swap collision-free joint step selection (`oc-i64-safe-joint-act` via parallel bit-plane `ctz4`) at **6,368.6 frames/sec (`157.0 µs/tick`)** through [`hx_elf_driver.py`](./hx_elf_driver.py).

```bash
python3 hx_elf_driver.py
# Verified standalone zero-libc ELF64 overcooked-hx: {'elf_bytes': 995872, 'frames': 50000, 'elapsed_ms': 7850.99, 'ticks_per_sec': 6368.6, 'us_per_tick': 157.02}
```

---

## 4. Reproducing Everything Locally

```bash
# 1. Run standalone zero-libc ELF64 binary verification (50,000 frames)
python3 hx_elf_driver.py

# 2. Run the 15-layout official AgentEvaluator benchmark
python3 benchmark_overcooked.py

# 3. Train PyTorch BC_train / BC_test + PPO_SP / PPO_BC on Berkeley's 2019 human trials & evaluate HX + BC_test
python3 benchmark_human_bc_zsc.py
```

---

## License

Copyright (c) 2026 Hyperactive Labs, Inc. and Avik Jain (`root@hyperactivity.ai`).
Licensed under the **[Hyperactive Anti-Capitalist Commons & Commercial License v1.0](./LICENSE)**.
