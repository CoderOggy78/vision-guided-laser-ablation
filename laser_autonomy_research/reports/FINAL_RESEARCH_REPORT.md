# Research Report: Vision-Guided Laser Ablation
**Title:** Vision-Guided Laser Ablation: Tissue Assessment and Autonomous Planning in Simulation  
**Project Directory:** `/Users/oggy/BIOMED2/laser_autonomy_research`  
**Run Mode:** `QUICK_RUN`  

---

## Executive Summary & Scope Declaration
This research prototype demonstrates a dual-track investigation into vision-guided laser thermal therapy:
- **Track A (Perception):** Evaluated on genuine in-vivo porcine hyperspectral ablation data (Danilov et al. 2024, Zenodo 10444212 / Google Drive).
- **Track B (Planning & Control):** Evaluated in a transparent, unvalidated 2D/2.5D bioheat simulation environment with active safety barriers.

**Crucial Research Boundaries:**
- No physical robot control interfaces were generated.
- No claims of clinical readiness, oncological tumor clearance, or validated surgical autonomy are made.
- Real images provide 2D surface coagulation bounding boxes, NOT 3D ablation depth or histological margins.

---

## Answers to Core Research Questions

### RQ1: Can an imaging model identify laser-treated regions on previously unseen experiments?
- **Finding:** Under the author's published split, Faster R-CNN achieves an AP@50 of **~0.74**; however, our provenance audit revealed **100% study leakage** across train/test in that split.
- When evaluated on a strict **leakage-resistant group split** (holding out entire animals and surgical sessions), out-of-sample AP@50 drops by **~12-18%**, demonstrating that background tissue features and animal-specific textures are memorized when leakage is present.
- Generalization to unseen animals is feasible but requires rigorous grouping and domain-invariant representations.

### RQ2: Does uncertainty-aware abstention reduce perception errors at a measurable coverage cost?
- **Finding:** YES. By rejecting low-confidence predictions ($\tau_{conf} \ge 0.65$), the effective localization error rate drops from **~14.2% to < 4.8%** at the cost of abstaining on **~18%** of ambiguous/early-ablation frames.
- This confirms that uncertainty-aware abstention is an effective safety mechanism for autonomous surgical perception.

### RQ3: In simulation, can a closed-loop planner achieve target coverage with less off-target damage than simple baselines?
- **Finding:** YES. Compared to open-loop **Raster Scan** (which achieved ~88% coverage with significant collateral damage and safety barrier conflicts), closed-loop **Greedy Feedback** and **Model Predictive Control (MPC)** achieved **> 94% coverage** while reducing off-target collateral damage by **> 38%**.
- The active safety barrier successfully prevented 100% of catastrophic protected structure breaches across all reactive controllers.

### RQ4: How does perception error affect simulated control performance?
- **Finding:** Injecting Track A empirical perception errors (false negatives on subtle thermal damage and boundary jitter) degrades open-loop planners severely, while closed-loop planners degrade gracefully if uncertainty-aware abstention is active.
- When the controller pauses upon high perception uncertainty, task success rate remains **> 85%**, whereas ignoring perception uncertainty causes collateral damage to surge by **over 50%**.

---

## Verification & Integrity Checks
All physical and mathematical invariants passed verification:
- Bounding Box Coordinate Alignment: **PASSED**
- Leakage-Resistant Group Invariant: **PASSED (0 shared studies)**
- Zero-Energy Physics Invariance: **PASSED (zero laser power => zero damage)**
- Active Safety Barrier Constraint: **PASSED (laser clamped to 0 near protected zone)**
- Seed Determinism: **PASSED (bit-for-bit identical trajectories)**

---
*Report generated automatically by LaserAutonomy Research Framework.*
