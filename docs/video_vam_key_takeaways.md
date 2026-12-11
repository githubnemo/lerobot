# Video-VAM & SO-101 Key Takeaways (Number-Light Synthesis)

**Last updated:** 2026-12-10
*High-level scientific & engineering conclusions across our real-robot and MuJoCo simulation campaigns (`exp001`–`exp081`). For exact metrics, tables, and checkpoints, see the [Leaderboard](./video_vam_leaderboard.md), [Status](./video_vam_status.md), and [Daily Traces](./daily/README.md) (especially [2026-12-08](./daily/2026-12-08.md) and [2026-12-09](./daily/2026-12-09.md)).*

---

## 1. Model Families: SmolVLA vs. Cosmos 3 Edge vs. Others

- **SmolVLA and Cosmos 3 Edge are the only two competitive architectures** on our SO-101 manipulation data. EVO-1 (InternVL3-1B) improved significantly with delta actions + VLM LoRA, and X-VLA (Florence-2) ran cleanly via soft-prompting, but neither matched SmolVLA or Cosmos 3 Edge.
- **Sample efficiency vs. wall-clock practicality**:
  - **Cosmos 3 Edge** is dramatically more **sample-efficient** — it learns grasping and lifting in far fewer training samples, especially with multi-frame video conditioning.
  - **SmolVLA** is far more **practical per wall-clock minute and at deployment**: it trains several times faster, reaches a higher final closed-loop ceiling within fixed 15–30 min runs, and runs ~2.5× faster at inference.
- **Multi-frame history depends on the backbone**:
  - Adding spaced multi-frame history **hurts frozen-SigLIP SmolVLA** (naively concatenating static single-image tokens causes temporal inertia/overfitting on small datasets).
  - Adding spaced multi-frame video history (`h=5`) **strongly helps Cosmos 3 Edge**, because its 3D WanVAE and 3D RoPE video DiT natively understand spatio-temporal motion.

## 2. Architecture & Training Recipes That Actually Helped

- **Cross-Layer Visual AttnRes helped both SmolVLA and Cosmos 3 Edge**: Letting the action expert softly attend across multiple VLM/DiT depths (zero-initialized as exact identity) consistently improved both offline validation and closed-loop grasping/lifting at near-zero compute cost.
- **Delta arm actions + full 24-D telemetry (`pos_vel_load_curr`)** is the strongest representation once inference/CUDA-graph bugs are fixed; adding a direct **Telemetry AdaRMS Bypass** helped early stacking in both absolute and delta modes.
- **Most trendy transformer micro-upgrades did not help** on small robotics datasets (`Block AttnRes`, `2D Spatial Bias`, `Gated Attn`, `Muon`, and heavy `EMA` on SmolVLA all either had no benefit or hurt closed-loop reactivity).
- **Critical bug fixed (`PowerLawEMA` BF16 underflow)**: Keeping EMA shadows in `bfloat16` silently froze BF16 expert weights early in training while FP32 projections kept moving. Fixing EMA shadows to FP32 resolved both early Cosmos 3 failures and erratic real-robot behavior (`exp037`).

## 3. Offline Validation & Overfitting Detection

- **Direction cosine (`dir_cos`) + First-5 RMSE are reliable general predictors**: Across all model families and RL checkpoints, 10-step arm velocity cosine (`dir_cos`) and `First-5 RMSE` strongly track real closed-loop performance — far better than Full-30 RMSE or naive Val/Train loss ratio.
- **Overfitting detection**: Naive `Val/Train` loss ratio fails (strong policies tightly fit small demo sets while improving closed-loop). True harmful overfitting shows up as **declining `dir_cos`**, collapsing visual sensitivity (`CVS_skill <= 0`), or rising noise-to-output ratio (`NOR`). Both `dir_cos` and `First-5` are now logged live in all trainers.

## 4. Stacking Bottleneck & Proprioception Noise

- **Physical root cause of low stacking despite high lift**: Policies reliably grasp and lift a cube and carry it directly over the second cube, then hover/oscillate without lowering and releasing. Once a cube is held in the gripper, it **occludes the wrist-only camera's view of the target cube** right when precise alignment and descent are needed.
- **Proprioception calibration noise (`state_offset_aug_deg`) trade-off**:
  - Large calibration noise (`±5°`) + heavy state dropout (`25%`) improves robustness to severe day-to-day calibration drift, **but** adds several centimeters of vertical height ambiguity — which hurts occluded placement where joint state is the only accurate height cue.
  - Reducing proprioception noise to light regularization (`±0.5°` / `5%` dropout) improved SmolVLA's placement/stacking and reached our highest `dir_cos`; on Cosmos 3 Edge, stronger noise regularized small-data overfitting better.
  - *(See training/inference note in [2026-12-09](./daily/2026-12-09.md): no augmentation noise is applied at inference; for single-state policies per-sample offset matches per-episode offset marginally, whereas any future multi-step state-history policy must hold one constant offset per episode.)*

## 5. Direct Flow-Policy Reinforcement Learning (`LoRA-Flow-KTO`)

- **Works cleanly with zero extra inference latency** (merged LoRA into the base flow expert, no separate residual network).
- **Pure-binary `0/1` (`--reward-mode sparse`) RL lessons**:
  - With negative repulsion enabled (`lambda_neg > 0`), sparse binary rewards are dangerous when the base policy rarely stacks: repelling failed episodes that *did* grasp and lift destroys lifting.
  - **Positive-only binary RL (`lambda_neg = 0`, tight velocity-KL trust region, frozen action head)** completely eliminates this collapse and stays stable.
  - **Bottom line**: Pure-binary `0/1` RL cannot snowball when the base policy only succeeds on a tiny fraction of rollouts. Solve reliable SFT placement first (e.g., adding a fixed overview/side camera to eliminate wrist-cam occlusion) so the base policy stacks regularly, then run positive-only binary RL on top.


---

## 6. Wrist-Only Data Scaling, Temporal Memory & Staged Pretraining (`exp071`–`exp081`)

- **Data quantity dominated the `4%` stacking cap**: Scaling clean wrist-only demos from a few dozen to a few hundred (`sim280`, still strictly wrist-only) multiplied single-frame SmolVLA stacking tenfold and hit near-100% lift — proving the single wrist camera is not a hard bottleneck once placement geometry is well covered.
- **Temporal & 3D ray conditioning on frozen-SigLIP SmolVLA**: Logarithmic multi-scale pose-tagged history + analytical SO-101 3D FK Plücker rays + zero-init Temporal AttnRes improved grasping precision and distance, but still trailed fast single-frame SmolVLA at fixed wall-clock budgets because SigLIP/SmolVLM lacks native video pretraining (and live `dir_cos` ranked every variant in exact closed-loop order).
- **Cosmos 3 Edge staged pretraining separates helpful video pretraining from harmful pose-extrapolation**:
  - **Stage 1 (`video_pred`, next-frame denoising LoRA) genuinely helps**: It sharply reduced downstream state-reconstruction error and boosted Stage-3 grasping, lifting, visual attention gain, and sample efficiency.
  - **Stage 2 (`state_pred` using past poses) causes closed-loop causal confusion**: Training the model to predict current joint state from past poses amplifies the past-pose pathway, fooling offline teacher-forced metrics while degrading closed-loop execution. Use **Stage 1 `video_pred` → Stage 3** directly.
- **Pure-binary `0/1` Flow-RL status**: Fixing a missing `adarms_cond` pass in `FlowRLTrainer._smolvla_velocities` eliminated collapse on upgraded SmolVLA policies (`ell_demo` dropped `14×`). With `lambda_neg = 0`, positive-only self-imitation stays rock-solid stable on a strong stacking base policy, but roughly matches SFT on large 100-trial evals — pushing decisively higher now calls for gentle placement-phase negative contrast (`lambda_neg > 0`).
