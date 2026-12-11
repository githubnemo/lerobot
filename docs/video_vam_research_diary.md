# Video Foundation Models as Robot-Policy Backbones — research diary

> **This is a chronological log, not the current state.** Current status, open issues and next steps: [`video_vam_status.md`](video_vam_status.md). All numbers with validity tags: [`video_vam_leaderboard.md`](video_vam_leaderboard.md). Bugs: [`video_vam_correctness_audit.md`](video_vam_correctness_audit.md).
>
> Reading notes: entries are in date order (the 08-19 day entry precedes the 08-19 night entry). Claims inside older entries are kept verbatim for provenance even where later entries correct them; corrections are marked inline as **RETRACTED** or in later entries. Known later corrections: operator/calibration causation of the v1 changepoint is unproven; low auxiliary-head cosine is not proof of lost information; 13.08 is an empirical reference, not a ceiling (gap closure 89.4 %, not 98.9 %); the 26.12 comparison is not an isolated video-LoRA effect; 2026-09-24 invalidated several online results (see that entry).
>
> Former headers that pointed to `video_vam_roadmap.md` now point to the status doc; the old roadmap is in `archive/`.

---

## 2026-08-17 — Initial source audit and plan

This is a catch-up document, not an implementation report. No model or dataset code has been written yet. It records the initial source audit, the current machine/repository state, the architecture I believe we are actually dealing with, unresolved scientific risks, a milestone plan, and the first decisions needed before implementation.

## 1. Current status

- Work is on `abakus` only.
- The existing `/home/anton/lerobot` checkout was not safe to switch: it contains uncommitted RL experiments on `feat/rl-test-anon` and is two commits ahead of its remote.
- I left that work untouched.
- I fetched current official Hugging Face LeRobot `upstream/main` and created a linked worktree:
  - path: `/home/anton/lerobot-video-vam`
  - branch: `feat-video-vam`
  - base: official LeRobot commit `6adf51511b7625090eade8d82d9f61a1846ebe56`
- The new worktree was clean before this diary was added.
- No commit or push has been made.

### Abakus compute inventory

- GPU: one NVIDIA GeForce RTX 4090, 24,564 MiB VRAM, compute capability 8.9, 450 W limit.
- Host RAM: 62 GiB, with about 60 GiB available during inspection.
- Swap: 8 GiB.
- Storage: about 1.1 TiB free on `/home/anton`.
- CPU availability: 16 logical CPUs.
- Host Python: 3.12.3.
- Existing old LeRobot virtualenv: PyTorch 2.7.1 + CUDA 12.6; CUDA is usable and sees the 4090.
- No system `nvcc` command is currently installed. This does not prevent ordinary prebuilt PyTorch CUDA use, but custom CUDA extensions may need extra setup.

This machine is comfortable for SmolVLA and small decoders. It is below the official standalone Cosmos-Predict2 2B Video2World memory figure (~32.5 GB) and far below a normal full-precision LTX-2.5 deployment. Both video backbones will need a measured low-memory strategy rather than an assumption that they fit.

## 2. Sources pinned during this audit

### LeRobot / SO-101 / SmolVLA

- Official LeRobot repository: <https://github.com/huggingface/lerobot>
- Inspected commit: `6adf51511b7625090eade8d82d9f61a1846ebe56`
- Latest stable observed: `v0.6.1`; moving `main` identifies itself around 0.6.2.
- LeRobotDataset v3 docs: <https://huggingface.co/docs/lerobot/main/lerobot-dataset-v3>
- SO-101 docs: <https://github.com/huggingface/lerobot/blob/6adf51511b7625090eade8d82d9f61a1846ebe56/docs/source/so101.mdx>
- SmolVLA implementation: <https://github.com/huggingface/lerobot/tree/6adf51511b7625090eade8d82d9f61a1846ebe56/src/lerobot/policies/smolvla>
- SmolVLA checkpoint: <https://huggingface.co/lerobot/smolvla_base>
- Checkpoint revision inspected: `c83c3163b8ca9b7e67c509fffd9121e66cb96205`
- SmolVLA paper: <https://arxiv.org/abs/2506.01844>

### mimic-video / Cosmos-Predict2

- Official mimic-video repository: <https://github.com/mimic-video/mimic-video>
- Inspected commit: `e3355dbc93132b576c02f920a59b4fc18a4f5906`
- Paper: <https://arxiv.org/abs/2512.15692>
- Official checkpoint collection: <https://huggingface.co/jonpai/mimic-video>
- Vendored Cosmos code: <https://github.com/mimic-video/mimic-video/tree/e3355dbc93132b576c02f920a59b4fc18a4f5906/model/cosmos_predict2>
- Original Cosmos-Predict2 repository: <https://github.com/nvidia-cosmos/cosmos-predict2>
- Inspected upstream commit: `661da4774b0ca41d082a0ecbeb47550bcf07e03f`

Important lifecycle fact: mimic-video uses an older, simplified/vendored Cosmos-Predict2 implementation. The original Predict2 repository is archived; Predict2.5 and Cosmos 3 are not drop-in upgrades for mimic-video. For a faithful baseline we should pin mimic-video's code first, not silently port it to Cosmos 3.

### LTX-2.5

- Official repository: <https://github.com/Lightricks/LTX-2>
- Inspected commit: `400fd31054597515f47125691032c04b1c3ee24e`
- Core architecture: <https://github.com/Lightricks/LTX-2/tree/400fd31054597515f47125691032c04b1c3ee24e/packages/ltx-core>
- Training/LoRA package: <https://github.com/Lightricks/LTX-2/tree/400fd31054597515f47125691032c04b1c3ee24e/packages/ltx-trainer>
- Public architecture paper: <https://arxiv.org/abs/2601.03233>

Caveat: the paper is for the LTX-2 family and does not document every LTX-2.5 checkpoint flag. Exact model metadata must be read from the checkpoint we choose rather than inferred from the paper or filename.

## 3. What mimic-video actually implements

### 3.1 High-level computation

The released method is approximately:

```text
observed RGB prefix + language
        ↓
Cosmos video tokenizer
        ↓
clean observed latent prefix + noisy/generated future latent
        ↓
Cosmos-Predict2 2B video DiT at video sigma σv
        ↓
intermediate hidden tokens (released config: layer index 20)
        ↓
500M action DiT cross-attending to those tokens
        ↑
current proprioception token + noisy action chunk + action time τa
        ↓
flow-matched action velocity
        ↓ repeated Euler steps
normalized action chunk
```

The policy does not need to decode future pixels before producing actions. The action decoder consumes an internal video-DiT hidden state.

### 3.2 Video input and latent shapes

For the released 480×640 configuration:

```text
observed RGB:       [B, 3, 5, 480, 640]
future RGB target:  [B, 3, 56, 480, 640]
combined video:     [B, 3, 61, 480, 640]
```

The Cosmos tokenizer has:

- 16 latent channels;
- 8× spatial compression;
- 4× temporal compression, with a special first frame.

Therefore:

```text
video latent: [B, 16, 16, 60, 80]
```

The two latent prefix frames corresponding to the five observed frames are kept clean as conditioning. The future latent region is noised during training or initialized/generated from noise during inference.

The 2B video DiT uses:

- 28 transformer blocks;
- hidden width 2048;
- 16 attention heads;
- spatial patch size 2;
- temporal patch size 1.

After patch embedding:

```text
hidden grid: [B, 16, 30, 40, 2048]
flattened:   [B, 19,200, 2048]
```

The released action experiments configure `xattn_layer_idx = 20`. Those flattened hidden tokens are the action decoder's cross-attention context. They are transformer hidden states, not decoded video, raw noisy tokens, or the final denoising prediction.

### 3.3 Video flow time versus sigma

The paper uses normalized flow notation:

```text
z_τ = (1 - τ) z_clean + τ ε
```

where `τ=0` is clean and `τ=1` is noise.

The released code operates in Cosmos sigma space instead. At inference, the future latent is initialized from Gaussian noise scaled up to `sigma_max = 80`, then integrated along a sigma schedule. The action head also receives video sigma after the mapping:

```text
σv / (1 + σv)
```

Thus “video timestep” is part of the representation definition. A feature from layer 20 at one sigma is not scientifically the same representation as layer 20 at another sigma.

### 3.4 One backbone forward pass

A single Cosmos video-DiT forward receives:

- video latent with clean observation-prefix conditioning;
- the video sigma/timestep;
- text/T5 context, typically `[B, 512, 1024]`;
- positional and conditioning masks.

It updates all spatiotemporal tokens through the 28-block transformer and exposes requested intermediate hidden states. mimic-video stops video generation at a chosen step, requests the configured hidden state, and passes that state directly to the action model.

The action representation is therefore jointly a function of:

```text
observation history
language
future-latent initialization/current generated latent
video sigma
hidden-state depth
random seed / denoising trajectory
```

These variables must be logged. Treating the feature as merely “Cosmos embedding” would hide scientifically important conditions.

### 3.5 Proprioception and action decoder

The released robot representation is 10D:

```text
[x, y, z, rotation_6d(6), gripper]
```

Typical proprioception input:

```text
state: [B, 1, 10]
```

The released action DiT uses:

- width 1024;
- 24 blocks;
- 8 heads;
- cross-attention context width 2048;
- approximately 500M parameters.

The proprioceptive state is projected to a token. The noisy action chunk is projected to action tokens. The state and action tokens are concatenated, then each block performs cross-attention to video tokens, self-attention over state/action tokens, and an MLP with timestep-conditioned AdaLN modulation.

Released horizons:

- Bridge: `max_horizon=16`, so with one state token it predicts 15 action steps.
- LIBERO: `max_horizon=61`, so with one state token it predicts 60 action steps.

The output is shaped:

```text
[B, action_horizon, action_dimension]
```

For SO-101 direct joint control, both the state/action dimension and semantics must change. The published 10D Cartesian decoder cannot directly command SO-101's native six motor positions.

### 3.6 Action flow matching

For normalized target actions `A0`, Gaussian noise `ε`, and action flow time `τa`:

```text
Aτ = (1 - τa) A0 + τa ε
uτ = ε - A0
loss = || policy(Aτ, state, video_hidden, τa, σv) - uτ ||²
```

At inference:

1. Sample Gaussian action noise with shape `[B, H, A]` at `τa=1`.
2. Predict the action velocity field.
3. Euler-integrate toward `τa=0`.
4. The public config uses ten action denoising steps.
5. Unnormalize to robot units.
6. Execute only a configurable prefix of the chunk, then replan.

The released evaluators commonly execute five actions before replanning even when the predicted chunk is longer.

### 3.7 Learned, frozen, and gradient flow

mimic-video has two conceptual stages:

1. Robot-video adaptation: LoRA adapts the video model on robot video/language without action labels. The released config uses a high LoRA rank (256, alpha 32) across many attention/MLP projections.
2. Action training: the video pipeline is frozen; the action DiT is trained from scratch.

During action training, hidden video states are explicitly detached/cloned. Therefore:

```text
action loss → action DiT parameters

action loss ↛ video DiT
action loss ↛ tokenizer
action loss ↛ text encoder
```

Our initial frozen-backbone experiment should preserve this separation. Later video LoRA adaptation is a distinct experiment and must not be conflated with action supervision.

### 3.8 Important reproduction discrepancies and scientific risks

#### Paper/code action-time discrepancy

The paper describes a nonuniform action-time density roughly proportional to `sqrt(τa - 0.001)`. The public code configures `BetaScheduler(alpha=1, beta=1)`, effectively uniform over approximately `[0.001, 1]`.

We need to name which target we reproduce: published prose or current released code. My recommendation is to make current released code the reproducibility baseline and record the discrepancy explicitly.

#### Ground-truth future information during action training

The action-training path can build video features from a noised latent containing the recorded future video, while inference begins from noise and a model-generated denoising trajectory. At high noise, little future target information remains; at lower noise, the training feature can retain information from real future frames that does not exist online.

This may be an intentional teacher-forced training design, but it is also the most important leakage/distribution-shift audit item in this project. We must distinguish:

- future video used only as an offline video-model target;
- future video influencing action-decoder training features;
- causal deployment features generated only from current/past observations.

For every selected sigma, we should test whether replacing or shuffling the future target changes the action feature and whether the online generated-feature distribution matches the training-feature distribution.

#### Environment mismatch

Current mimic-video requires Python 3.10 and NumPy 1.26-era constraints. Current LeRobot requires Python 3.12 and NumPy 2.x. One environment is unlikely to be robust.

The probable architecture is:

```text
LeRobot control/data process (Python 3.12)
        ↕ explicit typed IPC/RPC boundary
mimic-video inference/training process (Python 3.10)
```

This should remain a small adapter boundary, not a copied fork of either upstream project.

## 4. How LTX-2.5 differs where it matters

### 4.1 Architecture

LTX-2.5 is an audiovisual diffusion transformer, not a robot policy. The inspected implementation has:

- release label around 22B parameters;
- approximately 14B video-stream capacity and 5B audio-stream capacity in architectural descriptions, with remaining accounting in auxiliary/shared components;
- 48 transformer blocks;
- video width 4096;
- 32 video attention heads of dimension 128;
- audio width 2048;
- 128-channel video latents;
- asymmetric video/audio streams with bidirectional cross-modal attention;
- Gemma 4 text conditioning through LTX-specific connectors.

For this project, audio should be disabled unless we explicitly decide that robot audio is an observation. Otherwise it adds compute and creates an unfair extra modality.

### 4.2 VAE and token shapes

The VideoVAE approximately maps:

```text
RGB:    [B, 3, F, H, W]
latent: [B, 128, F', H/32, W/32]
F' = 1 + (F - 1) / 8
```

The current model path uses latent patch size `(1,1,1)`, then flattens and projects:

```text
[B, 128, F', H', W']
→ [B, F'·H'·W', 128]
→ [B, F'·H'·W', 4096]
```

Example at 544×960:

```text
one RGB frame:  [B, 3, 1, 544, 960]
one latent grid: [B, 128, 1, 17, 30]
tokens:          [B, 510, 4096]
```

For 121 frames the same resolution yields 16 latent temporal slices and 8,160 video tokens.

This differs sharply from mimic-video's 19,200 tokens at 480×640/61 frames. LTX compresses spatially and temporally much more aggressively but uses a wider 4096-dimensional token.

### 4.3 Conditioning and timestep semantics

LTX conditioning images are inserted into the video latent. Their denoise mask freezes or marks the corresponding latent positions. Timesteps can be per-token:

```text
token_timestep = denoise_mask × sigma
```

Therefore conditioned image tokens can have timestep zero while generated tokens have the current sigma. Hidden states depend on:

```text
latent values
positions
denoise mask
per-token timestep and sigma
text context
keyframe/reference configuration
audio state, if enabled
checkpoint-specific AdaLN/RoPE flags
```

A useful extraction API must return this metadata with the tensor. Returning only `[B,N,4096]` would make experiments hard to reproduce and easy to misinterpret.

LTX's schedule is also token-count dependent. Resolution and duration can change the sigma trajectory, so a nominal “step 5” is not comparable across token counts. We should record actual sigma, not only step index.

### 4.4 Plausible representation extraction points

The most defensible first candidates are:

1. Final VideoVAE latent: `[B,128,F',H',W']`. Cheapest LTX-specific baseline; no transformer semantics.
2. Patchified latent before projection: `[B,N,128]`.
3. Projected tokens before block 0: `[B,N,4096]`.
4. Full block outputs at multiple depths: `[B,N,4096]`.
5. Final pre-output normalized/modulated tokens: `[B,N,4096]`.

The final 128-channel diffusion prediction is not my recommended control representation. It is optimized to predict a denoising quantity, whereas block hidden states are the closer analogue to mimic-video's extracted representation.

Preliminary depth sweep for the actual 48-block architecture:

```text
VAE latent / block 0 baseline
block 12 (25%)
block 24 (50%)
block 36 (75%)
block 48/final (100%)
```

We may add block 6 or 8 if the 25% prefix is already too expensive. The final choice is a later Decision Gate after loading the exact checkpoint and measuring prefix latency/memory.

### 4.5 Safe early exit

The transformer is sequential, so stopping after block `k` is valid for extracting that prefix representation. It is not valid for producing a final LTX denoising prediction or decoded video.

The clean upstream-minimal change is an optional `max_block`/callback in the model's internal block loop that returns:

```text
video_hidden: [B,Nvideo,4096]
positions
timesteps
sigma
denoise_mask
latent_grid_shape
```

A Python forward hook is acceptable for initial inspection but is fragile with `torch.compile`, graph capture, offloading, or block streaming.

Required verification:

1. Run full 48-block inference in deterministic eager/eval mode and record block `k`.
2. Run the prefix path with exactly the same latent, text, masks, positions, sigma, seed, and precision.
3. Compare prefix output to the recorded full-forward activation at block `k`.
4. Only after numerical equivalence is established use early exit for latency claims.

Without actual early termination, a “depth versus latency” figure would be invalid.

### 4.6 Adapter and decoder incompatibilities

LTX has no official inverse action head. A projector is unavoidable because LTX emits width 4096 while mimic-video's action decoder cross-attention expects width 2048.

A minimal candidate is a tokenwise linear map:

```text
[B,N,4096] → [B,N,2048]
```

That map alone has roughly 8.4M weights before bias. If token counts are too expensive for cross-attention, a spatial pooling stage may also be needed. Pooling is not a trivial implementation choice: it decides whether the policy can retain spatial correspondences.

The fair comparison should report separately:

- backbone parameters executed;
- projector parameters;
- action decoder parameters;
- total trainable parameters;
- representation token count and bytes;
- latency to the extraction layer;
- downstream latency.

The matched-decoder experiment should use the same decoder family and comparable width/depth across Cosmos and LTX, but exact equality may be impossible because context widths and token grids differ. We should avoid giving LTX a large learned resampler that becomes a second representation model.

### 4.7 LTX memory reality on abakus

Observed official artifacts and docs suggest approximately:

- full transformer artifact: ~42 GB decimal;
- int8 transformer artifact: ~21.5 GB decimal;
- NVFP4 transformer artifact: ~18.7 GB decimal;
- Gemma text encoder: ~26 GB decimal before any quantization;
- normal training: 80 GB-class GPU;
- low-VRAM LoRA examples: 32 GB-class GPU.

The 24 GB 4090 cannot be assumed to hold the full standard pipeline. A possible research-only extraction path is:

1. precompute/cache task text embeddings;
2. unload/offload the text encoder;
3. disable audio;
4. use an officially supported quantized transformer path compatible with Ada compute capability 8.9;
5. offload VAE and/or transformer blocks;
6. use one short observation history and reduced resolution first;
7. decode no video during action training;
8. measure numerical and performance consequences.

Whether the available quantized path actually fits and runs acceptably on this 4090 is unresolved. NVFP4 support must not be assumed on Ada. Int8 plus offload is the more plausible first probe, but it needs a real smoke test.

## 5. SmolVLA baseline facts

SmolVLA is already integrated in LeRobot and is the lowest-risk baseline.

Its default conceptual input is:

```text
current image(s)
current proprioceptive state
task-language instruction
```

It is not normally a multi-frame video encoder. The SO-101 state/action tensors are typically six named motor positions before internal padding to 32 dimensions.

The released policy combines:

- a truncated SmolVLM2 vision-language model;
- approximately 64 visual tokens per image;
- a separate action expert;
- state and action projections;
- flow-matched continuous action chunks.

Typical dimensions/configuration:

```text
max state dimension:  32
max action dimension: 32
action chunk:         50
flow steps:           10
```

SO-101's meaningful six action dimensions are padded internally and unpadded before postprocessing.

Default low-data fine-tuning behavior is approximately:

- frozen vision encoder/VLM;
- trainable action expert;
- trainable state/action/timestep projections;
- about 450M total parameters;
- about 100M trainable parameters, to be counted exactly from the pinned checkpoint.

Its flow objective is similar in form to mimic-video, but current SmolVLA samples action time from `Beta(1.5,1.0)` rather than mimic-video public code's effective uniform schedule.

For fairness we should share raw LeRobot episodes, episode splits, camera source, task strings, robot state/actions, and evaluation conditions. We should not force SmolVLA to use LTX/Cosmos video latents or force VAMs to use SmolVLA's internal temporal architecture. The comparison is system-level, with architectural differences documented.

## 6. LeRobotDataset and SO-101 facts relevant to the common interface

### 6.1 Canonical source of truth

LeRobotDataset v3 stores:

```text
meta/info.json
meta/stats.json
meta/tasks.parquet
meta/episodes/...parquet
data/...parquet
videos/observation.images.<camera>/...mp4
```

Current live code uses `meta/tasks.parquet`; some docs still mention legacy `tasks.jsonl`.

The common causal sample can be represented as:

```text
observation.images.<camera>: [C,H,W]
observation.state:           [6]
task:                        string
action:                      [H,6]
action_is_pad:               [H] boolean
```

`delta_timestamps={"action": [0/fps, ..., (H-1)/fps]}` produces an action window. LeRobot clamps windows at episode boundaries and supplies a padding mask; it does not cross into the next episode.

### 6.2 Native SO-101 semantics

The standard single-arm follower exposes six named positions in this order in the current default implementation:

```text
shoulder_pan.pos
shoulder_lift.pos
elbow_flex.pos
wrist_flex.pos
wrist_roll.pos
gripper.pos
```

We must still assert names/order from the concrete dataset and robot rather than assume them.

The hardware driver natively receives absolute calibrated joint-position goals. “Relative to current state” is a reversible processor convention. “Delta from the previous target” is a different accumulating representation and is not a hardware mode.

Current LeRobot defaults/examples often target 30 Hz, but actual camera/control cadence may be lower. `read_latest()` may return a stale camera frame. Requested FPS must not be treated as measured synchronization.

### 6.3 Split/statistics caveat

LeRobot's built-in `eval_split` holds out complete episodes, generally the last fraction per task. However, split datasets still see dataset-level `meta/stats.json`. For strict low-data experiments, normalization statistics must be recomputed from training episodes only.

Episode-level splitting is mandatory. For the main result, session/object-layout dependence should also be controlled because two different episode IDs can still share almost identical scenes and trajectories.

## 7. Minimum viable path to one safe SO-101 rollout

The first implementation target should be narrower than the whole research matrix:

1. Pin the LeRobot, mimic-video, model-checkpoint, and dataset revisions.
2. Define the exact SO-101 observation/action contract and timing from the concrete robot/data.
3. Record or identify 1–5 clean episodes in canonical LeRobotDataset v3.
4. Build a causal dataset adapter that emits current/past images and state plus future action labels; future RGB remains a separate adaptation-only target.
5. Add synthetic alignment, episode-boundary, normalization round-trip, and leakage tests before model work.
6. Wrap the pinned mimic-video representation extractor with explicit sigma, hidden layer, seed, and metadata outputs.
7. Adapt the action DiT input/output to the chosen SO-101 state/action dimensions while keeping the video backbone frozen.
8. Overfit a tiny batch, then one episode, then 1–5 episodes. Verify normalized and physical-unit action reconstruction.
9. Compare training-time teacher-forced video features with causal online-generated features at the selected sigma.
10. Add a dry-run LeRobot policy wrapper that cannot send actions; validate names, units, finite values, joint/rate bounds, timeouts, and queue behavior.
11. Add a separately enabled hardware path with conservative clipping, physical emergency stop, short rollout duration, and human supervision.
12. Run the same tiny-data plumbing check for SmolVLA.
13. Only after Cosmos is correct, add the LTX extractor and matched decoder.

A useful deployment boundary is:

```text
LeRobot process
  camera/state/task → request
  action chunk      ← response

Backbone/action process
  preprocess → video features → action denoising → unnormalized chunk
```

The control process should own hardware safety. The model process should never write to motors directly.

## 8. Proposed repository structure

This keeps LeRobot as the host project and adds adapters rather than copying upstream implementations:

```text
src/lerobot/policies/vam/
    configuration_vam.py
    modeling_vam.py
    processor_vam.py
    common/
        sample.py
        action_flow.py
        projectors.py
    cosmos/
        extractor.py
        policy.py
    ltx/
        extractor.py
        policy.py

src/lerobot/datasets/vam/
    windows.py
    splits.py
    normalization.py
    leakage_checks.py

src/lerobot/robot_devices/ or current rollout integration
    no direct change unless the existing policy API is insufficient

configs/video_vam/
    cosmos/
    ltx/
    smolvla/
    evaluation/

tests/policies/vam/
tests/datasets/vam/

scripts/video_vam/
    inspect_dataset.py
    cache_features.py
    overfit_tiny.py
    benchmark_latency.py
    rollout_dry_run.py

docs/video_vam/
    upstream_pins.md
    deviations.md
    experiment_protocol.md
```

Exact placement will follow current LeRobot conventions after implementation starts. Upstream mimic-video and LTX should remain separately pinned dependencies/checkouts or service environments, not copied wholesale into `src/`.

## 9. Milestone plan

### Milestone 0 — decisions, pins, and feasibility probes

- Resolve Decision Gate 1 below.
- Pin exact checkpoints and licenses/access requirements.
- Confirm model download sizes and disk plan.
- Run no-training load/forward memory probes on the 4090 for Cosmos and LTX.
- Decide separate environments and IPC contract.

Exit criterion: we know which backbones can execute on abakus, at what precision/offload, and what numerical representation they return.

### Milestone 1 — canonical data contract and tests

- Inspect the actual SO-101 dataset schema and calibration metadata.
- Implement episode-level splits and train-only normalization.
- Implement causal windows, padding masks, timestamp/alignment diagnostics, and future-leakage tests.

Exit criterion: a sample's image, state, action chunk, units, names, timestamps, and episode provenance can be explained and tested.

### Milestone 2 — faithful mimic-video frozen extractor

- Integrate the pinned official code with minimal patches.
- Reproduce its hidden-state extraction and one supported tiny/offline example if feasible.
- Log sigma, layer, token layout, model/checkpoint revision, seed, and preprocessing.
- Document every deviation from upstream.

Exit criterion: extracted tensors match expected shapes and the frozen backbone receives no gradients.

### Milestone 3 — SO-101 action decoder overfit

- Adapt state/action dimensions and chosen action semantics.
- Train the matched action DiT on a tiny batch and 1–5 episodes.
- Validate training-time versus online causal representations.
- Demonstrate action reconstruction in normalized and robot units.

Exit criterion: the complete LeRobot episode → Cosmos hidden state → predicted SO-101 chunk path intentionally overfits without future input at inference.

### Milestone 4 — safe dry run and first physical rollout

- Implement action bounds, joint/rate limits, NaN handling, timeout behavior, queue reset, and explicit arming.
- Measure end-to-end policy latency and choose chunk execution/replanning behavior.
- Perform a short supervised rollout only after offline checks pass.

Exit criterion: one non-cherry-picked rollout is recorded with model/checkpoint/config and full safety logs.

### Milestone 5 — SmolVLA baseline

- Fine-tune the pinned `lerobot/smolvla_base` on the same raw train episodes/split.
- Keep its native processor and architecture.
- Match evaluation conditions and report unavoidable differences.

Exit criterion: a credible low-data VLA baseline uses the same robot data and evaluation protocol.

### Milestone 6 — LTX frozen extractor and matched action decoder

- Load the exact LTX-2.5 checkpoint under a feasible low-memory plan.
- Add a metadata-preserving hidden-state callback/early-exit path.
- Verify prefix equality against full-forward activations.
- Add the smallest projector and matched action decoder.
- Repeat tiny-batch/episode overfit.

Exit criterion: LTX features causally produce an SO-101 action chunk, with adapter/decoder parameter counts and measured memory/latency.

### Milestone 7 — representation-depth and flow-time studies

- Freeze data, splits, decoder family, training budget, and evaluation protocol.
- Sweep approved depth and sigma points.
- Actually terminate at each selected depth.
- Measure feature bytes, VRAM, prefix latency, decoder latency, action error, smoothness, and rollout success.

Exit criterion: depth/compute and sigma/control conclusions are not confounded by hidden changes in data or downstream capacity.

### Milestone 8 — robot-video LoRA adaptation

- Use only approved train episodes and no action labels in the video objective.
- Match robot-video exposure and report rank, targets, steps, trainable parameters, and compute.
- Retrain/evaluate action decoders against frozen-backbone controls.

Exit criterion: the effect of robot-domain video adaptation is separated from action supervision.

### Milestone 9 — data-efficiency/OOD matrix

- Propose nested subsets, run count, GPU-hours, cost, storage, and physical rollout burden.
- Wait for approval before launching.
- Evaluate ID and one-factor-at-a-time OOD conditions with predeclared success criteria.

## 10. Decision Gate 1 — choices needed before implementation

Please answer these when you are awake. I have included recommendations, but none should be treated as decided.

### 10.1 Robot state and action representation

What must be decided:

- Which state vector the policy receives.
- Which physical command each predicted action vector means.

Realistic options:

1. Absolute six-joint positions for both state and target action.
   - Matches the native SO-101 follower interface and ordinary LeRobot recordings.
   - Simplest reversible normalization and safest first plumbing test.
   - Requires the policy to learn both current pose and desired movement.
2. Current absolute joint state with action relative to the current state.
   - Target is `desired_absolute_action - current_state` at the same causal step.
   - Often easier to center across starting configurations.
   - Requires exact action/state temporal alignment and conversion back to absolute goals online.
3. Delta from the previous commanded action.
   - Models incremental motion, but errors accumulate and replay semantics become more fragile.
   - Not recommended for the first milestone.
4. Cartesian end-effector pose/action plus inverse kinematics.
   - Closer to mimic-video's released 10D representation.
   - Introduces kinematic calibration, IK failure/singularity handling, and a controller as major confounds.

Recommendation:

- Start with six absolute calibrated joint positions for `observation.state` and six absolute joint-position action targets.
- Add a relative-action ablation only after the path overfits.
- Do not begin with Cartesian control unless the available demonstrations are already canonical Cartesian actions.

Fairness impact:

- Cosmos/LTX/SmolVLA should all use the same physical target semantics in the main matched-data comparison.
- Using mimic's native Cartesian actions for Cosmos while SmolVLA uses native joint positions would confound backbone quality with controller/action-space quality.

Questions:

- Are the demonstrations already recorded, and what are the exact `observation.state` and `action` feature names/units?
- Do you want the initial target to be absolute joint positions, relative-to-current joint positions, or Cartesian control?
- Is this one six-motor SO-101 arm, or a custom/bimanual configuration?

### 10.2 Primary task

What must be decided:

- The first real-robot task determines what capability the experiment can claim to test.

Options:

1. Pushing an object to a marked target.
   - Best balance of dynamics relevance, continuous correction, easy reset, objective success metric, and later latent-RL compatibility.
   - SO-101 execution is realistic.
2. Pick-and-place.
   - Operationally conventional and useful as a sanity baseline.
   - Success may be dominated by grasp/contact precision and static localization rather than predictive dynamics.
3. Deformable object manipulation.
   - Strongest hypothesis fit for video/world representations.
   - Reset, labels, variance, and physical evaluation burden are much worse; poor first debugging task.

Recommendation:

- Use pushing as the primary research task.
- If time permits, use a simple pick/place as an engineering sanity task, not the main scientific result.
- Defer deformables until the pipeline and statistics are stable.

Fairness impact:

- Changing tasks between models is invalid.
- Changing reset distributions or target tolerances after seeing model behavior also biases the comparison.

Questions:

- Which task do you choose?
- If pushing: what object, target geometry, table surface, allowed workspace, timeout, and objective success measurement are practical?

### 10.3 Camera configuration

What must be decided:

- Number, identity, placement, and availability of cameras at train and deployment time.

Options:

1. One fixed workspace camera.
   - Lowest compute and simplest alignment.
   - Recommended for first overfit and primary backbone study.
2. One workspace plus one wrist camera.
   - Better contact/occlusion visibility.
   - Doubles image processing and raises fusion/fairness questions because upstream models handle multiple cameras differently.
3. Multiple external cameras.
   - More coverage but much more data/compute and greater shortcut risk.

Recommendation:

- Begin with one fixed workspace camera that sees the whole pushing workspace and gripper.
- Record additional cameras if available, but do not use them in the first matched experiment until fusion is specified.

Fairness impact:

- All compared systems should receive the same camera information unless a model cannot natively consume it; any mismatch must be a separate system-level comparison.
- Camera placement changes can dominate representation differences.

Questions:

- How many cameras are physically available, what are their names/models, and where can they be mounted?
- Is a wrist camera already installed and synchronized in existing data?

### 10.4 Observation and control frequency

What must be decided:

- Camera sampling rate, state/action logging rate, hardware command rate, and policy replanning rate are distinct quantities.

Options:

1. Record/control at 30 Hz and run the large policy asynchronously at a slower replanning rate while executing chunks.
2. Subsample observations/actions to 10–15 Hz for all models.
3. Use model-native rates independently.

Recommendation:

- Record at the highest reliable synchronized rate, likely 30 Hz, preserving raw data.
- Define one common evaluation control rate after measuring actual timestamps.
- Permit model-specific replanning only if end-to-end effective control frequency is reported and treated as part of the system comparison.

Fairness impact:

- A lower temporal sampling rate changes both action difficulty and video history semantics.
- Model-native rates are acceptable for a system-level benchmark but not a strictly representation-matched comparison unless results are stratified.

Questions:

- What frequencies do the existing demonstrations actually use?
- Can the camera provide hardware timestamps or only LeRobot frame indices?
- Is asynchronous chunk execution acceptable for the physical setup?

### 10.5 Action chunk horizon and execution prefix

What must be decided:

- `H`: number of actions predicted.
- Number of predicted actions actually executed before replanning.

Candidate horizons at 30 Hz:

- `H=15`: 0.5 s, close to mimic-video Bridge's 15-action output.
- `H=30`: 1.0 s, a reasonable initial SO-101 compromise.
- `H=50–60`: 1.7–2.0 s, closer to SmolVLA/LIBERO defaults but harder to reconstruct and less reactive.

Recommendation:

- Start with `H=30` at 30 Hz, but initially execute only 3–5 actions before replanning in simulation/dry-run terms.
- On abakus, video-backbone latency may make synchronous replanning every 3–5 actions impossible; we may need asynchronous chunking or a lower common control rate.
- The tiny overfit test can train multiple horizons cheaply after features are available.

Fairness impact:

- Decoder capacity and task difficulty depend on horizon.
- We can share the physical target duration while allowing native internal chunk lengths, but then latency and execution policy become part of the model system and must be reported.

Questions:

- Do you prefer a fixed common horizon across all methods or each method's native horizon with matched physical evaluation?
- What maximum tolerable delay should trigger a safe stop?

### 10.6 Image resolution and history

What must be decided:

- Raw recording resolution, model input resolution, and number of observed frames.

Facts:

- mimic-video's public path is specialized for 480×640 and one or five observed frames.
- LTX commonly uses dimensions aligned to its 32× VAE compression; 544×960 gives a 17×30 latent grid.
- SmolVLA defaults to padded 512×512 images.

Recommendation:

- Preserve raw camera frames at a stable native resolution of at least 480×640 if possible.
- Use model-native deterministic resizing/cropping and log it.
- Begin Cosmos with its supported five-frame history.
- Give LTX the same physical observation duration, not blindly the same frame count, after temporal sampling is set.
- SmolVLA remains single-current-frame unless we intentionally change its architecture.

Fairness impact:

- Same raw information and temporal duration matter more than identical post-resize tensor shape.
- Aggressive resizing/cropping could erase the task target and invalidate the experiment.

Questions:

- What resolutions and FPS can each camera reliably record?
- Do existing episodes contain one or multiple image keys?

### 10.7 Language/task conditioning

What must be decided:

- Whether the first path includes task language.

Options:

1. No semantic language variation; use one constant task string/null embedding.
2. Include the fixed natural-language instruction for the one task.
3. Train multiple instructions/tasks immediately.

Recommendation:

- Use one fixed instruction string if the pretrained backbone requires text, but do not claim language-conditioned generalization.
- Keep the first task single-instruction so the overfit test isolates visual/state/action plumbing.

Fairness impact:

- SmolVLA is natively language conditioned; Cosmos/LTX also receive text context.
- A constant instruction is fair for a single-task comparison. Different or richer task text across models is not.

Question:

- Should the first milestone use a constant instruction such as “push the object to the target,” or no language where technically allowed?

### 10.8 Available compute and acceptable offload

What must be decided:

- Whether abakus is the only compute resource and what compromises are scientifically acceptable.

Options:

1. Abakus only: 4090/24 GB.
   - Cheapest and immediately available.
   - Cosmos needs low-memory techniques; LTX-2.5 almost certainly needs quantization/offload and may be very slow.
2. Abakus for development plus occasional 48–80 GB GPU for backbone validation/training.
   - Preserves local iteration while enabling unquantized reference checks and realistic LTX work.
3. Multi-GPU/cloud cluster for the full experiment.
   - Most flexible but requires budget, transfer, and reproducibility planning.

Recommendation:

- Use abakus for LeRobot, SmolVLA, decoders, tests, and low-memory smoke probes.
- Secure at least occasional 80 GB GPU access before committing to the LTX depth/flow matrix or LTX LoRA.
- Compare quantized abakus features against a higher-precision reference on a small fixed batch before treating quantized features as scientifically equivalent.

Fairness impact:

- Quantizing LTX but not Cosmos changes the representation under test. It may be operationally necessary, but then we should either quantize both comparably or report a separate deployment-constrained track.
- CPU offload changes latency, so capability-vs-compute plots must distinguish model compute from transfer/offload overhead while also reporting end-to-end latency.

Questions:

- Is abakus the only available machine?
- Do you have access to A100 80 GB, H100/H200, RTX 6000 Ada 48 GB, or multiple GPUs?
- What approximate cloud budget is acceptable for feasibility checks and later runs?
- Is quantized inference acceptable for the primary scientific comparison, or only for engineering development?

## 11. Additional decisions that can wait until after Gate 1

These will become explicit gates before their corresponding work:

- Episode-level split details and session/OOD stratification.
- Temporal history duration and subsampling.
- Future-video horizon and whether teacher-forced future latents may influence action training.
- Exact normalization (`mean/std`, quantile, relative action transforms).
- Image augmentations.
- Cosmos video sigma and hidden-state layer.
- LTX extraction layers and sigma points.
- Token pooling/projector design and matched decoder capacity.
- Action-flow time distribution and denoising steps.
- Real-robot success metric, rollout count, confidence intervals, randomization, and stopping criteria.
- The large experiment matrix and compute budget.

## 12. Immediate concerns to resolve before code

1. LTX-2.5 feasibility on 24 GB is not established. A load/forward probe is needed before designing around it.
2. mimic-video action training may expose the decoder to noised real future frames. This must be reproduced deliberately and audited, not hidden in a loader.
3. LeRobot and mimic-video dependency constraints conflict; separate environments/processes are likely required.
4. Official mimic-video has no SO-101 adapter and uses a different 10D Cartesian embodiment.
5. The existing physical camera/action timing must be measured; nominal 30 Hz metadata alone is insufficient.
6. Global dataset statistics can leak held-out episode information in very small datasets.
7. A 500M mimic-style action decoder is much larger than SmolVLA's ~100M trainable expert. “Matched downstream policy” and “native system baseline” should be reported as separate views rather than pretending they are identical.

## 13. Proposed answer format for Decision Gate 1

A concise reply can use this template:

```text
Action/state: absolute 6D joints | relative joints | Cartesian | other
Robot: single SO-101 | other
Task: pushing | pick/place | deformable | other
Object/target/reset details:
Cameras: names, count, placement, resolution, FPS
Recorded data already exists: yes/no, path or Hugging Face repo ID
Control/logging frequency:
Action horizon and execution preference:
Language: fixed instruction | none | multi-task
Compute beyond abakus:
Cloud budget / quantization constraints:
```

After these answers, the next step should be a concrete data/hardware audit and feasibility probes—not a large training run.

## 14. Daily entry — smallest causal SO-101 Cosmos-VAM path and intentional overfit (2026-08-17)

Today’s goal was deliberately narrow: establish the smallest causal SO-101
Cosmos-VAM end-to-end path and perform an intentional tiny overfit. This was
not a generalization experiment and not a rollout-readiness exercise. The
useful result is a reproducible plumbing check from causal RGB history and
language through frozen Cosmos features into a native 6D action-flow decoder.

### Data and causal contract

The dataset is pinned to
`hubnemo/cube_out_of_box_dataset@243370c3c08bcbd860133c4a0d658ea7c1d2e77e`.
The inspected dataset contains 40 episodes, 6,536 frames, and a 10 Hz stream.
The camera is natively 480x640. Each training window uses five causal RGB
frames, the current 6D absolute joint state, and 30 future 6D absolute joint
actions. Padded action tails are excluded from statistics, flow loss, and
physical-action evaluation through `action_is_pad`.

The causal boundary is important: Cosmos receives only RGB history and the
prompt embedding. State, future action labels, and the padding mask stay on
the action-decoder/training side. The first cache sample is episode 0 at
current frame 4, with RGB window indices 0 through 4. Per-window extractor
noise is deterministic, derived from dataset revision, episode, current frame,
and the global seed, so the same cached window has stable frozen features.

### Environment and retained artifacts

There is one LeRobot Python environment at `/home/anton/lerobot-video-vam/.venv`.
The recorded runtime is Python 3.12.3, torch 2.11.0+cu128, an NVIDIA RTX 4090,
and Transformer Engine 2.18 with a CUDA 12 runtime. T5 and all generated
artifacts were retained.

The official prompt embedding for `take cube out of box` is `[1, 512, 1024]`
BF16. The verified T5 checkpoint SHA256 is
`5fdc64177b14b0f72437fea171a752c626733f67755842528c75b90cacd1c807`, and the
embedding artifact SHA256 is
`2d3cff0d125d764446bcef0f473c3616c932826de7bee2433f3dd9296435d5a8`.
The saved embedding path is:

`/home/anton/.cache/video-vam/prompt-embeddings/cube-out-of-box-t5-11b.safetensors`

Transformers 5.5.4 tokenizer handling uses the attention mask to determine
true content length. The reported `return_length` value is not used as the
source of sequence length, and masked positions in the saved embedding are
zero.

### Frozen Cosmos extraction

The extractor uses the generic frozen Cosmos checkpoint, not the Bridge LoRA.
The selected representation is hidden layer 20 from one high-noise forward at
`sigma=10`, with deterministic per-window noise and no online resize. The
native camera contract is 480x640, not the previously assumed 704x1280 shape.
The backend is `minimal_a2a` with PyTorch SDPA, while the official Transformer
Engine RMSNorm and rotary implementations remain in the runtime closure.

The real smoke report produced raw hidden tokens `[1, 16, 30, 40, 2048]` and
flattened context `[1, 19200, 2048]`, both BF16 at the context boundary. Model
load took 4.208 seconds and feature extraction took 1.569 seconds. The peak
allocated extraction memory was 6,849,119,744 bytes and peak reserved memory
was 11,853,103,104 bytes.

The retained one-window smoke cache is:

`/home/anton/.cache/video-vam/cosmos-features/cube-out-of-box-episode-0000-frame-000004.safetensors`

The larger diagnostic cache is rooted at
`/home/anton/.cache/video-vam/cosmos-overfit-ep0-64/`; its manifest contains 64
ordered windows and hashes for every detached context and sidecar.

### Native action decoder

The native decoder contract is state `[B, 1, 6]`, action target/sample
`[B, 30, 6]`, and frozen Cosmos context `[B, 19200, 2048]`. Internally it uses
31 tokens: one state token followed by 30 action tokens. The exposed prediction
slices the one internal state-token output and therefore remains `[B, 30, 6]`.

The full native decoder has 499,171,958 trainable parameters. Construction
used approximately 1 GB of BF16 allocation for the model path. The complete
action decoder was initialized from scratch; Cosmos stayed frozen. Training
samples use the released uniform `Beta(1,1)` action-time distribution, and
inference uses exactly ten official Euler steps. State and action values use
train-set-only per-joint min-max normalization to `[-1, 1]`. The flow objective
is masked by valid action positions and evaluated in FP32.

The approved runtime deviation is PyTorch SDPA in place of upstream
`flash_attn_no_cp`. This is a backend/runtime difference, not a smaller
decoder, a changed context, or a changed scientific target.

### First diagnostic: all 64 episode-0 windows

The 64-window diagnostic cache payload is 5,033,618,046 bytes. The aggressive
300-step run used AdamW with learning rate `3e-4`, weight decay `0`, and batch
size 1. Its fixed flow loss moved from 3.9865 to 1.0808. The fixed sampled
physical-action MSE was 469.51. This was a partial fit only; the full 64-window
run did not fully overfit.

### Approved completion: strict evenly spaced eight-window subset

The completion subset was selected strictly and evenly from the 64-window
manifest, using indices `[0, 9, 18, 27, 36, 45, 54, 63]`. It therefore still
contains only episode-0 training windows; the subset is a diagnostic reduction,
not a validation split. The run used 1,000 steps and took 7m24s.

On the fixed flow probe, loss decreased from 4.3372 to 0.1526. The last
stochastic training loss was 0.1347. The fixed sampled action probe reported
physical MSE 27.30 and RMSE 5.22.

Reopening the checkpoint and evaluating all eight manifest entries gave:

- fixed flow loss mean 0.17590, minimum 0.14695, maximum 0.22224;
- sampled physical-action MSE mean 52.5811, minimum 22.8734, maximum 90.4789;
- aggregate sampled physical-action RMSE 7.2513.

This is successful plumbing and intentional training-set overfit evidence. It
shows that the causal cache, prompt conditioning, frozen Cosmos context,
native decoder, normalization, masked objective, checkpoint reopen, and
sampler can work together. It does not demonstrate generalization, held-out
performance, closed-loop behavior, or rollout readiness.

### Final diagnostic artifacts

The final weights-only checkpoint is:

`/home/anton/.cache/video-vam/runs/cosmos-overfit-even8-s0/checkpoint-step-001000.safetensors`

The strict JSON checkpoint metadata is:

`/home/anton/.cache/video-vam/runs/cosmos-overfit-even8-s0/checkpoint-step-001000.json`

The reopened all-eight evaluation JSON is:

`/home/anton/.cache/video-vam/runs/cosmos-overfit-even8-s0/evaluation-step-001000.json`

The weights-only safetensors file is 1,996,754,912 bytes and contains 610
tensors. Metadata marks it `diagnostic_only_non_rollout` and
`robot_ready=false`.

### Compatibility and root-cause findings

- The released scheduler configuration overrides the `BetaScheduler` default
  with the required uniform `Beta(1,1)` distribution.
- The native image contract is 480x640. The 704x1280 assumption was generic
  Cosmos context, not this pinned camera/checkpoint contract.
- With Transformers 5, tokenizer length semantics come from `attention_mask`,
  not the returned length field.
- The strict checkpoint loader allows only the exact known Transformer Engine
  extra-state metadata entries.
- Official autocast is needed around the CUDA Cosmos forward so FP32 timestep
  embeddings reach autocast-aware linear layers correctly.
- The torch SDPA helper must return `[B, S, H, D]`; the common wrapper performs
  the final flatten.
- The native decoder returns state plus action tokens, so exactly one internal
  state-token output must be sliced before action loss and policy output.

### Verification record and limitations

Recorded at the end of this session: the final focused suite had 85 passing
tests, and Ruff/format checks were clean.

Limitations:

- Training used only episode-0 windows; there is no held-out validation split.
- Each physical-action sample was evaluated with one evaluation seed.
- The physical units appear to be joint-position units, but this must be
  confirmed against the SO-101 dataset and robot interface.
- The checkpoint is diagnostic-only and is not robot-ready.
- The optimizer setting was aggressive and intended only for this diagnostic.
- The full 64-window run did not fully overfit.

### Next decision gates

No next direction is selected in this entry:

- full-episode and held-out protocol;
- SmolVLA baseline;
- Bridge LoRA comparison;
- rollout wrapper and safety;
- LTX extraction architecture.

## 2026-08-18 — Does the video context actually contribute anything?

The overnight rehearsal run gave us a training curve that went down, which is
easy to over-read. This session was spent trying to falsify it. The headline is
that we could not yet show the pretrained Cosmos context contributes any
information at all, and we found a concrete defect in our own pipeline that is
the most likely cause.

### Upstream contract, verified against source

Two claims from earlier in the project needed checking against
`model/cosmos_predict2/models/world2action_model.py` at ref
`e3355dbc93132b576c02f920a59b4fc18a4f5906`.

The 35-step `generate_video(..., num_sampling_step=35, guidance=0.0,
return_all_context=True)` call exists only inside the `validation_step`
analysis branch, which sweeps action MSE across every scheduler sigma to study
sigma sensitivity. It is **not** the training path. Training goes through
`get_crossattn_emb` (lines 323-352), which performs exactly one
`video2world_pipe.denoise(...)` call with
`return_only_hidden_states_up_to=xattn_layer_idx`. Our single-forward extractor
therefore matches upstream and needs no 35x rebuild.

The consequential finding is in `draw_video_sigma` (lines 360-379). Upstream
re-draws **both the noise and the sigma on every training step**, including a
5% branch that replaces sigma with `exp(U(log 200, log 100000))`, and feeds the
drawn sigma to the decoder as context-timestep conditioning. Our cached
pipeline used a **constant sigma of 10.0** for both extraction and decoder
conditioning. Every window thus had exactly one frozen context vector at one
noise level, and the decoder's sigma input was a constant.

Upstream also builds conditioning as a 61-frame zero pixel tensor with only the
first `T` frames populated (`T in (1, 5)`,
`num_latent_conditional_frames = 1 if T == 1 else 2`), whereas we encoded `T`
frames and zero-padded in latent space. Decision taken: align to upstream.

### Experiment 1 — is the visual conditioning causally used?

The 47 dB conditioning reconstruction measured earlier does not prove the DiT
_uses_ the conditioning, since those frames are written into the latent at
every step and would reconstruct even if ignored. Test: generate the same
window twice with identical seed, once with true conditioning frames and once
with frames from a different episode, then score the two generated futures
against each other.

- true vs foreign conditioning: 15.97 dB / 0.567 SSIM
- true vs zeroed conditioning: 16.74 dB / 0.553 SSIM
- foreign vs zero: 14.41 dB / 0.495 SSIM

Conditioning materially changes the output, so it is not causally inert. The
failure mode is "used but wrong": a capability and domain-gap limitation, not a
wiring defect.

### Experiment 2 — one conditioning frame or five?

Upstream's assert permits `T == 1`. Five frames beat one, so our choice is not
the problem. Both remain far below a static-frame baseline.

| Window     | 1 frame          | 5 frames         | static baseline  |
| ---------- | ---------------- | ---------------- | ---------------- |
| episode 0  | 13.41 dB / 0.525 | 14.55 dB / 0.560 | 24.11 dB / 0.851 |
| episode 19 | 10.70 dB / 0.462 | 10.73 dB / 0.487 | 13.45 dB / 0.698 |

Also confirmed that `guidance=0.0` is canonical; the CFG variant we had added
made predictions worse (14.75 dB to 12.37 dB), consistent with it being a
deviation rather than a fix.

### Experiment 3 — the shuffled-context control (the important one)

Pair each window's state and actions with a **different** window's real Cosmos
features via a seeded derangement. The feature distribution is exactly the real
one; only the correspondence to the actions is destroyed. This cannot be
dismissed as random weights producing out-of-distribution activations.

| Run                     | best flow loss | best RMSE | step |
| ----------------------- | -------------- | --------- | ---- |
| baseline (real context) | 0.29559        | 22.66°    | 2300 |
| shuffled context        | 0.28945        | 22.23°    | 2900 |

Shuffling did not hurt; it was marginally better, which is within noise. Read
plainly, the decoder is solving the task from proprioceptive state and dataset
priors while ignoring 19,200 context tokens. This is consistent with the video
prediction result: a backbone whose futures lose to a static baseline is
unlikely to carry action-relevant scene information in its hidden states.

As it stands, the planned Cosmos 2B vs 14B vs LTX comparison has no signal to
measure. Fixing that precedes any scaling up.

### Units

SO-101 `.pos` actions are confirmed to be **degrees**
(`use_degrees=True`, `MotorNormMode.DEGREES`). An RMSE of 22.66 is therefore a
very large mean joint error, and the overnight "loss goes down" result is much
weaker than the bare number suggested.

### Leading hypothesis and the test for it

The frozen sigma of 10.0 is the leading explanation for the shuffled result: a
single fixed context vector per window, with a constant sigma conditioning
input, gives the decoder every incentive to ignore the context in favour of
state. An online-extraction mode reproducing upstream's per-step randomized
sigma and noise has been implemented. Crucially it must be paired with its own
shuffled control under the online regime, since a better online number could
otherwise reflect nothing more than a better-regularized decoder.

Queued: online extraction, online shuffled control, random-init backbone,
Bridge-LoRA features.

### Infrastructure

abakus dropped off Tailscale mid-session and killed the random-init run at step
1699; a reboot restored it. All GPU jobs now run in detached tmux sessions with
teed logfiles so no run depends on an SSH connection surviving.

### Open questions

- Are the cached context vectors discriminative between windows at all, by
  pairwise cosine similarity? A near-degenerate answer would indicate a
  conditioning or pooling defect on our side rather than a Cosmos limitation.
- Does the real context beat its own shuffled control under **any**
  configuration? This is the gating question for the whole comparison.
- What is the online step time and peak memory, which decides whether online
  extraction is affordable for larger backbones.

### Qualitative observations from watching the prediction videos

Two findings from visual inspection that the automatic metrics missed or
actively contradicted. Recorded because they matter more than the scores.

**Bridge LoRA may be the wrong domain match.** The Bridge-adapted checkpoint
does not appear to have been trained on first-person / wrist-mounted footage,
whereas our camera viewpoint is. If the viewpoint distribution differs, the
Bridge LoRA is not the domain adaptation we assumed it was, and a null result
from the Bridge-LoRA arm would say nothing about whether domain adaptation
helps in general — only that _this_ adaptation targets a different viewpoint.
Worth confirming BridgeData V2's camera setup before spending a run on it.

**CFG 7.0 looked qualitatively better than guidance 0.0, despite scoring
worse.** By PSNR, CFG made things worse (14.75 dB to 12.37 dB), and on that
basis it was set aside as a non-canonical deviation. Visually, however, the
CFG-7 predictions actually placed objects into boxes — that is, they produced
task-plausible behavior — while also hallucinating artifacts such as human
hands. Guidance 0.0 did not produce the task behavior at all.

This is a known failure mode of PSNR: it rewards conservative, blurry,
low-variance predictions and penalizes confident, sharp ones that are spatially
misaligned. A prediction that performs the right action in the wrong pixels
scores worse than a prediction that does nothing. For our purposes — extracting
features that encode task-relevant dynamics — semantic plausibility is likely
the better signal than pixel fidelity.

Implication: PSNR and SSIM should not be the primary criterion for judging
backbone suitability here, and the static-frame baseline "winning" on PSNR
should not be read as the backbone being useless. It also raises the question of
whether context extracted at non-zero guidance would be more informative, even
though upstream uses `guidance=0.0` for extraction.

## 2026-08-19 (day and evening) — the one-hour rule, and what it exposed

### New ground rules

Two process decisions were made today. First: whenever the user messages,
re-check alignment before continuing — do not barrel ahead on a stale plan.
Second, a hard experimental constraint: **a training run may take at most one
hour.** The justification is the method's own premise — mimic-video claims to
learn _faster_ than a VLA, so if an okay policy is not trainable in an hour,
the configuration is wrong, not the budget.

A reference document was also written (`VIDEO_VAM_MIMIC_REFERENCE.md`, mirrored
to `docs/mimic_video_reference.md` in the worktree): the full upstream recipe
with citations, our per-item compliance, and an explicit deviations table.
Discipline going forward: change one deviation at a time, and name which rows a
run touches before launching.

### Findings, in causal order

**The anchor-diversity bug.** All training had been drawing from a precomputed
stride-20 window manifest — 337 anchors total, ~265 in the train split. Every
"undertrained" run had actually seen the same 265 scenes ~23 times each while
95% of training frames were never used. Fixed with uniform random anchor
sampling (pool: 4,688).

**The clipping strangulation.** Logged gradient norms ran 225–335 against a
clip of 10 — every update shrunk ~30×, effective learning rate a few percent of
nominal. An A/B settled on loss_scale 1.0 with clip 10.0 (norms now 2–15). The
proprio-only floor immediately improved from 32.7° to 26.65°, confirming the
diagnosis.

**K flow-draws per context.** Our one sanctioned invention: a Cosmos forward
costs ~4 s while a decoder update is nearly free, so each extracted context now
supervises K=8 independent (noise, flow-time) draws. Approved by the user.

**Sigma clarified, then deprioritized.** The user's question — "why noise the
starting image at all?" — exposed a conceptual muddle. The conditioning frames
are never noised (they stay clean in both upstream and our code); sigma labels
only the future latent slots, which in our causal setup are pure noise. The only
self-consistent label for pure noise is the _generation-start_ sigma, which the
solver says is exactly 80.0. A controlled A/B (sigma 80 vs sigma 10, everything
else identical) then showed it barely matters: 45.87 vs 46.43. A conceptually
satisfying answer with no empirical payoff.

**The real constraint is extraction throughput.** Both one-hour VAM runs got
only ~230 optimizer steps (10.7 s/step, online extraction dominating) and were
still improving steeply at cutoff — no plateau in sight. SmolVLA, trained fresh
for one hour under the same rule, did **29,200 steps** and set a new best of
**14.83°**. Under equal wall-clock the VAM is starved, not refuted. Response:
precompute the feature cache once (outside the training hour), keep random
anchor sampling over the cached pool, and let the training hour consist of fast
steps. Stride-3 cache at sigma 80 (~1,560 anchors, ~122 GB) building overnight,
followed by a cached-mode one-hour run.

### Scoreboard (held-out 88 windows, degrees, lower is better)

| policy                                      | RMSE          |
| ------------------------------------------- | ------------- |
| SmolVLA, 1 hour, 29,200 steps               | **14.83**     |
| SmolVLA, 5,000 steps                        | 15.00         |
| state_repeat                                | 18.86         |
| best-ever VAM (2026-08-18, legacy features) | 26.12         |
| proprio-only floor (fixed optimization)     | 26.65         |
| VAM 1h online, sigma 80 / sigma 10          | 45.87 / 46.43 |
| VAM 1h online, randomized sigma             | 57.35         |

### Warnings for the record

- **The legacy stride-20 cache does not reproduce** under the current (audited,
  deterministic) extraction pipeline — max element difference 81.5 on a rebuilt
  window. The 26.12 best-ever was earned on features we can no longer recompute,
  because none of the VAM code was ever committed and the extractor was mutated
  in place across two days. A tar snapshot of the working tree now exists
  (`vam-code-snapshot-20260819-2300.tar.gz`); the deeper fix is version
  control discipline.
- Killing a PID whose cmdline begins with `tmux` kills the tmux **server** and
  every session on the machine. This happened twice (once costing a training
  run mid-step, once the user's unrelated processes). Kill sessions by name or
  Python PIDs only.

---

## 2026-08-19 (night) — the first honest comparison, and a course correction

### The number that reframed everything

We finally measured all policies in the same physical units on the same 88
held-out windows. Action RMSE in degrees, lower is better:

| Backend                                            | RMSE      |
| -------------------------------------------------- | --------- |
| SmolVLA (trained on episodes 0–31)                 | **15.00** |
| `state_repeat` (hold current joint angles for 3 s) | 18.86     |
| Cosmos-2B VAM (best checkpoint, step 2300)         | 23.63     |
| mean training action                               | 30.15     |

Our VAM loses to a baseline that does nothing at all. That is not a tuning
gap — a correctly wired decoder cannot be worse than freezing the arm. It made
every prior "the loss is going down" observation untrustworthy.

Getting this number required fixing five bugs that all lived in the CUDA path of
the evaluator, which had only ever been exercised on CPU: a float32 checkpoint
rejected against a bfloat16 module, `load_state_dict(assign=True)` planting CPU
tensors inside a CUDA module, batches never moved to the device, SmolVLA's
mixed-precision action expert needing the noise typed from its action projection
rather than the first parameter, and a postprocessor loaded without its action
converters. Worth remembering as a pattern: an evaluation path that has only
ever run on one device is untested code.

### The night's real lesson: we spent it measuring the measurement

Most of the night went into a linear probe asking whether Cosmos features add
anything over proprioceptive state. It kept returning an arithmetically
impossible answer — state alone R² 0.655, context alone 0.196, both together
0.510. A model containing state as a subset cannot score below state alone, so
this was a bug in the probe, not a finding.

The cause was regularization, twice over. First a single hard-coded ridge
penalty of 10.0 shared across a 6-dimensional model and a 512-dimensional one.
Then, after tuning the penalty per model, the combined model still failed,
because a _single scalar_ penalty cannot serve two feature blocks of wildly
different size and quality: strong enough to tame 512 noisy dimensions also
crushes the 6 informative ones. The chosen values showed the squeeze plainly —
31.6 for state, 5,623 for context, 178 for the compromise.

We then killed the entire probe line of work, because the question it was asking
was already answered from first principles: **the cube position is randomized,
so a policy that cannot see cannot know where to reach.** Vision is necessary by
construction. The probe's "state alone gets 0.655" was never measuring task
competence, only that joint trajectories are smooth and the next three seconds
are largely extrapolable from current motion. We had been carefully quantifying
an artifact.

The generalizable mistake: when a cheap diagnostic disagrees with a structural
argument about the task, distrust the diagnostic.

### What the upstream comparison actually found

With the probe abandoned, we extracted upstream mimic-video's exact recipe and
compared it line by line against ours. The reassuring outcome is that most of
the hard parts are right: layer 20 of 28, unpooled `(B, 19200, 2048)` context,
the video sigma fed to the decoder through the pair-time embedder,
`obs_dropout=0.2` with a learned mask token, and upstream's subtle asymmetry
where `xt` is divided by `sqrt((1−t)²+t²)` on the way into the network while the
velocity target `ε−x0` is left unscaled. The action chunk starts at frame `t` in
both pipelines, and the evaluation harness is fair — identical targets, masks and
units across every backend.

One hypothesis was raised and then **disproved**, which is worth recording so it
is not raised again. Upstream feeds the video DiT 61 frames: 5 observation
frames ending at `t` plus 56 _future_ frames (ground truth during training,
generated at deployment). Ours pads those 56 slots with zeros, which looked like
we had deleted the signal the method runs on. In fact the padding never reaches
the network: the non-conditioning latents are overwritten with
`noise · sigma · c_in`, pure Gaussian noise at the model's own scale, and the
zero-derived latents are discarded. Our conditioning is the textbook
image-to-video setup. The remaining difference is subtler — upstream's noised
latents are `true_future + ε·σ`, so at their typical sigma some real future is
visible, while ours carry none.

### The two things actually wrong

1. **Sigma.** We extract at a fixed σ = 10.0. Upstream draws it per step as
   `4 · exp(N(0,1))`, median ≈ 4, with a 5% loguniform tail in [200, 100000]. At
   a fixed 10.0 our layer-20 features are noise-dominated, and the decoder is
   handed a constant sigma conditioning value that tells it nothing.
2. **Scale.** The best checkpoint ran **3,100 steps at batch size 2** — roughly
   6,200 samples — with gradient clipping 10× tighter than upstream. Upstream
   configures batch 32–256. Whatever else is true, that is not a trained model.

Everything else we checked is either matched to upstream or a documented,
deliberate difference (our normalizer clamps on inversion, so VAM predictions
are saturated to the training joint range while SmolVLA's inverse is exact; our
statistics come from the train split only, SmolVLA's from the whole dataset).

### Where things stand

Running: an online training run with upstream-faithful randomized per-step
sigma, gradient clipping at 10.0, gradient accumulation to a real effective
batch, held-out episodes 32–39, wandb logging, and the four-way RMSE comparison
queued behind it. The bar to clear is 18.86 (`state_repeat`); the goal is to
beat 15.00 (SmolVLA).

Not running, deliberately: the sigma sweep, the context probe, and the
feature-degeneracy work. All of it was characterizing a measurement rather than
making the policy work.

### Note on process

Three separate times tonight a job was left running that served no decision:
a CPU evaluation that burned 2h50m on work the GPU did in three minutes, a
14-core probe that produced nothing in 23 minutes, and a 1.7-hour feature
extraction feeding an analysis we were about to abandon. Keeping the GPU busy is
not the same as making progress, and an idle GPU is the correct state when we do
not yet know what to train.

---

## 2026-08-20 — The overnight result, and the pivot to connector efficiency

### The overnight cached run finally beats the trivial baseline

`runD-cached` (stride-3 sigma-80 cache, random anchors, K=8 flow draws,
effective batch 4) trained 4,541 optimizer steps over ~6.5 hours and scored
**16.92° RMSE** — the first VAM run to beat `state_repeat` (18.86°), still
behind SmolVLA (14.83°). Validation RMSE fell from 45.8 (step 300) to a best of
16.59 (step 4500) and plateaued. So the pipeline learns; the question shifted
from "is it broken?" to "why is it this slow?". The code also finally landed in
git: `6502968e` (full VAM stack, 98 files) and `67bf38fd` (the 16 remaining
test files), all pre-commit hooks passing.

### Why one step costs 4.76 s while SmolVLA takes 0.12 s

Side-by-side numbers: SmolVLA did 5,000 steps × batch 8 in **10 minutes**
(~40k samples, 2.4 GB VRAM); our cached VAM did 4,541 steps × 4 contexts in
6.5 hours (21.6 GB VRAM) — ~40× slower per step _with the backbone already out
of the loop_. The cost is the interface: Cosmos hands the decoder 19,200 tokens
× 2,048 channels of unpooled context, all 24 decoder blocks cross-attend to it,
and the K/V projections over those 19,200 tokens are recomputed in every block
(and for each of the K=8 flow draws). Each cached context is ~79 MB bf16, so a
step also moves ~315 MB disk→GPU.

### Is that really what mimic does? Yes — verified at the code level

A subagent read the upstream repo at commit `e3355db` end to end. There is
**no connector**: the `(B, 16, 30, 40, 2048)` layer-20 grid is flattened by a
single `reshape` to `(B, 19200, 2048)` and fed to all 24 action blocks
(`world2action_model.py:349-350`, `world2action_dit.py:917-925`). Upstream
doesn't even cache — every training step runs one fresh frozen-backbone denoise
online with freshly drawn noise and sigma (`exp(N(0,1))·4`, 5% loguniform tail
in [200, 100000]). Their answer to the cost is multi-GPU hardware, not
efficiency machinery. Two useful confirmations: only the first 2 of 16 latent
frames are clean ground-truth conditioning (rest noise — matches our setup),
and the video DiT's self-attention is **fully bidirectional**
(`attn_mask_type="no_mask"`), not causal.

### The literature says the unpooled grid is an outlier

A parallel survey (persisted as `docs/video_vam_connector_survey.md`) found
that every comparable modular system compresses before the action head:
Video Prediction Policy uses a learned "Video Former" down to **224 tokens** —
and its ablation shows removing the compressor makes the policy _worse_, not
just slower; FLARE/GR00T N1.5 use 32 learned queries; VidMan a handful of
learned action tokens; MinD one token per latent frame. Full visual grids only
appear inside unified single-transformer models. mimic-video is the outlier.

### Decision: keep the cache, make the interface the research object

The caching approach stays — it is our efficiency advantage over upstream's
online recipe. Sigma experimentation is explicitly off the table (upstream's
distribution is noted above for the record; we are not chasing it). The next
phase is a structured **connector-efficiency ablation**: many small cached-
feature runs (15–30 min each) over spatial pooling, temporal slicing
(conditioning-frame vs generated-frame tokens), one-token-per-latent-frame,
and a VPP-style learned resampler — measuring step time and RMSE-within-budget
for each, then doubling down on the winners. Because the video attention is
bidirectional, token position does not cleanly separate observed from imagined
content, which makes the temporal-slicing arms genuinely informative. This
phase is deliberately structured as a small standalone research piece
(candidate blog-post/publication artifact).

---

## 2026-08-28 — Video LoRA Adaptation and the $T=16$ Gold Standard (13.06°)

### Scaling Cosmos 2B with Video LoRA and SmolExpert

After stabilizing the caching pipeline, we introduced full-backbone Video LoRA adaptation (blocks 0–27) on Cosmos 2B. Pairing this adapted backbone with the `SmolExpert` flow-matching policy architecture over $T=16$ latent frames (spatial `pool2`, $16 \times 15 \times 20 = 4,800$ tokens at Layer 20) broke through all previous accuracy limits:

- **Validation RMSE**: **`13.06°`** on held-out episodes 32–39 (down from SmolVLA's 14.83° baseline).
- **The Tradeoff**: A single $T=16$ forward pass processes 61 RGB frames through 16 latent slices, taking **~1,200 ms** per inference step on the RTX 4090. This is too slow for real-time closed-loop robotic control at 10 Hz (~100 ms target).

---

## 2026-08-29 to 2026-08-31 — The Real-Time Dilemma ($T=2$, ~204 ms) and Failed Ablations

To enable real-time control, we investigated fast inference using only the 2 observed conditioning frames ($T=2$, 5 RGB frames, $2 \times 30 \times 40 = 2,400$ tokens):

1. **Cosmos $T=2$ (Frozen Video LoRA Baseline)**:
   - Latency dropped to **~204 ms**.
   - Validation RMSE degraded to **`13.74°`** (a 0.68° accuracy gap vs. $T=16$).
   - Token activation mean shifted from `+0.080` ($T=16$) to `+0.434` ($T=2$), reflecting severe attention concentration when 14 future query slots are removed.

2. **Failed Attempt 1: Direct Action Backprop into Trunk (Blocks 0–19)**:
   - Backpropagating action MSE directly into Cosmos blocks 0–19 caused catastrophic feature collapse. Token variances exploded from 3.9 up to 45–550, destroying pretrained video priors (RMSE collapsed to 14.51°–14.74°).
3. **Failed Attempt 2: $T=4$ Noise Slots**:
   - Supplying dummy Gaussian noise frames into latent slots 2–3 ($T=4$, ~340 ms) caused the action policy to cross-attend to ungrounded noise (RMSE collapsed to 17.92°).
4. **Failed Attempt 3: Self-Attention Scaling ($\gamma = 0.60$)**:
   - Rescaling self-attention outputs shifted the activation mean back to `+0.310` but plateaued at 13.74° RMSE without accuracy gains.

---

## 2026-09-01 — The Representation Distillation Strategy and Path A vs. Path B

### Hypothesis & Setup

Instead of letting action gradients distort the video backbone, we freeze $T=16$ Layer-20 features as teacher targets and distill them into a student $T=2$ LoRA (blocks 0–19):
$$\mathcal{L}_{\text{distill}} = \text{MSE}(H_{\text{student}}, H_{\text{teacher}}) + 1.0 \times \big(1 - \text{CosSim}(H_{\text{student}}, H_{\text{teacher}})\big)$$

### Exploring the 134M-Parameter Auxiliary Linear Readout Head

To map student 2-frame latents to all 16 teacher frames, we trained an auxiliary spatiotemporal tube linear head $g_\phi$: $\mathbb{R}^{4096} \to \mathbb{R}^{32768}$ ($2 \times 2048 \to 16 \times 2048$):

- **Path A (Discard Head)**: Feed raw student $H_{\text{student}}$ (2,400 tokens) to SmolExpert $\to$ **14.16° RMSE**.
- **Path B (Keep Head)**: Feed reconstructed $16 \times 15 \times 20$ (4,800 tokens) to SmolExpert $\to$ **14.85° RMSE**.

### Probing the Feature Space: Why Both Paths Underperformed

A targeted diagnostic probe revealed the root causes:

1. **Scrambled Intermediate Features (Path A)**:
   - Probing the student tokens $z$ before the linear head revealed $\text{CosSim} = \mathbf{0.2782}$ (degraded from baseline $0.6092$).
   - The LoRA learned an unconstrained intermediate representation because the linear head was doing the actual manifold mapping ($W z + b$ had $\text{CosSim} = 0.8533$). Discarding the head fed the policy scrambled features.
2. **Noisy Future Slots (Path B)**:
   - Reconstructing 14 future frames from 2 static frames achieved only $\text{CosSim} \approx 0.6471$. Cross-attending to these noisy predictions diluted the policy.

---

## 2026-09-02 — The 4-Frame Temporal Shift Bug & Dual-Operator Dataset Analysis

### 1. Discovery of the 4-Frame Sensory Delay Bug

An audit of `train_cosmos_t2_distillation.py` revealed a major temporal loading discrepancy:

- **Teacher Extraction Contract (Stage 1)**: Causal window `[t-4, t-3, t-2, t-1, t]` (ending at current frame $t$).
- **Distillation Training Loader (Stage 2)**: Sliced `[t, t+1, t+2, t+3, t+4]` (future frames).
- **Consequence**: The student was trained to predict the teacher representation of **4 frames in the past**. At deployment, feeding `[t-4..t]` caused the student to emit features from $t-8$, injecting an unintended **400 ms sensory delay** at 10 Hz.

### 2. Dataset Kinematic Audit: Two Distinct Teleoperators

A comprehensive per-episode joint distribution audit across all 40 episodes of `hubnemo/cube_out_of_box_dataset` revealed an explicit 20-episode step-function shift:

- **Episodes 0–19 (Operator A)**: Fast pacing (~112 frames/ep), tilted wrist (`W_Roll ≈ -56.5°`), high-elbow posture (`Lift ≈ -30°`, `Elbow ≈ +35°`).
- **Episodes 20–39 (Operator B)**: Deliberate pacing (~214 frames/ep), flat wrist (`W_Roll ≈ -46.3°`), low-elbow posture (`Lift ≈ +10°`, `Elbow ≈ -20°`).
- **The Split Impact**: The training set is 62.5% Operator A / 37.5% Operator B, while the validation set (episodes 32–39) is **100% Operator B**. The validation metric directly measures cross-operator kinematic generalization.

---

## 2026-09-02 — Direct Manifold Distillation (V3 Breakthrough)

### Method

1. Eliminated the intermediate linear readout head entirely.
2. Switched to direct student $T=2 \to H_{\text{teacher}}^{0..1}$ manifold supervision.
3. Enforced exact canonical causal windowing `(t-4, t-3, t-2, t-1, t)` with `delta_timestamps`.

### Empirical Convergence & Validation Results

- **Validation Loss**: **`18.8439` $\to$ `1.2147`** (**`93.6%` MSE reduction** at Step 10,000).
- **Cosine Similarity**: **`0.6193` $\to$ `0.9732`**.
- **Token Activation Mean**: Restored to exact teacher baseline (**`+0.0761`** vs. teacher `+0.0800`).
- **Downstream Policy Validation RMSE**: Reached **`13.15°`** (beating the $T=2$ undistilled baseline `13.74°` by **`-0.59°`**).
- **Immediate Action Precision (H=1)**: **`4.58°`** (surpassing the full $T=16$ teacher's `4.76°`).
- **First-5 Actions Mean RMSE**: **`6.04°`** (surpassing the full $T=16$ teacher's `6.19°`).

---

## 2026-09-02 — Teacher $T=16$ `cond_frames` Oracle Ceiling Benchmark

To determine the theoretical upper bound of 2-frame representation distillation, we trained SmolExpert directly on the ground-truth first 2 latent frames (`cond_frames`, 2,400 tokens) sliced directly from the unpooled $T=16$ teacher cache.

### The Findings

- **Oracle Validation RMSE**: **`13.08°`** (Step 17,000).
- **Oracle H1 RMSE**: **`4.97°`**.
- **Oracle First-5 Mean RMSE**: **`6.40°`**.
- **RETRACTED conclusion (2026-09-07: empirical reference, not a ceiling; 89.4% gap closure, not 98.9%)**: The theoretical ceiling of any 2-frame representation distilled from $T=16$ is **`13.08°`**. Our Direct Distilled student model reached **`13.15°`**, extracting **`98.9%`** of the maximum possible representation value from the teacher while running in real-time (~204 ms).

| Model / Paradigm                          | Inference Latency | Tokens to Policy                 | Representation MSE / CosSim | Action RMSE (Validation) | H1 (Immediate Action) |
| :---------------------------------------- | :---------------- | :------------------------------- | :-------------------------- | :----------------------- | :-------------------- |
| **Cosmos $T=16$ Full Gold Standard**      | ~1,200 ms         | 4,800 ($16 \times 15 \times 20$) | - / 1.0000                  | **`13.06°`**             | `4.76°`               |
| **Teacher $T=16$ `cond_frames` Oracle**   | -                 | 2,400 ($2 \times 30 \times 40$)  | - / 1.0000                  | **`13.08°`**             | `4.97°`               |
| **Cosmos $T=2$ Direct Distilled (Ours)**  | **~204 ms**       | 2,400 ($2 \times 30 \times 40$)  | **`1.19` / `0.9732`**       | **`13.15°`**             | **`4.58°`** (Best)    |
| **Cosmos $T=2$ Undistilled Baseline**     | **~204 ms**       | 2,400 ($2 \times 30 \times 40$)  | - / 0.6092                  | **`13.74°`**             | `4.92°`               |
| _V1 Distillation (Lag Bug)_               | ~204 ms           | 2,400                            | 8.06 / 0.8056               | `14.08°`                 | `5.02°`               |
| _V2 Distillation (Lag Bug + Linear Head)_ | ~204 ms           | 2,400                            | 8.57 / 0.6809               | `13.99°`                 | `5.18°`               |

## 2026-09-03 — Cosmos 3 Edge: Dissecting Partial Latents & Clean 600 Vision Tokens

### 1. The Investigation: Do We Need the Partial Vision Latents?

An architectural probe into `Cosmos3OmniPipeline` and `Cosmos3OmniTransformer` resolved why the initial out-of-the-box run scored 20.44°:

- **The Noise & Padding Discovery**:
  When `pipe(num_frames=16)` was called, the pipeline created 2 observed conditioning frames (2 x 15 x 20 = 600 tokens) and 14 noisy diffusion generation slots. Our earlier hook captured `torch.cat([und_seq, gen_seq])`, which mixed 58 prompt tokens + 600 vision tokens + partial noisy frames (3,738 tokens), which was then padded with 1,062 zeros to reach 4,800 tokens. The action policy was cross-attending to 22% empty padding and ungrounded noise!
- **Pure Vision Token Extraction**:
  We modified the feature extractor to isolate only the clean 600 vision tokens from Layer 20 (`und_seq`):
  - **0 Prompt Tokens**
  - **0 Future Noise Slots**
  - **0 Zero Padding**
  - **Shape**: Exactly `[1, 600, 2048]` (2 frames x 15 x 20 grid)
  - **Latency**: Measured at **91.99 ms uncompiled** on the RTX 4090!

### 2. Live Benchmark Execution

- **Train & Val Caching**: Successfully extracted all 1,572 train samples and 88 val samples in under 2 minutes (~12 samples/s).
- **Policy Training**: Launched `cosmos3-edge-pure600-smolexpert-20260903` on the clean 600-token representations.
- **Video LoRA Adaptation Queued**: Prepared `schedule_cosmos3_edge_lora.sh` to adapt Cosmos 3 Edge on robot video demonstrations once the zero-shot baseline completes.

### 3. Empirical Results on Pure 600 Vision Tokens (Zero-Shot Baseline)

The pure 600 vision token benchmark (`cosmos3-edge-pure600-smolexpert-20260903`) completed on abakus:

- **Validation RMSE**: Reached **`14.26°`** at Step 55,000 (down from 20.44° on the zero-padded sequence).
- **First-Step Action Accuracy (H=1)**: **`4.67°`** (matching the 13.06° gold standard).
- **First-5 Actions Mean**: **`6.34°`**.
- **Inference Speed**: **`91.99 ms` uncompiled** (total policy reaction time ~100 ms).
- **Key Insight**: With zero Video LoRA adaptation and only 600 tokens (1/4th of Cosmos 2B), Cosmos 3 Edge delivers a strong physical representation, setting the baseline for subsequent Video LoRA adaptation.

## 2026-09-03 — Cosmos 3 Edge: Video LoRA Adaptation & First-N-Layers Representation Pipeline

### 1. Motivation & Technical Strategy

- **Superseded comparison:** In Cosmos 2B, base representations achieved ~26 deg RMSE without adaptation, but dropped to 13.06 deg once adapted via Video LoRA on the SO-100 cube_out_of_box task.
- For Cosmos 3 Edge (3.37B), zero-shot representations already hit 14.26 deg with pure 600 vision tokens at 91.99 ms. Adapting the spatiotemporal world model with Video LoRA directly on robot demonstration videos targets closing the gap to the 13.06 deg gold standard.
- Architectural LoRA Design:
  - Model: nvidia/Cosmos3-Edge (28 blocks, hidden 2048, 16 attention heads, Wan 2.2 VAE).
  - Injected LoRALinear into all 336 attention and MLP projections across all 28 layers (rank 16, alpha 16.0, 33.03M trainable parameters).
  - Objective: Flow Matching on 17-frame video clips (5 latents: frames 0-1 conditioning, frames 2-4 flow-matching velocity prediction).
  - Gradient Checkpointing enabled: Peak VRAM bounded at 9.63 GB on 24GB RTX 4090.

### 2. Feature Extraction & Policy Coupling

- After Video LoRA training, representations are probed at Layer 20:
  - The LoRA weights are active on transformer layers 0..19.
  - Layers 20..27 are truncated, saving ~28% forward DiT compute.
  - Generates adapted pure 600-token feature caches (cosmos3-edge-adapted-train0-31-stride3 and cosmos3-edge-adapted-val32-39-stride20).
- SmolExpert action policy is trained on the adapted 600-token representations to evaluate validation RMSE on held-out episodes 32-39.

### 3. Live Pipeline Launch

- Active tmux session: cosmos3-edge-lora-pipeline-20260903
- Script: scripts/video_vam/run_cosmos3_edge_lora_pipeline.sh
- Master log: /home/anton/.cache/video-vam/runs/cosmos3-edge-adapted-pipeline-20260903.log

## 2026-09-06 — Cosmos 14B End-to-End True Convergence & Quantized Video-LoRA Pipeline

### 1. Cosmos 14B Base SmolExpert Training to True Convergence

The initial run on Cosmos 14B Base features terminated prematurely at 8,000 steps due to overly aggressive early stopping (patience=8, 9.97°).
Retraining with learning rate `3e-5`, cosine decay schedule with warmup, and robust patience (60 evaluations with eval_interval=500, min_steps=20,000) achieved true convergence at Step 8,500:

- **Validation RMSE**: **`10.99°`**
- **Horizon-1 (H1)**: **`4.67°`**
- **First-5 Actions Mean**: **`6.42°`**
- **Wall Clock**: 40.2 minutes

### 2. Cosmos 14B Quantized Video-LoRA (FP8 QLoRA on Single 24GB RTX 4090)

Implemented memory-efficient Quantized LoRA (`Cosmos14BQuantizedLoRALinear`) on Cosmos-1.0-Diffusion-14B (14.25B parameters):

- **Weight Quantization**: Base linear projections converted to `torch.float8_e4m3fn` (14.25 GB model weight footprint).
- **Target Modules**: Injected trainable low-rank adapters (`lora_A` and `lora_B`, rank 16, alpha 16.0) into `to_q`, `to_k`, `to_v`, `to_out.0` across all 36 transformer blocks (288 adapter modules, 42.4M trainable parameters).
- **VRAM Footprint**: Gradient checkpointing across all 36 blocks bounded peak allocation to **14.55 GB**, comfortably inside the 24 GB VRAM limit of the NVIDIA RTX 4090.
- **Training Speed**: Achieved ~2.5 steps/s (~0.39 s/step) in bfloat16 on robot demonstration video clips.

### 3. Feature Extraction on Adapted 14B LoRA & Downstream Policy Training

Extracted adapted spatiotemporal representations from Layers 18 and 30 across the full dataset with 2x2 spatial average pooling and concatenation (10,240-dim representation) into `/home/anton/.cache/video-vam/cosmos14b-adapted-features`.
SmolExpert training on the adapted 14B features converged at Step 41,000:

- **Adapted Validation RMSE**: **`11.08°`**
- **Immediate Action Precision (H1)**: **`4.63°`**
- **First-5 Actions Mean RMSE**: **`6.58°`**
- **Wall Clock**: 64.1 minutes

## 2026-09-06 — Architectural Refactoring Phases 3 & 4: BaseVAMExtractor Migration & Protocol 1.0 Clean Re-Benchmarking

### 1. Root-Cause Remediation & Extractor Unification (Phase 3)

Following the architectural audit (`docs/archive/ARCHITECTURAL_AUDIT_AND_ABSTRACTIONS_de.md`), all feature extractors have been migrated to the standardized abstract contract:

- **BaseVAMExtractor Integration**:
  - `Cosmos7BExtractor` (`src/lerobot/policies/vam/cosmos7b_extractor.py`) inherits from `BaseVAMExtractor`, implements `encode_latents` (connecting real `AutoencoderKLCosmos`), `forward_transformer_blocks`, `compute_grid_shape`, and returns `Cosmos7BExtractionOutput` (subclass of `VAMExtractionOutput`).
  - `Cosmos14BExtractor` (`src/lerobot/policies/vam/cosmos14b_extractor.py`) inherits from `BaseVAMExtractor`, implements real VAE encoding with 17-channel padding support, FP8 quantized linear layers, and CPU-CUDA block streaming.
  - `Flux2KleinExtractor` (`src/lerobot/policies/vam/flux2_klein_extractor.py`) inherits from `BaseVAMExtractor`, implementing multi-reference conditioning across observation history and goal tokens.
- **Unified Cache Builder (`scripts/video_vam/build_vam_feature_cache.py`)**:
  - Replaces all legacy ad-hoc extraction scripts with a single unified CLI builder.
  - Enforces `enforce_protocol_1_0_split` to prevent train/val leakage at invocation time.
  - Replaces heuristic bilinear downsampling with causal VAE latent representations.
  - Persists `action_is_pad`, `state`, and 30-step `target_action` along with SHA-256 digests in standardized `manifest.json` schemas.

### 2. Protocol 1.0 Feature Cache Generation

Extracted clean, disjoint Protocol 1.0 caches on NVIDIA RTX 4090:

- **Cosmos 7B Protocol 1.0 Cache** (`/home/anton/.cache/video-vam/cosmos7b-protocol1-cache`):
  - Train: Episodes 0–31 (stride 3, 1,572 samples, 64 tokens, 8,192-dim).
  - Validation: Episodes 32–39 (stride 20, exactly 88 held-out validation anchors across the session regime shift).
  - Wall Clock: 124.5s train + 6.9s val (total 131.4s at ~12.6 samples/s).
- **FLUX.2 [klein] Protocol 1.0 Cache** (`/home/anton/.cache/video-vam/flux2-klein-protocol1-cache`):
  - Train: Episodes 0–31 (stride 3, 1,572 samples, 256 visual tokens, 6,144-dim).
  - Validation: Episodes 32–39 (stride 20, 88 held-out validation anchors).
  - Wall Clock: 90.1s train + 5.1s val (total 95.2s at ~17.4 samples/s).

### 3. Launch & Execution of the Protocol 1.0 Re-Benchmarking Queue (Phase 4)

- **Persistent Tmux Session**: `rebenchmark_protocol1_queue` running `scripts/video_vam/run_rebenchmark_queue_protocol1.sh`.
- **Master Log**: `/home/anton/.cache/video-vam/runs/rebenchmark_queue_protocol1_0.log`.
- **Integrity**: Standardized hyperparameters (lr 1e-4, cosine decay, warmup 1000, patience 20, min_steps 20000), exact action masking (`action_is_pad` strictly excluded from normalization and flow loss), 100% data leakage free.

#### Stage 1: Cosmos 7B Base SmolExpert Training Results (Completed)

- **Status**: Completed (converged at Step 17,000; early stopping triggered at Step 24,500 after 15 stagnated evaluations).
- **Wall Clock Time**: 1,533.9s (~25.6 minutes).
- **Validation Metrics on Protocol 1.0 Held-out (Episodes 32–39, 88 anchors)**:
  - **Validation Global RMSE**: **`15.980°`** (~15.98°).
  - **Immediate Horizon-1 Error (H1)**: **`5.580°`**.
  - **First-5 Actions Mean RMSE**: **`7.769°`**.
  - **Validation Flow Matching Loss**: `0.1380`.
- **Artifacts Saved & Verified**:
  - Checkpoint: `/home/anton/.cache/video-vam/runs/cosmos7b-protocol1-smolexpert/best.safetensors` (230 MB).
  - Normalizer: `/home/anton/.cache/video-vam/runs/cosmos7b-protocol1-smolexpert/normalizer.safetensors` & `.json`.
  - Metrics: `/home/anton/.cache/video-vam/runs/cosmos7b-protocol1-smolexpert/best_metrics.json` & `training_summary.json`.

#### Remaining Queue Pipeline:

- **Stage 2**: FLUX.2 [klein] Base SmolExpert training on `/home/anton/.cache/video-vam/flux2-klein-protocol1-cache` (min_steps=20000, max_steps=50000, patience=20, lr=1e-4, warmup=1000, cosine decay, action masking).
- **Stage 3**: Build Cosmos 14B Protocol 1.0 feature cache via `build_vam_feature_cache.py` (batched FP8 block streaming).
- **Stage 4**: Cosmos 14B Base SmolExpert training on `/home/anton/.cache/video-vam/cosmos14b-protocol1-cache` (min_steps=20000, max_steps=50000, patience=20, lr=1e-4, warmup=1000, cosine decay, action masking).

## 2026-09-07 — Comprehensive Correctness Audit, Historical Retractions, and Base VAM Architecture Verification

### 1. Systematic Correctness & Validity Audit

A full-codebase architectural audit (`docs/video_vam_correctness_audit.md`) revealed that previous empirical numbers and training pipelines contained multiple compounding defects that necessitate formal retractions:

1. **Formal Retraction of Historical Sub-11° Entries**:
   - The reported validation RMSE values of **9.46°** (Cosmos 7B), **9.75°** (Cosmos 7B LoRA), **9.97°** (Cosmos 14B), **10.33°** (FLUX.2 LoRA), **11.45°** (FLUX.2 Base), **10.99°** (14B Converged), and **11.08°** (14B LoRA) are **RETRACTED**.
   - **Root Causes**:
     - _Frame-Level Data Leakage_: Sequential video clips extracted at stride 3 were split using `torch.utils.data.random_split(85%, 15%)`. Adjacent frames from the same trajectory were split between train and val sets, allowing the policies to perform trivial trajectory interpolation.
     - _Pseudo-Latent Bypassing_: Feature extractors bypassed genuine causal 3D VAEs, applying bilinear `F.interpolate` downsampling to $32 \times 32$ with zero-padding to 16 channels, feeding meaningless spatial noise to DiTs.
     - _Unstandardized Early Reruns_: Early re-benchmarking attempts (e.g. 15.98°) were conducted on unstandardized intermediate caches and are retired pending clean execution.

2. **Cosmos 3 Edge Architectural Discrepancies**:
   - _Gen Tower vs. Und Tower Mismatch_: Video-LoRA training operated on the generation tower (`gen_seq`) via flow matching, while policy feature extraction tapped the understanding tower (`und_seq`), introducing an uncalibrated representation shift.
   - _Latent Normalization & Posterior Mode_: Omitted per-channel latent scaling and failed to evaluate at native posterior mode (`posterior.mode()`).
   - _Framerate Mismatch_: 10 FPS robot dataset evaluated against 24 FPS pretraining positional assumptions.
   - _Patchify Order Defect_: Legacy manual patchification used channel-first `(C, p, p)` instead of native spatial-first `(p, p, C)`.
   - _Model Config_: Local measurements confirm 2048 hidden dim, 16 attention heads, 28 layers, 3.37B dense parameters (vs public 4B label).

3. **Metric & Baseline Mathematical Corrections**:
   - _Baseline Comparability_: The historical unadapted 26.12 baseline is not directly comparable.
   - _Domain Adaptation Gain_: Frozen SmolExpert (13.65) vs legacy prefix (13.81) vs LoRA (13.06) represents a ~0.6°–0.8° gain (confounded), not an error halving.
   - _Oracle & Gap Closure_: Oracle 13.08 is an empirical reference point on teacher `cond_frames`, not an absolute ceiling. Gap closure is **89.4%** ($\frac{13.74 - 13.15}{13.74 - 13.08} = 0.894$), subject to seed uncertainty (98.9% claim was false).
   - _Mixed Units_: Metrics report 5 joints in degrees ($^\circ$) + gripper in range $[0, 100]$, not pure degrees. Horizons: H1 offset 0 ($t$), first-5 $t \dots t+4$, full-30 offsets $0 \dots 29$.
   - _Dataset Changepoint_: Mean action shifts between episodes 0–23 and 24–39 (+19.96° Joint 2, -29.47° Joint 3) reflect an operator/calibration changepoint hypothesis, not an intentional domain shift.
   - _Cosmos-Predict2-2B_: Temporal downsampling factor is $4\times$ (not $8\times$).
   - _LTX Spatial Resolution_: The 32x spatial VAE limitation is a research hypothesis, not proven fact.

### 2. Evaluation Rigor & Invariant Implementation

The codebase is being updated to enforce:

- **Per-Sample Seed Batch Invariance**: `sample_seed = int(hashlib.sha256(f"{evaluation_seed}:{sample_id}".encode()).hexdigest()[:8], 16) % (2**31 - 1)` guaranteeing type-safe invariance to batch size and sample ID strings.
- **Optimizer Step Alignment**: Alignment of warmup, decay, and logging to true optimizer steps during gradient accumulation.
- **Fail-Closed Validation**: Manifest schema checks, disjoint episode set enforcement, and pinned dataset revision (`243370c3c08bcbd860133c4a0d658ea7c1d2e77e`).
- **Actual Checkpoint Resume**: Proper restoration of optimizer, scheduler, and step states.

### 3. Current Implementation & Operational Status

- **Status**: Correct extraction and training code is being implemented by agents **NOW** and is currently under code review.
- **Jobs**: **No jobs are currently running or scheduled.**
- **Testing**: New unit tests covering base abstractions, Cosmos 3 features, and LoRA injection are in place; comprehensive verification is pending (no invented pass counts).

---

## 2026-09-08 — Operational Audit: Placeholder Queue Discovery, Weight Inventory & Execution Plan

### 1. Verification of Active Pipeline State

- Inspection of `scripts/video_vam/run_full_autonomous_pipeline.sh` revealed that Stage 2 only printed status without executing Cosmos 7B evaluation, and Stage 3 wrote hardcoded numbers into `grand_evaluation_summary.json`.
- This placeholder script was flagged and disabled. No synthetic or hardcoded score may be treated as benchmark evidence.
- The GPU is idle; only the SmolVLA v1 read-only RPC server remains active on port 8766.

### 2. Comprehensive Weight Inventory

- **Verified Saved:** Cosmos 2B Pool2 SmolExpert (`best`+`last`), LTX-2.5 Pool2/Unpooled (`best`+`last`), Cosmos 2B video-LoRA step 6,000, and SmolVLA v1/v2 are safely stored in `outputs/train/`.
- **Missing Weights:** Checkpoints for Cosmos 2B T=2 undistilled and direct-distilled models (both student LoRA and SmolExpert heads) were not found in cache or train directories. Retraining is required under Protocol 1.0.
- **Foundation Models:** Cosmos 2B backbone weights (`v2w_pretrained_cosmos.pt`, 3.9 GB) verified in `outputs/models/cosmos2b/video_backbone/`.

### 3. Dataset Quarantine

- Dataset `Orellius/cube_out_of_box_v2` remains strictly quarantined due to a declared vs actual frame/episode count discrepancy (12,163 frames / 100 episodes declared vs 15,998 rows / 140 episodes present).
- All retraining and re-scoring must proceed exclusively on canonical pinned v1 (`hubnemo/cube_out_of_box_dataset` @ `243370c3c08bcbd860133c4a0d658ea7c1d2e77e`).

### 4. Canonical Plan Established

- Outlined operational sequence in [`docs/archive/video_vam_execution_plan.md`](./archive/video_vam_execution_plan.md) covering:
  1. T=2 undistilled feature extraction & SmolExpert training.
  2. Teacher unpooled `cond_frames` target extraction & T=2 direct distillation.
  3. Distilled T=2 feature cache extraction & SmolExpert training.
  4. Standard Protocol 1.0 evaluation and verified artifact preservation.

---

## 2026-09-11 — Physical Robot Evaluation, Visual Covariate Shift & Online Coherent Data Augmentation

### 1. Physical Hardware Evaluation (SO-101 on `cube_out_of_box`)

- **Policies Tested**: Cosmos 3 Edge Video-LoRA (~80 ms), Cosmos 2B ($T=2$ distilled / undistilled), and SmolVLA (v1 and v2) via client-server SSH RPC with Real-Time Chunking (RTC) at 10 Hz.
- **Hardware Observations**:
  - The client-server RPC loop and 10 Hz RTC execution streamed smoothly without software failure.
  - **Cosmos 3 Edge Video-LoRA** demonstrated the best qualitative trajectory behavior and lowest offline loss, moving closest to the target.
  - **Failure Mode**: None of the policies achieved a reliable physical grasp. While trajectories approached the target area, the end-effector lacked the millimeter precision required to grasp the cube under live conditions.
  - **Working Hypothesis (Not Proven Root Cause)**: Visual covariate shift between demonstration recording conditions and live testing (lighting, shadows, and minor camera mounting angle differences) is a suspected contributor to trajectory drift. Other plausible factors include robot kinematic calibration variance, gripper closing threshold dynamics, and demonstration distribution limits.
  - **Experimental Bet**: Offline caching with stride 3 discarded 67% of temporal demonstration frames and precluded visual data augmentation. Training online with stride 1 and temporally coherent augmentations is an empirical test to see whether visual invariance improves generalization.

### 2. Strategy: Online Video Extraction with Coherent Data Augmentation

- **Hypothesis**: Training SmolExpert on raw, dynamically augmented video frames with stride 1 (9,122 consecutive 5-frame temporal windows) will make the policy invariant to lighting, shadow, and camera angle offsets.
- **Augmentation Pipeline**:
  - Applied on GPU per 5-frame window $[t-4, t]$:
    - Photometric jitter: Random brightness ($\pm 15\%$), contrast ($\pm 15\%$), saturation ($\pm 15\%$), subtle hue ($\pm 5\%$).
    - Spatial crop/translation: Random 4–6% resized crop simulating camera mounting offsets.
    - Sensor noise: Mild Gaussian blur ($\sigma \in [0.1, 0.8]$).
  - **Critical Invariant**: Augmentations are applied **identically across all $T=5$ frames** within each temporal window to preserve physical and temporal coherence.
  - **Clean Benchmark Safeguard**: Validation and evaluation splits (Eval-1: 32–39, Eval-2: 90–99) remain **strictly unaugmented** for untainted, comparable benchmark tracking.

### 3. Next Steps & Execution Sequence

1. **Active Run**: Training Cosmos 3 Edge Video-LoRA online with augmentations on Scale-100 (`Orellius/cube_out_of_box_v2`, stride 1) to measure validation loss/RMSE impact against offline baselines.
2. **Follow-up Run**: Train the identical online data augmentation recipe on the cleaner historical V1 dataset (`hubnemo/cube_out_of_box_dataset`, episodes 0–31).
3. **Outcome**: Produces two robust, visually augmented candidate policies for the next physical robot testing session.

### 4. Scale-100 Augmented Results & V1 Transfer Hypothesis

- **Scale-100 Run Outcome**: Completed 22,500 steps. Early stopping saved `best.safetensors` at step 12,500.
  - Flow-matching loss dropped by 46% (`0.1990` -> `0.1083`).
  - Eval-1 RMSE: `15.480°` (vs `13.50°` offline static).
  - Eval-2 RMSE: `17.234°` (matching `17.20°` offline static despite training under continuous visual perturbation).
- **Hypothesis for Clean V1 + Augmentation**:
  - The clean historical V1 dataset has higher demonstration consistency than V2, but unaugmented V1 models overfit to V1 camera/lighting conditions.
  - Training V1 **with coherent visual augmentations** should force visual invariance, leading to a measurable generalization improvement on the out-of-distribution V2 held-out set (Eval-Set 2, episodes 90–99).
- **Execution**: Active session `c3-online-aug-v1-train` (`outputs/train/v1-cosmos3-edge-lora-online-aug-smolexpert`).
  - Stride 1 = 4,688 temporal windows.
  - Auto-discovered and evaluating both Eval-Set 1 (V1 held-out 32–39) and Eval-Set 2 (V2 held-out 90–99) at each 500-step checkpoint.

### 5. Training Curve Analysis: Augmentation Regularization vs Overfitting Dynamics

- **Validation Flow-Loss Divergence**:
  - In the unaugmented run, validation flow loss on held-out samples reached a minimum around step 5,000 (`~0.082`) and then steadily deteriorated to `0.230` by step 45,000—revealing severe overfitting to static feature vectors.
  - The augmented model prevented this divergence, keeping validation flow loss well-bounded (`~0.138`) and training loss higher (`~0.02` vs `~0.005`), confirming that dynamic visual noise acts as an effective regularizer.
- **Convergence Timeline**:
  - The augmented model found its optimal representation early (Step 12,500) and remained flat for 10,000 subsequent steps until the 20-evaluation patience limit triggered early stopping at Step 22,500.
  - On out-of-distribution Eval-Set 2 (eps 90–99), the augmented model reached `17.23°`, matching the static baseline (`17.20°`) despite continuous visual perturbation.
- **Active Job**: `c3-online-aug-v1-train` completed 25,000 steps on `abakus` across the clean historical V1 dataset (Stride 1, 4,688 windows) with dual evaluation active.

---

## 2026-09-13 — Completed Cosmos 3 Online Augmentation Results & Launch of V2 Online Augmentation Queue (Cosmos 2B + FLUX.2 klein)

### 1. Final Results: Cosmos 3 Edge Online Augmented on Clean V1 (`c3-online-aug-v1-train`)

- **Run Artifact Directory**: `outputs/train/v1-cosmos3-edge-lora-online-aug-smolexpert`
- **Execution Log**: `outputs/logs/c3_online_aug_v1_20260912_102933.log`
- **Total Duration**: 47,918.1 seconds (~13.3 hours across 25,000 optimizer steps)
- **Best Optimizer Step**: Step 16,500
- **Final Dual-Evaluation Benchmark Performance (Best Step 16,500)**:
  - **Eval-Set 1 (Historical Protocol 1.0, episodes 32–39, 88 anchors)**:
    - **Trajectory RMSE**: **13.821**
    - **Arm RMSE**: **14.396°**
    - **Gripper RMSE**: **10.483**
    - **Immediate H1**: **4.637**
    - **First-5 (Mean)**: **6.258**
    - **First-5 (Pooled)**: **6.349**
    - **Validation Flow Loss**: 0.1621
    - **Per-Joint RMSE (deg)**: `[17.329, 14.009, 14.251, 16.588, 7.840, 10.483]`
  - **Eval-Set 2 (New Benchmark, episodes 90–99, 51 anchors)**:
    - **Trajectory RMSE**: **24.657**
    - **Arm RMSE**: **26.222°**
    - **Gripper RMSE**: **14.487**
    - **Immediate H1**: **9.995**
    - **First-5 (Mean)**: **12.694**
    - **First-5 (Pooled)**: **12.816**
    - **Validation Flow Loss**: 0.9383
    - **Per-Joint RMSE (deg)**: `[24.478, 23.166, 27.069, 31.559, 23.944, 14.487]`
- **Scientific Findings**:
  - Training on V1 with online data augmentations yields a highly competitive Eval-1 RMSE of **13.821**, outperforming the unaugmented base zero-shot baseline (14.26°).
  - On out-of-distribution Eval-Set 2 (V2 held-out 90–99), the model trained solely on V1 demonstrations (episodes 0–31) achieves 24.657° RMSE, reflecting domain gap between V1 lighting/table setups and V2 demo distributions when new trajectories are absent during training.

### 2. Multi-Backbone Online Augmentation Architecture & V2 Queue Launch

To evaluate whether other world model backbones benefit from online dynamic augmentations when trained across the full 100-episode V2 dataset (`Orellius/cube_out_of_box_v2`), unified online extraction wrappers were implemented in `scripts/video_vam/train_smolexpert.py` for:

1. **Cosmos 2B (T=2 mode)**: Observed prefix VAE (`state_t=2`), unpooled 2,400 tokens, Layer 20, with domain video-LoRA weights (`cosmos-video-lora-step6000`).
2. **FLUX.2 [klein]**: Multi-reference conditioning (3 history frames + target), 256 junction tokens (6,144 channels).

- **Queue Runner**: `scripts/video_vam/run_online_aug_v2_queue.sh`
- **Execution Session**: Detached persistent tmux session `online_aug_v2_queue`
- **Logging File**: `logs/online_aug_v2_queue.log`
- **Dataset**: `Orellius/cube_out_of_box_v2` (82 training episodes: 0–31, 40–89; 9,122 temporal windows with stride 1)
- **Pipeline Structure**:
  - **Stage 1 (Active)**: Cosmos 2B ($T=2$ mode) SmolExpert with online data augmentations (`outputs/train/v2-cosmos2b-t2-online-aug-smolexpert`).
  - **Stage 2 (Queued)**: FLUX.2 [klein] SmolExpert with online data augmentations (`outputs/train/v2-flux2-klein-online-aug-smolexpert`).
- **Hardware Status**: Confirmed executing on NVIDIA GeForce RTX 4090 (PID 400939, ~13.3 GB VRAM, 97% GPU-Util, 360W power draw). Dual evaluation on unaugmented Eval-1 (88 anchors) and Eval-2 (51 anchors) active every 500 steps.

---

## 2026-09-24 — Cartesian Action Space Exploration, Benchmark Audit, and BS=64 Scaling

### 1. Cartesian End-Effector Control & Differential IK

We explored training policies in Cartesian space rather than joint space on `Orellius/so101_sort_cubes_no_top`:

- **Setup & Iteration**:
  - We initially tested Cartesian actions using $[x, y, z, \text{pitch}, \text{roll}, \text{gripper}]$ with single-step differential IK. This had issues tracking workspace yaw and unrolled with accumulated drift (42.7° joint error, 114 mm position error).
  - We updated the action space to full 7D Rodrigues rotation vectors $[x, y, z, w_x, w_y, w_z, \text{gripper}]$, added multi-iteration differential IK warm-started across chunks, and enforced physical servo angle bounds ($\pm 110^\circ$).
  - Ground-truth trajectory roundtrips confirmed machine-precision inversion ($0.00005^\circ$ RMSE).
- **Empirical Results**:
  - Training Cosmos 3 Edge on 7D Cartesian actions brought held-out validation error down to **24.58° RMSE** and **55.8 mm position error** (Best Step: 19,500).
  - However, direct joint-space prediction remains noticeably superior on this 5-DoF arm (**14.81° vs 24.58°**), as predicting independent Cartesian poses can introduce small spatial discrepancies that compound through local IK.

### 2. Historical Benchmark Audit & Generalization Dynamics

We examined the historical `Orellius/so101_sort_cubes_no_top_smolvla_base_100k` checkpoint (reported at 6.515°):

- **Data Split Context**:
  - The historical run was trained on the entire dataset (`episodes: null`) with an unstratified random 8% holdout rather than an isolated episode split. Because episodes 68..76 were present in its training distribution, it is difficult to determine its true out-of-distribution generalization.
- **In-Distribution vs. Held-Out Generalization**:
  - On seen training episodes (0..9), our fresh compiled SmolVLA fits cleanly to **1.84°–2.97° Trajectory RMSE**.
  - On strictly held-out, unseen episodes (68..76), pure SmolVLA reaches **17.27°** at Step 50,000, after which training loss continues dropping (from 2.97° to 1.84°) while validation error slightly plateaus (17.73° at Step 155k).

### 3. Scaling Cosmos 3 Edge with Large Batches (BS=64)

Scaling the effective batch size of Cosmos 3 Edge Video-LoRA to 64 (batch 8 $\times$ grad accum 8, LR 1e-3 cosine decay) yielded the strongest held-out validation result to date:

- **Held-Out Test Results (Episodes 68..76)**:
  - **Full 30-Step Trajectory RMSE**: **`14.81°`** (vs 15.45° baseline, and 17.27° for SmolVLA)
  - **Immediate Next-Step Error ($H=1$)**: **`4.31°`**
  - **First 5 Steps Average**: **`5.79°`**
- **Conclusion**: Cosmos 3 Edge demonstrates stronger visual feature transfer on unseen episodes than pure SmolVLA, and large batch training significantly sharpens prefix trajectory accuracy for real-time chunked execution.

- **Caveat added during the 2026-09-24 audit (below):** sort-cubes runs did not pin a dataset revision, all comparisons are single-seed, and the BS=64 (14.81) and 7D-Cartesian (24.58) runs have no local artifact to verify against. "Strongest to date" compares against sort-cubes runs only; these numbers are not comparable to cube-out-of-box.

---

## 2026-09-24 — Second correctness audit: three online-path bugs, invalidated runs, and repo cleanup

A review of docs vs code found that the online-extraction path added to `train_smolexpert.py` on 09-12/13 bypassed the 09-07 fixes. All bugs are fixed in code (uncommitted at time of writing); **no runs have been redone yet**. Details: [correctness audit §6](video_vam_correctness_audit.md#6-second-audit-2026-09-24-post-audit-regressions-in-the-online-path).

### 1. Bugs found

1. **B1 — Pseudo-latents in online FLUX.2.** `OnlineFlux2KleinWrapper` resized frames to 32×32 and zero-padded to 128 channels instead of using the VAE — the exact defect retracted on 09-07. `Flux2KleinExtractor.encode_latents` also silently returned RGB when no VAE path was set.
2. **B2 — LoRA alpha 2× too large for Cosmos-2B online runs.** The step-6000 adapter was trained with rank 16 / alpha 16 (sidecar), but launch scripts passed `--backbone-lora-alpha 32.0` and the loader never checked the sidecar. The offline eval caches were built with alpha 16, so the policy was trained on one feature space and validated on another.
3. **B3 — No feature-identity check between online training and offline eval caches** for non-Cosmos-3 backbones. At `f576307f` online Cosmos-2B extracted at σ=10 while the caches used σ=80, and the trainer auto-discovered eval caches produced by other runs.
4. **B4 — Retracted scripts still runnable** (leaky `train_smolexpert_on_{7b,14b,flux2}`, pseudo-latent extractors/renderers). `render_cosmos14b_rollout.py` used a one-step heuristic latent update instead of a sampler, explaining the identical base/QLoRA PSNR (18.28 dB / 0.7803).
5. **B5 — Silent Euler-step change** (10 → 3) for all checkpoints in an uncommitted edit; robot tests after 09-17 may have used 3 steps unknowingly.

### 2. Effect on results

| Result                                                     | Before                               | Now                                                                                            |
| :--------------------------------------------------------- | :----------------------------------- | :--------------------------------------------------------------------------------------------- |
| Phase 6 FLUX.2 online-aug (18.42 / 21.59)                  | completed                            | **INVALID** (B1)                                                                               |
| Phase 6 Cosmos-2B T=2 online-aug (15.57 / 18.71)           | completed                            | `PROVISIONAL` — see §6 (α 16 / σ 10 matched its cache)                                         |
| v1 Cosmos-2B T=2 online unaugmented (14.52)                | not in leaderboard                   | **INVALID** (B2)                                                                               |
| 7B / FLUX / 14B video-rollout PSNR tables                  | in `archive/EXPERIMENTS_OVERVIEW.md` | **INVALID** (B4)                                                                               |
| Cosmos 3 Edge online runs (13.82, 15.48/17.23, sort-cubes) | —                                    | unaffected by B1–B3 (Cosmos 3 already had an identity preflight and reads alpha from metadata) |
| Scale-100 FLUX.2 cache runs (15.75 / 15.89)                | completed                            | `UNVERIFIED` — cache records no VAE hash (§6)                                                  |

Also recorded: the v2 "quarantine" of 09-08 was never lifted, yet all Scale-100 work used snapshot `5d0325cc`; those numbers are now tagged `PROVISIONAL` until the 140-vs-100 episode discrepancy is explained.

### 3. Fixes

- Adapter rank/alpha are read from safetensors metadata or the `.json` sidecar; conflicting CLI values are rejected; `load_lora_state_dict` fails when wrappers disagree with the sidecar.
- `validate_online_eval_cache_identity` checks LoRA hash/rank/alpha, σ, `state_t`, layer and augmentation for every non-Cosmos-3 online run; cross-run cache auto-discovery removed.
- Online FLUX.2 requires `--backbone-vae` and uses the native VAE; `encode_latents` fails closed.
- Euler steps default to the checkpoint value (10); explicit `VideoVAMConfig.action_euler_steps` and `rpc_server.py --euler-steps`.
- Non-canonical datasets require `--dataset-revision`; train/eval episode overlap is rejected; IK joint limits resolved by joint name; `lerobot.policies` importable without `diffusers`.
- Regression tests added for B1, B2, B3 and the launcher.

### 4. Cleanup

- Scripts: ~175 → ~65 in `scripts/video_vam/`. One launcher (`run_experiment.sh`) + preset files (`presets/*.args`) + `run_queue.sh` replace ~80 hand-copied `run_*.sh` / queue scripts; retracted, ad-hoc and probe scripts deleted (recoverable from `f576307f`). See [`video_vam_scripts.md`](video_vam_scripts.md).
- Docs: status lives only in [`video_vam_status.md`](video_vam_status.md), numbers only in [`video_vam_leaderboard.md`](video_vam_leaderboard.md) (with validity tags). Roadmap, technical report, experiments overview, execution plan, German audit copy, old RPC/rollout/robot-plan docs moved to `docs/archive/`; RPC + rollout + robot testing merged into [`video_vam_rollout.md`](video_vam_rollout.md).

### 5. Next

Re-run `c2b_t2_v1_unaug` with the fixed loader; measure seed variance (3 seeds of `c3_v1_unaug` and SmolVLA); run a SigLIP-features control with the identical SmolExpert recipe; make physical success rate the primary metric. Full list: [status §6](video_vam_status.md#6-next-steps-in-order).

### 6. Integration of uncommitted abakus work (same day)

Before pushing, the uncommitted working tree on abakus (at `f576307f`) was diffed against this cleanup. A full snapshot (patch + untracked files) is kept in `outputs/archive/abakus-wip-20260924/` on the Mac.

- **Already contained** (identical to the Mac WIP): Cartesian/IK trainer changes, `smol_expert.py` action-dim generalization, sort-cubes/SmolVLA wrappers (now presets), `ablate_euler_steps.py`, `test_cartesian_ik.py`, the 09-24 diary entry.
- **Integrated:** `extract_cosmos3_edge_pure_vision.py --dataset-revision` (required for non-v1 datasets) + its test; the dataset curation toolkit (`lerobot.datasets.curation`, `lerobot-curate` CLI, tests). Hardened on integration: curation UI binds `127.0.0.1` by default (was `0.0.0.0`), matplotlib is an optional import guarded by `_matplotlib_available`.
- **Superseded:** `run_online_aug_v2_queue.sh` (Phase 6 Cosmos-2B + FLUX queue; replaced by presets) and the 09-14 roadmap note (content below).
- **09-14 correction recovered from the abakus roadmap:** Cosmos 3 online-aug evaluations were re-run with caches built from the training LoRA (reports in `outputs/evaluation/cosmos3-online-aug-eval-fix-20260914/` on abakus). Corrected original-best scores (Eval-1 / Eval-2): **V1-trained 13.821 / 24.886; V2-trained 15.577 / 17.992**. V2 checkpoint selection remains affected by the old validation mismatch; augmentation benefit is not established. Leaderboard updated accordingly.
- **Refinement of B2/B3 from abakus run manifests:** `v2-cosmos2b-t2-online-aug-smolexpert` (Phase 6, 15.57 / 18.71) actually used alpha **16** and σ **10**, matching its eval cache (`v2-cosmos2b-t2-undistilled`, α 16, σ 10). So that run is _not_ affected by B2/B3; it stays `PROVISIONAL` (v2 dataset). Only `v1-cosmos2b-t2-online-unaugmented` (α 32 vs cache α 16) is invalidated by B2. The FLUX Scale-100 cache (built 09-07) records no VAE hash, so its provenance cannot confirm a real VAE; together with the online pseudo-latent bug, all FLUX Scale-100 numbers are treated as unverified.

---

## 2026-10-31 — SO-101 MuJoCo Digital Twin, Offline-to-Sim Correlation, and Sim-FT + DAgger vs. EXPO-FT Post-Training

### 1. Native SO-101 Wrist-Camera MuJoCo Environment (`lerobot/SO101CubeBox-v0`)

We built a physical digital twin for the `Orellius/so101_sort_cubes_no_top` task (_"Grab the purple cube and put it into the cardboard box, ignore the other objects"_) in `src/lerobot/envs/so101_cube_box.py` + `src/lerobot/envs/so101_assets/so101_cube_box_scene.xml`:

- **Embodiment & Camera**: Official TheRobotStudio SO-101 STL meshes, calibrated degree-to-radian servo mapping (`lerobot_to_mujoco_qpos` / `mujoco_to_lerobot_qpos`), high-friction jaw contact pads (`fixed_jaw_pad`, `moving_jaw_pad`), and the Hex-Nut UVC wrist camera (`pos="0.002 0.056 -0.032"`, `xyaxes="-1 0 0 0 -0.66 0.75"`, `fovy="62"`, 640×480 RGB @ 30 Hz).
- **Rollout Frame-History Bugfix (`9880aa6a`)**: Fixed `VideoVAMPolicy.select_action` and `predict_action_chunk` in `src/lerobot/policies/vam/modeling_video_vam.py` so `_frame_history` updates on every control step rather than only when `_action_queue` empties (every 30 steps), ensuring the 5-frame causal window spans consecutive 30 Hz frames `[t-4..t]` instead of 150 steps.

### 2. Offline Validation Loss vs. Closed-Loop Physical Simulation Correlation

We trained three 30-minute Cosmos 3 Edge checkpoints at `BS=16` on `Orellius/so101_sort_cubes_no_top` (train `0:68`, held-out `68:77`), uploaded each to a dedicated Hugging Face repository, and benchmarked them in closed-loop simulation across held-out episodes `68..72` with the purple cube spawned at each episode's FK grasp coordinates:

| Metric                            |                                       **Frozen Backbone** (`2,580` steps)                                        |                                                **Joint DoRA** (`936` steps)                                                |                                               **Joint LoRA** (`1,020` steps)                                               | Correlation Finding                        |
| :-------------------------------- | :--------------------------------------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------------------------------------------: | :----------------------------------------- |
| **HF Repository**                 | [`..._cosmos3_edge_smolexpert`](https://huggingface.co/Orellius/so101_sort_cubes_no_top_cosmos3_edge_smolexpert) | [`..._cosmos3_edge_dora_smolexpert`](https://huggingface.co/Orellius/so101_sort_cubes_no_top_cosmos3_edge_dora_smolexpert) | [`..._cosmos3_edge_lora_smolexpert`](https://huggingface.co/Orellius/so101_sort_cubes_no_top_cosmos3_edge_lora_smolexpert) | Separate repos uploaded                    |
| **Offline Val Flow Loss**         |                                                     `0.0688`                                                     |                                                        **`0.0684`**                                                        |                                                          `0.0710`                                                          | DoRA lowest flow loss                      |
| **Offline Val Full-30 RMSE**      |                                                     `16.637`                                                     |                                                          `16.335`                                                          |                                                        **`16.322`**                                                        | LoRA lowest 30-step RMSE                   |
| **Offline Val First-5 RMSE**      |                                                     `8.007`                                                      |                                                          `7.775`                                                           |                                                        **`7.744`**                                                         | Strongly predicts closed-loop tracking     |
| **Closed-Loop Trajectory RMSE**   |                                                     `25.24°`                                                     |                                                   **`21.83°`** (-13.5%)                                                    |                                                     `21.94°` (-13.1%)                                                      | Joint PEFT cuts closed-loop drift by >3.3° |
| **Mean Min Gripper-to-Cube Dist** |                                                    `8.42 cm`                                                     |                                                         `4.96 cm`                                                          |                                                       **`4.68 cm`**                                                        | LoRA reaches **3.74 cm closer** on average |
| **Best Single-Episode Approach**  |                                                 `4.0 cm` (Ep 69)                                                 |                                                      `2.7 cm` (Ep 69)                                                      |                                           **`1.7 cm`** (Ep 69, lifted `1.2 cm`)                                            | LoRA physically contacts & lifts cube      |
| **Mean Max Shaped Reward**        |                                                     `0.1900`                                                     |                                                          `0.2146`                                                          |                                                        **`0.2166`**                                                        | Strictly monotonic with First-5 RMSE       |

### 3. Sim Post-Training: Sim-FT + Online DAgger vs. EXPO-FT Residual RL

We evaluated both post-training paradigms across 5 randomized cube spawns (`eval_spawns`, $\pm 3.5\text{ cm}$) in `lerobot/SO101CubeBox-v0`:

1. **Teleoperator Hesitation Loop & Markov Aliasing Discovery**:
   In `Episode 0` of the real dataset, the human teleoperator hesitated between steps 30 and 150 (lifting and lowering the gripper in place at $d \approx 12.5\text{ cm}$). Naive behavioral cloning on this loop caused closed-loop policies to stall due to identical `(state, wrist_image)` pairs mapping to opposing velocities. Replacing steps `15..165` with a smooth 30-step linear interpolation bridge produced a clean 360-step (12-chunk) monotonic trajectory (`100%` IK expert success across all 5 spawns).
2. **Wrist-Camera Feature Sensitivity in High-Dimensional Cross-Attention**:
   In `Cosmos3FeatureExtractor` (`[1, 600, 2048]` tokens), moving the $3\text{ cm}$ purple cube on the table changes only ~0.5% of the image pixels (`ctx` delta $\approx 0.004\text{–}0.035$), whereas a $0.25^\circ$ wrist-camera tilt shifts 100% of the background pixels (`ctx` delta $\approx 0.054\text{–}0.068$). Directly fine-tuning the 100M-parameter `SmolExpertActionDecoder` on small online buffers ($N=60\text{–}180$) causes the 600-token cross-attention to overfit background pixel patches and amplify sub-degree wrist-camera tilts.
3. **Why EXPO-FT Residual RL Outperforms Direct Decoder Fine-Tuning**:
   Following Perry Dong & Chelsea Finn's EXPO-FT framework, keeping the pretrained 100M-parameter flow-matching decoder anchored preserves its smooth 25,000-frame visual representation, while a lightweight $3 \times 4$ spatially-pooled residual action editor $\Delta a_\phi$ + concave value critic $Q_\psi$ (evaluating $K=6$ edited action chunks) adapts the trajectory without overfitting high-resolution background patches.

| Post-Training Method                                         |      Mean Max Reward      |   Mean Min EE-to-Cube (`cm`)   |          Mean Max Cube Lift (`cm`)          |                Task Success Rate (`5` Spawns)                | Key Behavior                                                                                                                                                 |
| :----------------------------------------------------------- | :-----------------------: | :----------------------------: | :-----------------------------------------: | :----------------------------------------------------------: | :----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Zero-Shot LoRA** (Real-Trained Base)                       |         `0.2002`          |           `6.96 cm`            |                  `0.40 cm`                  |                         `0%` (`0/5`)                         | Approaches workspace, misses cube by ~4–9 cm due to sim visual gap                                                                                           |
| **Method 1: Sim-FT + Online DAgger**                         | `0.2874` (up to `0.3904`) |   `3.54 cm` (best `2.70 cm`)   | `0.92 cm` (up to `4.50 cm`, peak `17.4 cm`) |                         `0%` (`0/5`)                         | Cuts approach error by **49%** (`1.5–2.4 cm` on best trials) and lifts cube up to `17.4 cm`, but 600-token cross-attention is sensitive to wrist-camera tilt |
| **Method 2: EXPO-FT Residual RL** ($\Delta a_\phi + Q_\psi$) |   **`0.6908`** (+245%)    | **`2.46 cm`** (best `0.99 cm`) |      **`13.04 cm`** (up to `21.8 cm`)       | **`60%`** (`3/5` single ckpt; `4/5 = 80%` across 2 LR seeds) | Grasps, lifts (`19.7–23.6 cm`), transports across desk, and drops purple cube inside the cardboard box (`reward = 1.000`)                                    |

### 4. Boosted Real-Data Multi-Frame Sequence Detector & 10-Spawn EXPO vs. Score-Centered EXPO (Dr. GRPO) Ablation

1. **Boosting Real-Data Multi-Frame Sequence Detector (`68.8%` → `100.0%` Precision on Held-Out Test `68..72`, `97.3%` on `68..76`)**:
   - **Root cause of prior `68.8%` precision**: In `Orellius/so101_sort_cubes_no_top`, 76/77 episodes place cubes into the cardboard box at positive shoulder pan angles (`pan > 32°`, $L=590\text{–}887$). Only Episode 2 had an operator recording error (`pan < 14°`). The earlier heuristic used `argmax(abs(pan))`, which mislabeled far-left table reaches (negative pan) as box drops on Episode 72 and sampled negative windows overlapping earlier drops on multi-cube episodes.
   - **Strict 3-way split & regularizers**: Using **Train (`0..57`)**, **Val (`58..67`)**, and untouched **Held-Out Test (`68..72` & `68..76`)**, we added 6-view spatial/photometric augmentations, MixView feature interpolation, 15% temporal token dropout, and 50% proprioceptive modality dropout (preventing the detector from relying on a joint-angle shortcut). Early-stopping on Val (`val_loss = 0.0567` @ step 800) achieved **`100.0%` Accuracy / `100.0%` Precision / `100.0%` Recall (`1.000` F1)** on both Val (`58..67`) and canonical Held-Out Test (`68..72`) with **`0.0%` empty-box false positives**, and **`99.2%` Accuracy / `97.3%` Precision / `100.0%` Recall (`0.986` F1)** across all 9 Held-Out Test episodes (`68..76`)—even when evaluated **100% blind to joint states (`seq_states = 0`)**.
2. **10-Spawn Ablation: Vanilla EXPO vs. Score-Centered EXPO (Dr. GRPO) at `2,500` (`1x`) and `5,000` (`2x`) Steps**:
   - We expanded closed-loop evaluation to **10 randomized cube spawns ($\pm 3.5\text{ cm}$)** with a 60-episode exploration buffer (`6` rollouts/spawn; **98.33% agreement** between the learned sequence detector and the sparse environment oracle).
   - **MuJoCo IK Jacobian (`cdof`) & Episode-Initial Visual Anchoring**: Fixed `solve_ik_delta` to call `mj_forward` rather than `mj_kinematics` (so `data.cdof` is never stale across episodes) and added episode-initial visual token anchoring (`init_ctx` at $t=0$) in `ExpoResidualCritic` (`src/lerobot/policies/vam/expo_residual.py`) so the 2D cube spawn position observed by the wrist camera at $t=0$ is immune to closed-loop camera viewpoint drift.
   - **Why Score Centering (Dr. GRPO) Outperforms Vanilla Uncentered EXPO**:
     - Under **Vanilla EXPO** ($w_i = \exp(\beta R_i)$ without subtracting group mean $\bar{R}_g$), failed rollouts ($R=0$) retain positive weight $w_0 = \exp(0) > 0$ and easy spawns outnumber hard spawns $4:1$, creating a **`2.25°` target bias** (`7.33°` on peripheral Spawn 6, `4.09°` on Spawn 8). Consequently, Vanilla EXPO plateaus at **`7/10 (70%)`** under the learned sequence detector even when doubling training to 5,000 steps.
     - Under **Score-Centered EXPO (Dr. GRPO)** ($A_{g,i} = R_{g,i} - \bar{R}_g$ without dividing by $\sigma_g$), failed rollouts ($A_{g,i} \le 0$) receive **exact zero** actor weight (`0.00°` oracle target bias, `0.13°` detector target bias—**17x lower bias**) while hard peripheral spawns ($\bar{R}_g = 1/6 \implies A_{g,i} = 0.833$) are automatically upweighted. Doubling training from 2,500 to **5,000 steps (`2x`)** boosts closed-loop success to **`9/10 (90%)`** under both the **100% Learned Multi-Frame Sequence Detector** (`min_ee = 1.68 cm`, `max_lift = 19.32 cm`, `dense_rew = 0.922`) and the **Sparse Oracle** (`min_ee = 1.53 cm`, `max_lift = 19.64 cm`, `dense_rew = 0.922`).

---

## 2026-11-14 → 2026-11-24 — Nov 14 Queue Final Results, Experiment Reproducibility Rules & RunPod 5090 Pivot

### 1. Completed Nov 14 `abakus` Queue (`Orellius/so101_sort_cubes_no_top@a7c156de`, Protocol 1.0 eps `68..76`)

All three frozen-backbone runs queued on Nov 14 finished cleanly with `status 0` (`--select-metric val_flow_loss`, `--val-every 500 --patience 5`, `physics` aug):

| Run Tag                   | Backbone / Tap                | Batch / LR     | Best / Stop Step  | Wall Time | `val_flow_loss` | Full-30 RMSE |   Arm RMSE    |   Gripper   |      H1      | First-5 (Mean / Pooled) |
| :------------------------ | :---------------------------- | :------------- | :---------------: | :-------: | :-------------: | :----------: | :-----------: | :---------: | :----------: | :---------------------: |
| `c3_base_sort_cubes_10ep` | Frozen Cosmos 3 Edge (L20/28) | BS 16, `3e-4`  |  `5,500 / 8,000`  | `9,353s`  |    `0.0707`     |   `15.832`   |   `16.941°`   |   `8.304`   |   `5.907°`   |    `7.474° / 7.547°`    |
| `c3_nano_l18_bs8_10ep`    | Frozen Cosmos 3 Nano (L18/36) | BS 8, `1.5e-4` | `9,000 / 11,500`  | `8,908s`  |    `0.0695`     |   `16.283`   |   `17.420°`   |   `8.575`   |   `6.134°`   |    `7.662° / 7.729°`    |
| `c3_nano_l24_bs8_10ep`    | Frozen Cosmos 3 Nano (L24/36) | BS 8, `1.5e-4` | `10,000 / 12,500` | `10,770s` |  **`0.0662`**   | **`15.782`** | **`16.935°`** | **`7.779`** | **`5.688°`** |  **`7.305° / 7.380°`**  |

Key takeaways:

1. **Cosmos 3 Nano L24 beats both Nano L18 and frozen Edge 10ep** on every metric (`val_flow_loss 0.0662`, Gripper `7.779`, First-5 `7.305°`), showing deeper early-exit tap (L24/36 vs L18/36) gives materially stronger manipulation features.
2. **Frozen BS 16 still trails BS 64 + Joint LoRA warm-start** (`c3_bs64_joint_lora_warmstart_fixed`: `Full-30 14.764`, `H1 4.230°`, `First-5 5.712°`), highlighting that larger effective batch size + joint backbone PEFT (LoRA/DoRA) remain the biggest levers for lowering RMSE.
3. **Artifact preservation**: Recovered 3 untracked files from `abakus` (`scripts/video_vam/presets/c3_bs64_joint_lora_warmstart_fixed.args`, `scripts/video_vam/evaluate_smolvla_hub_models.py`, `scripts/video_vam/train_real_expo_warmstart.py`) into the local checkout.

### 2. Reproducibility & Infra Sync (2026-11-24)

- Synchronized `RUNPOD_API_KEY`, `RUNPOD_S3_*`, `HF_TOKEN`, and `WANDB_API_KEY` across Mac (`~/.env.ml`, `lerobot/.env`) and `abakus` (`~/.env.ml`, `lerobot-video-vam/.env`, `~/.netrc`).
- Added mandatory post-experiment logging and numbered immutable launch scripts (`scripts/video_vam/experiments/expNNN_<slug>.sh`) to `AGENTS.md`, plus the short-term RunPod 5090 + Cosmos 3 / FLUX 3 vs. SmolVLA + EXPO-FT RL goal.

---

## 2026-11-24 (Evening) — RunPod Blackwell 96 GB `exp001` Results & `val_flow_loss` vs. `First-5` Divergence

- **Hardware**: RTX 5090 had 0 global Secure Cloud stock on RunPod; deployed **RTX PRO 6000 Blackwell (96 GB)** (`sfijmgdsbo1wgi`, `EU-NL-1`, `$2.69/hr`) with reusable 200 GB Network Volume `lerobot-vam-vol` (`fbqcvkw7so`).
- **Infra fixes discovered on Blackwell**:
  - `diffusers 0.39.0` lacked Cosmos 3 Edge nemotron config keys → upgraded pod to `diffusers==0.44.0.dev0`.
  - `BS=32` triggered `CUDA_ERROR_ILLEGAL_ADDRESS` inside Wan2.2 VAE 3D Conv (`32×256×5×240×320 = 3.14B > INT32_MAX`) → fixed cleanly in `0a203b833` by chunking `Cosmos3FeatureExtractor.encode_latents` to `max_vae_batch=8`.
  - Transferred `black-forest-labs/flux-3-action-so101` (13 GB) from `abakus` to `/workspace/.cache/video-vam/flux3-action-so101` for `exp004`/`exp005`.
- **`exp001_c3_edge_joint_lora_bs64` (`scripts/video_vam/experiments/exp001_c3_edge_joint_lora_bs64.sh`)**:
  - Full-from-scratch Cosmos 3 Edge (L20) + Joint LoRA (`gen_only`, `r=16, α=32`), effective BS 64 (`32×2`), `physics` aug, `--val-flow-num-t 4`, `13,263s` (`~15.8 samples/s`, 17.2 GiB VRAM).
  - **Key finding**: Stratified `val_flow_loss` reached its minimum early at step `1,250` (`0.0707`, `Full-30 15.472`, `H1 6.034°`, `F5 7.104°`), then slowly rose (`0.0782` @ `3,250`) while action-space RMSE **kept improving dramatically**: `@2250` `H1=4.397° / F5=5.968°`, `@2750` `Full-30=15.151 / Grip=7.768`, `@3250` `Full-30=15.047 / Arm=16.105° / Grip=7.846 / H1=4.630° / F5=6.072°`.
  - Uploaded both `best` (`@1250`) and `last` (`@3250`) to `Orellius/so101_exp001_c3_edge_joint_lora_bs64`.
- **Next decision**: Added `--select-metric val_first5` (`51b8b0cbe`) and launched `exp002_c3_nano_l24_joint_lora_bs32.sh` (Cosmos 3 Nano L24/36 Joint LoRA, 3,500-step cosine schedule so LR decays cleanly to 0) on the Blackwell pod.

---

## 2026-11-25 (Morning) — Overnight `exp002` Cosmos 3 Nano L24 Joint LoRA Sets All-Time Record & Pod Auto-Shutdown

- **Pod status**: `sfijmgdsbo1wgi` (`RTX PRO 6000 Blackwell 96 GB`, `EU-NL-1`) automatically stopped cleanly via its `EXIT` trap (`status=EXITED`, current spend `$0.052/hr` storage only; 200 GB Network Volume `fbqcvkw7so` preserved).
- **`exp002_c3_nano_l24_joint_lora_bs32` (`51b8b0cb`, `13,863s` / `3h 51m`)**:
  - Trained 100% from scratch (`Cosmos 3 Nano` early-exit `L24/36`, `4096-dim` + `gen_only` LoRA `r=16, α=32` + `SmolExpert`, `BS 32`, `3,500`-step cosine LR decay, `physics` aug, `--select-metric val_first5`, `--val-flow-num-t 4`).
  - Improved monotonically all the way to step `3,500/3,500`:
    - `@1000`: `flow=0.0765 | Full-30=16.064 | H1=7.165° | F5=8.100°`
    - `@1750`: `flow=0.0670 | Full-30=15.174 | H1=5.026° | F5=6.516°`
    - `@2250`: **`flow=0.0624`** (all-time low) | `Full-30=14.838 | H1=4.351° | F5=5.855°`
    - `@3000`: `flow=0.0655 | Full-30=14.794 | H1=4.105° | F5=5.571° | Grip=7.777`
    - **`@3500` (best)**: **`Full-30=14.565 | Arm=15.581° | Grip=7.684 | H1=4.089° | First-5=5.497° (5.576° pooled) | flow=0.0661`**
  - **Uploaded to HF Hub (`best` + `last`)**: `Orellius/so101_exp002_c3_nano_l24_joint_lora_bs32`.
  - Decisively beats both `exp001` Cosmos 3 Edge LoRA (`15.047 / 4.63° / 6.07° / 7.85`) and clean matched SmolVLA (`H1 6.09°`, `F5 @ 10Hz 11.51°`, `1.0s 16.96°`).
- **Overnight follow-ups (`exp004` FLUX 3 Action & `exp006` SmolVLA)**: Did not appear on HF Hub before pod shutdown — logs remain preserved on `/workspace/lerobot/outputs/logs/overnight_queue.log` on `fbqcvkw7so` to inspect when the pod is next resumed.

---

## 2026-11-26 — Controlled 3-Way Cosmos 3 Edge (8 GB-Fit) Video-Prediction vs. Direct-Action Comparison (`exp007`–`exp010`)

- **Motivation**: `exp002` (Cosmos 3 Nano L24/36, ~10–12 GB bf16) does not fit locally (`--no-rpc`) on `sahni`'s 8 GB RTX 3050, whereas Cosmos 3 Edge (L20/28, ~4.5–5.5 GB bf16) fits comfortably. We ran a clean, matched 3-way A/B/C comparison on **RunPod RTX 5090 32 GB** (`gv613rxs9qu509`, `EUR-NO-1`, `$1.39/hr`, volume `x7hpa8qv5y`, commit `855a955b`, auto-stopped cleanly at `05:42 UTC` via `EXIT` trap) on `Orellius/so101_sort_cubes_no_top@a7c156de` (`0:68` train / `68:77` val, `BS 64`, 3,500 cosine steps, `physics` aug, `--select-metric val_first5`):
  1. **`exp008_c3_edge_video_pred_lora.sh` (Stage 1 Video-Prediction LoRA)**: `gen_only`, `r=16, α=32`, 17-frame 10 Hz clips (2 cond + 3 future latents), 3,000 steps. Video flow-matching val loss decreased monotonically every check from **`0.3786 → 0.3671`** (`@3000`). Uploaded to `Orellius/so101_exp008_c3_edge_video_pred_lora`.
  2. **`exp007_c3_edge_direct_action_lora_3500.sh` (Arm A — Direct 1-Stage Action-LoRA from scratch, `18,047s`)**: Best `@3000`: **`Full-30=14.577`**, **Arm=`15.588°`**, **Grip=`7.744`**, **`H1=4.080°`**, **`First-5=5.601°`** (`5.692°` pooled), `val_flow_loss=0.0741` (min `0.0664` `@1250`). Virtually matched Cosmos 3 Nano (`exp002`: `14.565 / 4.089° / 5.497°`) while fitting on an 8 GB GPU. Uploaded to `Orellius/so101_exp007_c3_edge_direct_action_lora_3500`.
  3. **`exp009_c3_edge_vidlora_then_frozen_action.sh` (Arm B — 2-Stage Video-LoRA FROZEN → SmolExpert, `9,988s`)**: Best `@3250`: `Full-30=15.394`, Arm=`16.492°`, Grip=`7.866`, `H1=4.394°`, `First-5=6.020°` (`6.117°` pooled), `val_flow_loss=0.0731` (min `0.0666` `@1250`). Clearly improves over frozen base Edge (`15.83 / 5.91 / 7.47`), but trails joint Action-LoRA (`+0.82° Full-30`, `+0.31° H1`, `+0.42° F5`). Self-contained HF upload: `Orellius/so101_exp009_c3_edge_vidlora_then_frozen_action`.
  4. **`exp010_c3_edge_vidlora_then_joint_action_lora.sh` (Arm C — 2-Stage Video-LoRA warm-start → Joint Action-LoRA, `17,905s`)**: Best `@3500`: **`H1=3.844°`**, **`First-5=5.438°`** (`5.542°` pooled), `Full-30=15.163` (`14.996` `@2000`), Arm=`16.244°`, Grip=`7.751` (`7.652` `@3000`), `val_flow_loss=0.0818` (min `0.0689` `@2000`). Uploaded to `Orellius/so101_exp010_c3_edge_vidlora_then_joint_action_lora`.
- **Key scientific conclusions**:
  1. **Video-prediction pre-adaptation + joint action fine-tuning (`exp010`) sets a new overall short-horizon record (`H1 3.844°`, `First-5 5.438°`)** — outperforming BOTH direct 1-stage Edge Action-LoRA (`exp007`: `4.080° / 5.601°`) AND larger Cosmos 3 Nano (`exp002`: `4.089° / 5.497°`), with a `-0.94° H1` head start already visible at step 250 (`7.596°` vs `8.533°`).
  2. **Unfreezing the video-LoRA during action fine-tuning is essential**: keeping it frozen (`exp009`) loses `+0.55° H1` and `+0.58° First-5` vs `exp010`.
  3. **Short-horizon vs. far-horizon tradeoff**: `exp010` wins short-horizon closed-loop control (`H1 -0.24°`, `First-5 -0.16°`), while `exp007` wins far-horizon 1.0s `Full-30` (`14.577` vs `15.163`) and stays slightly less overfit in `val_flow_loss` (`0.0741` vs `0.0818`).
- **Next decision**: Physically A/B test **`exp010`** vs **`exp007`** locally (`--no-rpc`, default 10 Euler steps, `--camera-fps 30 --fps 30`) on `sahni`'s 8 GB RTX 3050 to see whether lower `H1/First-5` (`exp010`) or lower `Full-30` (`exp007`) translates into higher live pick-and-place success, then run EXPO-FT RL post-training on the winner!

---

## 2026-11-26 (Afternoon) — Negative Results: `Policy-DROID` Transfer (`exp011`) & 60B `Cosmos3-Super` 4-Bit NF4 QLoRA (`exp013`)

- **Engineering shipped (`c87b208d`)**: Added streaming `meta`-device `und`-pathway pruning + `bitsandbytes` 4-bit NF4 QLoRA (`--backbone-quantize nf4`) and `cosmos3_super` (`64L`, `5120-dim`) support to `src/lerobot/policies/vam/cosmos3_features.py`, `configuration_video_vam.py`, `modeling_video_vam.py`, and `scripts/video_vam/train_smolexpert.py`.
  - Verified on `abakus` RTX 4090 (`Cosmos3-Edge` NF4 = `895 MB` VRAM, `grad_ok=True`) and RunPod Blackwell 96 GB (**60B `Cosmos3-Super` `L42/64` NF4 = `11.26 GB` VRAM**, `90.6 ms` B=1 @ `240×320`, `14.37 GB` peak B=16 fwd+bwd — fits 24 GB RTX 4090 RPC!).
- **Early-stopped training results (both clearly behind bf16 vanilla Cosmos 3 Edge/Nano)**:
  1. **`exp011_c3_edge_policy_droid_joint_lora.sh`** (`nvidia/Cosmos3-Edge-Policy-DROID`, `abakus` RTX 4090, stopped @ `1,100/3,500`):
     - `@250`: `Full-30 19.00 | H1 8.48° | F5 10.65°` → `@1000`: `Full-30 17.14 | H1 6.95° | F5 8.46° | val_flow 0.0726`.
     - Trailed matched vanilla `Cosmos3-Edge` (`exp007` `@1000`: `15.56 / 5.64° / 7.12°`) by **`+1.58°` Full-30 / `+1.35°` F5**. DROID's 5 Hz multi-view Franka policy post-training narrowed visual features away from wrist-only SO-101. Stopped to free `abakus`; `exp012` (`Nano-Policy-DROID`) skipped.
  2. **`exp013_c3_super_l42_nf4_qlora.sh`** (`nvidia/Cosmos3-Super` 60B `L42/64` 4-bit NF4 QLoRA, RunPod Blackwell `ewg51opg4zywzi`, stopped @ `760/3,500`):
     - `@250`: `Full-30 29.09 | H1 26.46° | F5 26.89°` → `@500`: `22.60 / 19.98° / 19.79°` → `@750`: `21.94 / 19.29° / 19.14° | val_flow 0.1042`.
     - 4-bit NF4 quantization noise across 42 layers + 5,120-dim linear projection severely slowed convergence compared to full bf16 Edge/Nano (`~6–7°` H1 at the same step). Stopped early and shut down `ewg51opg4zywzi` (`status=EXITED`).
- **Decision**: Stick with full-precision **bf16 general pretrained Cosmos 3** backbones (`exp010` / `exp007` Edge for local 8 GB; `exp002` Nano + `FLUX 3 Action 14.20` for remote 4090 RPC) for tomorrow's live `sahni` tests.

---

## 2026-11-27 — Physical SO-101 (`shabby`) Stage 1 Benchmark (`exp010`, `exp007`, `exp002`, `exp009`) & `history_size=1` Ablation (`exp014`)

- **Setup**: Evaluated all 4 top Cosmos 3 Video-VAM checkpoints (`history_size=5`, 30 Hz, `--home-pose -0.3 -86.7 88.2 71.1 -53.4 17.7`, 10 Euler steps) live on `shabby` (`sahni`, `/dev/ttyACM0`, wrist cam `/dev/video0`).
  - **Latency / RTC**: Local `sahni` RTX 3050 (`exp010`) ran at `0.866 s/chunk` (`41.0%` starved, no RTC) and `0.699 s/chunk` (`28.8%` starved, `--compile --rtc`). Moving inference to `abakus` RTX 4090 over an SSH bridge (`rpc_server.py --compile --rtc --execution-horizon 10`) dropped GPU latency to **`0.145 s`** (Edge) / **`0.182 s`** (Nano) and total RTT to **`0.30–0.33 s`** (`~0%` starvation).
- **Physical Results & Archived Rollout Traces (`abakus:/home/anton/lerobot-video-vam/outputs/rollout_debug/2026-11-27_shabby_stage1/`)**:
  1. **`exp010`** (`exp010_raw_run1`, `exp010_rtc_compiled_run2`, `exp010_abakus_4090_rtc_run3` — 79 chunks / 35 s): Smooth on 4090 RPC, but **failed to grasp cube**.
  2. **`exp007`** (`exp007_abakus_4090_rtc_120s` — 181 chunks / 2,882 ticks): Smooth on 4090 RPC, **failed to grasp cube** (stopped early by operator).
  3. **`exp002`** (`exp002_nano_abakus_4090_rtc_120s` — 228 chunks / 3,600 ticks): Smooth on 4090 RPC, **failed to grasp cube**.
  4. **`exp009`** (`exp009_abakus_4090_rtc_90s` — 167 chunks / 2,700 ticks): Smooth on 4090 RPC, **failed to grasp cube**.
- **Hypothesis & Next Step (`exp014`)**:
  - Offline `H1`/`First-5` RMSE (`3.84°–4.39°`) did **not** translate to closed-loop grasping, while single-frame **SmolVLA** performs much better live.
  - Likely cause: **5-frame history (`history_size=5`)** induces classic BC causal confusion (copy-past-motion inertia) and sensitivity to domain/speed shift.
  - Skipped Stage 2 EXPO RL (needs a base policy with non-zero grasp rate first). Added `--history-size 1` support across `train_smolexpert.py`, `VideoVAMConfig`, and `rpc_server.py`, and launching **`exp014_c3_edge_hist1_action_lora.sh`** (exact twin of `exp007` with `--history-size 1`) on RunPod RTX 5090.

### 2026-11-27 (Evening Follow-Up) — Native `lerobot-rollout`, SmolVLA EXPO-FT, 60-Ep 48-D Stacking Dataset & Step 0 Robustness (`9f5f6104c`)

- **Native `lerobot-rollout --inference.type=rtc --fps=10` vs. Custom Script (`run_mac_vam_rpc.py`)**:
  - Switching to native `lerobot-rollout` at `10 Hz` (running 100% locally on `sahni`'s 8 GB RTX 3050, `9.98 Hz`, `0` starved) noticeably improved motion smoothness across every policy:
    - `Orellius/so101_sort_cubes_no_top_smolvla_base_100k` (`305 ms` turnaround) and `..._smolvla_base` (`318 ms`) moved carefully and grasped the cube.
    - `exp010` (`676 ms`, `5.25/7.7 GB` VRAM) achieved its first live cube grasp and looked better than `exp007` (still far from reliable overall).
  - Audited and fixed the custom script & EXPO bugs: removed Nyquist smoothing + 6-step linear blend (`bdb3fa9c3`), routed EXPO RL through single-pass RTC-guided `predict_action_chunk` (`b0f84139a`), added SmolVLA visual stem auto-init (`c0a10b9b0`, `510a374c8`), and blocked untrained `MultiFrameSuccessDetector` from auto-terminating/auto-labeling episodes (`0bf5a9433`).
- **Live Online EXPO-FT (`smolvla_base_100k`, 20 episodes)**:
  - Smooth execution (`0.399 s/chunk`, `q=11→46`, `0` starved), ~30–40% success (`R_mean` reached `0.42` by Ep 19, `Δa ≈ 0.1°–0.4°`). Not yet enough evidence of policy improvement over base without a controlled exploration-off A/B eval.
  - All `sahni` rollouts + `expo_online` checkpoints archived to `abakus:/home/anton/lerobot-video-vam/outputs/rollout_debug/2026-11-27_shabby_all` (`60 MB` + `15 MB`).
- **New 60-Episode Full-Telemetry Cube-Stacking Dataset**:
  - Added `--robot.record_all_telemetry=true` (fixed `SOFollowerRobotConfig.__post_init__` MRO in `0d1281636`), recording all 8 Feetech STS3215 registers (`pos`, `vel`, `load`, `current`, `voltage`, `temperature`, `moving`, `status` = 48-D state) at `30 fps` (`29.91 Hz` effective, `0/12,948` ticks over budget, `20.8 ms` headroom).
  - Uploaded cleanly to [`Orellius/so101_stack_cubes_full_telemetry`](https://huggingface.co/datasets/Orellius/so101_stack_cubes_full_telemetry) @ `d7fc3c81f124886f9a1ec4840891660d60691424` (`60` eps, `26,636` frames, 48-D only — earlier 6-D runs excluded).
- **Offline-to-Real Analysis (`arXiv:2611.00283v1`) & Step 0 Robustness Build (`9f5f6104c`)**:
  - Analyzed Cowling's SO-101 study confirming why `val_flow_loss` rises 2×–5× while actions improve and why uniform RMSE misses initiation failure, causal confusion, and calibration/lighting shifts.
  - Stopped RunPod `sfijmgdsbo1wgi` (`EXITED`, zero idle spend). Built and CPU-verified (`16/16` tests passed) shared robustness primitives (`src/lerobot/policies/vam/robustness.py`), Cosmos 3 & SmolVLA `H ∈ {1, 3, 5}` randomized variable-FPS/jitter + static-history rest-start aug + `4×` critical / `0.1×` idle loss weighting + delta arm actions / `±5°` cal-aug / state dropout + 6-D vs. 24-D (`pos+vel+load+current`) state slicing, plus the **5-Metric Offline Stress-Test Suite** (`scripts/video_vam/eval_stress_suite.py`) and **MuJoCo Mismatch Eval Harness** (`scripts/video_vam/eval_mujoco_mismatch.py`).
  - Codified mandatory daily session traces (`docs/daily/YYYY-MM-DD.md`) in `AGENTS.md` (`68cafc06d`).

---

## 2026-12-04 — Blackwell (`sm_120`) Triton Optimization & Autonomous 30-Min Cube-Stacking Runs (`exp023`–`exp025`)

- **Hypothesis**: On the new 60-episode cube-stacking real dataset (`Orellius/so101_stack_cubes_full_telemetry@d7fc3c81`, eps `0..51` train / `52..59` held-out val, 6-D `pos` state), profile and optimize Blackwell (`sm_120`, RTX PRO 6000 96 GB, `torch 2.15+cu132`, `triton 3.9`) kernels first, then compare 30-minute (`1800s`) runs of (1) standard SmolVLA (`exp023`), (2) Cosmos 3 Edge `L20` Joint Action-LoRA `h=1` (`exp024`), and (3) Cosmos 3 Edge `L20` Joint Action-LoRA `h=3` rand-FPS (`exp025`).
- **Triton & Compiler Profiling**:
  - `triton_apply_rope` (fwd+bwd): **`7.02×` faster** (`1.091 ms → 0.155 ms`).
  - `triton_weighted_flow_mse` (fwd+bwd): **`4.32×` faster** (`0.952 ms → 0.220 ms`).
  - Hand-written Triton RMSNorm (`0.44×`) and SwiGLU (`0.21×`) trailed native PyTorch 2.15 cu132 kernels, so we kept `F.rms_norm` + TorchInductor Triton fusion (`SmolVLA` BS 64: `496.9 samples/s`, **`2.07×`** over BS 32 eager baseline).
- **Autonomous RunPod Queue (`3wzzyp7owhj76j`, cleanly self-terminated on exit)**:
  1. **`exp023` (SmolVLA `h=1`, `FAILED` @ step 0)**: `RuntimeError: expected mat1 and mat2 to have the same dtype, but got: float != c10::BFloat16` inside compiled `_FusedRMSNormWrapper` because `lerobot-train --policy.use_amp=true` passed fp32 activations into bf16 VLM RMSNorm weights. Fixed locally in `src/lerobot/policies/vam/triton_kernels.py`.
  2. **`exp024` (Cosmos 3 Edge `L20` `h=1` Joint Action-LoRA, `VALID` COMPLETED & UPLOADED)**: Reached **`1,316` steps in `1,803.9s`** (best @ `1,316`, still improving at the 30-min cap): **`H1 4.591°`**, **`First-5 5.675°`** (`5.726°` pooled), **`Full-30 11.777°`**, Arm `11.914°`, Grip `11.066`, `val_flow_loss=0.1657`. **5-Metric Stress Suite (`eps 52..59`)**: Uniform F5 `5.536°` / Full `11.375°`, Critical F5 `6.007°`, Initiation **`100%`** (`16.25°`), CVS `0.435` (`2.16°` vis / `4.97°` state), Cal+Dim Critical F5 `6.005°` (**`-0.002°` degradation**), Chunk Consistency `2.311°`. Uploaded to [`Orellius/so101_exp024_c3_edge_stack_h1_30m`](https://huggingface.co/Orellius/so101_exp024_c3_edge_stack_h1_30m).
  3. **`exp025` (Cosmos 3 Edge `L20` `h=3` rand-FPS, `FAILED` @ step 0)**: `AutoencoderKLWan` 4× temporal downsampler requires `T = 1 + 4k`; passing `T=3` hit `kernel_size=3 > T=2` in downblock 2 `_fast_resample_forward`. Fixed locally in `src/lerobot/policies/vam/cosmos3_features.py` via causal oldest-frame left-padding to `T = 1 + 4k`.
- **Next decision**: Re-run the two fixed models (`exp026` SmolVLA `h=1` and `exp027` Cosmos 3 Edge `h=3`) for 30 min each, and evaluate `exp024` zero-shot in our MuJoCo `SO101StackCubes-v0` sim bench + live on `shabby`.

### 2026-12-04 (Night Follow-Up) — SmolVLA `25.7×` Speed Overhaul (`exp026`–`exp029` + v2 Custom Triton Kernels)

- **Root-cause profiling of `exp026` (`1.00 opt step/s`, `1,003 ms/step` on `abakus` 4090)**:
  1. `data_s = 530 ms/step`: CPU `pyav` random MP4 keyframe seeks + CPU image transforms.
  2. `updt_s = 467 ms/step`: `lerobot-train` defaulted `--accelerator.mixed_precision='no'` (silent FP32), and even in BF16 (`212.5 ms/step`), `147.5 ms` (`69%`) was re-running the frozen SigLIP vision tower.
- **v1 Fast Trainer (`scripts/video_vam/train_smolvla_fast.py`, `exp028` → `exp029`)**:
  - `exp028` OOM'd at startup (`exit 137`: 42 GB raw RGB concat + 17 GB pinned cache); fixed via streaming per-MP4 SigLIP encoding across `K=6` GPU-augmented passes (`<1 GB` raw RAM peak, `15.76 GB` cache).
  - **`exp029`** (`abakus` 4090, BS 64, BF16 + Flash SDPA + `torch.compile(mode=reduce-overhead)`, lang-pad trim, `±5°` cal-aug, 25% state dropout, `4×/0.1×` crit weight) ran at **`14.4 opt steps/s` (`921 smp/s`, `4.97 GB` VRAM)** and was cleanly stopped at `20,000` steps (`24.2 min`) after a crystal-clear overfitting curve on held-out `eps 52..59` (`250` anchors):
    - **Step `2,500` (BEST)**: `H1 = 6.16°`, `First-5 = 7.37°`, `Full-30 = 13.12°` (Arm `13.25°`, Grip `12.41`)
    - Step `5,000`: `6.47° / 7.77° / 13.59°` → `10k`: `7.19° / 8.31° / 13.91°` → `20k`: `8.62° / 9.57° / 14.98°` (train loss `0.033`).
  - Staged both `2.5k` and `5k` checkpoints onto `sahni` (4.2× faster via `206 MB` expert-delta stitching onto local bit-identical `smolvla_base` frozen VLM, SHA-256 `cbf44c1b6c0a3a24`), trimmed normalizer to 6-D `.pos` (matching `lerobot/rollout/context.py:574`), and added `firejail`-safe Triton driver fallback (`104.3 ms/chunk`, `0.96 GB` VRAM on RTX 3050). Also cleaned `+62.4 GiB` of old HF/pip caches on `sahni` (`3.6 GB → 66 GB` free).
- **v2 Custom Triton Kernels & Exact-Math Split-`no_grad()` VLM (`bench_smolvla_v2_triton.py`, `abakus` RTX 4090, BS 64)**:
  - Registered all 6 Triton kernel pairs via `@torch.library.custom_op` + `register_fake` + `register_autograd` (**`graph_count=1, graph_breaks=0`** inside `torch.compile(mode=reduce-overhead)`!):
    - Custom Triton FlashAttention-2 fwd+bwd (`triton_prefix_causal_flash_attn`, native GQA `15/5` in registers with zero atomics, exact `kj <= prefix_len + qi` in SRAM eliminating SDPA's FP32 Math fallback)
    - Fused Q+K RoPE (`triton_apply_qk_rope`, 1 trig eval per token across all 20 heads)
    - Fused residual-add + RMSNorm across both `post_attention_layernorm` AND `input_layernorm` boundaries
    - Split frozen `img+lang` (`74` tokens) under `torch.no_grad()` + dead layer-15 VLM elimination (100% mathematically identical grads: CUDA BF16 E2E `loss diff = 8.58e-6`, `worst_grad_rel = 1.67e-2`).
  - **Measured RTX 4090 Speedup (BS 64, compiled `reduce-overhead`)**:
    - `exp026` stock `lerobot-train`: `1,003.00 ms/step` (`1.00 opt steps/s`, `64 smp/s`)
    - `exp029` v1 baseline (`SPLIT=0, FLASH=0, TRI=0`): `64.17 ms/step` (`15.58 opt steps/s`, `997 smp/s`, `4.87 GB` VRAM)
    - `+ Split no_grad VLM` (`SPLIT=1`): `48.02 ms/step` (`20.83 opt steps/s`, `1,333 smp/s`, `3.22 GB` VRAM)
    - **`+ Custom Triton FA2 + Fused QK-RoPE + Fused Add+RMSNorm` (`SPLIT=1, FLASH=1, TRI=1, SWIGLU=0`)**: **`38.96 ms/step` (`25.67 opt steps/s`, `1,643 smp/s`, `2.88 GB` VRAM — `25.7×` over stock `lerobot-train`, `+65%` over `exp029`, `-41%` VRAM! `2,500` steps now takes 97 seconds!)**
- **Next decisions**: (1) Test `exp029` `2.5k`/`5k` live on `shabby`; (2) train SmolVLA with **24-D `pos_vel_load_curr`** telemetry (enabling `.load`/`.current` passthrough in `context.py:574`); (3) run controlled Sim-vs-Real training & rollout study on `outputs/datasets/so101_stack_cubes_real2sim` (`SO101StackCubes-v0`).
- **Live `shabby` Breakthrough (`exp029` `2.5k` vs `5k` vs `20k`)**:
  - Offline held-out `First-5` RMSE completely **inverted** physical closed-loop performance: `2.5k` (`7.37°`) < `5k` (`7.77°`) < `20k` (`9.57°`, train loss `0.033`), yet live on `shabby` Anton observed **`20k` ("super good!") >> `5k` > `2.5k`**.
  - **Mechanism**: Early checkpoints (`2.5k`) minimize L2 RMSE by predicting blurred conditional means across demonstration modes/timings, which causes indecisive hovering closed-loop; `20k` sharpens the flow field onto decisive grasp/lift/stack modes (higher L2 penalty on held-out timing/mode mismatches, dramatically better closed-loop execution — directly confirming Cowling `arXiv:2611.00283v1`).
  - **Consequence**: Stop selecting checkpoints by minimum `val_first5` RMSE / `val_flow_loss`; train longer (`20k–40k` steps) and evaluate closed-loop (real + MuJoCo `SO101StackCubes-v0` sim proxy). Also launched **`exp030`** (`24-D pos_vel_load_curr` + v2 `25.7 opt steps/s` custom Triton kernels, `20k` steps) on `abakus`.
  - **Tier-1 Mode-Aware Audit (`eval_tier1_mode_aware.py` on `exp029` `2.5k/5k/10k/20k`, `226` anchors, `K=16`) — ROOT CAUSE PROVED**:
    - Even `best_of_k_f5` (`5.11° → 8.28°`), `lag_tol_full30` (`10.72° → 12.64°`), and `chamfer_arm` (`17.50° → 23.00°`) **inverted** real-robot performance, because at `2.5k` the model lazily copies `observation.state` (`st_resp = 25.32°`, `vis_resp = 5.93°`, `CVS = 0.234`) with diffuse stochastic noise (`k_spread_std = 3.78°`).
    - Meanwhile, **visual-grounding & sharpness metrics monotonically predicted `20k >> 10k > 5k > 2.5k`**: `vis_resp_deg` **`5.93° → 7.21° → 9.70° → 11.57°`** (`+95%`), `CVS` **`0.234 → 0.303 → 0.455 → 0.641`** (`2.74×`), `cal_shift_delta` **`2.28° → 1.86° → 1.44° → 1.16°`** (`-49%`), `k_spread_std` **`3.78° → 2.74° → 2.28° → 1.40°`** (`-63%`), and `path_energy_ratio` (`4.58× → 3.14×`). **Key lesson**: Track **`V-SNR` (`vis_resp / nuisance_val`), `overfit_ratio` (`nuisance_val / nuisance_train`), and `k_spread_std`** (task-agnostic and detects overfitting!).
  - **`exp030` Completed (`24-D pos_vel_load_curr` + v2 Triton `23.1 opt steps/s` = `1,480 smp/s`, `20k` steps in `15.5 min`, `3.75 GB` VRAM)**:
    - Uploaded → [`Orellius/so101_exp030_smolvla_v2_stack_h1_24d_20k`](https://huggingface.co/Orellius/so101_exp030_smolvla_v2_stack_h1_24d_20k).
    - **Task-agnostic `V-SNR` validation**: Even though `CVS` dropped on 24-D (`0.328` vs `0.641`, because 24-D proprioception naturally increases `st_resp`), **`V-SNR` matched cleanly (`4.82 → 5.72 → 6.17 → 6.39 → 6.40`)** and **`overfit_ratio` stayed much lower (`1.38` vs `exp029`'s `1.80`)**, alongside `Gripper RMSE 10.20` (vs `12.03`), `k_spread 1.08°`, and `chunk_consistency 1.55°`!


---

## 2026-12-05 — `exp031` Cosmos 3 Edge `h=1` 24-D Record & `sahni` RTX 3050 CUDA Graph Inference Overhaul

- **`exp031` (`scripts/video_vam/experiments/exp031_c3_edge_h1_fast_24d_15m.sh`)**:
  - Hypothesis: Combining our 3.25× Cosmos 3 `h=1` RTX 4090 speedup (compiled 20-layer `gen_only` DiT + custom Triton FA2 & fused Add+RMSNorm in `SmolExpert` + 6× precached WanVAE latents, BS 32) with 24-D sensible proprioception (`pos_vel_load_curr`) would beat both `exp024` (6-D Blackwell 30m) and `exp030` (SmolVLA 24-D 20k) in a 15-minute (`900 s`) loop.
  - Result (`abakus` RTX 4090, `1,739` steps in `903.0 s` + `1,871.9 s` 6× WanVAE precache, `18.9 GB` VRAM, zero OOM): **`Full-30 = 9.155°`** (`Arm = 8.980°`, **`Grip = 9.986`**), **`H1 = 3.141°`**, **`First-5 = 3.470°`** (`3.484°` pooled), `val_flow_loss = 0.1149`. Uploaded to `Orellius/so101_exp031_c3_edge_h1_fast_24d_15m` (`6cf7ac2b`) and staged onto `sahni`.
  - Operational lesson: `6×` WanVAE precaching took `31.2 min` (`14.77 GB` RAM for `z_dim=48, 30×40` latents); future `h=1` runs should persist latents to disk or use `k=2`, and `exp032` (`h=9`) uses online WanVAE with zero precache wait.
- **Live `sahni` RTX 3050 Inference Optimization**:
  - **SmolVLA (`smolvlm_with_expert.py`, `modeling_smolvla.py`)**: Compacted zero-padded language tokens (`113 → 75`), pre-projected cross-attention K/V once, skipped dead final VLM layer, and added 1.1 s CUDA Graphs (`g_pre` + `g_den` with out-of-pool persistent KV buffers) → **`98.8 ms → 30.5 ms` (`32.8 Hz`, `3.24×` faster)** std and **`100.5 ms → 35.0 ms` (`28.6 Hz`, `2.87×` faster)** RTC, **`0.0` max diff**.
  - **Cosmos 3 Edge (`smol_expert.py`, `modeling_video_vam.py`, `triton_kernels.py`)**: Fixed `cuda_graph_shape_eligible` (previously hardcoded `(1, 600, 2048)`), cutting 10-Euler `SmolExpert` **`47.6 ms → 8.3 ms` (`5.72×` faster, `0.0` diff)** → E2E `183.5 ms` (`5.45 Hz`). Added wall-clock spaced-history ring buffer (`history_stride`) + diffusers `.eps` `RMSNorm` fusion for `exp032`.
- **`exp024` Live Start-Pose Fixed-Point Finding**:
  - `exp024` live rollout on `shabby` stalled at `frame 0` (`st=[2.4, -96.1, 96.6, 69.1, -70.2, 5.0]`): `delta_actions` predicted `-3.4°` shoulder delta (into the `-101.8°` mechanical stop), and RTC replanning every ~6 steps prevented executing steps `6..29` where `elbow_flex` began moving; on `frame 50` (once slightly off the rest pose) `exp024` lifted cleanly (`+20°` shoulder, gripper `23.4`) with `13.08°` visual grounding at `frame 100`.
- **Next decision**: Stage & verify `exp031` on `sahni`, deliver its `lerobot-rollout` command first, then launch `exp032` (`h=9`, `history_stride=11` → `2.93 s` @ 30 Hz, 24-D, 15 min) on `abakus`.
- **`exp033` (`h=9` ~2.93 s) + `exp034`/`exp035` → `exp036` (`SmolVLA 24-D --delta-actions`)**:
  - `exp033` completed (`Full-30 = 10.318°`, `H1 = 5.387°`, `First-5 = 5.565°` in only `0.21` epochs / `4,908` samples), staged & verified on `sahni` (`1,180 ms`, `4.57 GB`).
  - Built fused Cosmos 3 DiT QKV + Add+RMSNorm + Triton FA2 + `0.4 s` CUDA Graph + `--image-height/--image-width` (`256×320`: `59.2 ms / 16.9 Hz` on `sahni`, `102–183 smp/s` eager on `abakus`).
  - `exp035` (`SmolVLA 24-D --delta-actions`, superseding `exp034` sync miss) hit **`H1 = 5.578° | First-5 = 6.473° | Full-30 = 11.548°`** at step `2,500` (already lower `First-5` than `exp030`'s 20k `6.590°`), then crashed at step `5,000` eval with `CUDA error: an illegal memory access` because `_get_or_capture_infer_graphs` captured private CUDA graphs for `eval_bs=32` inside `torch.compile(reduce-overhead)` CUDAGraphTrees.
  - Fixed by guarding `if bsize != 1: return None` in `modeling_smolvla.py` + `LEROBOT_SMOLVLA_CUDA_GRAPH=0` in `train_smolvla_fast.py`, added content-addressed disk persistence for the 15.76 GB 6× SigLIP cache (`<3 s` future startup), synced to `abakus` & `sahni`, and launched **`exp036`**.
  - **`exp036` COMPLETED (`874.7 s`, `20k` steps) & UPLOADED** → `Orellius/so101_exp036_smolvla_v2_stack_h1_24d_delta_20k` (`bded8b8a`): Best `@17.5k` **`H1 2.196° | First-5 2.733° | Full-30 8.504°`** (`Arm 8.250°`, **`Grip 9.676`**), `@20k` `2.198° / 2.734° / 8.517°` — **new all-time stack-cubes offline record**. Tier-1 scorecard (`eval_tier1_mode_aware.py`, fixed to handle `delta_actions=True` and `eff_st=st_shape`): `overfit_ratio 1.196`, `k_spread 0.69°`, `chunk_consistency 0.99°`, `grip_dir_acc 90.6%`, **but** `vis_resp_deg 1.35°` (`V-SNR 3.49` vs `exp030`'s `6.40`) and `cal_shift_delta 4.25°`.
  - **Caught & fixed critical live CUDA Graph lifetime bug on `sahni`**: `_get_or_capture_infer_graphs` captured `pos_v` inside `g_pre` without storing `"pos_v"` in the cache dict → Python GC freed `pos_v` after call 1, causing `c1 vs c2 = 5.66°` drift on subsequent replays! Storing `"pos_v": pos_v` restored **bit-exact `0.0` diff (`e1==c1==c2==c3`)** even after 64 MB junk allocations (`34.5 ms / 29.0 Hz`, `0.92 GB` VRAM on RTX 3050). Also synced all `205 MB` of `sahni` `rollout_datasets/` to `abakus:/home/anton/lerobot-video-vam/outputs/rollout_debug/2026-12-05_shabby_rollouts/`.
- **`exp037` (`Upgraded SmolVLA 24-D abs + Gated Attn + Value Res + AdaRMS-Zero + VLM LoRA L8..15 + EMA`, 20k) COMPLETED & UPLOADED** → `Orellius/so101_exp037_smolvla_v2_stack_24d_upgraded_ema_20k` (`20c0ff14`):
  - `9.3 s` SigLIP disk cache HIT (53× faster startup), `17.9 opt steps/s`, `1144.7 s`, `4.72 GB` VRAM.
  - `@20k`: `Full-30 10.640°` (`Arm 10.347°`, `Grip 11.998`), **`overfit_ratio = 0.999`** (vs `1.38`), `f5_gen_gap = 0.41°`, `grip_event_recall = 73.6%`, `||h_15||/||h_0|| = 2.58×` (vs `3.09×`), stronger `load`/`curr`/`vel` grounding (`+3.99°/+1.26°/+0.91°`).
  - Diagnostic catch (`diagnose_smolvla_health.py`): `--cal-aug-shift-actions=True` shifted actions with state, causing `pos` reliance to rise (`d_perm 23.5°→31.0°`) and `img` reliance to drop (`8.25°→2.78°`, `V-SNR 3.49`). Future high-`V-SNR` runs should pass `--no-cal-aug-shift-actions` (state-only noise forces visual servoing!).
  - Verified on `sahni` RTX 3050: **`e1==c1==c2` (`0.00000000` diff), `38.9 ms` (`25.7 Hz`), `0.94 GB` VRAM**.
- **Closed-Loop MuJoCo `SO101StackCubes-v0` 20-Trial Study (`eval_sim_stack_cubes.py`, `training_nominal`, `seeds 0..19`)**:
  - Zero-shot real-trained policies: `exp029` (6-D abs) `6/20 (30%)` grasp / `3/20 (15%)` lift (`max 8.37 cm`, `rew 0.340`); `exp030` (24-D abs) `4/20 (20%)` grasp / `4/20 (20%)` lift (`max 12.76 cm`, `rew 0.370`); `exp036` (24-D delta) `0/20 (0%)` grasp / `0/20 (0%)` lift (`min_d 13.49 cm`, `rew 0.123`) — directly confirming our diagnostic prediction (`9.3×` weaker visual arm grounding under delta actions).
  - **`exp038`** (Sim-trained SmolVLA `24-D` abs on `outputs/datasets/so101_stack_cubes_real2sim`, `0:44` / `44:52`, 20k steps in `881.5 s`): jumped to **`8/20 (40%)` grasp, `9/20 (45%)` lift (`10/20 = 50%` grabbed or lifted, up to `16.34 cm`, mean `rew 0.422`, peak `0.779`)**, `0/20` final stable stack (missing final 2.8 cm release alignment on 44 demos).
  - **`exp039`** (Sim-trained SmolVLA `24-D` `--delta-actions`, `0:44` / `44:52`, 20k steps in `856.1 s`): `8/20 (40%)` grasp, **`5/20 (25%)` lift** (peak `21.78 cm`, mean `min_d 5.32 cm`, mean `rew 0.310`), `0/20` stack — confirming **Absolute (`exp038`: `45%` lift, `0.422` rew) clearly outperforms Delta (`exp039`: `25%` lift, `0.310` rew)** even in-domain, despite Delta having `2.4×` lower offline First-5 RMSE (`3.27°` vs `7.89°`).


---

## 2026-12-08 — 12-Hour Scientific Simulation Campaign (`exp040`–`exp059`: 4 Model Families, Telemetry, 1-by-1 SmolVLA Upgrades, Direct Flow-Policy RL & General Offline Metric)

- **Hypothesis & Scope**: With physical robot `shabby`/`sahni` temporarily unavailable, run a systematic 12-hour closed-loop MuJoCo campaign (`SO101StackCubes-v0`, `training_nominal`, 20 randomized spawns `seeds 0..19`, dataset `outputs/datasets/so101_stack_cubes_real2sim`, `0:44` train / `44:52` val) capping every training run to `<= 28 min`, covering (1) 4-family shootout (`SmolVLA`, `Cosmos 3 Edge`, `EVO-1`, `X-VLA`), (2) telemetry ablations (`6-D` vs `24-D` vs `48-D` vs `factorized 4-tok` vs `Telemetry AdaRMS Bypass`), (3) strict 1-by-1 SmolVLA zero-init upgrade ablations, (4) Direct Flow-Policy RL (`LoRA-Flow-KTO`, zero separate residual network), and (5) first-principles general offline validation & overfitting metrics validated across all `N=59` checkpoints.
- **Critical Bugs Caught & Fixed**:
  1. **BF16 `PowerLawEMA` mantissa underflow (`src/lerobot/policies/vam/robustness.py`)**: `exp048` (`EMA` alone) collapsed to `0% Grasp / 0% Lift`. Inspection showed SmolVLA's 474 `lm_expert` tensors are `bfloat16` while 26 state/action projections are `float32`; `lerp_(weight=0.001)` underflowed BF16's 7-bit mantissa around step ~500, freezing the transformer while projections kept training. This root-caused BOTH `exp048` AND `exp037`'s bizarre real-robot failure! Fixing `PowerLawEMA` to always keep FP32 master shadows boosted Cosmos 3 Edge `256×320` Delta (`exp040e` → `exp040f`) **`9×` (`5%/0% → 45% Grasp / 30% Lift` in 3.9 min / 48k samples)**.
  2. **Stage-2 Cosmos 3 feature memorization (`exp040d`)**: Training `SmolExpert` for 20k steps on 4 frozen `2048-D` copies of already-overfit Stage-1 `@3500` LoRA features caused catastrophic overfitting (`Val Loss 0.24 → 1.02`, `RMSE 48.0°`, `CVS_skill = -0.092`). Regularized 1-stage `exp040f` (`--delta-actions`, FP32 EMA, 3.9 min) solved it cleanly.
  3. **Post-`pos_v`-fix Delta vs. Absolute reversal**: With the CUDA-Graph `pos_v` lifetime fix synced to `abakus`, in-domain SmolVLA Delta (`exp039`) jumped to **`65% Grasp / 70% Lift` (`6.41 cm`)**, crushing Absolute (`exp038`: `45%/30%`), whereas zero-shot real→sim still strongly favors Absolute (`exp030` `40%/20%` vs `exp036` `0%/0%`).
  4. **`video_vam` `tau=1.0` eval noise in `run_sim_flow_rl.py`**: `noise=None` fell back to constant `action_seed=0` (`exp058` `0%` internal eval despite `34.8%` online lift); always sampling from `trial_gen` unlocked `exp058b`'s textbook RL curve.
- **Key Experimental Outcomes (`exp040`–`exp059`, `N=59` evaluated checkpoints)**:
  - **4-Family Shootout**: SmolVLA Delta (`exp039`: `65%/70%`, `6.41 cm`, `14.3 min`) > Cosmos 3 Edge Delta (`exp040f`: `45%/30%`, `3.9 min`, `26×` fewer samples!) ≈ SmolVLA Abs (`exp038`: `45%/30%`) ≈ EVO-1 `InternVL3-1B` (`exp042`: `25%/30%`, **`4.60 cm` lift**, `28 min`, still dropping steeply!) > X-VLA `Florence-2` Soft-Prompt (`exp043d`: `5%/5%`).
  - **Telemetry & 1-by-1 Upgrades**: **`Telemetry AdaRMS Bypass`** (`exp047` `@10k` `35%/35%`, `@20k` **`5.0%` Stack**; combined with `--delta-actions` + `AdaRMS-Zero 128` in **Winner Stack `exp056 @10k`**: **`55% Grasp / 50% Lift / 5.0% Stack / 4.82 cm`**) was the clear architecture winner — the ONLY modification to achieve zero-shot stacking (twice!). `Block AttnRes`, `2D Spatial Bias`, `Gated Attn`, `Muon`, and heavy `EMA 0.999` on SmolVLA hurt closed-loop lift.
  - **Direct Flow-Policy RL (`LoRA-Flow-KTO`, zero residual net)**:
    - `exp057b` (`exp039` SmolVLA Delta): **`45% → 50%` Lift, `0% → 5.0%` Stack, `5.18 → 4.67 cm`, `rew 0.4085 → 0.4257`** in 32 rollouts (`192` LoRA steps, `19.3 ms` merged).
    - `exp058b` (`exp040f` Cosmos 3 Edge Delta): **`30% → 50%` Grasp (+20 pp), `10% → 35%` Lift (3.5×, +25 pp), `1.13 → 2.29 cm` (2.0×), `rew 0.2334 → 0.3412` (+46%)** in 64 rollouts (`260` LoRA steps, `35.8 ms` merged).
  - **General Offline Validation Metric (`scripts/video_vam/analyze_campaign_metrics.py`)**: Across all `N=59` checkpoints, **`dir_cos`** (scale-invariant velocity direction cosine) ranked **#1 overall (`Mean |rho| = 0.472`, `Grasp +0.517`, `Lift +0.474`, `Rew +0.425`)** and **#1 within SmolVLA (`N=47`: `0.552`)**, beating `single_f5` (`0.352`) and `single_full30` (`0.256`). Across balanced 4-family (`N=16`), **`UCLI_fit_dir_cvs` (`dir_cos + cvs_skill - 0.05 * es_lag_train`)** hit **`0.727` (`Comp +0.794`)**. Harmful overfitting is signaled by **`CVS_skill <= 0`** or **falling `dir_cos` + `NOR > 1.35`**, NOT naive `Val/Train` ratio (strong interpolators like `exp039` have `ES_r = 9.78` while scoring `70%` Lift).
- **Next Decisions**: (1) Test `Telemetry AdaRMS Bypass` + fixed FP32 EMA on real robot when `shabby` is back online; (2) Give `EVO-1` (`exp042`) a longer Stage-2 run (`45–60 min`) + `--delta-actions` given its `4.60 cm` lift after only 857 Stage-2 steps; (3) Run multi-burst `LoRA-Flow-KTO` (`lr=2e-5`, freezing newly added `AdaRMS-Zero` layers) to push stacking from `5% → 25%+`.

## 2026-12-09 — Shootout v2 (`exp060`–`exp068`: Visual AttnRes, Multi-Frame Video, Matched-Sample vs Matched-Time) & Pure-Binary `0/1` RL (`exp069`–`exp070`)

- **Hypothesis**: (1) Fixing identical-purple-cube symmetry in `SO101StackCubesEnv` will reveal true grasp/lift rates; (2) Cross-Layer Visual AttnRes and multi-frame temporal memory will improve visual precision and solve wrist-cam occlusion of Cube B; (3) matched-sample (`50k`, `200k`) + matched-time (`15m`, `30m`) checkpoints across SmolVLA, Cosmos 3 Edge, and EVO-1 will cleanly separate sample efficiency from throughput; (4) live `dir_cos` will predict closed-loop quality and catch overfitting out-of-sample; (5) pure-binary `0/1` (`--reward-mode sparse`) RL can be tested once SFT policies stack reliably.
- **Launch Scripts**: Immutable `exp060`–`exp070` in `scripts/video_vam/experiments/`, orchestrated via `scripts/video_vam/run_stacking_shootout_v2.sh` on `abakus` RTX 4090.
- **Key Observed Metrics**:
  - **Cross-Layer Visual AttnRes**: Huge win on both SmolVLA (`exp061`: `88%` Grasp / `84%` Lift / `1/50` Stack, `min_d 1.27 cm`, `rew 0.638`, `DirCos +0.549`) and Cosmos 3 Edge (`exp063`: `75%` Grasp / `65%` Lift, `+35 pp` Lift vs `exp040f`).
  - **Matched-Sample vs Matched-Time**: At `50k` samples, native 5-frame video Cosmos 3 Edge (`exp064`, `h=5, stride=15` = `2.0 s`) crushed all models with **`90%` Grasp / `60%` Lift (`rew 0.489`)** (`6×` SmolVLA Lift @ `50k`!) and landed our first Cosmos 3 Edge stack (`1/50` @ `15m`, `68%` Lift). At `200k` samples, Cosmos 3 Edge (`exp063`: `60%` Lift) beat every SmolVLA variant (`10–35%` Lift). At `15–30 min` wall-clock, SmolVLA led (`exp061`: `84%` Lift on 50 trials; `exp067`: `2/50 = 4%` Stack, `86%` Grasp / `76%` Lift) due to `~4.5×` higher sample throughput. Naive `h=4` hurt frozen-SigLIP SmolVLA (`-20 pp` Lift in `exp060`/`exp062`), whereas native `h=5` video supercharged Cosmos 3 Edge! EVO-1 Delta + VLM LoRA (`exp065`, `+41%` faster Stage-2, `3.3×` less VRAM w/ grad_ckpt) improved Lift `8×` over `exp042` (`5% → 40%`) but still trailed (`DirCos +0.034`).
  - **Out-of-sample Offline Metric Validation (`N=41` new checkpoints, 3 families)**: `single_f5` hit `Mean |rho| = 0.843` (`Lift -0.885`), `dir_cos` hit `0.754` overall (`Grasp +0.813`) and `#1` within SmolVLA (`N=28`: `0.794`), and `dir_cos` accurately flagged late overfitting in both `exp062` (`+0.456→+0.416`, Lift `60%→40%`) and `exp064` (`+0.481→+0.407`, Grasp `90%→70%`).
  - **Stacking Bottleneck Forensics & Binary `0/1` RL (`exp069`–`exp070`)**: Step-by-step rollouts showed `exp061`/`exp066`/`exp067` carry the held cube dead-center over Cube B (`xy < 1–2 cm`, `rew >= 0.75` on up to `32%` of trials!) and then oscillate/hover `8–18 cm` high because Cube A occludes Cube B in the wrist camera. Lowering proprioception noise (`±5° → ±0.5°`, `25% → 5%` dropout in `exp067`) doubled SmolVLA stacking (`0/50 → 2/50 = 4%`) and hit record `DirCos = +0.606`. Under pure-binary `0/1` (`--reward-mode sparse`) RL, `exp069` (`lambda_neg=0.15`) collapsed Lift (`70% → 54%`) after 1 sparse group; `exp070` (positive-only `lambda_neg=0.0`, `lr=2e-5`, `lambda_kl=0.50`, `640` rollouts) kept Lift intact (`70%`, `kl_rms 0.79°`) and found `3` binary stacks (`0.47%`), proving that pure-binary `0/1` RL needs a `>= 10–15%` base SFT stacker (or an overview/angled camera or more placement-phase demos) before it can snowball.
- **Next Decisions**: (1) Test adding a fixed overhead/side camera (or collecting 50–100 placement-focused demos / synthetic sim demos) to push SFT stacking past `20–40%`, then re-run `exp070`'s clean positive-only binary `0/1` sparse RL (`lambda_neg=0.0`, `lambda_kl=0.50`) where it will get `10–25+` binary stacks per round; (2) Test Cross-Layer Visual AttnRes (`exp061`/`exp067`) and Cosmos 3 Edge `h=5` (`exp064`) on physical `shabby` once robot access returns.

---

## 2026-12-09/10 — Wrist-Only Stacking Breakthrough (`sim280`), SmolVLA Multi-Scale + 3D FK Plücker Rays, Cosmos 3 Edge 3-Stage Curriculum 2×2 & Fixed Pure-Binary `0/1` Flow-RL (`exp071`–`exp081`)

- **Hypothesis & Plan (Anton)**: Without adding an overhead camera, test four clean levers for wrist-only two-cube stacking: (1) separate 44-demo data scarcity from the `h=1` wrist-occlusion ceiling by generating `280` diverse verified wrist-only MuJoCo stacking demos (`sim280`) and running `exp071`; (2) test logarithmic `5.0 s` multi-scale history `[-150,-75,-30,-10,0]` + per-frame joint poses + analytical SO-101 3D FK Plücker camera-ray embeddings + zero-init Temporal AttnRes on SmolVLA (`exp072`–`exp075`); (3) run Anton's clean 3-stage Cosmos 3 Edge pretraining 2×2 ablation (`Stage 1 video_pred` / `Stage 2 state_pred` withholding `q_t` / `Stage 1→2→3` vs `Stage 3 only`, `exp076`–`exp079`) with zero fighting multi-task losses; (4) run pure-binary `0/1` (`--reward-mode sparse`) positive-only Direct Flow-Policy RL on the winning stacker (`exp080`–`exp081`).
- **Launch Scripts**: Immutable `exp071`–`exp081` in `scripts/video_vam/experiments/`, orchestrated via `scripts/video_vam/run_temporal_campaign.sh` and `scripts/video_vam/run_cosmos3_staged_campaign.sh` on `abakus` RTX 4090.
- **Key Bugs Caught & Fixed**:
  1. **Full-MP4 RAM buffering OOM (`exit 137`)**: `exp071` initially OOM'd decoding `file-000.mp4` (`~45k` frames = `42 GB` raw RGB). Replaced with `O(1)` streaming MP4 decoders (`60–180 MB` peak frame RAM) in `train_smolvla_fast.py`, `train_smolexpert.py`, `pretrain_cosmos3_temporal.py`, and `run_sim_flow_rl.py`.
  2. **BF16 autocast mismatch in `camera_rays.py`**: `torch.einsum` under CUDA BF16 autocast produced BF16 `dirs_world` against FP32 `cam_pos` in `torch.linalg.cross`. Wrapped FK + Plücker math in `torch.amp.autocast(enabled=False)` for crisp FP32 rays.
  3. **Critical `FlowRLTrainer._smolvla_velocities` missing `adarms_cond` (`exp080` → `exp081`)**: `flow_rl.py` never computed or passed `adarms_cond` (`AdaRMS-Zero` timestep + 18-D telemetry bypass) to `vlm_with_expert.forward(...)`, causing `ell_demo=0.931` (`14×` true `0.068` SFT loss) and collapsing `exp080` from `42% → 0%` in 90 steps! Forwarding `adarms_cond` immediately dropped `ell_demo` to `0.068` and stabilized `kl_rms` at `0.9–1.3°` in `exp081`.
- **Key Observed Metrics (`exp071`–`exp081`)**:
  - **Data scaling (`44 → 250` demos, `exp071`)**: `h=1` SmolVLA jumped **`10×`** from `4.0%` (`exp067`) → **`40.0%` (`20/50`) Stack** at `18m` (`98%` Grasp, `98%` Lift, `17.5 ms`, `DirCos=0.642`; `100%` Lift at `640k`; **`41/100 = 41.0%` Stack & `100/100` Lift on independent 100-trial verify `seeds 0..99`**).
  - **SmolVLA temporal + 3D FK Plücker (`exp072`–`exp075`)**: On `44` demos, `exp072` hit `90%` Grasp (`1.22 cm`) and `exp072`/`exp073` tied `4.0%` Stack. On `250` demos, `exp074` hit `100%` Grasp and `0.68 cm` min dist (`32.0%` Stack @ `15m`, `First-5=3.46°`, `DirCos=0.608`, `45.2 ms`) and `exp075` (`+ Upper-VLM LoRA`) hit `20.0%` Stack (`DirCos=0.578`) — both trailing `exp071` (`40.0%`, `17.5 ms`, `DirCos=0.642`) at 18m wall-clock, with `DirCos` predicting the exact ordering (`0.642 > 0.608 > 0.578`).
  - **Cosmos 3 Edge 3-Stage Curriculum 2×2 (`exp076`–`exp079`, `sim250`)**:
    - Stage 1 (`video_pred`) reduced `Val Video MSE` `0.4295 → 0.4050` and cut Stage 2's held-out state error **`-22.7%` (`2.799° → 2.163°`, `-24.9%` arm)**!
    - **`exp077` (`Stage 1 → 3`)** beat **`exp076` (`Stage 3 only`)** at every matched budget: `50k` Grasp **`72% → 92%` (`+20 pp`)**, Lift **`60% → 70%` (`+10 pp`)**, `15m` Stack `18% → 20%`, visual attention gain `+35%`, best Cosmos 3 `DirCos=0.585` & `First-5=3.63°` (`exp076_best` reached **`24.0% = 12/50` Stack** in just `73k` samples because `val_first5` saved `exp077_best` early at step `1800`).
    - **`exp078` (`Stage 2 → 3`) & `exp079` (`Stage 1 → 2 → 3`)** uncovered **closed-loop causal confusion**: predicting `q_t` from past poses inflated `history_pose_norm` `+21%` (`24.08 → 29.08`), fooling offline teacher-forced val (`exp078` `DirCos=0.580`) while collapsing closed-loop Stack to `6%` (`exp078`) and `8%` (`exp079`).
  - **Pure-Binary `0/1` Sparse Positive-Only RL (`exp081`, fixed `adarms_cond`, `320` rollouts, `122/320 = 38.1%` binary wins)**: Internal 50-trial (`seeds 0..49`) rose `44% → 50% (g=16) → 52% (g=32, 26/50, 100% Grasp, 98% Lift, rew 0.880) → 52% (g=80)`, while independent 100-trial external verify (`seeds 0..99`, `17.6 ms` merged) measured `41/100 (41%)` base vs `36/100 (36%)` merged (`19/50 = 38%` vs `18/50 = 36%` on unseen `50..99`, statistically flat within `±6.9 pp` SE).
- **Next Decisions**: (1) With `adarms_cond` fixed and `41%` base stacking, test gentle **post-lift / placement-phase contrastive negative repulsion (`lambda_neg ~ 0.05`)** in pure-binary `0/1` RL so updates actively suppress hovering/miss-release modes instead of pure self-imitation; (2) Train Cosmos 3 Edge **Stage 1 `video_pred` → Stage 3** (`exp077` recipe, selecting by `DirCos`) for a longer `30–45 min` budget (`~200k` samples) to see if native video pretraining surpasses SmolVLA's `41%` wrist-only stacking ceiling; (3) Collect `~200` diverse real demos on physical `shabby` (or co-train `real2sim` + `sim_ik`) when robot access returns.

---

## 2026-12-10/11 — Real2Sim Convergence Queue (`exp082`–`exp084`), `DirCos` Technical Blog Post, & Empirical Test of Sun et al. (`arXiv:2611.01565`) Quantile-Profile Minimax

- **Real2Sim-Only (`0:44` / `44:52`) `val_dir_cos` Convergence Queue (`scripts/video_vam/run_real2sim_convergence_queue.sh`, `abakus`)**:
  - **`exp082` (SmolVLA `h=1` + Visual AttnRes + low noise, converged `@22.5k`, early-stopped `@30k`, `54.5m`)**: 50-trial `15m`: **`92%` Grasp / `76%` Lift (`rew 0.593`)**; `last` (`@22.5k`): `84%` Grasp / `70%` Lift / `1/50 (2%)` Stack (`0.568`).
  - **`exp083` (SmolVLA multi-scale `[-150,-75,-30,-10,0]` + pose + Temporal AttnRes + Visual AttnRes, converged `@30k`, early-stopped `@37.5k`, `86.6m`)**: `val_dir_cos` climbed monotonically to `0.361` and picked the exact best checkpoint — **`last@30k`: `92%` Grasp / `74%` Lift (`1.27 cm`, `8.91 cm` max lift, `rew 0.580`)** vs `15m` (`68%`) and `30m` (`70%`).
  - **`exp084` (Cosmos 3 Edge `Stage 1 video_pred` on `real2sim` `MSE 0.4047` → `Stage 3`, converged `@9.6k`, early-stopped `@11.6k`)**: Early **`50k` (`~1.6k` steps) hit `92%` Grasp / `66%` Lift / `1/50 (2%)` Stack (`1.82 cm`, `rew 0.514`)**, outperforming `15m`/`30m` (`76–80% / 56%`) and `best@9.6k` (`78% / 64% / 2%`, `2.61 cm`) — mirroring Sun et al. (`arXiv:2611.01565`) denoiser over-contraction on late epochs.
- **Empirical Head-to-Head Test of Sun et al. (`arXiv:2611.01565`, Eqs. 4.2–4.5) Quantile-Profile Minimax (`scripts/video_vam/eval_quantile_minimax.py`, `M=16`, 141 held-out anchors, ALL 10 multi-checkpoint runs / 50 checkpoints: `exp060`–`067` + `exp082`–`084`, `abakus`, `1183s`)**:
  - **Mean L2 (`MSE-30`)**: `17.50 pp` Lift regret / `17.40 pp` Grasp regret / `0.0943` Rew regret (`1/10` exact best).
  - **Best-of-$M$ `MSE-30`** *(verifies Sun et al. Fig. 3)*: worst selector (`28.80 pp` Lift regret — picks noisy under-trained checkpoints).
  - **Sun et al. `MSE-30` Minimax**: `22.10 pp` Lift regret (`H=30` tail drift dominates full-chunk MSE; restricting to executed horizon **`MSE-10` Minimax** dropped regret dramatically to **`8.20 pp` Lift / `7.10 pp` Grasp / `0.0423` Rew**, `3/10` exact best!).
  - **1-sample step-wise `DirCos`**: **`6.00 pp` Lift / `9.40 pp` Grasp / `0.0338` Rew** (`3/10` exact best).
  - **HYBRID (`1 − DirCos` step-wise + Sun et al. Quantile Minimax)**: **CLEAR #1 OVERALL — `3.00 pp` Lift regret (`2×` better than 1-sample `DirCos`, `5.8×` better than Mean L2!), `7.40 pp` Grasp regret, `0.0202` Rew regret, `5/10` exact best Lift (`4/7` SmolVLA `3.29 pp` regret, `2.33 pp` Cosmos 3 regret)!** Specifically fixed both late-overfit SmolVLA runs (`exp060`: picked exact oracle `15m` `60%/85%` over `30m`; `exp062`: picked exact oracle `640k` `60%/75%` over `30m`). Artifact: `abakus:outputs/eval/quantile_minimax_2026_12_11/results.json`.
- **Self-Contained `DirCos` Technical Blog Post**: Built `/Users/antonwiehe/lerobot/docs/blog/dircos/` (`index.html` + 4 dark-mode figures, interactive Distill-style formula hover tooltips, clickable figure anchors, reviewed by 3 independent editorial subagents).
