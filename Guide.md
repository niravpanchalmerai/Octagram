# Rebuilding Open-π1 for humanoids
A G1-first engineering plan for multi-view, dexterous manipulation and long-horizon control. Prepared 22 December 2026.

## A01 / Field guide | Start with one measurable behavior
**First deliverable.** From synchronized head and wrist images, pick up an inert plug, keep it secure through a lift, and release it into the requested bin. Log the cause of every failure. Keep the G1 stationary under its approved balance controller. Only then add a second hand, retries, longer tasks and locomotion.

### How to use this guide
| Workstream | Read | What the team should produce |
|---|---|---|
| Program lead | A01–A04, F01 | Scope, test protocol, staffing and weekly decisions |
| Controls and safety | B01–B03, E01–E03 | Isolated cell, timing trace, bounded interface and fallback |
| Data and teleoperation | C01–C04 | Calibrated streams, verified labels and immutable splits |
| Simulation | C05, E02 | Contact-validated twin, paired scenes and replay tests |
| Model training | D01–D12 | Baselines, expert losses, ablations and scale decision |
| Integration and release | E01–E03, F02–F04 | Shadow logs, results, failure analysis and evidence bundle |

### Three decisions to make now
1. **Rebuild the training pipeline in your own repository.** Start with pretrained text and visual encoders as in Open-π1. Initialize the robot-specific components yourself. Reserve a separate experiment for random-initialized vision. Sections D09 and D12 cover fully random initialization.
2. **Keep the current π0.5 implementation as a control.** Reuse the same evaluation objects, camera streams, reset procedure, task timeouts and controller for every policy. Include GR00T if its adapter is already validated.
3. **Keep compute allocation conditional.** Use a workstation to prove data integrity and control. Give the DGX large runs only when the small model beats basic controls and a measured profile predicts a useful scaling benefit.

> The schedule, thresholds, sample counts and hyperparameters below are proposed starting points. They are not manufacturer limits, claims of π1 performance or measurements on your machines. Bracketed references point to F03–F04.

## A02 / Scope | Define the model you are rebuilding
Physical Intelligence describes a language-initialized system that learns vision and action together, predicts future video during training and uses two levels of reasoning plus an advantage signal. Open-π1 scales down the idea. Its public design is evolving. Freeze the exact reference commit and treat its later stages as research hypotheses. [1–3]

| Component | First humanoid implementation | Later controlled experiment |
|---|---|---|
| Perception | Shared SigLIP 2, 256 px, head and one wrist | Both wrists, dense supervision, randomly initialized ViT |
| Language | Qwen3-1.7B-Base, text only | Qwen3-8B-Base after data and compute checks |
| Action | Fresh flow expert, two arms and two hands | Relative wrist poses plus fingers with a validated IK layer |
| Backbone training | Grounding, FAST action tokens, vision action head | Mix human activity data, dense geometry and history |
| Memory | Current observation and state | Five earlier sets at 1 Hz, plus persistent object state |
| Video | Disabled in control run | Future latent targets at +1 and +2 seconds |
| Planning | Instruction directly conditions motion | Evidence-grounded task and motion labels |
| Value | Behavior cloning on valid demonstrations | Distributional V and Q with conditional quality levels |
| Mobility | Independent stable stance | Bounded navigation requests to a separate controller |

### What will count as a reproduction?
Publish a module-by-module comparison, a pinned run manifest, an executable evaluation protocol and results for every attempted seed. Describe the system as a humanoid adaptation. PI's training mix, full weights, exact optimizer schedule and several expert details cannot be recovered from the report. No equivalent generalization claim follows from matching a block diagram.

### Define the boundary early
The policy proposes upper-body targets. A local controller owns physical execution. The learned model has no direct write access to the low-level motor bus. The controller can refuse an entire chunk and report why. A rejected proposal is useful evidence for debugging.

> The critical unknown is whether better representations improve contact and recovery on the actual hand. Measure each separately from visual question accuracy and average imitation loss.

## A03 / First sprint | Make the first ten working days count
Work in parallel across controls, data, simulation and learning. The dates below assume the existing teleoperation cell is already operational. Delay hardware work if B01 is incomplete.

| Day | Lead and action | Evidence due that day |
|---|---|---|
| 1 | Lead defines task, object families, permitted work area and failure codes. Infrastructure inventories every GPU. | Signed task card, separate development and test IDs, topology report |
| 2 | Controls identifies the exact G1 revision, hand firmware, controller ownership, stop behavior and network boundaries. | Interface map and safety review with unresolved items visible |
| 3 | Data captures ten teleoperated clips after clearance. Record requested, accepted and measured targets separately. | Raw logs, calibration bundle, synchronized video and event timeline |
| 4 | Controls maps all 26 channels. Data creates deterministic training windows and inspects latency. | One-channel tests, chunk round trips, lag plots, no future images |
| 5 | Simulation recreates one scene and replays accepted commands without a physical robot connection. | Camera overlays, FK residuals, grasp and release discrepancies |
| 6 | Learning fits a tiny policy to 16 fixed windows and establishes mean, hold and current π0.5 controls. | Predicted and recorded curves split by arm and hand |
| 7 | Data finishes the first 100-episode pilot if cleared. Annotators agree on contact, secure lift and release. | Frozen pilot manifest and independent audit |
| 8 | Infrastructure benchmarks one workstation and a DGX subset with real decoded batches. | Windows/s, peak memory per rank, checkpoint resume log |
| 9 | Learning runs initial closed-loop simulated trials and controlled stream swaps. | First failure matrix and 10 replayable examples |
| 10 | Team reviews data quality, physical constraints and evidence for scaling. | Decision to fix, collect, or proceed, with named owners |

### Keep these five records from day one
A dataset manifest, versioned hardware mapping, per-run training configuration, per-trial outcome ledger and change log. Link all five by immutable identifiers. Use the templates in the companion kit. Keep the final evaluation layouts inaccessible to anyone tuning the model.

> Exit the sprint with one traceable data-to-action path. If sign, units, timing, joint order or control ownership remain uncertain, keep operating offline.

## A04 / System map | Separate training from physical control
1. Timed head and wrist frames, hand and arm state, goal and memory enter the vision encoder, projector and language backbone. Only causal prefix features reach the action expert.
2. The action expert generates a 30 × 26 proposal. FAST, language and vision losses train the backbone. Video reads noisy action features during training. The V/Q branch uses a separate neutral prefix. Future frames never feed action outputs.
3. During serving the supervisor checks each proposal before the local controller executes it. Observations return to the model. Planning, action sampling and control can run at separate rates. Balance and independent stopping remain under local authority.

## B01 / Controls | Qualify the cell before autonomy
Unitree warns operators to keep clear of its humanoids. Have the responsible robotics safety engineer review the actual robot, tools, support equipment, workspace and applicable local requirements. The general risk-assessment reference [6] is background. It cannot certify a particular installation. [4–6]

### 1 / Separate failure domains
1. Put simulation and hardware on isolated networks or interfaces with explicit discovery and publishing allowlists. Unitree's simulator can use the same DDS topics as hardware. Run a negative discovery test in both directions. Domain numbers alone are insufficient.
2. Bind each robot to an expected identity and calibration revision. Two G1/H-series machines may share an address. Verify the endpoint before enabling any controller. Reject the wrong robot, stale session or a second writer.
3. For first trials use a clear, access-controlled area, a vendor-approved support arrangement as appropriate, an independent stop path, a trained observer and a documented recovery procedure. Use soft fixtures, inert objects and no live electrical connection.

### 2 / Specify the local motion supervisor
| Trigger | Required response to test before release |
|---|---|
| Old, absent or inconsistent input | Refuse new motion. Expire buffered commands under the approved fallback. |
| Invalid shape, units, NaN or sequence | Reject the complete packet. Log source, sequence and reason. |
| Predicted joint, velocity, acceleration, contact, balance or collision violation | Block the trajectory before execution. Escalate to the validated controller response. |
| Inference disconnect, manual takeover or stop | Revoke policy ownership, invalidate queued work and require a deliberate reset. |
| Loss of support, unexpected contact or hand jam | Invoke the site-specific response. Suspend testing until the event is reviewed. |

### 3 / Prove fault behavior
Inject each fault in simulation and a disconnected controller harness. Test the approved physical stop and restart procedure independently under supervision. Record command age, stopping behavior, ownership and any residual buffer. Never assume torque removal, damping, freezing a pose or opening the hands is safe for a standing humanoid.

> Release condition • The controls owner signs off on measured limits, support, fallback and takeover for this exact cell. An ML success metric cannot waive this review.

## B02 / Compute | Profile the DGX and workstations
The reported 2 TB is aggregate GPU memory. Identify the GPU count, usable memory per device, interconnect, CPU locality and job boundaries before choosing a distributed strategy. Do not assume the DGX is a single device or that all GPUs share one high-speed fabric. [12–14]

### 1 / Inventory each host
```
hostname
nvidia-smi -L
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvidia-smi topo -m
lscpu
df -h
```
Archive the output with the container digest, available local NVMe, filesystem throughput, network interfaces and job allocation. Run approved NCCL collective tests only on the reserved ranks. Record throughput by collective size and repeat under load.

### 2 / Allocate by workload
| Resource | Primary assignment | Protect against |
|---|---|---|
| DGX, fast local GPU group | Joint pretraining, bigger models, large controlled trials | CPU decode stalls and slow cross-node synchronization |
| RTX PRO 6000 pool A | Isaac Sim rendering, task replay, domain randomization | Synthetic episodes leaking into real evaluation |
| RTX PRO 6000 pool B | Data QA, video latent extraction, labeling, small-model runs | Cache mismatch after camera or encoder changes |
| Dedicated inference workstation | Timed replay and supervised serving | Training contention, latency spikes and unplanned restarts |
| Robot computer | Capture, time checks, supervisor, approved controller | Loss of network or inference availability |

### 3 / Benchmark a real batch
Use 50 warm-up updates and at least 200 measured updates per configuration. Sweep microbatch 1, 2 and 4 in BF16 where supported. Log median and p95 update time, slowest rank, peak allocated and reserved GPU memory, data wait, host RAM, send rate and checkpoint stall. Repeat with video and history active. Compare to synthetic inputs to isolate I/O.

> A 2.5B model at a rough 16 bytes per parameter costs 40 decimal GB of model and optimizer state before activations. An 8B backbone alone costs about 128 GB under the same assumption. Precision, optimizer and sharding change these estimates.

## B03 / Software | Build isolated, reproducible environments
Preserve the working teleoperation setup. Create separate versioned images for recording, simulation, training and serving. Use the same definitions of state, action, masks and timestamps in all four. Pin commits after a smoke test. [3–5, 7–14]

| Environment | Packages and boundary | Required smoke test |
|---|---|---|
| Robot and recorder | Unitree SDK2, XR teleoperation, matching Teleimager, Inspire driver, optional ROS 2 bridge | Read-only identity, all camera frames, both hand states and clock status |
| Simulator | Matched Isaac Sim and Isaac Lab release, pinned Unitree environment, isolated DDS, custom hand asset | Launch headless, reset and replay a known trajectory twice |
| Training | PyTorch, Transformers, data loader, pinned LeRobot, video decoder, tokenizers, tracking | Forward/backward, gradients, multi-rank resume and fixed-noise parity |
| Serving | Minimal policy dependencies, matching processor and controller client | Replay an entire saved episode with publishing disabled |

### Establish the repository
```
git init humanoid-pi1
cd humanoid-pi1
mkdir -p adapters data sim model train eval serve tests configs manifests
git clone https://github.com/TarunTomar122/open-pi.git refs/open-pi
git -C refs/open-pi rev-parse HEAD
python -m pip freeze > manifests/packages.txt
```
Use the last command inside each isolated environment with a distinct filename. Record the driver and Python separately. Keep third-party sources outside the tracked project or use pinned submodules. Inspect licenses before redistributing code, model derivatives or recordings.

### Write the boundary tests first
Implement a common episode reader, named-channel mapper, time aligner, action codec, sample collator and simulator adapter. Add a golden example with expected output at each boundary. Pin the exact tokenizer and image processor revision and store the prompt template. A checkpoint must refuse a mismatched processor.

> Integration trap • The XR repository pins a Teleimager submodule in the revision reviewed. Check its protocol before updating. The Unitree simulator lists G1 with Dex1/Dex3. Budget separately for Inspire geometry, coupling, state conversion and contact validation. [4, 5]

## C01 / Data | Specify the observation clock
Choose an explicit policy clock. Use 30 Hz as a first hypothesis because the existing client requests it. Measure the actual camera, arm and hand rates independently. Repeating a slow hand observation 30 times per second does not create new information.

### 1 / Log four different times
For each sensor record capture time, host arrival and the estimate of its offset to the robot clock. For commands retain proposal, local acceptance and intended execution timestamps. Acknowledge actual dispatch separately. Use monotonic sequence IDs and retain original hardware timestamps. Validate synchronization after every reconnect and clock reset.

### 2 / Build causal observations
At policy decision time t, select the latest sample from each stream that was captured and available by t. Reject stale required streams. Preserve age and missing-view masks for optional inputs. Never interpolate with later samples unavailable online. Keep raw high-rate measurements for diagnostics.

| Field group | Suggested training view | Preserve in the archive |
|---|---|---|
| Head and wrist RGB | 2 or 3 × 256 × 256 × 3, uint8 | Original resolution, frame ID, intrinsics, distortion, extrinsics |
| Arm and hand state | 26 mapped coordinates, validity and age | Raw measurements, units, velocity and device status |
| Body context | Optional torso pose, IMU, controller mode | Support state, relevant base pose and FK transforms |
| Future command | 30 × 26 accepted targets, validity mask | Requested, accepted, dispatched and measured trajectories |
| Instruction | UTF-8 task plus object references | Original prompt, goal parameters, operator and layout ID |
| Event labels | Stage, failure, correction, terminal status | Annotation provenance, evidence frame and reviewer |

### 3 / Measure alignment
Correlate observed wrist motion with projected forward kinematics and hardware events. Fit offsets per session and compare the beginning and end. For a 30 Hz two-camera pilot, flag inter-view skew above 16.7 ms and gaps over two nominal frames for investigation. Derive production cutoffs from measured delays, motion blur and tolerated pose error.

> At 0.3 m/s, 50 ms of uncompensated delay moves a wrist 15 mm. Compare this error with the plug's graspable width before spending time on larger models.

## C02 / Actions | Make all 26 channels unambiguous
The following logical layout assumes two seven-axis arms and six independent command channels on each Inspire hand. Audit the exact installed hardware. Passive or coupled joints do not become independent policy outputs. Never send these logical indices directly to a motor driver.

| Logical indices | Group | Canonical units | Required check |
|---|---|---|---|
| 0–6 | Left arm | radians | SDK joint IDs, sign, reference and order |
| 7–13 | Right arm | radians | Independent right-arm mapping and asymmetric limits |
| 14–19 | Left hand | calibrated [0,1] | Explicit endpoints for each control, including thumb opposition |
| 20–25 | Right hand | calibrated [0,1] | Direction, coupling, response delay and sensor availability |

### 1 / Define the target at a decision time
Use the next H accepted, non-overridden position commands at times t+Δ through t+HΔ. Store command validity independently for every dimension. Keep measured positions as inputs and diagnostics. When hand state is unavailable, record an explicit missing mask and last accepted target with age. Do not label a command as measured feedback.

### 2 / Compare two representations
```
A: y[k, :]   = accepted_target[t + k]            # absolute baseline
B: y[k, :14] = accepted_target[t + k, :14] - state[t, :14]
   y[k, 14:] = accepted_target[t + k, 14:]       # absolute fingers
B: arm[k]    = y[k, :14] + state[t, :14]         # fixed anchor
```
Use k = 1…H in ticks. For B every row references the same measured anchor. Never cumulatively sum the differences. If blending old and new chunks, first decode each relative to its own recorded anchor. Fit separate training-only statistics for A and B after transformation.

### 3 / Guard against silent channel mistakes
Flatten named feature schemas before matching the hand names. Assert exactly 14 relative and 12 absolute channels for B, including when reading nested LeRobot features. Fail on duplicates and unknown names. Check 26 one-channel perturbations in both directions and verify full round-trip error below 1e-5 in canonical units before clipping. Inspect physical limit checks separately.

> Preserve your existing absolute-action π0.5 baseline. Recompute statistics, FAST tokens and cached windows whenever units, ordering, horizon or action representation changes.

## C03 / Collection | Design demonstrations around failures
Start with an inert plug, two clearly marked bins, a second distractor and soft fixtures. Vary one factor at a time in the pilot. Then randomize jointly within reviewed ranges. Count usable demonstrations, attempts, operator time and resets separately.

| Pilot block | Episodes | Deliberate variation | Label to inspect |
|---|---:|---|---|
| Approach and lift | 20 | Near/far, yaw, hand choice | Wrist alignment at first contact |
| Place and release | 20 | Different drop locations, bin heights | Early release and recontact |
| Full transfer | 30 | Left/right bins, lighting, plug position | Secure lift and correct bin |
| Language contrast | 10 | Same layout, different requested target | Does object choice follow the prompt? |
| Recovery | 20 | Benign initial offsets, failed first attempt, regrasp | Failure event and start of valid correction |

### Operator procedure
1. Scan the session card. Verify identity, camera overlays, timing status, object set, room and intended split. Start recording before the first movement.
2. Show the task instruction exactly as presented to the policy. Demonstrate at natural speeds within the approved envelope. Avoid one fixed start pose, bin side or background.
3. Mark reach, contact, closure, secure lift, transit, release and final control state. Tag operator interventions and controller rejections separately. Never create hazardous real failures to fill a quota.
4. After the reset, review the final camera image and verify outcome. Keep failed attempts. Exclude the failure-producing intervals from positive behavior cloning and preserve successful corrective intervals.

### Scale only when the pilot passes
An illustrative second tranche is 1,000 usable trajectories across 5 skills, 4 object families, 5 initial-layout strata and 10 repetitions, balanced across operators. Include both hands. Then consider 5,000–10,000 targeted examples when held-out learning curves still improve. Reserve tasks and scenes before allocating counts. Do not count evaluation trials as training data.

> Capacity example • At 45 seconds of recording, 75 seconds of reset and 80% usable yield, one staffed station produces about 24 usable episodes per hour. A 1,000-episode tranche takes roughly 42 staffed hours before annotation.

## C04 / Quality | Publish a dataset you can audit
Use immutable native logs and derive a LeRobot-compatible view. LeRobotDataset v3 separates tabular data, videos and metadata. Keep a versioned sidecar for fields unsupported by your installed loader. Validate a complete record-to-decoded-batch round trip. [7]

### 1 / Freeze grouping before preprocessing
Assign a split group to a recording session, related multi-step chain, scene family and all its derived variants. Use connected groups when scenes or near-duplicates overlap. Target 80/10/10 by group for training, validation and internal testing if there are enough groups. Separately lock novel objects, rooms and language combinations. Avoid splitting frames or overlapping windows across partitions.

### 2 / Build a reproducible sample
```
decode -> align by availability -> map named channels -> build masks
       -> construct H future labels inside one episode -> transform
       -> apply train-only statistics -> tokenize -> batch
```
Fit robust per-channel quantiles on valid training actions, for example p01 and p99. Map the center to zero and half-range to one. Guard tiny ranges with explicit constant-channel handling. Keep unbounded normalized flow targets when practical. For a clipped token branch, log saturation separately. Maintain a reversible physical action codec.

### 3 / Fail fast before publishing shards
| Test | Pilot acceptance rule and response |
|---|---|
| Provenance | All sessions have calibration, mapping, prompt, consent/rights and split IDs. Quarantine unknowns. |
| Timing and geometry | No time reversals or future observations. Overlay projected fingertips on sampled frames from each session. |
| Labels | Confirm intended versus accepted targets and command lag. Exclude interventions, padding and invalid dimensions from BC. |
| Leakage | Zero shared source chains across splits. Search for repeated recordings and mirrored variants. |
| Human review | Double-code at least 50 pilot events. Resolve differences on grasp, slip and outcome before generating more labels. |
| Reproducibility | Rebuild a fixed batch by ID on another host. Compare decoded pixels within codec tolerance, tokens and target arrays. |

> Storage example • Three 8 Mb/s video streams require 10.8 decimal GB per recorded hour. At 1,000 hours that is 10.8 TB before depth, additional signals, derived caches, checkpoints and backups. Measure actual bitrate.

## C05 / Simulation | Validate the Inspire digital twin
Use Isaac Lab for task logic, physics stepping, resets and closed-loop evaluation. Use Isaac Sim cameras and Replicator for labeled images. Use Mimic only after the task has reliable object poses, subtask boundaries and a compatible action adapter. [5, 8]

### 1 / Rebuild the physical setup
1. Import the exact G1 and hand revision from traceable assets. Verify link frames, masses, inertia, contact meshes, joint axes, fingertip thickness, mimic relationships and actuator conversion. Compare neutral and articulated poses with measured hardware.
2. Recreate the table, bins, inert plug and camera mounts at measured scale. Synchronize rendered intrinsics, cropping and wrist transforms. Use simulation-only object poses for labels, separate from observation tensors.
3. Replay a held-out set of at least 20 real motions spanning open/close, translation, rotation, slip and release. Compare fingertip paths, contact timing, hand delay and lift outcome. Calibrate only against development trajectories. Validate again on untouched traces.

### 2 / Turn tasks into executable tests
| State | Example transition | Failure label |
|---|---|---|
| Acquire | Correct target approached and contacted | Wrong target, occlusion, missed reach |
| Lift | Object clears table by 5 cm for 0.5 s under hand control | Slip, push, premature release |
| Transfer | Object remains supported until inside target region | Drop or collision |
| Release | Object unsupported by hand, inside correct bin for 2 s | Wrong bin, bounce-out or retained object |
| Recover | New grasp after recorded failed attempt, then success | Repeated miss, timeout or intervention |

### 3 / Expand the distribution
Randomize measured ranges for plug shape, friction, mass, compliance, joint lag, camera jitter, lighting, background, hand starting pose and occlusion. Retain the exact sampled values and seed. Start with 500 development resets. Compare real-only with 10% and 30% synthetic windows at equal update budgets and report real sample exposure.

> If the simulated hand cannot reproduce the real grasp and slip sequence, use those scenes for visual training or stress testing only. Disable action supervision on unreliable contacts. Never award a success just for moving the target.

## D01 / Baselines | Prove the pipeline before scaling
A smaller model that fails predictably is a useful instrument. Run the following experiments with the same held-out layouts and outcome definitions. Keep the current production-like baseline intact, including its original preprocessing.

| ID | How to build it | What a failure tells you |
|---|---|---|
| B0 | Predict a held pose, per-channel train mean and repeat-last-target offline. | Near-zero average error may just reflect long idle periods. |
| B1 | Teacher replay in the twin, first from the exact logged state, then perturbed. | Poor exact replay points to timing, physics, actuator mapping or bad demonstrations. |
| B2 | Small CNN per view, pooled features plus state and task embedding, 4 transformer blocks, H × 26 regression. | Weak fit on a tiny fixed set points to data or optimization issues. |
| B3 | Keep B2 conditioning and replace regression with a small flow expert. | Compare valid multi-modal approaches and closed-loop precision. |
| B4 | Existing π0.5 absolute policy and, where compatible, GR00T. Match sensors and tasks. | Establish the actual deployment hurdle for the new model. |

### Run the tiny overfit test
1. Pick 16 nonduplicated windows including motion and closure. Disable dropout, augmentation and random sample order. Fix the flow noise and time for an initial diagnostic. Compare every channel to ground truth.
2. Ask the regression model to cut its starting masked loss by at least 90% on this fixed set. Verify that a held-out sample has not entered it. Then restore stochastic flow times, augmentation and regularization separately.
3. Swap the image and instruction on paired ambiguous scenes. The correct target should change when the instruction changes. Measure the direction of motion and final object choice. Mere output differences can be noise.
4. Report failure stage, arm error in radians, hand error in calibrated range, fingertip position error in mm, closure timing and successful trials. Plot metrics both with and without idle frames.

> Stop rule • If a logged trajectory cannot be replayed or the tiny model cannot memorize clean windows, debug the data path. Extra pretraining is unlikely to resolve an indexing or control bug.

## D02 / Architecture | Build the multi-view policy
Create a new implementation with a shared image encoder, language backbone, auxiliary heads and a continuous action expert. Start with two views and a one-second action horizon. Add history separately. [1–3, 9–11]

| Boundary | Proposed tensor or operation |
|---|---|
| Input | RGB [B,V,3,256,256], view mask [B,V], state and mask [B,26], task IDs and attention mask |
| Visual tokens | Shared SigLIP 2 large patch-16 encoder, 16 × 16 patch grid. Remove any special tokens explicitly. |
| Projector | Group adjacent 2 × 2 patches, concatenate, normalize and map through an MLP to language width. Produce 64 tokens/view. |
| Context | Add view and time identifiers, robot ID, state embedding and instruction. With three views the current frame uses 192 visual tokens. |
| Backbone | Qwen3-1.7B-Base. Record each block's prefix K/V tensors. Keep language/grounding and FAST losses differentiable. |
| Flow expert | Fresh transformer. Start with 28 blocks of width 1,024, 16 attention heads and gated MLP width 3,840. Profile actual size. |
| Output | Velocity [B,30,26] at the chosen noise level. Integrate to normalized action targets and apply the matching decoder. |

### Make cross-attention explicit
For each expert block read the corresponding text-layer prefix keys and values through stop-gradient. Inspect the actual number of grouped-query heads, KV heads, rotary convention and head width from the pinned backbone. Project detached K/V into compatible expert dimensions or use explicit cross-attention. Do not blindly reshape by language hidden size.

### Keep the conditioning causal
The language model sees current observations, available history, state and task. Teacher-forced future action codes live after that prefix. The flow expert cannot read those codes. Reasoning tokens may condition the expert only when the same field is available at deployment. The value branch gets a separate neutral prefix without the quality target.

> Parameter budget • The open project's 2.5B is a reference point. Count actual trainable, frozen and serving parameters separately. Explicit projections, hand heads, video tokens and architecture changes alter both count and memory.

## D03 / Model math | Implement flow matching correctly
Train the action expert to turn a Gaussian sample into a normalized command sequence conditioned on the available observations. The convention below moves from noise at time zero to data at time one. Reversing the convention also requires reversing the target and sampler.

### Training step
```
x1 = normalize(encode(accepted_targets, anchor))     # [B,H,D]
x0 = randn_like(x1)
t  = uniform(0, 1, shape=[B,1,1])                   # first control
xt = (1 - t) * x0 + t * x1
u  = x1 - x0
v  = expert(xt, t, detached_prefix, action_mask)
L  = sum(valid * weight * (v-u)^2) / sum(valid * weight)
```
Use H = 30 and D = 26 initially. Trial a beta-distributed time schedule only after the uniform reference works. Broadcast time embeddings across the chunk and use adaptive normalization. Isolate invalid time steps in attention and loss. Reject empty batches. For unequal masks across ranks reduce the weighted numerator and denominator consistently.

### Sampling step
```
x = fixed_or_random_gaussian([B,H,D])
for i in range(N):
    x = x + expert(x, i/N, detached_prefix, mask) / N
targets = decode(denormalize(x), captured_anchor)
```
Start with N = 10 Euler steps, then compare 4, 6 and 10 on identical seeds. Reuse prefix features across steps. Evaluate latency and success together. The output is a proposal that still requires the local supervisor.

### Four tests to write before first training
1. A constant oracle field x1−x0 recovers x1 within numerical precision for one or many steps.
2. Perturb masked padding. Confirm valid action outputs and gradients are unchanged. Test with different episode lengths in the same batch.
3. Backpropagate flow loss alone. The expert must update and the vision/language backbone must receive no flow gradient. Check state and projector branches as well.
4. Hold the observation and noise fixed. Change every future FAST label and future video target. Action predictions must remain unchanged with dropout disabled.

> Check translation conventions. A repository using t = 1 for noise will appear to run under the wrong sampler but can drive a sample away from its target.

## D04 / Supervision | Train the backbone to understand motion
Insulating the flow branch prevents its loss from teaching the backbone directly. Supply action-grounded gradients through other objectives and confirm each path independently. [1–3, 10]

### Step 1 / Prepare action codes
Start with the public FAST tokenizer on one-second, normalized training chunks. Measure encode/decode error on held-out G1 clips by arm, hand and contact phase. Track token length percentiles, truncated chunks, finger timing error and fraction outside the quantile range. Fit a G1-specific tokenizer on train-only samples if reconstruction removes finger motion. Freeze and hash the codebook before training.

### Step 2 / Implement a minimum set of losses
| Term | Initial weight | Inputs, targets and gradients |
|---|---:|---|
| Flow MSE | 1.0 | Valid continuous velocity targets, expert only |
| FAST cross-entropy | 1.0 | Teacher-forced codes shifted one token, language and visual prefix, mask pad and prompt |
| Language cross-entropy | 0.2 | Grounding questions, captions, later task and motion annotations, answer tokens only |
| Vision action L1 | 0.1 | Small instruction-conditioned action head on visual features. Detach text to isolate the visual path. |
| Video velocity MSE | 0 then 0.1 | Future latents, expert only, averaged per valid latent |
| Value distribution loss | Separate optimizer initially | V and Q branch only using detached neutral features |

### Step 3 / Define the visual questions
Use calibrated projections and reviewed mask labels to ask which object is requested, which fingers touch it, whether it lifted, which bin is correct and whether it slipped. Generate distractor pairs with identical language and different positions. Include wrist and head views with explicit image IDs. Use depth and segmentation as training supervision without requiring them at inference.

### Step 4 / Check loss balance
Average each loss over its own valid elements before weighting. Log per-branch gradient norms and counts. Exclude missing labels instead of replacing them with negatives. Keep a fixed held-out visual set and action set at every checkpoint. Investigate regressions before increasing any coefficient.

> The weights above are a test configuration. PI does not specify a complete optimizer recipe. A lower total loss can hide deterioration in contact accuracy, grasp timing or language sensitivity.

## D05 / Training | Run a staged experimental program
These are bounded pilot budgets. Stop sooner on leakage, collapse, severe validation regression or repeated data. A training window is one anchor with its causal inputs and future targets. It is not an independent episode.

| Run | Initial budget and sampler | Decision to proceed |
|---|---|---|
| T0 • debug | 16 fixed windows, then 1,000 shuffled windows | Pass D01 and all gradients, masks and codec tests |
| T1 • connect | 400 projector-only updates then up to 1,600 with language unfrozen, image-text batch 64 | Held-out grounding improves, wrong-image control declines, captions remain usable |
| T2 • joint | 500-update profile, then up to 5k updates with global batch 128 if justified by data | Stable simulated transfer success above B2, correct prompt sensitivity, reliable resume |
| T3 • video | Restart from T1, replay the T2 manifest with video enabled | Improvement on real contact or transfer without unacceptable cost |
| T4 • memory | Matched runs with history, then reasoning added | Better occlusion recovery and sequence order |
| T5 • value | Train a neutral critic, calibrate, then test conditioning | Better held-out recovery with no increase in interventions |
| T6 • integrated | Joint run from T1 with supported losses and staged activation | Reproduce across seeds, evaluate on locked scenarios |

### First optimizer sweep
Use AdamW with β1 = 0.9, β2 = 0.95, weight decay 0.05 on eligible matrices and BF16 where validated. Start at 1e-4 for new layers, 1e-5 for language and 2e-6 for the vision encoder. Use 5% warm-up, cosine decay and independent gradient norm clipping at 1.0 for backbone and expert. Test half and double learning rates on short identical runs.

### Control data exposure
Start T2 with 70% real G1 action windows, 10% validated simulator windows and 20% image-text samples. Replace synthetic data with real examples until the twin passes C05. Log sample counts per source. A 5,000 × 128 budget draws 640,000 samples, including 448,000 real windows at this mix. Divide by eligible anchors and track unique episodes. Reduce updates on tiny pilots.

> Treat v1 stages as experiments. For an integrated π1-style run, enable the selected objectives during joint training and compare against an equal-exposure control. Sequential fine-tuning alone cannot establish causality.

## D06 / Video | Add future prediction without serving cost
The goal is a better grasping policy. Predicting plausible future frames is useful only if it improves physical outcomes. Start with the head view. Add wrist targets if the measured gain warrants the extra memory. [1, 3, 11]

### 1 / Generate targets
Use timestamps to select frames near t+1 s and t+2 s, with an explicit tolerance and target mask. Never cross episode, reset or intervention boundaries. Freeze a compatible Wan 2.1 VAE and document whether each image is encoded individually or as a causal clip. Verify decode shape, latent scaling and channel order by reconstructing 100 examples.

Store encoder revision, normalization, source frame IDs, view, time and crop transform in the cache key. Use a consistent spatial crop for inputs, masks, box labels and future targets. Disable random crop for the first controlled comparison. A two-second target may include motion beyond the one-second action horizon. Compare +1 alone before interpreting +2 gains.

### 2 / Use directional attention
| Query | Observation prefix | Noisy actions | Noisy future visual tokens |
|---|---|---|---|
| Prefix | Causal or valid image block | Block | Block |
| Action expert | Detached, allowed | Valid chunk | Block at every layer |
| Video tokens | Detached, allowed | Allowed | Valid video tokens only |

Use independent time draws for action and video. Under the D03 convention, bias the video time toward zero to increase noise, for example Beta(1,4). Project latent patches into expert width, tag view and relative time, and use a separate output head. Normalize the video loss by valid tokens. Test self-flow regularization only after this baseline.

### 3 / Verify and compare
With identical noise and observations, drop the entire video branch and compare action outputs numerically. Any unexplained change suggests a mask, position or normalization dependency. Run paired T2/T3 training from the same weights with identical examples, augmentations and update counts. Record incremental GPU-hours and latency.

> Promotion measure • Focus on secure lift, slip rate and successful transfer. A lower video loss with unchanged physical outcomes is a reason to defer the extra complexity.

## D07 / Memory | Teach recovery from observable evidence
Give the model a rolling visual context and a compact, correctable task record. Begin with visible state transitions. Short structured annotations make it easier to detect errors than long unconstrained narrative descriptions. [1–3]

### 1 / Add visual history
Retrieve current views plus five previous sets at one-second intervals. At episode start mask unavailable frames. Encode camera ID, time offset and missingness. Three views produce 6 × 3 × 64 = 1,152 visual tokens before any language. Compare full history against compressing older views to 16 tokens per camera. Retain high resolution for the current wrist images.

### 2 / Annotate task and motion separately
```
goal         move the plug into the blue bin
evidence     plug visible on table, hand empty after attempted lift
completed    approach
pending      secure grasp, lift, transfer, release
subtask      reacquire plug
motion       align open fingers around the plug body
confidence   uncertain
```
Use human-reviewed labels to seed an annotator. Withhold future frames from any generator describing the current scene. Future outcomes may label later events, never the currently observed state. Label uncertainty and occlusions. Check a stratified 100-example sample for unsupported contact or completion claims. Revise any class with systematic errors.

### 3 / Train the closed loop
Start by predicting structured fields with a masked language loss. Train the action expert with the latest available record. Mix clean labels, model-generated records and missing records. Compare 0%, 25% and 50% record dropout. Evaluate under the model's own memory, including scenarios with outdated facts and failed grasps. Reject impossible state transitions locally.

### 4 / Schedule deployment work independently
Try one task update every 1–2 s and one motion update every 250–500 ms, subject to measured latency. Use timestamps and episode/subgoal IDs. Older replies cannot overwrite newer state. Clear history on reset, intervention or task change. A missing planner result must not silently authorize a new action.

> Hold out two-step and three-step tasks such as transfer two different plugs in a specified order, then verify both bins. Report order errors, missed retries, spurious completion and actual end-to-end success.

## D08 / Value | Learn from failure without imitating it
PI reports joint distributional V and Q learning with continuous advantage conditioning. The following is an implementable approximation for your dataset. The exact PI reward, reference distribution and update schedule are not fully specified. [1]

### 1 / Collect defensible transitions
Start on approved simulation tasks. Save s, the action segment actually executed, elapsed duration, next state, success event, safety termination, manual correction and timeout. If only six ticks of a 30-step chunk ran, label the six executed ticks. A critic must never assign credit to an unexecuted suffix. Exclude interrupted segments unless their semantics are known.

### 2 / Fit and validate a critic
Use detached neutral context. Fit separate V(s) and Q(s,a) heads, initially with 32 return quantiles and quantile Huber loss. Use a fixed behavior reference from logged continuations. Set a simple initial reward of +1 on verified completion, 0 otherwise and discount by elapsed time. Handle a genuine terminal failure as zero return. Censor ambiguous manual resets. Treat a time limit as terminal only if it is part of the defined task.

```
Q target = reward + (1 - terminal) * gamma^elapsed * V_slow(next)
V target = Q_slow(state, observed_behavior_action)
A_hat    = mean(Q_slow(state, action)) - mean(V_slow(state))
```
For a pilot try gamma = 0.99 per second and a slow-target update fraction of 0.005. Validate return estimates by task, difficulty and controller version against held-out rollouts. Compare to an empirical success-rate baseline. Split folds by episode for out-of-fold advantage labels.

### 3 / Condition the policy
Estimate an empirical rank of A_hat within matched task and phase groups, using only training data. Require sufficient positive and negative samples per group. A conditional rank is a proxy for the paper's state-conditional advantage. Reserve q = 0 as an explicit unconditional token by randomly dropping quality labels. Keep q out of the critic input. Train on actually executed labels.

### 4 / Test for exploitation
Evaluate q = 0, 0.6 and 0.9 on the same development resets. Check success, completion time, interventions and distribution shift. If higher q creates abrupt motions, critic disagreement or worse recovery, disable conditioning. Only later test simultaneous critic and policy updates.

> Keep online learning off the physical robot during this phase. Sensor failures, unsafe trajectories and correction segments require separate handling regardless of their reward.

## D09 / Scale | Spend DGX time on a specific hypothesis
First reproduce the small branch. Then isolate model size, vision initialization and dataset breadth. A large allocation is useful when its measured throughput or increased model capacity changes a decision. [9, 12–14]

### Distributed training procedure
1. Measure one-rank training on real data. For a model fitting per device, try replicated data parallelism first. For model-state pressure use FSDP2 with sharding per transformer block and an outer root. Use activation checkpointing for long sequences. Profile cross-attention and detached K/V lifetimes.
2. Keep synchronized training within a fast group initially. Global batch = independent data replicas × per-replica microbatch × accumulation. With eight data replicas, microbatch 2 and eight accumulation passes, the global batch is 128. Tensor-parallel ranks sharing a sample are not independent replicas.
3. Shard training sample IDs without duplicates within the epoch unless deliberately resampling. Coordinate multi-task sources across ranks so optional module use and collective calls agree. Track wall time to target accuracy and scaling efficiency relative to one rank.
4. Checkpoint model, optimizer, scheduler, EMA, sampler position, per-rank RNG, world layout, precision, dataset hash, codebook and normalization every 500 updates initially. Save atomically. Terminate a short job and resume. Compare next batch IDs and loss with the uninterrupted control.
5. Use projected hours = updates × global batch ÷ measured aggregate samples/s ÷ 3,600. Multiply by allocated GPUs for GPU-hours. Include evaluation, saves and retries separately. Never extrapolate single-view throughput to full history.

### Three meanings of starting from scratch
| Track | Initialization and investment |
|---|---|
| Recommended Open-π1 rebuild | Pretrained text-only Qwen and SigLIP. Initialize projector, experts and task heads randomly. Rebuild loaders, training and serving. |
| Closer to PI | Retain text weights. Train a fresh vision transformer with caption, contrastive, action, grounding, depth, normal and mask objectives. Scale only after small frozen-probe tests. |
| All weights random | Separate foundation-model program. License a broad corpus, deduplicate, train tokenizer and causal LM, evaluate language first, then repeat visual alignment and joint training. |

> For the third track, pilot a 100–300M text model, measure tokens/s and validation curves, and forecast token budget before scaling. PI itself used a pretrained language model. Randomizing every weight is not required for a faithful Open-π1 rebuild.

## D10 / Data scale | Expand beyond the plug task
A stationary pickup policy proves the interface. To build a general humanoid model, train on distinct manipulation families, controllers and settings. Decide what each source can teach before concatenating data. Split by source lineage and retain permissions for every derivative.

### Build a task and embodiment matrix
| Source | Initial use | Exclude or mask |
|---|---|---|
| Your G1 and Inspire logs | Full action, state, wrist grounding and task supervision | Rejected actions and unknown hand measurements |
| Other G1 datasets [14] | Image-language, motion and wrist-pose prediction after alignment | Finger targets until actuation and semantics match |
| H1-2 and H2 recordings | Named embodiment token, separate state and action projection | Cross-robot joint labels without a verified adapter |
| Simulated demonstrations | Exact pose, contact, segmentation and verified successful action labels | Privileged simulator inputs at deployment |
| Human task videos | Object state, subtask order, future frames and grasp affordances | Robot motor targets without validated retargeting |
| General text and images | Maintain language, spatial reasoning, referring expressions and counting | Synthetic captions that expose the answer or future outcome |

### Sample an explicit curriculum
Begin with five families such as transfer, alignment, stacking, drawer operation and handover. Add clutter, occlusion, alternate fixtures, different operators, swapped bins and multi-step instructions. Build paired examples where only the target description differs. Weight rare contact windows deliberately and record the effective sampling distribution.

For a later mixed run, test 50% real target robot, 15% compatible other robots, 15% simulation, 10% human video and 10% general image-text. This is a sampling hypothesis. Log effective valid action, visual and language counts separately. Retain a real-G1-only control. Perform an optional target-robot finish and check for cross-robot forgetting.

### Design optional outputs
Give different hands distinct decoders and validity masks. For shared wrist supervision, convert end-effector transforms into one declared convention with pose timestamps and a consistent rotation representation. Match real time in seconds when resampling. A 5 Hz dataset does not provide 30 independent labels per second.

> Before scaling, require three plots by task and source. Track unique episodes consumed, validation success versus new real demonstrations, and intervention rate versus additional synthetic data.

## D11 / Implementation | Wire the first joint training loop
Keep the training code independent of the robot driver. The following is a blueprint for a new trainer. Each function needs a tested implementation. The offline kit supplies data checks and planning inputs only. [3, 7, 9, 10, 12]

### Build the modules in dependency order
| Module to implement | Contract | Unit test |
|---|---|---|
| episodes and windows | Index by episode, anchor, source, split and revision | Reject boundary crossing and wrong calibration |
| processor and collator | Return image, text, state, action tensors and masks | Training and serving prefixes match for the same log |
| vision and projector | Map views to language width with camera identifiers | Drop one view without reassigning the others |
| backbone | Return hidden states, prefix K/V, language and FAST logits | Shift targets once. Prevent future-code leakage. |
| generator | Map noisy actions, time and K/V to velocity | Oracle sampler, mask and stop-gradient tests |
| trainer and evaluator | Save resumable state and replay predictions by ID | Resume deterministic run and check metrics and IDs |

### Pseudocode for one logical update
```
zero_grad()
for microbatch in accumulated_batches:
    obs, y, masks, labels = processor(microbatch)
    prefix = pack(vision(obs.views), obs.state, obs.prompt)
    ctx, aux = backbone(prefix, shifted_targets=labels)
    kv = detach(prefix_only(ctx.kv, masks.prefix_end))
    x_t, t, u = flow_training_pair(y)
    velocity = generator(x_t, t, kv, masks)
    losses = masked_losses(velocity, u, aux, labels, masks)
    backward(weighted_global_mean(losses))
clip_each_parameter_group()
optimizer_step_and_update_ema()
```

### Handle the hard edges
Precompute valid denominators across accumulation and ranks. With DDP's gradient averaging, scale local summed losses by world size divided by the global valid count for that term. Do not divide by accumulation again if the denominator already includes it. Skip globally absent terms consistently across ranks. Prove equivalence to an unsharded full batch before adding FSDP.

> Reproduction check • For every term, print its trainable parameter groups and the observed gradient norms. Run an auxiliary-only batch and an action-only batch. A nonzero loss can still be attached to the wrong parameters.

## D12 / Research branch | Train vision or language from random weights
Launch this branch only if the team needs independent encoders, has sufficient licensed data, or wants to isolate how initialization affects robotics. The steps here make the resource decision explicit. Keep the pretrained branch running as a control.

### Option A / Fresh vision with pretrained text
1. Establish a common patch-16 interface and begin with a small random ViT at the same resolution as the pretrained control. Use an explicit pooling rule and record positional interpolation. Initially freeze the language network to test projection quality.
2. Prepare synchronized robot clips and image-text sources. Pair visual features with captions or matching text embeddings. Add an action L1 probe and a contrastive loss pairing an observation with its correct motion segment. Avoid treating alternate valid grasps as negatives.
3. Add boxes, keypoints, segmentation, normals and depth using reliable targets. Mask invalid depth and unannotated pixels. Update the vision encoder directly through these losses. Include robot action supervision from the first joint run.
4. Freeze each candidate encoder at equal sample milestones. Fit identical lightweight probes on wrist state, affordances, depth error and held-out action error. Then compare full closed-loop transfer. Increase width and resolution only for failures supported by these probes.

### Option B / Full language pretraining as well
| Stage | Deliverable and review |
|---|---|
| Corpus | Licensed text and code manifest, exact/near-duplicate removal, held-out document and evaluation exclusions, removal of secrets and identifying data |
| Tokenizer | Train on a representative subset. Reserve explicit robot markup, test round trips and measure tokens per instruction. Keep FAST as a separate alphabet. |
| Pilot | Random causal decoder, 100–300M parameters. Sweep data size and learning rate, report validation loss, instruction parsing and tokens per second. |
| Scale | Forecast hours from required tokens divided by measured full-model cluster throughput. Include failures, evaluation and repeats. Reprofile for each model size. |
| Integration | Compare text-only evaluation and grounding after alignment. Then train the same action and multimodal curriculum as the pretrained control. |

> A one-billion-token entry in the calculator is an arithmetic example. It does not establish an adequate corpus for a 1.7B or 8B language model. This track requires a separate schedule and budget.

## E01 / Serving | Close the loop without stale commands
Separate capture, policy inference, planning, approval and actuation. Replay the full asynchronous pipeline offline before enabling any physical output. LeRobot's real-time chunking is a useful reference. A custom expert needs its own integration and timing tests. [15]

### 1 / Establish a timing budget
At 30 Hz a 30-tick horizon spans 1 s. Try requesting a new chunk every six ticks, or 200 ms. For comparison your existing 50-tick baseline spans 1.67 s. The controller still runs at its independently validated rate. Record capture, transfer, queue, encode, prefix, flow sampling, network return, local checks and first application.

| Illustrative p99 budget | Milliseconds | Instrument |
|---|---:|---|
| Capture through aligned request | 35 | Sensor and host timestamps |
| Transport and queues both ways | 20 | Sequence IDs and clock offsets |
| Vision, prompt and flow sampling | 90 | Device events plus host timing |
| Local checks and dispatch | 15 | Supervisor log |
| Total allocation / reserve | 160 / 40 | Measure true end-to-end p99 separately |

### 2 / Align predictions by intended execution time
Attach robot ID, episode ID, model and mapping hashes, observation time, chunk anchor, first target time, tick duration and valid-until timestamp. Drop elapsed targets. At 120 ms, the first three 30 Hz target times have passed, so the next eligible target is tick four. Apply any dispatch margin before selection. Reject expired or discontinuous chunks.

### 3 / Compare chunk replacement strategies
Test fresh replanning, valid overlap blending in absolute coordinates and prefix-aware flow sampling. Condition only on actual committed future commands. Never mix different anchors, episodes, hands or subgoals without conversion. Do not average discrete grasp phases across a release boundary. Keep one authoritative queue and clear it on takeover.

### 4 / Run fault injection
Replay dropped packets, late chunks, repeated sequence IDs, reordered images, GPU stalls and an unavailable planner. Verify no invalid proposal reaches the controller. Count buffer starvation, target jumps and p50/p95/p99 observation age. Missing deadlines should trigger the locally validated fallback.

> These figures allocate engineering time. Only a site-specific risk assessment and measured control behavior can establish a permissible age or stop response for a particular humanoid.

## E02 / Evaluation | Decide whether the rebuild is better
Freeze task conditions before selecting a checkpoint. Use paired object layouts and reset seeds, randomize policy order and report all assigned trials including timeouts, interventions and failures. A separate evaluator should verify outcomes from synchronized video.

### A proposed evaluation ladder
| Stage | Trial design | Advance only when |
|---|---|---|
| Offline | Fixed validation episodes, channel tests and deterministic replays | No leakage, mapping or mask errors. Better contact-phase metrics than the naive controls. |
| Simulator | 200 paired development resets per candidate, balanced across four conditions | Example target ≥80% familiar success and ≥60% shifted success. Zero invalid proposals executed. |
| Shadow | Replay and then observe 100 approved teleoperated trials with outputs disconnected | Every injected fault rejected, latency within approved budget and intervention logic verified. |
| Supervised pilot | 10 individually reviewed easy trials, then 30 varied development trials if cleared | No unexplained contacts, balance events or missed stops. Inspect every failure before expansion. |
| Locked comparison | Start with 100 paired scenarios per finalist and baseline if practical | Predeclare primary metric, meaningful gain and confidence rule. Expand only under a predefined sampling plan. |

### Definitions that prevent optimistic reporting
- **Primary success** requires correct object, secure lift, transfer, release, two-second stable placement in the requested bin and no intervention within the preregistered timeout. Use a fixed timeout derived from development teleoperation.
- **Secondary metrics** include target choice, grasp conditional on correct reach, retention conditional on lift, order, recovery given an eligible failure, completion time, successful episodes per staffed hour and near misses.
- **Generalization** uses separate strata for familiar scenes, new objects, new layout/lighting and language contrasts. Split the pair count among strata and report denominators. Report trained-seed variation separately from scenario uncertainty.
- **Uncertainty** uses Wilson intervals for single rates and paired bootstrap over independent scenario groups for differences. With 80/100 successes the 95% Wilson interval is roughly 71–87%. A few points of improvement can remain inconclusive.

> Example decision • Require ≥5 percentage points of paired gain and a lower 95% bound above zero, with no regression on prespecified constraints. Power the final study from development discordance. A 100-pair study may be underpowered.

## E03 / Expansion | Progress to bimanual and mobile work
Advance one capability at a time so a regression can be attributed to a change. Keep a permanent stationary manipulation benchmark. Treat each change in support, payload, hand type or robot as a new commissioning case.

### A staged humanoid curriculum
| Stage | Next task | Additional validation |
|---|---|---|
| M0 | Single-hand pickup and placement from a stable stance | Reach, grip, retention, correct release and controllable retreat |
| M1 | Either-hand choice from mirrored layouts | Both hands individually calibrated. Test handedness and occlusion. |
| M2 | One hand steadies a tray as the other places an object | Inter-hand clearance, role consistency and collision checks |
| M3 | Soft-object handover and two-stage sorting | Sustained support during handover, no early release, recovery after missed transfer |
| M4 | Move to a prevalidated station, settle, then manipulate | Independent navigation and stance acceptance, observation refresh and explicit ownership |
| M5 | Coordinated whole-body manipulation in simulation | Full-body feasibility, balance margins, contact limits, safe fall handling and a new review before hardware |

### Separate action spaces
Keep the first policy at 26 dimensions. For M4 expose approved requests such as a station ID and a cancel event. The locomotion controller owns foot placement, balance and base actuation. Require a settled, fresh observation before issuing a reach. Flush the manipulation queue when motion mode changes.

For a later mobile dataset, record synchronized base pose, twist, torso, foot contact, support state, controller mode, command acceptance and actual body motion. Do not append arbitrary velocity dimensions to a stationary dataset without labels. Train a high-level skill selector before attempting simultaneous whole-body control.

### Transfer to H1-2 or H2
Build a separate adapter and calibration package per platform. Compare joint-space targets with wrist poses relative to a named torso frame plus hand controls. Specify rotation convention, handedness and IK branch continuity. Validate reachability and singularities. Keep an unseen-robot test untouched if making a zero-shot claim.

> Official π1's cross-embodiment experiments used relative end-effector outputs on specific tasks. They do not establish transfer to G1 with Inspire hands. Report zero-shot, few-shot and full fine-tuning results separately. [1, §5.3]

## F01 / Program | Assign owners and release decisions
Use these 24 weeks as a planning envelope for the first research cycle with parallel workstreams. They assume an operational teleoperation cell, dedicated operators and several engineers. It is entirely reasonable to finish with a stationary policy and an unresolved experiment. Dependencies take priority over dates.

| Weeks | Primary owners | Work and review decision |
|---|---|---|
| 1–2 | Controls, data, ML platform | Complete A03. Approve capture and control boundaries. Establish replay and baseline costs. |
| 3–4 | Simulation, hand engineer, operators | Validate Inspire twin, collect first 100 usable episodes, audit failures and authorize the next tranche. |
| 5–6 | Data, learning, evaluation | Collect new strata, train B2/B3, freeze matched baseline protocols and establish prompt controls. |
| 7–9 | Learning, infrastructure | Run T1/T2. Review per-source exposure, language and closed-loop success before allocating more GPUs. |
| 10–12 | Learning, perception, controls | Matched video runs, corrected wrist geometry, shadow replay and first cleared pilot if eligible. |
| 13–15 | Annotation, learning, operators | Add history and task records, collect regrasp examples. Score order and memory errors. |
| 16–18 | RL, simulation, evaluation | Validate logged transitions and critic calibration. Drop unreliable quality conditioning. |
| 19–21 | Learning, infrastructure | Integrated joint run, repeat best variants across seeds. Authorize 8B only with a measured case. |
| 22–24 | Independent evaluation, controls | Conduct locked evaluation if ready, package reproducible release, decide on bimanual expansion. |

### Weekly review packet
Show the task funnel, 10 representative failures, action and timing distributions, per-source sample counts, training and inference costs, version changes and next experiment. Publish one decision with an owner and a date. Preserve negative results and unresolved safety findings.

### Resource priorities
Reserve roles for a technical lead, model and distributed-training engineers, robotics controls, simulation, data/teleoperation and independent evaluation. Roles may overlap. Keep separate responsibility for authorizing physical testing. Run collection while training only when inference and safety-critical services remain isolated.

> Protect the locked set. If the team changes the model after reviewing its results, label that set as development data and commission a new final comparison.

## F02 / Diagnostics | Find the earliest point of failure
Use the first failed transition to select the next test. Aggregate action MSE can fall while exact grasping gets worse. Inspect accepted commands, measurements, synchronized video and intervention traces together.

| Failure observed | Run this diagnostic first | Change only if confirmed |
|---|---|---|
| Constant wrist offset | Overlay FK and tagged target in all views, static and moving | Repair extrinsics for static bias or align clocks for speed-dependent bias |
| Correct reach, empty hand | Align first contact, finger closure, current and actual fingertip position | Correct hand mapping, collect contact-focused examples and audit occlusion |
| Plug slips during lift | Compare observed hold against commanded hold and simulated contact | Repair actuation/calibration or twin friction before retraining |
| Same object for every prompt | Counterbalance two targets in the same scene and swap language | Rebalance examples and add grounded contrastive labels |
| Offline fit, failed rollout | Compare teacher-forced and closed-loop states after the first two chunks | Collect corrective states and recheck queue lag |
| Good simulator, poor hardware | Replay identical starts with the real delays and camera model | Reduce unvalidated synthetic weight and fix the earliest divergence |
| Oscillation at chunk boundary | Record old/new anchor, first valid tick, committed prefix and replacement | Decode to common units, fix stale slicing and test shorter replans |
| Video lowers loss only | Keep seed and exposure fixed. Remove video tokens at inference. | Check mask leakage, compare +1 s horizon and restrict useful views |
| More confident wrong plans | Compare event evidence with generated task state | Reset stale memory and train on corrected prefixes |
| High quality token hurts | Plot rank versus actual held-out outcome by task | Disable conditioning and recalibrate the critic |
| DGX scales poorly | Compare real and synthetic batches, per-rank data wait and collective time | Pre-shard locally, bucket lengths or reduce cross-host synchronization |

### Required release bundle
Combine model weights, model card, pinned environment, dataset hashes, camera calibration, robot mapping, inference processor, tokenizer, normalization, evaluation ledger and rollback target. Sign off on the exact combination and test cold start and rollback in the disconnected harness.

> A failed run is informative only if another engineer can replay the same inputs with the same controller and identify the first divergence.

## F03 / Companion | Use the offline starter kit
The ZIP contains an editable copy of this guide, experimental configuration, example records and CPU-only checks. Unpack into a new directory and run from the folder containing README.md with Python 3.10 or newer. No GPU, robot, package installation or network is needed.

```
python3 -m unittest discover -s tests -v
python3 tools/check.py configs/pilot.json examples/episodes.jsonl
python3 tools/estimate.py configs/capacity.json
python3 tools/compare.py examples/trials.jsonl
```

### Replace the example data in this order
1. Copy the pilot config. Inspect logical names and replace the mapping template with independently verified source names, units and calibration identifiers. The offline checker operates on canonical values. It does not convert raw motor units.
2. Create one JSON line per episode with the fields in README.md. Export three real development episodes from your recorder. Keep measured times and label masks. Run the checker before sharding and fix the first error at the source.
3. Replace the illustrative capacity variables with observed hardware throughput, real bitrate, recorded station cycle and eligible window counts. Revisit the budget after adding another view or history.
4. Add one row per scenario and policy to a new trial ledger. A pair requires exactly one baseline and one candidate, with the same scenario group. Use the tool to inspect paired results. Never treat the demonstration ledger as hardware evidence.

### Reference map, part 1
[1] Physical Intelligence, π1 technical report, December 2026. Use the supplied paper, especially §§3.1–3.5, 5.3 and 5.5, and Figures 3, 4, 13, 16 and 17. [Official blog](https://www.pi.website/blog/pi1) • [Technical report](https://www.pi.website/download/pi1.pdf)

[2] Open-π1, unofficial project. [Project overview](https://taruntomar122.github.io/open-pi/index.html) • [Progress tracker](https://taruntomar122.github.io/open-pi/progress.html) • [Live training run](https://taruntomar122.github.io/open-pi/run.html)

[3] Open-π1 source and training plans. [Repository](https://github.com/TarunTomar122/open-pi) • [Design decisions and plan](https://github.com/TarunTomar122/open-pi/blob/main/PLAN.md) • [Stage 2 code](https://github.com/TarunTomar122/open-pi/tree/main/stages/02-base-vla) • [Training checkpoints](https://huggingface.co/tarat122/open-pi-runs)

> The kit is a starting point for engineering validation. It does not include a pretrained policy, a full trainer, a robot driver or permission to actuate a robot.

## F04 / References | Pin the sources you actually use
These links identify the public implementation references behind the plan. Documentation and repository branches change. Store the resolved Git commit, model revision, license snapshot and container digest in the run manifest. Access date for this review is 22 December 2026.

### Hardware, capture and simulation
[4] Unitree • [XR teleoperation and supported hands](https://github.com/unitreerobotics/xr_teleoperate) • [SDK2](https://github.com/unitreerobotics/unitree_sdk2) • [Unitree LeRobot integration](https://github.com/unitreerobotics/unitree_lerobot). Confirm the exact hand model, firmware and camera protocol on each robot.

[5] Unitree • [Isaac Lab integration](https://github.com/unitreerobotics/unitree_sim_isaaclab). Check the end-effector support table, simulator dependency matrix and DDS topic warning at the selected commit.

[6] [Unitree G1 safety information](https://www.unitree.com/g1/) • [OSHA technical manual on robotic systems](https://www.osha.gov/otm/section-4-safety-hazards/chapter-4). General background only. Obtain site-specific review and the installed system's manuals.

[7] Hugging Face • [LeRobotDataset v3](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3). Validate loader, metadata, video decoding and timestamp behavior in your pinned release.

[8] NVIDIA • [Isaac Lab Mimic](https://isaac-sim.github.io/IsaacLab/main/source/features/imitation-learning/teleop_imitation.html) • [Replicator](https://docs.isaacsim.omniverse.nvidia.com/latest/replicator_tutorials/index.html). Validate tasks and geometry before treating generated trajectories as labels.

### Models and runtime
[9] Model cards • [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) • [Qwen3-8B-Base](https://huggingface.co/Qwen/Qwen3-8B-Base) • [SigLIP 2 large patch-16](https://huggingface.co/google/siglip2-large-patch16-256). Use model configs as the source of truth for dimensions.

[10] Physical Intelligence • [FAST action tokenizer](https://huggingface.co/physical-intelligence/fast) • [Official openpi repository](https://github.com/Physical-Intelligence/openpi). The official repository and the independent project in [3] are distinct.

[11] [Wan 2.1](https://github.com/Wan-Video/Wan2.1) • Verify the particular frozen VAE checkpoint, latent dimensions and license before caching.

[12] PyTorch • [FSDP2](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html) • [Distributed checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html) • [torchrun](https://docs.pytorch.org/docs/stable/elastic/run.html).

[13] NVIDIA • [System management interface](https://docs.nvidia.com/deploy/nvidia-smi/index.html) • [NCCL tests](https://github.com/NVIDIA/nccl-tests).

[14] Optional additional data • [NVIDIA G1 teleoperation dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-Teleop-G1). Verify schema, rights, hand type and coordinate compatibility before any mixing.

[15] Hugging Face • [LeRobot real-time chunking](https://huggingface.co/docs/lerobot/en/rtc). Use the algorithms as references and revalidate for custom action semantics.
