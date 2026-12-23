# Building a small π1 for Maven, from scratch

You write each piece, a test proves it works, and an experiment shows why it exists. A lesson is done when **you wrote
the code and can explain every line**.

**You are here:** lesson 2, [lesson02/README.md](lesson02/README.md). Lesson 1 is in [lesson01/README.md](lesson01/README.md).

## The model on one page

    cameras ─► vision encoder ──► projector ─┐
    "put the block in the bin" ──────────────┼──► language model ──► coarse action tokens, reasoning text
    joint angles ────────────────────────────┘         │
                                                       │ keys and values, READ ONLY (knowledge insulation)
                                                       ▼
                               noise ──────────► action expert ──► 16 steps × 16 joints
                                                 (10 flow steps)

    training only:  the action expert also predicts future video  (teaches how the world reacts)
                    a value expert scores each action             (teaches good from bad)

## What you need to understand

**Before you begin.** Only these five; lessons 1 and 2 teach the last three.

| Concept | You have it when you can say |
|---|---|
| PyTorch training loop | what `backward`, `step` and `detach` each do |
| State, action, action chunk | why we predict many future steps at once, and what "predict 16, execute 8" means |
| Flow matching | why averaging demonstrations fails, and what the network outputs at each noise level |
| Attention, and masks | what a query, key and value are, and what goes wrong if actions can see the answer |
| Normalisation and splits | why statistics come from training data only, and why we split by episode, not by frame |

**When you reach them.** Don't study these ahead of time.

| Concept | In one sentence | Lesson |
|---|---|---|
| Contact simulation, control loops | the policy sets targets; motors, friction and gravity decide what happens | 3 |
| Time alignment | pairing frame *t* with the action that came after it, not before | 4 |
| Vision encoder, projector | turning patches of an image into tokens the language model can read | 6 |
| Grounding | answering "where is the block?" with coordinates, so language is tied to pixels | 6 |
| KV cache, cross-reading | how the action expert reads the language model's thoughts, layer by layer | 7 |
| Knowledge insulation | blocking the action loss so it cannot damage the language model | 7 |
| FAST tokens (DCT + BPE) | compressing motion into "words" so the language model still learns about actions | 8 |
| Video latents, one-way masks | predicting the future in training, at no cost when the robot runs | 9 |
| Memory and reasoning | writing the plan down before moving | 10 |
| Value, Q, advantage | scoring actions, then asking for good ones | 11 |
| Paired tests, confidence intervals | telling a real improvement from luck | 5, 12 |

## The build

| # | You build | Done when | open-pi's version |
|---|---|---|---|
| 0 | `robot.py`: Maven as 16 numbers | written; read it and run it | none (theirs is 7-D, one arm) |
| 1 | Flow matching on Maven's two arms | your four functions pass, and you can answer the questions | stage 1 toy |
| **2** | **A transformer action head: attention, masks, time input** | **it beats lesson 1's MLP; a mask-leak test passes** | stage 1 policy |
| 3 | A MuJoCo scene: physics, head and wrist cameras, linked fingers, a scripted expert | the expert solves at least 90% of layouts | SimplerEnv |
| 4 | Data: recording, alignment, chunks, statistics, splits, loader | replaying recorded actions repeats the success | stage 0 |
| 5 | A tiny policy (about 40M parameters) from pixels to actions | beats "always the average action" and solves a simple task in simulation | stage 1 policy |
| 6 | Teach a text-only language model to see | answers collapse when the images are shuffled | stage 2a |
| 7 | The action expert, reading the language model under insulation | flow loss gives exactly zero gradient outside the expert | stage 2b |
| 8 | FAST tokens written by hand, then joint training | success beats lesson 5, tested on the same layouts | stage 2b |
| 9 | Future-video prediction | actions are unchanged when video is removed | stage 3 |
| 10 | Memory and reasoning, labelled from simulator state | swapping the written subtask changes the motion | stage 4 (planned) |
| 11 | Value expert and advantage conditioning | separates held-out successes from failures | stage 5 (planned) |
| 12 | The honest scorecard | each piece switched off in turn, with intervals | stage 6 (planned) |
| 13 | The real Maven: calibration, real demonstrations, shadow mode, supervised trials | your safety review passes first; then the same scorecard on hardware | none (simulator only) |

## What Maven changes

Checked by loading `maven/maven_dex1.urdf` in MuJoCo:

- **16 action numbers:** 7 joints per arm and 1 per gripper. Legs, waist and head stay still at first.
- **The older `Guide.md` does not match this robot.** It assumes a G1 with two six-channel Inspire hands (26 numbers).
  Its process advice still holds; its channel map, configs and hand sections do not.
- **Wrists bend very little:** pitch ±0.47 rad (27°), yaw ±1.03 rad (59°). Many top-down grasps will be impossible, so
  the tasks must suit side and angled grasps.
- **Grippers open to about 95 mm but close only to about 6 mm**, going by the finger meshes. Use objects 15 to 80 mm wide.
- **Each finger is a separate joint,** with nothing linking the pair. The simulator needs an equality constraint.
- **Cameras differ from the URDF.** The real robot has a RealSense D436 on the head and a D405 on the wrist. The URDF
  has only a head camera, named `d435i` and tilted 35° down, and no wrist camera. This matters because the D436 colour
  camera sees about 87° × 58° and the D435i only 69° × 42°, so a simulator built from the URDF's camera name would show
  the model a much narrower picture than the robot sees. The D405 also sees about 87° × 58° and works best from 7 to 50 cm.
  Published figures vary a little, so lesson 3 should use the intrinsics read from your own cameras.
- **The URDF does not load in MuJoCo as it is:** `torso_link.STL` (231,991 faces) and `lidar_link.STL` (205,097) exceed
  the 200,000-face limit. Lesson 3 simplifies them. `robot.py` drops all meshes, so it is not affected.

## Size and hardware

| Where | Used for |
|---|---|
| Laptop (RTX 5080, 16 GB) | lessons 1 to 5, and every test on tiny versions of the big model |
| RTX PRO 6000 workstation (96 GB) | training from lesson 6 on |
| DGX | only if a measured result says more compute would help |

With 96 GB we can build open-pi v1's full size, so their memory, speed and loss figures are useful checks. (Success
rates won't compare: the robot and tasks differ.)

| Part | Size |
|---|---|
| Language model | Qwen3-1.7B-Base, 1.72B |
| Vision encoder | SigLIP 2 large, 0.30B, shared by all cameras (64 tokens per picture) |
| Action expert | 0.44B |
| **Total** | **about 2.5B** |

- **Memory:** open-pi's pilot trained this size in 43.5 GB with 32 examples at a time and one camera. Two or three
  cameras need more. It should fit in 96 GB, but lesson 7 measures it before we rely on it.
- **Time:** open-pi's 5,000-step run took about 17 hours from start to finish, with one camera. Treat that as a rough guide.
- **Fallback for the laptop:** Qwen3-0.6B-Base has the same 28 layers and attention shape, so the same code should
  run with only a config change.

## What to expect

open-pi is a good map, but it is not a finished recipe. As of 22 and 23 December 2026:

- its 37.6M-parameter tiny policy solved 2 of 96 simulator episodes;
- its 2.5B base model scored 8% on the four standard tasks after 5,000 steps, and training continues;
- video prediction is still training; reasoning and the value expert are designed but not trained.

We should have an easier time early on: one simulator for both training and testing, and as many demonstrations as we
like. It also means a high score here says nothing yet about the real robot. To keep that door open, the simulator uses
the real robot's camera views, 16-number order, control rate and gripper convention from lesson 3 on, so real recordings
can go through the same loader unchanged.

Sources: [open-pi site](https://taruntomar122.github.io/open-pi/index.html),
[repository](https://github.com/TarunTomar122/open-pi) at commit `7b06223`,
[π0](https://arxiv.org/abs/2410.24164), [knowledge insulation](https://arxiv.org/abs/2505.23705),
[FAST](https://arxiv.org/abs/2501.09747),
[RealSense D405](https://realsenseai.com/products/stereo-depth-camera-d405/),
[D435i](https://realsenseai.com/products/depth-camera-d435i/),
[D436](https://www.generationrobots.com/en/404465-realsense-d436-depth-camera.html). The [π1 report](https://www.pi.website/download/pi1.pdf) could not be
downloaded automatically, so every statement about π1 here comes from open-pi's notes on it.
