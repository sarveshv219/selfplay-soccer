# Joga on G1 in mjlab — implementation plan (sim-only)

Source of truth: the Joga paper (appendix Tables I–V), read 2026-10-26. The task prompt is a
summary of it; where the two differ, the difference is listed under §7.

Status: **M0 and M1 done 2026-10-27 (notes/M0.md, notes/M1.md). Plan approved 2026-10-26 (v3); v4 2026-10-27 makes the actor's ball obs privileged and orcs-style (D5) and drops the actuated
neck (D6).**
Decisions are recorded in §6. The project layout follows
orcs (`/mnt/ssd500/gyms2/orcs`). `joga` is installed editable in `./.venv`. M2 env built and checked; the M2 short run (2026-10-31) FAILS: the policy stands behind a ball at rest (notes/M2.md). Resuming to 5k iterations did not help (plateau). 2026-11-01: a command speed/direction curriculum was added (A15, user's choice over shaping rewards or a warm start). The fresh 5k run with it also FAILS: the ball stays at rest. A paper re-read found Table II has no locomotion reward and the paper's budget is ≥7.1e9 env-steps (ours 4.9e8 per run), so the curriculum was removed (back to Table IV only). 2026-11-02/03: the paper-scale run (CARC, 16,384 envs, 30k iterations) **passes**. The ball starts moving at ~3k iterations (1.2e9 env-steps), and model_29999 dribbles at 88% of command speed with <1% falls under DR (notes/M2.md). Next: M3 eval (`joga-eval-dribble`). 2026-11-03: user chose shoot before M3 eval, toward 1v1 self-play; the dribble bank is collected and `Joga-Shoot-Dsc` (shoot pretraining + DSC in one run) is built and checked (notes/M4.md), ready for CARC. 2026-11-11: the CARC run (20k iterations) passes. In `joga-eval-strike`, model_19999 strikes in ≥ 99.5% of first episodes from both standing and bank starts, with median heading error ≤ 1.2° and median speed ratio 1.00 at 6–12 m/s (notes/M4.md §6). Next: self-play design (MS). 2026-12-08: MS option A (frozen opponent) chosen; §4 MS. 2026-12-11: `Joga-Match` built and checked (MS-a pass, MS-b measured, notes/MS.md); ready for the MS-c CARC run. 2026-12-13: MS-c v1 fails (blocking); rules v2 built (restarts inside the episode, varied rule-bot attack), ready for the v2 run. 2026-12-14: MS-c v2 fails (stands and blocks after the teacher anneals); v3 raises goal to 20 and fall to 5, ready to run.

---

## 0. What I inspected (no APIs are guessed)

Everything below was read from the installed stack in `./.venv` (re-checked 2026-10-26; the first
draft read `../mjkick/.venv`, which no longer exists):
**mjlab 1.6.0 (latest on PyPI), mujoco 3.11.0, mujoco-warp 3.11.0, warp-lang 1.14.0,
torch 2.11.0+cu128, rsl-rl-lib 5.4.2, Python 3.11.** GPU here: **RTX 3070 Ti, 8 GB** (see risk R1).

| Need | What mjlab 1.6.0 provides | Consequence for us |
|---|---|---|
| G1 robot | `asset_zoo/robots/unitree_g1`: **29 actuated DoF**, 7 sole capsules per foot (`{left,right}_foot[1-7]_collision`, priority 1, μ=0.6), `BuiltinPositionActuatorCfg` groups (5020 / 7520-14 / 7520-22 / 4010 / waist / ankle) with `ElectricActuator(effort_limit, velocity_limit)` | Use as-is. Joint stall torque τ̄ and no-load speed q̇̄ come from these `ElectricActuator` constants (logged in ASSUMPTIONS) |
| Camera | G1 MJCF has **no head camera**. Only a `head_collision` sphere on `torso_link` at z=0.43. mjlab's `CameraSensorCfg` adds one with `parent.add_camera(...)` (`sensor/camera_sensor.py:edit_spec`). **But any camera sensor in the scene makes `sim.sense()` render every env step** (`manager_based_rl_env.py:377`, `sensor_context.py`) | Add the camera with the same `add_camera` call inside our G1 `spec_fn`, **with no sensor**. Perception reads its pose from `sim.data.cam_xpos/cam_xmat` at zero render cost. A sensor that wraps the existing camera (`CameraSensorCfg(camera_name=...)`) is added only in `joga-camera-view`, for eyeballing (§3). **Deferred to MP by D5** |
| Velocity task | `tasks/velocity/velocity_env_cfg.py` + `config/g1/env_cfgs.py`. Joga's regularizer weights match it exactly (upright 1.0, foot clearance −2, swing height −0.25, slip −0.1, action rate −0.1, torso ang vel −0.05, ang momentum −0.02, soft landing −1e-5, self collision −1 at 10 N, joint limits −1), and so do its pushes, CoM, and encoder-bias DR | Reuse these mdp functions and the G1 wiring (sensors, sites, pose-std tables). Do not copy them |
| PPO config | `config/g1/rl_cfg.py` is **identical to Joga Table I** ([512,256,128] ELU, obs norm, std 1.0, 24 steps, 5×4, lr 1e-3 adaptive, ent 0.01, γ .99, λ .95, clip .2, vf 1.0 clipped, grad 1.0) | Reuse; only `num_envs` and `experiment_name` change |
| Action application | `ManagerBasedRlEnv.step` calls `action_manager.apply_action()` **once per physics substep** (×4) | Torque-speed target clipping runs per 5 ms substep on the current q, q̇, as the paper's equation needs |
| Actuator delay | `ActuatorCfg.delay_min_lag/max_lag` (in physics steps) | Not needed now: it was only for the neck, which is dropped (D6) |
| Contact-param DR | `dr._randomize_model_field` is generic. `pair_solref/solimp/friction` and `geom_solref/solimp/friction` are **per-world batched** in mujoco-warp | Ball, foot–ball and foot–ground DR become thin wrappers over the existing engine |
| Obs history | `ObservationGroupCfg.history_length` (per group or per term) | 3-step actor history with no custom code |
| Curricula | `CurriculumTermCfg` and `env.common_step_counter` (env steps, so iteration = steps / 24) | Stage tables are written in iterations and converted once |
| Task registry | `register_mjlab_task(...)`. `import mjlab` loads every `mjlab.tasks` entry point (`mjlab/__init__.py:_import_registered_packages`). *(The first draft said 1.6.0 had no entry-point discovery. That was wrong.)* | Like orcs: `[project.entry-points."mjlab.tasks"] joga = "joga.registration"`. mjlab's stock `train` / `play` / `list-envs` see our tasks, so no train/play wrappers are needed |
| Reused rewards | `feet_clearance` / `feet_swing_height` / `feet_slip` / `soft_landing` read `command[:, :2]` as linear and `command[:, 2]` as angular | Our ball-velocity command exposes a **3-vector (vx_w, vy_w, 0)** so these functions work unchanged. The obs term slices `[:2]` |

References used for patterns only: **orcs** (`/mnt/ssd500/gyms2/orcs`, an mjlab project: LoRA-adapted
SONIC tracker) for project design, i.e. layer contract, registration, agent placement, CLI
packaging and play overrides (§2). **vibe** (`/mnt/ssd500/gyms2/vibe-distill`) for the G1 head-camera
mount and the pitch→quaternion convention (§3). **mjkick** for the uv/pyproject pins. I'm not reusing mjkick's
training code, since you said it fails. Nothing from orcs is a dependency. Its frozen-base/LoRA
machinery (mocke, the rsl_rl fork, SONIC checkpoints) doesn't apply here, because Joga trains from
scratch.

---

## 1. Environment setup (Milestone 0)

- **Done (2026-10-26):** `pyproject.toml` pins `mjlab==1.6.0`, `mujoco==3.11.0`, `mujoco-warp==3.11.0`,
  `warp-lang==1.14.0`, `torch>=2.7` (cu128 index), `rsl-rl-lib==5.4.2` from PyPI, and
  `wandb<0.29`. The wandb cap comes from orcs: wandb 0.29 breaks rsl_rl's logger. Python 3.11. The venv
  was created with `uv venv --python 3.11 && uv sync --no-install-project --extra dev`. Verified:
  everything imports, torch sees the 3070 Ti, and the stock G1 tasks are listed.
- After your OK: create the package skeleton, then run `uv sync --extra dev`, which installs `joga`
  editable along with the entry point.
- `git init` (approved, D3). Commits only when you ask.

**Check:** `uv run list-envs` shows the `Joga-*` ids. The contract tests in `tests/` pass on CPU
(§2). `uv run joga-smoke` builds each registered env at 16 envs and steps 100 random actions with
no NaN.

---

## 2. Package layout (orcs conventions)

Extend mjlab, **don't fork it**: our own env-cfg factories compose mjlab's mdp functions and
G1 constants. mjlab stays an unmodified PyPI dependency. *(This is the structural decision rule 5 asks
about. Approved, D1.)*

```
joga/
  pyproject.toml  .python-version  PLAN.md  ASSUMPTIONS.md  README.md  CLAUDE.md (index only)
  notes/M<k>.md                 # per-milestone results + open assumptions
  src/joga/
    __init__.py                 # lightweight: no mjlab import, no registration side effects
    registration.py             # THE mjlab entry point: imports each task package, aggregates SKIP_REASON
    core/                       # robot + ball infrastructure shared by every skill
      paths.py                  # REPO/DATA/LOGS roots, env-overridable (JOGA_DATA_ROOT…); no __file__ math elsewhere
      registry.py               # register_all(rows) -> SKIP_REASON (missing state bank skips a row, never raises)
      rl.py                     # THE agent: Table I PPO runner. Tasks pick it + name an experiment
      actions.py                # JointPositionAction + torque-speed target clipping (per substep)
      camera.py  perception.py  # MP (deferred, D5): frustum/range gate; noise / bias / dropout / latency / hold-last
      commands.py               # BallVelocityCommand (world frame, 3-vector, resample + curriculum hooks)
      obs.py                    # orcs-style signal library: T/grp helpers, term-bundle atoms, actor/critic groups (D5)
      domain.py                 # Table III + V DR, applied unconditionally; strip_domain() for play
      mdp/                      # shared rewards / events / terminations / curriculums
    assets/
      g1.py                     # G1 spec surgery: foot ball-hulls now; fixed torso camera in MP (D5). No neck (D6)
      ball.py                   # FIFA-5 ball EntityCfg (hollow shell, priority, condim 6)
      contacts.py               # explicit foot–ball <pair>s, nominal Table V params
    tasks/                      # one self-registering package per skill; never imports a sibling
      dribble/{__init__.py, env_cfg.py, mdp/}
      _base.py                                    # the shared skill scaffold (scene, action, obs, DR); not a task
      strike/{__init__.py, env_cfg.py, state_bank.py, mdp/}  # shoot + pass = one factory, delta_z arg;
                                                  # strike detector; -Dsc rows (bank resets) skip until a bank exists
    cli/                        # every executable; [project.scripts] entry points
      fifa_ball_tests.py  bench_throughput.py  smoke.py  camera_view.py (MP)
      collect_state_bank.py  eval_dribble.py  eval_strike.py  eval_dsc.py
  scripts/*.py                  # 3-line wrappers over joga.cli.* (or none at all)
  tests/                        # pytest, CPU, ~seconds: contracts + pure-math unit tests
```

**What is taken from orcs, and why:**

| orcs convention | here |
|---|---|
| Discovery through the `mjlab.tasks` entry point, with a lightweight package root | `train Joga-Dribble` / `play Joga-Dribble` straight from mjlab. `import joga` stays cheap for cli tools |
| `core/registry.register_all` → `SKIP_REASON` per row | DSC rows need a state-bank file. Until M5 produces it, those rows skip with a reason instead of breaking discovery |
| **Agents live in `core/rl.py`, with no `rl_cfg.py` under any task** (and a test enforces it) | One Table I PPO definition. A task's whole RL config is `joga_agent_cfg("joga_dribble")`. This replaces the first draft's per-task `rl_cfg.py` |
| Layer contract: `core` never imports `assets`/`tasks`, tasks never import siblings (enforced by a test) | Same rule. **Adapted grep rule:** `core` may know the robot and the *ball* (every Joga task has one), but not a *skill*. "strike", "dribble" and "bank" stay out of `core/` |
| Executable code in `cli/`, with `scripts/` as thin wrappers | Eval and check scripts ship with the package and get a `joga-*` console name each |
| `core/paths.py`, with no `__file__` depth math | The state bank, eval outputs and notes resolve via env-overridable roots |
| `_play_overrides` runs **last** and *subtracts* DR | Play/eval builds strip the training domain unless an eval asks for it explicitly. In MP, the perception noise ablation evaluates **with** noise, so perception gets its own flag, separate from `strip_domain` |
| `pytest` tests contracts (no GPU); behavior is verified by running | `tests/`: registration partition, layer imports, no `rl_cfg.py`, packaging. Plus the pure-math checks (clip envelope now; camera geometry and perception statistics in MP), which are CPU-cheap. Physics and RL checks are `joga-*` cli runs with outputs in `notes/` |
| `_mjlab_compat` caps mujoco-warp's CCD workspace (`nccdmax`) | **Probably needed here:** foot hull (mesh) ↔ ball contacts consume CCD rows, and the default `nconmax × nworld` sizing could eat the 8 GB. M1g measures it. I'll only add the patch if the measurement says so |
| Not taken | `--agent initial`, mocke/SONIC, `deps.lock` (no git deps), LoRA agents, the multi-clip motion sentinel |

Task ids (orcs style `Org-Task[-Variant]`): `Joga-Dribble`, `Joga-Shoot`, `Joga-Pass`,
`Joga-Shoot-Dsc`, `Joga-Pass-Dsc`. orcs always names the agent in the
id. I'm leaving it out because there is one agent, and a one-valued axis isn't an axis. The student
token arrives with distillation.
**One config per skill:** each `tasks/<skill>/env_cfg.py` holds every number that is specific to
that skill (reward weights, curricula, resets). Shared numbers live in `core/`.

**Extensibility for later** (not built now): get-up, distillation and 1v1 are each a new
`tasks/<x>/` plus one line in `registration.py`. The actor obs space is identical across skills
(paper §A.1), which a distillation student needs. `ball.py` and `contacts.py` take an entity name,
so a 2nd robot can be added later. orcs rule 5 applies: move something into `core` only once a second
task needs it.

---

## 3. Design of the core pieces

**Ball / contacts (Table V).** A free-body sphere with r=0.11 m, m=0.43 kg, I=(2/3)mr², condim 6.
*Ball takes contact priority* is implemented as a ball geom with `priority` above everything
(ground and robot). With unequal priority, MuJoCo uses the higher-priority geom's friction, solref
and solimp without mixing. So ball–ground uses the ball geom's params (0.75/0.05/0.02, (0.055, 0.18),
(0.85, 0.95)), and ball–ground DR randomizes `geom_friction/solref/solimp` on the ball geom.
Feet: each foot gets one extra mesh geom built from the ankle-roll-link STL (MuJoCo collides meshes
as their convex hull). It has `contype=conaffinity=0` and touches the ball **only through an explicit
`<pair>`** (μ_slide=0.3, dampratio 0.14). The 7 sole capsules are excluded from the ball so the
two colliders don't double-count. Foot–ground stays on the existing capsules; its DR (μ, solref) is
per-episode (`mode="reset"`), whereas mjlab's G1 uses `startup`.

**Torque-speed clipping (eqs. 9–10).** A custom `ClippedJointPositionAction`: in
`apply_action()` (every substep) it computes the PD torque the position actuator will produce,
τ = kp(q* − q) − kd·q̇. It then clips q* so that τ ∈ [τ_lo, τ_hi] from the envelope with
r = q̇/q̇̄, i.e. q* ∈ [q + (τ_lo + kd·q̇)/kp, q + (τ_hi + kd·q̇)/kp]. kp and kd are read from the
actuators, so they stay correct if gains are later randomized. It runs in train and play, and a
flag turns it off for ablations.

**Camera + perception — deferred to MP (D5).** The design below is kept as is, so MP is
implementation only. Until then the actor gets the privileged ball term described under
*Observations*. A fixed camera on `torso_link`, pitched down. Pitch, FOV, mount offset
and max range are all in config. Ball in camera frame uses the paper's convention (+X fwd, +Y left,
+Z up).
*Camera mount, following vibe* (`vibe-distill/src/vibe/core/sensors.py` `head_cam_cfg`,
`vibe/dodge/config/g1/sensors.py`):
- Parent `torso_link`, at vibe's head position `pos=(0.05, 0, 0.4318)`. This sits just above
  `head_collision`.
- The orientation is derived from one number, `pitch_down_deg`, with vibe's rule: look =
  (cos p, 0, −sin p), right = −y, up = right × look, and MuJoCo camera axes (x = right, y = up,
  −z = look). I checked the rule: it reproduces vibe's 45°-down literal (0.6533, 0.2706, −0.2706,
  −0.6533) and its 2°-up dodge literal to 6 digits. So pitch is a config scalar, never a
  hand-written quaternion.
- MuJoCo `fovy` is the **vertical** FOV. HFOV follows from the aspect ratio, and both are in config.

What we don't take from vibe:
- `CameraSensorCfg` in the training scene: it renders every step, and we don't use pixels.
- vibe's D435 setting of 45° down with fovy 42.5°. An estimate (inferred, not measured: camera ≈1.2 m
  above flat ground, centre line only) puts the nearest visible ground ≈0.53 m ahead of the camera,
  which misses the dribble zone at 0.2 m from the base. That's why the default stays wide (R3), and
  Pg measures the real coverage.

The same `pitch_down_deg` → coverage sweep that vibe ran for dodge (measured, not guessed) is the
procedure if Pg fails. The pipeline runs per control step, all batched torch:
true p_cam → frustum/range gate → dropout ~ Bernoulli(p0 + p1·ρ + p2·‖ω‖) → p + bias(ρ) + N(0, σ²)
with σ = a + b·ρ + c·‖ω‖ (depth axis × k) → latency buffer {0,1,2} steps, sampled per env at
startup → hold last when vis=0. Output: (x, y, z, vis). Every coefficient is in one
`PerceptionCfg` dataclass with `enabled: bool`.
**No actuated neck (D6).** The camera, when MP adds it, is fixed to `torso_link`. The action
dim is 29 in every task, there is no neck rate penalty, and the pose reward covers all 29 joints.

**Observations — built the orcs way** (`orcs/core/obs.py`, `orcs/tasks/uolm/observation_cfgs.py`,
`orcs/tasks/uolm/mdp/observations.py`). `core/obs.py` is one signal library:
- Helpers copied from orcs: `T(func, params)` makes one term; `grp(terms)` makes a group with
  `nan_policy="sanitize"` and per-term NaN checks (both fields verified in mjlab 1.6.0's
  `ObservationGroupCfg`).
- **Term bundles (atoms), each defined once and composed into groups:** `proprio_terms()`,
  `command_terms()`, and the ball atoms below.
- Group factories `actor_group()` / `critic_group()` and one layout `joga_obs()` →
  `{"policy", "critic"}`. A different ball modality swaps **one atom**; the groups, rewards and
  terminations are untouched. That is orcs' extension seam, and it is how MP plugs perception in.

*Ball atoms*, adapted from orcs `object_pose_b` / `object_twist_b`:
- `ball_state_terms(ball)` (actor): `ball_pos_b` = `subtract_frame_transforms(pelvis pose, ball
  pose)` position part (3), and `ball_lin_vel_b` = `quat_apply_inverse(pelvis quat, ball lin vel)`
  (3). This is the **full pelvis (root link) frame**, as in orcs, not the yaw frame. orcs' reason
  holds here: a body frame is ego-observable, while a world frame would need odometry.
- `ball_state_priv_terms(ball)` (critic): the above plus `ball_ang_vel_b` (3), i.e. ball spin.
- What is dropped from orcs' atom: the orientation (`mat6d`), because a uniform sphere's
  orientation carries no information.
- No noise and no visibility bit while D5 holds.

Actor, history 3: torso ang vel, projected gravity, joint pos/vel rel (biased encoder), last
action, v_cmd (2), heading (cos, sin), `ball_state_terms` (6). Critic: the same terms without
noise, history 3, plus the privileged terms without history: base lin vel, foot heights, foot
contact, air time, foot contact forces, `ball_state_priv_terms`.
Rewards keep the paper's **yaw** frame (e.g. ball_in_zone at (0.2, 0)); only the obs use the body
frame.
*Note:* mjlab's `imu_ang_vel` gyro sits on the **pelvis**, and the paper says **torso**. I'll
add a torso gyro site (`imu_in_torso` already exists) and use it.

**Strike detection (shoot/pass).** I_pre flips 1→0 on the first control step with foot-hull–ball
contact (force > 5 N) in this or the previous control step **and** ball horizontal speed
> 0.7‖v_cmd‖ at the end of the step. I_win = 1 for the next 10 control steps (0.2 s). The speed
threshold is the paper's eval definition; the rest is mine (ASSUMPTIONS A27). *Changed
2026-11-03 from "speed > 0.5 m/s, touch in the same step": 0.5 m/s lets a dribble touch from a
bank start count as a strike, and a same-step touch missed 20% of real foot hits (notes/M4.md).*

---

## 4. Milestones and their checks

Each check below says what is measured and what pass means. Results go in `notes/M<k>.md`
together with the assumptions that are still open.

### M0 — scaffolding (§1)
Venv, package, registration, smoke test.

### M1 — physics and robot mods (no RL)
| # | Check | Data / procedure | Metric and pass criterion |
|---|---|---|---|
| 1a | `joga-fifa-ball-tests` (cli/fifa_ball_tests.py) | Ball alone on a flat plane, dt 5 ms, nominal Table V params, 1 run per test | (i) 2 m drop: apex of first rebound, measured as ball-bottom height. Pass if 0.60–1.00 m. (ii) Released at the top of a 1 m ramp (the incline angle is not in the paper, see ASSUMPTIONS), roll distance on the flat until speed < 1 cm/s. Pass if 4–10 m. (iii) 13.89 m/s at 28° to the ground: ‖v_out‖/‖v_in‖ over the first impact. Pass if 0.45–0.70. Also run at the DR range corners to report which corners fail (information only; the paper only claims nominal passes) |
| 1b | Contact wiring test | Compiled model | Assert the ball geom has the highest priority. Assert exactly 2 foot-hull↔ball pairs with μ=0.3. Assert sole capsules never contact the ball (1 k random-pose steps, contact list) |
| 1c | Stepped-on ball (`joga-stepped-ball`) | Foot hull on a vertical slide, pressed by the G1 weight onto the ball from 1 cm above; 0–2 cm horizontal offset, random yaw, foot tilt 0–10° | Ball leaves the foot's footprint within 0.5 s in every trial with tilt ≥ 1° (paper: "a stepped-on ball rolls out"). *Changed 2026-10-27:* a perfectly flat sole pins the ball by geometry (the normal force is vertical), so 0° is reported, not gated |
| 1d | Torque-speed clip unit test | 10⁵ random (q, q̇, q*) per joint group | After clipping, predicted τ lies inside the envelope for 100% of samples. Unclipped samples that were already inside are unchanged |
| 1e | Clip in sim | 64 envs × 500 steps of random actions | max over joints and steps of (MuJoCo `actuator_force` − envelope bound) ≤ small tolerance (the bound is evaluated at substep start, so a slack is reported, not assumed zero) |
| 1f | Ball obs atoms | Hand-placed robot (several yaws, and roll/pitch tilts) and ball (position, linear and angular velocity) | `ball_pos_b`, `ball_lin_vel_b`, `ball_ang_vel_b` equal the hand-computed pelvis-frame vectors; the actor group is 6 ball dims and the critic 9 |
| 1g | `joga-bench` (cli/bench_throughput.py) | Dribble env with zero policy, num_envs ∈ {2048, 4096, 8192, 16384} | env-steps/s and peak GPU memory, measured. This is information for scaling later (D2), not a gate |

### M2 — dribbling task, short training run
- `BallVelocityCommand`: speed and direction sampling, resampling interval and its curriculum
  (7 s → [5,7] → [3,7] → [2,8] s at 0/10k/14k/18k iterations).
- All 16 Table II dribble terms. Reset: robot xy U[−0.5, 0.5]², yaw U[−π, π], ball U[0.4, 1.0] m
  ahead. Full DR (Table III + V) and terrain (50% flat, 50% 0–1 cm noise).
- **Reward unit tests** on hand-constructed states, e.g. ball exactly at (0.2, 0) in the yaw frame
  gives ball_in_zone = 1; ball moving at exactly v_cmd gives velocity_match = 1; I_near gates
  correctly at the 0.4 + 0.25‖v_cmd‖ boundary; feet 5 cm apart gives a feet_too_close value equal to
  the closed form.
- **Short run:** 1 seed, N_env from M1g, 1500 iterations. Report: the per-step mean of the
  *unweighted* ball_in_zone and velocity_match terms (mjlab's `Episode_Reward/<term>` logs ÷ episode
  length), averaged over all envs over iterations 0–50 vs 1450–1500. Also mean episode length and
  fall-termination fraction. Pass: both terms rise and the fall fraction drops. A single seed only
  shows that learning happens. It doesn't establish final performance.

### M3 — full dribbling training + evaluation
- Train to ≥ 20k iterations (past the last curriculum stage at 18k).
- `joga-eval-dribble courses`: easy / medium / hard scripted v_cmd sequences (45° slow, 90°, 180°
  fast; exact speeds and segment durations defined in ASSUMPTIONS since the paper gives none).
  Metric per the paper: mean over time and envs of (v_ball · v̂_cmd)/‖v_cmd‖ (100% = perfect),
  with ± s.e. over envs. Run with the privileged ball obs the policy was trained with (D5).
- `joga-eval-dribble sharp-turn`: dribble straight, then hold 1.2 m/s toward 135° for 3 s. Success = no fall
  and ball within 1.0 m of the base at the end (my definition of "ball controlled"). Direction error
  = atan2 of the ball velocity minus the command angle, averaged over the last 1 s. Reported over
  N envs.
- `joga-eval-dribble max-speed`: ramp the forward command. The sustained speed is the highest command at
  which the ball covers 7 m staying in front (ball x > 0 in the yaw frame), with ≥ 2 foot–ball
  touches and no fall, in ≥ 80% of envs.

### M4 — shooting and passing
- `Joga-Shoot` / `Joga-Pass`: one factory with `delta_z ∈ {0, 0.2}`. 19 Table II terms,
  strike detector, arm/leg–ball contact sensors (leg = thigh, shin and knee-brace geoms; the
  foot-ball hull is the striking surface and is excluded), ball-in-zone weight curriculum and
  speed curricula as in Table IV.
- Reset: robot standing at the default pose, ball stationary ahead, v_cmd direction relative to
  the robot heading (ranges in ASSUMPTIONS).
- `joga-eval-strike`: 4096 envs per command bin. Reports missed-strike rate, fall rate, strike
  speed error |‖v_peak‖ − ‖v_cmd‖| (m/s), heading error at peak ball speed (deg), and for pass vs
  shoot the peak ball vz (loft) to confirm δz does what it should.

*2026-11-03: built as `Joga-Shoot` (standing resets) and `Joga-Shoot-Dsc` (half the resets from
the dribble bank, one run from scratch: M4 training and the M5 fine-tune merged, user's choice,
ASSUMPTIONS A30). Pass is not registered (the self-play plan does not need it). Checks:
notes/M4.md.*

### M5 — distributional skill chaining
- `joga-collect-bank` (cli/collect_state_bank.py): frozen dribble policy over its command distribution. The first
  2 s of each episode are dropped (reset transient). Entries are stored in the robot heading frame:
  joint pos/vel, pelvis height + roll/pitch relative to heading, base lin/ang vel, ball pos / lin
  vel / ang vel. Target bank size ≥ 10⁶, saved as `.pt`. Bank summary: speed and ball-offset
  histograms.
- `Joga-{Shoot,Pass}-Dsc`: reset = a uniform bank sample, transformed to the task's sampled
  global xy + yaw. Fine-tuned from the M4 checkpoints with the same rewards and obs.
- `joga-eval-dsc`: 4096 envs. Dribble for U[4, 6] s (the first 1 s counts as warmup and is
  excluded from failure attribution), then hard-switch policy + command. Strike = the paper's
  definition. Report the 4 metrics **with vs without DSC**. These are two policies evaluated on the
  identical seeded command set, so the comparison is paired.

### MS — 1v1 self-play (decisions 2026-12-08)
Goal: 1v1 football between two G1s.

**Decided:**
- **Option A:** frozen opponent. Robot 0 is the learner. Robot 1 is run by a frozen policy inside
  the env wrapper, and only robot 0's transitions go into PPO, so rsl-rl sees a single-agent env.
  GigaFlow (arXiv 2502.03349) also runs agents whose trajectories it drops from training. Option B
  (train on both sides when the opponent is the current policy) is a later upgrade.
- **Opponent schedule:** first the rule bot (below), then a pool of learner snapshots sampled per
  episode.
- **Contact:** shoving is allowed, and there is no robot–robot contact penalty, so tackling can be
  learned. A fall ends the episode and penalises the robot that fell. mjlab's G1 `FULL_COLLISION`
  (contype = conaffinity = 1) already makes the two robots collide (checked in source; MS-a
  measures it).
- **Rewards:**
  - goal +1 / conceded −1;
  - zero-sum possession: +r while I have the ball, −r while the opponent has it. "Have" = my foot
    touched it last AND it is within radius R of my base. The episode total is capped below one
    goal;
  - fading shaping terms, plus the existing regularisers.

**Built 2026-12-11 (notes/MS.md; values A32–A35):**
- **Arena:** 6 × 4 m, 2.5 m walls, goals 1.5 m wide and 2.0 m tall. A goal = the ball fully
  over the line inside the mouth. Kickoff: each robot in its own half, facing the ball.
- **Opponent:** a driven action term (`action_dim` 0) running frozen dribble/shoot under the
  rule-bot selector. Stock `train` / `play` work unchanged.
- **Rule bot (selector):**
  - DRIBBLE → SHOOT when the ball is in the strike zone, the goal is within ±45° of the
    heading and the ball is < 3 m from the goal;
  - SHOOT ends at the kick + 0.5 s, or after 1.5 s with no kick; then a 0.5 s cooldown;
  - dribble command = ball → goal at 1.5 m/s; shoot command = ball → goal at 8 m/s.
- **Student:** 29 joint targets. Obs (339) = proprio + mirrored game block (own pose, both
  goals, opponent as a point) + ball, history 3. Critic is privileged.
- **Teacher:** the same selector run for the learner. Its frozen-skill action is regressed onto
  the actor mean after each PPO update (`core.rl.TeacherPPO`), gated to ball < 3 m, bearing
  < 90°, ball speed < 3 m/s. β goes 1 → 0 over 3000 updates.
- **Warm start:** the actor starts from dribble (game columns 0).
- **Rewards:** goal ±1; fall −1; possession ±0.5 per episode at most; loose-ball approach
  potential (−0.1·d); Table II regularizers.
- **v2 (2026-12-13):** play goes on after goals / ball out (kickoff) and opponent falls
  (respawn); only a learner fall or the time limit ends an episode. Rule bot aims at a random
  spot in the mouth at a random dribble speed. Approach potential whenever the ball isn't mine.
- **Not built:** conditioning (GigaFlow-style); the snapshot pool.

**Checks:**

| # | Check | Pass |
|---|---|---|
| MS-a | Scene compiles; hand-placed contact checks (tests/test_match.py) | robot–robot, robot–wall and ball–wall contacts occur; 2 foot–ball pairs per robot; robots apart at qpos0. *Passed 2026-12-11* |
| MS-b | Rule bot vs passive learner (`joga-eval-match`) | scores in most episodes (rate measured, not gated). *2026-12-11: 77% of 1024 first episodes; it falls in 22%* |
| MS-c | Learner vs rule bot, CARC run | goal difference per episode rises. *v1 (2026-12-13): fails — converged to blocking (rule bot falls end 89% of episodes, learner scores 0.8%). Rules v2 (play goes on, `mdp.Referee`) built; v2 (2026-12-14): fails — stops attacking when the teacher reaches 0, then blocks. v3 (goal 20, fall 5; 2026-12-15): fails — action noise grows, stops scoring when the teacher reaches 0. Diagnosis: falls come from playing with an opponent the skills never trained with, mostly from it moving the ball (notes/MS.md). v5 (2026-12-16; no opponent until the teacher is off, then phased in, A36): keeps scoring after the teacher is off, but falls against the rule bot stay at ~3.6 per 20 s; a simulation blow-up broke the last 400 iterations (limits added, A37)* |
| MS-d | Elo of snapshots vs the rule bot | monotone-ish rise; reported with the episode count per pair *2026-12-16: built first as `Joga-Match-Self`, one shared policy learning from both robots, no snapshot pool yet (A38). 2026-12-17: v6 learned to fall before conceding (a fall ended its trajectory); v7 removes that ending; then the pitch became 12 x 6 m without walls (A39), so it restarts from a new solo stage, not run* |

### M6 — ablations
Both of the paper-motivated ablations need perception, so they moved to MP (D5). Ablations that
don't (e.g. torque-speed clip on vs off) can be added here; each is two runs that differ only in
the named flag, with the same seed, N_env and iteration budget.

### MP — perception (deferred by D5; design in §3 is unchanged)
Built when we decide to replace the privileged ball obs. Order: camera mount, checks, then the
obs swap, then retrain or fine-tune (the actor's ball input changes from 6 to 4 dims, so existing
checkpoints don't load as-is).

| # | Check | Data / procedure | Metric and pass criterion |
|---|---|---|---|
| Pf | Camera geometry | Analytic cases: ball on the optical axis, at a frustum edge, behind, beyond range | Camera-frame coords and vis match hand-computed values |
| Pg | Camera coverage at the nominal pose | Robot in its default stance, ball on a 5 cm grid over x∈[0, 3] m, y∈[−1.5, 1.5] m on the ground | Map of visible / not visible. **Required:** the dribble zone (0.2, 0)±0.1 m is visible. One offscreen frame is saved for eyeballing by `joga-camera-view`, which wraps the camera in a `CameraSensorCfg(camera_name=...)` for that one build |
| Ph | Perception statistics | 10⁶ samples per range bin, ‖ω‖ ∈ {0, 1, 2} rad/s | Empirical dropout and noise std match the configured curves within MC error. Latency test: obs(t) equals GT(t−k) for the env's sampled k |

Ablations (same pairing rule as M6):
- Perception noise on vs off **at training**, both **evaluated with noise on** (evaluating the
  noise-free policy noise-free would not test robustness), plus a noise-free eval column for
  reference.
- Privileged vs perceived ball obs, both evaluated with noise on: measures how much of the
  privileged result survives realistic perception.

---

## 5. Risks

- **R1 — 8 GB GPU.** *Measured at M1g: 16,384 envs run out of memory on the M1 scene; 8,192 peak at
  4.5 GB, 115k env-steps/s.* The paper uses 16,384 envs. It is unknown whether G1 + ball + hfield fits at
  that size on 8 GB until M1g measures it. Training length is also large: dribble needs > 18k
  iterations and shoot > 14k, so throughput sets wall-clock time. Deferred by D2: the current
  phase builds and tests the project at small N_env. Full-length runs come later.
- **R2 — mujoco-warp collision coverage.** *M1a/1c: sphere–plane, sphere–box (condim 6, priority) and
  mesh–sphere explicit pairs work and match CPU MuJoCo. Open: sphere–hfield (M2).* Needed: mesh(convex hull)–sphere, sphere–hfield
  with condim 6 (rolling friction), and explicit pairs with priority. I believe all are supported in
  3.11, but this is unverified. M1a–1c exercise each one and will fail loudly.
- **R3 — camera can see the ball at the feet** *(applies in MP; dormant while D5 holds)*. The ball at (0.2, 0) from a torso camera ≈1.2 m
  high is ≈80° below horizontal. A fixed camera needs a steep pitch plus a wide vertical FOV.
  Default: OAK-1 W-like HFOV 95° / VFOV 70°, pitch 50° down, mount at vibe's head position. The
  same flat-ground estimate as in §3 (inferred) gives ground visible from ≈0.10 to ≈4.5 m ahead of
  the camera. Pg measures it, and if it fails I'll sweep pitch first (as vibe did), then FOV, and
  log the result. vibe's dodge note applies too: a wider lens buys coverage at the cost of angular
  resolution. That matters only for a future rendered-perception build, not for our analytic model.
- **R4 — dribble reach vs terrain size.** 20 s at ≈2 m/s is up to 40 m. Envs are separate Warp
  worlds and don't collide with each other, so all envs can share one large terrain (one flat half,
  one noise half, ≥ 60×60 m). No out-of-bounds kill is needed. Hfield memory is checked in M1g.

---

## 6. Decisions (D1–D4 answered 2026-10-26, D5 2026-10-27)

- **D1 (structure): extend mjlab, don't fork it.** Our own env-cfg factories reuse mjlab's mdp
  functions and G1 constants. mjlab stays an unmodified PyPI dependency.
- **D2 (compute): scale later.** The current phase is about building and testing the project, so
  every check and short run uses a small N_env that fits the 8 GB card comfortably. Consequences:
  - `num_envs` is never hard-coded at the paper's 16,384. It's a CLI override
    (`--env.scene.num-envs`), and each check states the value it used.
  - The curriculum stage boundaries stay in **PPO iterations, as in the paper**, and live as
    config values in each skill's `env_cfg.py`. If we later want to rescale them by samples
    (16384/N_env), that's a config change, not a code change.
  - M2's "short run" shows only that learning happens at small N_env. It says nothing about
    paper-scale performance. M3–M5 full-length runs wait until we scale.
- **D3: `git init` approved.** The `.gitignore` is modeled on orcs: `.venv/`, `logs/`, `wandb/`,
  `data/`, `*.pt` banks, videos. Commits only when you ask.
- **D4 (layer rule): the ball lives in `core`**, because every skill shares it. Ball-state terms,
  the camera and perception go in `core`. Skill semantics (strike detection, dribble command
  schedule, state bank) stay in `tasks/`. A contract test greps `core/` for `strike|dribble|shoot|state_bank` (not "pass", which is a
  Python keyword).

- **D5 (perception): privileged ball obs for now; the pseudo-camera model stays in the design.**
  The actor's ball obs are ground-truth position and linear velocity in the pelvis frame, built
  with orcs' obs pattern (§3, *Observations*).
  Consequences:
  - Camera mount, perception pipeline, checks Pf–Ph and R3 move to milestone MP. Their design
    text is unchanged.
  - `core/obs.py` keeps the ball state in one atom, so MP swaps it without touching the skills.
    The camera gives position + visibility, not velocity, so the actor's ball input changes from
    6 dims to 4 and MP needs a retrain or fine-tune.
  - The actor gets ball velocity, which the paper's actor does not (it has camera position only
    and must infer motion from history). That is an orcs-pattern choice and part of the privilege
    that the MP ablation measures.
  - What our M3–M5 numbers mean: they come from a policy that sees the ball perfectly. The
    paper's come from noisy perception. I expect ours to be an upper bound on what perception would
    give (inferred, not measured); the privileged-vs-perceived ablation in MP is the experiment
    that measures the gap.

- **D6 (2026-10-27): no actuated neck.** The 2 neck DoF are dropped from the design, not deferred:
  29 actuated joints, a fixed camera in MP, no `-Neck` task variants, no neck rate penalty.

## 7. Where the prompt and the paper differ (I'll follow your prompt unless told otherwise)

- The paper's policy controls **31 joints including the neck** and learns where to look. We use 29
  with no neck (D6), so the paper's active gaze, and its neck rate penalty, are not reproduced.
- *(MP)* Your perception model (σ and dropout depending on ‖ω‖) is between the paper's "Linear" baseline
  (range-only) and PAM. The default coefficients are set to the shapes the paper reports: depth bias
  ≈ +5 cm at dribbling range changing sign beyond ~2 m, dropout a few % close growing to > 30% at
  2.5 m, and σ growing with range and ‖ω‖.

## 8. Unspecified values (each goes to ASSUMPTIONS.md with its choice)

Stall torque and no-load speed per joint (default: mjlab `ElectricActuator` effort/velocity limits;
waist/ankle = 2×5020) · frame and content of the privileged ball obs (pelvis frame, pos + lin vel; D5) · *(MP)* camera mount pose, pitch, FOV,
max range · *(MP)* perception coefficients ·
dribble v_cmd speed range and standing fraction (default ‖v_cmd‖ ∈ [0, 2.0] m/s, 10% zero,
direction U[−π, π]) · episode lengths (dribble 20 s; shoot/pass 6 s) · terminations (fall at 70°
tilt; dribble "ball lost" at > 3 m) · strike detector and I_win length · shoot/pass reset
distribution and command direction range (default ball 0.3–0.8 m ahead ±0.2 m lateral, direction
±45° of heading) · σ_j(‖v_cmd‖) (default: mjlab's G1 standing/walking/running std tables with
thresholds 0.05/1.5 m/s on ‖v_cmd‖) · ramp angle in the FIFA roll test · terrain noise horizontal
scale · feet-too-close / swing-height reuse details · dribble course definitions · state-bank
transient length and size · what "ball controlled" means in the sharp-turn eval · the torso
gyro site used for the angular-velocity obs.
