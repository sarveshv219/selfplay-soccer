# MS — 1v1 self-play, option A (frozen opponent)

Built 2026-12-11. Design: PLAN.md §4 MS. Values: ASSUMPTIONS A32–A35.

## What exists

- `Joga-Match`: the learner (entity `robot`, 29 joint targets) against the rule bot
  (entity `opp`), in a walled 6 × 4 m arena (`assets/arena.py`). `Joga-Match-Zero`:
  the same scene with the opponent holding its default pose.
- Opponent: a *driven* action term (`core.actions.DrivenJointPositionAction`). It
  reports `action_dim = 0`, so rsl-rl and mjlab's `train` / `play` see a single
  29-dim robot. Each step it runs frozen dribble or shoot (`core.rl.FrozenActor`)
  on the opponent's skill-layout obs (group `opp_in`), with the skill chosen by its
  `SkillSelector` (`tasks/match/mdp/selector.py`).
- Teacher: the learner's own `SkillSelector` + the same frozen skills, on the
  learner's skill-layout obs (`teacher_in`). The output goes to obs group `teacher`:
  29 action dims + 1 gate dim.
- Agent: `core.rl.TeacherPPO`, which is rsl-rl PPO plus an auxiliary pass after
  each update. The pass regresses the actor mean onto the teacher action, weighted
  by the gate, with β annealed from 1 to 0 over 3000 updates. The actor is
  warm-started from dribble.
- Shared kick detector: `core.mdp.kick`. The strike command now calls it; the
  strike tests still pass, 9/9.
- `joga-eval-match`: first episode per env, end reasons, rule-bot shots, kicks
  and touches.

## Checks

### MS-a — scene (tests/test_match.py, CPU MuJoCo on the compiled scene)

Hand-placed bodies, contact list from `mj_forward`. Pass:
- robot–robot, robot–wall and ball–wall contacts occur;
- a ball inside the goal mouth touches no wall;
- the end walls are closed outside the mouth and above the crossbar (sampled every 5 cm);
- each robot has its 2 foot-hull–ball pairs (4 in total);
- the ball keeps the highest contact priority;
- at `qpos0` (MuJoCo's reference pose, used before the first reset) the robots
  are apart. Before this was fixed, both robots stacked at the origin: 193
  contacts, which overflowed nconmax.

Also tested on a built env (4 envs, play cfg):
- the selector's shoot geometry, at each condition's edge;
- the KL gate at each bound, ±0.1 either side;
- the approach shaping telescopes (γ = 1: the sum over a path equals Φ_end − Φ_0);
- the warm start reproduces the dribble actor exactly when the student's game
  inputs are zero and dribble's command/heading inputs sit at their normalizer
  mean (64 random obs, atol 1e-4).

### Diagnostics that changed the build

Data: `Joga-Match-Zero` play cfg, 256 envs, seed 0, first episode per env. The
learner is driven by the teacher action (frozen skills on its own skill-layout
obs). The opponent is passive and topples at 1.42 s; its fall termination is
dropped where noted.

| kickoff | learner scores | learner falls | other |
|---|---|---|---|
| any yaw, ball at centre (first build) | 2% | 70% | — |
| ball 0.4–1.0 m ahead of the learner (dribble's training reset), opp fall ignored | 79% | 11% | ball out 8% |
| learner and opponent facing the ball ± 0.5 rad, opp fall ignored | 63% | 28% | ball out 9% (1 m walls) |

- **What it shows:** the skill-layout obs and the frozen skills are wired correctly.
  With the dribble policy's own reset distribution, the teacher scores 79%. Most
  falls come from out-of-distribution kickoffs: ball behind or far away. Hence the
  facing-the-ball kickoff (A32).
- **What it does not show:** how the skills do mid-game, where the ball also ends
  up behind or far away. Here the opponent was a passive, fallen robot.
- **Two side findings:**
  - A passive G1 (zero action = default-pose PD targets) topples at 1.42 s, in
    every env.
  - With 1 m walls, 13% of rule-bot episodes ended with the ball over the end
    wall, at 1.2–2.5 m high and still rising. This was measured on 512 envs with
    a passive learner. Hence 2.5 m walls and a 2.0 m crossbar.

### MS-b — rule bot vs a passive learner (joga-eval-match)

- **Data:** `Joga-Match` play cfg (no DR, no pushes, no obs noise), 1024 envs,
  seed 0, first episode per env.
- **Learner:** zero action, with `fell_over` dropped so its topple at 1.42 s
  doesn't end the episode. It lies on the pitch as an obstacle.
- **Selector:** defaults (D_shoot 3 m, dribble 1.5 m/s, shoot 8 m/s).

| quantity | definition | value |
|---|---|---|
| goal_against % | episodes the rule bot scored | 77.1 |
| opp_fell % | episodes ended by the rule bot falling | 22.5 |
| ball_out % | ball over a wall | 0.4 |
| shots / ep | DRIBBLE→SHOOT switches per episode | 1.04 |
| kicks / shot | detected kicks per switch | 0.91 |
| touched % | rule bot touched the ball at least once | 96.2 |
| t_touch median | time to its first touch | 1.68 s |
| t_goal median | episode length of scoring episodes | 2.12 s |

**What it does not establish:**
- It is an attack against a statue, not a measure of the rule bot's strength as
  an opponent.
- It uses one seed and the default selector values only; no sweep has been run.
- The 22.5% rule-bot falls are not attributed. Some may be collisions with the
  fallen learner; some are likely out-of-distribution states for the frozen skills.

### Training smoke

`train Joga-Match`, 64 envs, 3 iterations, local. PPO, the teacher pass and all
reward terms log without errors: `teacher_beta` 1.0, `teacher_gate` 0.89–0.96.

The teacher MSE at iteration 0 is 26.6, summed over 29 joints. The warm-started
student has no command or heading inputs; it acts like dribble with those inputs
at their mean. The teacher has the real command. The warm-start unit test above
is consistent with this explanation.

### MS-c v1 — CARC run (2026-12-12/13): converged to blocking

Run `joga_match/2026-12-12_22-41-43_ms_c_v1`, 16,384 envs, L40S, ~90k steps/s, v1 rules
(goals terminal; opponent fall and ball out truncate at 0). Data: `train.out`, one logged
iteration every 250 (single iterations, not averages; ~±2 points noise). End-reason share =
that termination's count / all terminations in the iteration's rollout.

| iter | β | teacher MSE | ep. len (steps) | opp fell | goal against | goal for | learner fell |
|---|---|---|---|---|---|---|---|
| 0 | 1.00 | 23.3 | 22 | 0% | 0% | 0% | 2% |
| 1000 | 0.67 | 2.31 | 111 | 24% | 13% | 4.2% | 59% |
| 2250 | 0.25 | 2.00 | 98 | 20% | 14% | 5.6% | 60% |
| 3000 | 0 | – | 105 | 11% | 37% | 1.7% | 50% |
| 3500 | 0 | – | 144 | 26% | 72% | 0.2% | 2% |
| 4000 | 0 | – | 213 | 85% | 13% | 0.2% | 0.6% |
| 6750 | 0 | – | 237 | 89% | 9% | 0.8% | 0.1% |

Measured: with the teacher on, the learner fell in ~60% of episodes and scored in ≤ 5.6%;
after β reached 0 its falls dropped to ~0.1%, and the rule bot's fall became the main
ending (89%). The learner's possession metric was 0.002 vs the bot's 0.030 (iter 6842).
Watched in `play` (user): the learner stands or moves in front of its own goal.

Inferred (not tested): (1) the Table II per-step terms net ≈ +0.8/s (mean episode reward
3.9 over 4.7 s), so an episode-ending goal forfeits more than its +1, and an
opponent fall ended the bot's attack at 0; blocking is the best response. (2) The teacher
term destabilised the student (falls 60% → 0.1% as β → 0). A run identical except for
`teacher_coef` 0 would test (2).

### Rules v2 (2026-12-13, user-approved): play goes on

`mdp.Referee` (step event): a goal or ball out re-runs the kickoff events mid-episode; a
fallen opponent respawns in its half ≥ 1 m from the learner and ball. Episodes end only on a
learner fall (terminal) or the time limit. The opponent's aim point (y ~ U[±0.5 m] on the
goal line) and dribble speed (U[1.0, 2.0] m/s) are redrawn at every restart. The approach
potential now applies whenever the learner does not have the ball. Values: A32–A34.
Instead of removing the positive `upright` / `pose` terms (proposed), they are kept: as
penalties (r − 1) they would cost ≈ −0.26/s at v1's posture, more over 20 s than a −1 fall.
Tests: tests/test_match.py `test_goal_restarts_play`, `test_fallen_opponent_respawns`.

`joga-eval-match`, play cfg, 1024 envs, seed 0, one 20 s episode per env, opponent with the v2
aim/speed ranges:

| learner | goals for / ep | goals against / ep | ≥1 against | opp respawns / ep | learner fell |
|---|---|---|---|---|---|
| passive (zero action, `fell_over` dropped: it topples at 1.4 s and lies there) | 0.02 | 4.67 | 93% | 5.5 | – |
| MS-c v1 model_7000 (trained under v1 rules) | 0.08 | 0.44 | 36% | 6.2 | 0.5% |

The rule bot falls ~5–6 times per 20 s against either learner, so most of its falls happen
without an active learner (the passive one is a body lying on the pitch, so this is not a
no-obstacle control). The v1 blocker still concedes far less than a statue but scores ~0.

### MS-c v2 — CARC mid-run (2026-12-14, job 16150185, iteration 2606 of 10000)

Training log (rsl-rl, 16384 envs; `Episode_Termination/*` = count of envs ending on that
term per env step, averaged over the rollout; `Episode_Restarts/*` = mean count per ending
episode):

| iter | β | ep len (steps) | fell / step | time_out / step | goals_for / ep | goals_against / ep |
|---|---|---|---|---|---|---|
| 250 | 0.92 | 230 | 77.5 | 0.67 | 0.06 | 0.33 |
| 1500 | 0.50 | 157 | 103.3 | 0.13 | 0.11 | 0.10 |
| 2606 | 0.13 | 188 | 92.1 | 0.13 | 0.18 | 0.03 |

Eval of model_2500 (`joga-eval-match`, play cfg, 1024 envs, seed 0, one episode per env):
99.5% end in a learner fall, mean length 4.2 s; goals_for 0.35 / ep, goals_against 0.02 / ep;
the rule bot touched the ball in 84%
(`touched` is the bot's touch, not the learner's), median 1.6 s.

v1 had the same shape at the same β: falls ~98 / step at iteration 2500, then 73 at 3000
(β = 0), 2.5 at 3500, ≤0.5 from 4000 on. Inference (not tested): the falls come from the
teacher phase, and v2 should stand up once β reaches 0 at iteration 3000. The test is the v2
log at ~4000. If falls stay high after β = 0, the reward is the suspect: at iteration 2606 the
per-step return without the fall term is net negative (action_rate −0.26 vs upright + pose
+0.24, in Episode_Reward units), so a −1 fall is barely worse than staying up.

### MS-c v2 — final (2026-12-14, 10000 iterations, 12 h 45 min): stands and blocks

The falls did stop after β = 0, but because the learner stopped playing. Training log, per
episode (length differs: ~4 s before 3000, 20 s after):

| iter | ep len (steps) | fell / step | goals_for / ep | goals_against / ep |
|---|---|---|---|---|
| 2750 | 200 | 85.3 | 0.21 | 0.03 |
| 3000 (β = 0) | 200 | 74.8 | 0.09 | 0.02 |
| 3250 | 924 | 2.7 | 0.02 | 5.00 |
| 5000 | 1000 | 0.1 | 0.11 | 2.57 |
| 9999 | 994 | 0.1 | 0.09 | 1.41 |

Eval of model_9999 (`joga-eval-match`, play cfg, 1024 envs, seed 0, one episode per env):
goals_for 0.13, goals_against 1.59, opponent respawns 5.8 per episode; 74% of episodes
concede; 0.1% end in a learner fall.

Reward paid per 20 s of play: deterministic actor, play cfg, 1024 envs x 1000 steps, seed 0,
mean over all env-steps, envs auto-reset after a fall.

| per 20 s | model_2500 | model_9999 |
|---|---|---|
| goals for / against | 1.63 / 0.10 | 0.10 / 1.66 |
| learner falls | 4.73 | 0.005 |
| base speed (m/s) | 1.01 | 0.11 |
| posture + motion terms (REGULARIZER_WEIGHTS, 12 terms) | +15.0 | +38.5 |
| goal_for + goal_against | +1.5 | -1.6 |
| fell | -4.7 | -0.0 |
| approach | +1.4 | +2.1 |
| total | 13.2 | 38.9 |

Attacking gains 3.1 goals per 20 s and costs 23.5 in posture / motion terms plus 4.7 in falls.
Break-even for these two policies, undiscounted, fall penalty held at 1: goal reward ~9.3.
With goal = fall = 5 the attacker still loses (it falls more often than it gains goals).
Inference: the reward balance is why play is dropped at β = 0; the test is a run that changes
only the goal / fall rewards. This compares two policies, not the optimum.

The `approach` log is not evidence of approaching: standing still d metres away pays
(1 - gamma) * 0.1 * d per step, 2.06 per 20 s at the measured 2.06 m.

## MS-c v3, v4_noise and the diagnosis (2026-12-15)

**v3** (goal 20, fall 5; job 16190369, cancelled at iteration 4544): failed. Log, 50-iteration means,
per 20 s: goals for 0.21 at 2500 (v2: 1.01), 0.02 at 3200; falls 11.6 at 2500 (v2: 5.9). Action std
rose 0.61 -> 1.14 by iteration 300 (v2: 0.56).

**v4_noise** (v3 + `entropy_coef` 0; job 16196647, 200 iterations, one seed): std 0.50 at iteration 196 vs
0.84 in v3; falls 4.2 vs 6.2, goals for 0.26 vs 0.18 per 20 s. So the entropy bonus is needed for the
blow-up. Large rewards are not: v1 (1 / 1 / 1, older match rules) also reached 0.76.

**Where falls come from.** Play cfg, 1024 envs x 1000 steps, seed 0, no action noise, envs auto-reset.
"Teacher" = the frozen skills driving the learner. "Removed" = opponent moved 60 m away every step.
The frozen skills have no opponent observation.

| per 20 s | falls | goals for | goals against |
|---|---|---|---|
| teacher, rule bot present | 4.19 | 1.46 | 0.93 |
| teacher, opponent removed | 0.64 | 8.02 | 0.00 |
| v2 model_2500, rule bot present | 4.69 | 1.63 | 0.10 |

State 0.5 s before the fall: opponent within 0.8 m (root to root) in 50% of falls, 30% of the time
(teacher); 50% and 34% (model_2500). Within 1 s of a kick: 10% and 14%. Limits: proximity is not measured
contact; removal also removes ball deflections and fallen-opponent obstacles.

**Ball or body?** 2x2: bot-robot contact on/off x bot-ball contact on/off (contact excludes added in the
scene spec; sensors read 0% contact when off). Teacher drives the learner, play cfg, 1024 envs x 1000
steps, no action noise, mean of seeds 0 and 1 (they differ by <= 0.05 falls; standard error <= 0.06 each).

| per 20 s | falls | goals for |
|---|---|---|
| bot touches nothing | 0.58 | 8.06 |
| bot touches the robot only | 1.79 | 4.56 |
| bot touches the ball only | 5.17 | 1.53 |
| both (normal match) | 4.18 | 1.47 |

Normal match, last 1 s before each fall vs all play: the bot had touched the ball in 74% of falls (40% of
the time). So the bot moving the ball is the main cause, body contact the smaller one. Skill training has
robot pushes (`push_robot`) but no event that moves the ball after the reset.
Limits: in "ball only" the bot can stand inside the learner and play the ball through it, so 5.17 may
overstate the ball effect. How a moved ball causes the fall (stepping on it, or a bad
reaction to an unseen ball state) is not measured. Teacher only, not a trained student.

**What PPO optimises.** Same start states (kickoff), return until the first fall, gamma 0.99, 1024 envs,
each policy with its own action std; standard errors <= 0.12.

| return | v2 weights | v3 weights |
|---|---|---|
| model_2500 (attacks), std 0.53 | -1.09 | -1.57 |
| v2 model_9999 (stands), std 0.31 | +2.80 | +0.27 |
| v2 model_9999 at std 0.53 | +0.56 | -2.47 |

v2 weights: standing pays more in all cases. v3 weights: attacking leads at equal noise, standing leads
once it also lowers its noise. Raising gamma to 0.998 widens standing's lead (-3.47 vs +0.33, v3
weights), because the attacker's return ends at its fall (median 2.3 s). The earlier "~14 ahead" was
undiscounted, noise-free and restarted after falls: not what PPO sees.

Inference: the opponent makes the taught attack fall every few seconds, so standing is the better local
choice once the teacher is gone. Test: the same run without an opponent should keep scoring after beta = 0.

## MS-c v5: opponent phased in (built 2026-12-15)

v3 rewards, `entropy_coef` 0, no opponent until iteration 3500 (teacher off at 3000), then the share of
envs with an opponent rises linearly to 1 at 6500 (A36).

New log rows `Match/{goals_for,goals_against,falls}_{opp,solo}`: events per 20 s of play, split by envs
with and without an opponent; 0 when a split is empty. Reference, teacher driving the learner with half the
envs in each split (1024 envs x 1000 steps, seed 0, no action noise):

| per 20 s | goals for, solo | falls, solo | goals for, opp | falls, opp |
|---|---|---|---|---|
| play cfg | 8.09 | 0.57 | 1.47 | 4.08 |
| training cfg (DR, pushes) | 7.73 | 0.77 | 1.45 | 4.33 |

What to read:
1. Iteration 3000-3500, `goals_for_solo`: must hold after the teacher is off. If it drops towards 0, the
   opponent was not the main reason earlier runs stopped attacking; stop the run.
2. Iteration 3500-6500, `goals_for_opp` with `falls_opp`: falls dropping while goals hold = learning to
   cope; both dropping = passive again.

Normalizer: without an opponent its inputs are constant, so their running std goes to 0. Short training
loop (512 envs, opponent phased in over iterations 5-10): largest normalized critic opponent input 52
without a std floor, 4.9 with the floor of 1.0.

## MS-c v5 result (2026-12-16, CARC job 16215891, 10,000 iterations)

Training log (action noise on), averages around each iteration, per 20 s of play:

| iteration | goals for, solo | falls, solo | goals for, opp | goals against, opp | falls, opp |
|---|---|---|---|---|---|
| 3500 (teacher off since 3000) | 10.0 | 0.19 | - | - | - |
| 4250 | - | - | 2.31 | 0.81 | 3.6 |
| 6500 | 11.0 | 0.45 | 2.56 | 0.74 | 3.5 |
| 9500 | - | - | 2.49 | 0.66 | 3.8 |
| 9995 | - | - | 0.19 | 0.60 | 9.9 |

- The attack survives the teacher's removal (the v1-v4 failure is gone).
- Against the opponent nothing improves after ~4250: falls stay at 3.5-3.8. Mean action std was 0.12 at
  3500 and 0.08 at the end, lr at its 1e-5 floor from ~4500. That too little exploration is the cause is
  inferred, not tested.

**Late collapse (iteration 9587).** A simulation blow-up (value loss 7.9e12) corrupted the running obs
normalizer: gyro std 0.74 -> 484, knee / ankle velocity std ~2 -> 1500-1700. Putting model_9500's normalizer
into model_9999 restores 0.72 goals per episode (9999: 0.02; 9500: 0.67; 512 first episodes, no noise).

Fix (A37): observation clips and a +-50 reward clamp. Check: 256 envs, 8 iterations from model_9500, 1e7 rad/s
written into one robot's joints at step 60. Value loss that iteration 5.8e10 without the limits, 6.0 with;
largest growth of any actor normalizer std 241x without, 1x with. One injected kind of blow-up, short run.

**Noise tolerance of model_3500.** Training cfg, 1024 envs, half solo, 1000 steps after 100 warm-up, seed 0,
one run each; action std = max(learned, floor) per joint. Per 20 s:

| std floor | mean std | goals, solo | falls, solo | goals for, opp | goals against, opp | falls, opp |
|---|---|---|---|---|---|---|
| none | 0.12 | 10.06 | 0.18 | 2.01 | 0.93 | 3.88 |
| 0.1 | 0.14 | 9.87 | 0.25 | 2.06 | 0.96 | 3.89 |
| 0.15 | 0.17 | 9.79 | 0.22 | 2.04 | 0.94 | 3.89 |
| 0.2 | 0.21 | 9.48 | 0.28 | 1.94 | 0.95 | 3.86 |
| 0.3 | 0.30 | 8.75 | 0.55 | 1.66 | 1.05 | 3.99 |
| 0.4 | 0.40 | 7.44 | 0.99 | 1.35 | 1.19 | 4.18 |

This shows how much noise the policy tolerates, not that more noise will make it learn.

## v6: self-play with one shared policy (built 2026-12-16, not run yet)

`Joga-Match-Self` (A38). Both robots are the learner; the rule bot is only a test opponent
(`joga-eval-match` loads the checkpoints unchanged).

Checks:
- tests/test_self_play.py: world 1 = world 0 rotated by pi with the robots swapped. Every observation and
  reward term of player two matches player one's over 3 steps. It caught the critic's foot forces, which are
  in world axes and were not mirrored. Also: a fall ends only that player's trajectory, a goal pays one side
  and charges the other, the time limit truncates both.
- Local run, 2048 worlds, 110 iterations from v5 model_3500, seed 42, training log averaged over the first and
  last 22 iterations, per 20 s and player: goals 1.41 -> 1.41 (player one) and 1.41 -> 1.50 (two), falls
  4.22 -> 3.94 and 4.21 -> 3.80, value loss 21 -> 5.6. Shows no collapse; too short to show learning.
- Speed, 2048 worlds, RTX 3070 Ti: 2.6 s per iteration vs 2.1 s for `Joga-Match`, for twice the samples.

What to read: `Match/falls_opp` and `falls_p2_opp` should drop from ~4. `goals_for_opp` and
`goals_against_opp` are the two players' goals, so they stay equal; both falling towards 0 = passive play.
Their difference says nothing about strength: test checkpoints against the rule bot.

## v6 first attempt (2026-12-17, CARC job 16358680, read at iteration ~7480 of 13,500; cancelled, run deleted)

**Blinded inputs.** `OBS_LIMITS` missed `field_pose`, `goals`, `opponent` (and the critic's `foot_height`).
Simulation blow-ups corrupted their running normalizer. Largest std in the actor's normalizer, model_3500 /
4000 / 5000 / 7000: opponent velocity 1 / 83 / 1.6e5 / 6.5e5 m/s; opponent position 1.0 / 1.0 / 852 / 4015 m;
own position 1.1 / 1.1 / 839 / 3843 m; goals 1.8 / 2.0 / 807 / 3121 m. Dividing by these makes the inputs ~0.
Fix: those terms are clipped too (20; foot height 5), and a test fails if an actor/critic term has no limit.
Forced glitch (one robot at 1e6 m and 1e6 m/s, step 60, 256 worlds, 8 iterations from v5 model_3500, seed 0):
largest std growth 37.4x without the new limits, 1.0x with; value loss that iteration 2.8e4 vs 140.

**Training log**, mean over 400-iteration blocks, per 20 s and player, with action noise: falls 3.86 (3500-3900),
4.33, then 3.48-3.55 (4300-5900), 3.94 (7100+). Goals 1.50, 1.27 (4300), 1.77 (7100+). That falls rose again
because the inputs were lost is an inference; the rerun with the fix tests it.

**Against the rule bot** (`joga-eval-match`, 1024 envs, first episode each, no noise, no DR, seed 0; an episode
ends at the learner's fall or 20 s), model_3500 / 5000 / 7000: goals for 0.66 / 0.91 / 1.16, against 0.25 /
0.25 / 0.22, ended by a fall 98.5 / 90.9 / 90.1 %, mean length 5.7 / 7.5 / 7.7 s. One seed; weak opponent.

## v6 result (2026-12-17, CARC job 16445581, cancelled at iteration ~11,200 of 13,500)

The input limits held: largest normalizer std ratio to model_3500 is 5.4 at model_11000 (critic).

**It learned to fall before conceding.** A fall cost 5 and ended that player's trajectory, so a goal conceded
just after it (-20) was never charged. Training log, per 20 s and player, 400-iteration blocks: falls 3.7 ->
9.3, goals 1.5 -> 4.9. Self-play diagnostic, 384 worlds, 400 steps (8 s) after 50 warm-up steps, play cfg, no
action noise, seed 0, v5 model_3500 / v6 7000 / v6 11000:
- goals whose conceder fell within the 1 s before: 34 / 76 / 94 % (11000 with noise 0.2: 92 %)
- falls followed by conceding within 1 s: 14 / 40 / 68 %
- falls with no own ball touch since that robot's last restart: 39 / 57 / 82 %
- falls with the robots < 0.8 m apart: 43 / 25 / 9 %
The timing is measured; that the ending rule causes it is an inference, tested by v7.

**Against the rule bot** (`joga-eval-match`, 1024 envs, first episode, no noise, no DR, seed 0), 5000 / 7000 /
9000 / 11000: goals for 1.65 / 1.88 / 1.39 / 1.67, against 0.11 / 0.07 / 0.02 / 0.02, mean length 6.9 / 5.7 /
3.4 / 3.8 s. Goals against are flattered: the episode ends at the learner's fall.

## v7: a fall no longer ends the trajectory (built 2026-12-17, not run yet)

A fall still costs 5 and respawns the robot, but only the 20 s limit ends a trajectory, so later goals are
charged to the robot that fell. Restarts from v5 model_3500. Not closed: the respawn is always in the robot's
own half, so falling could still pay as a quick way back to defend. Rerun the diagnostic above to check.

## Open pitch, 12 x 6 m (built 2026-12-17, user decision, A39; not trained yet)

Replaces v7 on the walled pitch. Why: the student shot from anywhere instead of dribbling. Ball distance to the
goal centre at the scorer's last hard foot touch (> 5 N), median over goals, player one, play cfg, no noise, seed
0, 256 worlds, 350-600 steps: teacher alone 2.3 m, v5 model_3500 alone 2.5 m, the same in self-play 2.5 m, v6
model_7000 in self-play 3.0 m. Kickoff is ~3 m from the goal and the selector shot from < 3 m, so the teacher
itself hardly dribbled. Rebounds were not it: a wall bounce between last touch and goal in 0 % (v5 alone, 1032
goals) and 3 % (v6, 319 goals). Light dribble touches are under 5 N, so touch counts are not reported.

Teacher alone on the new pitch (256 worlds, 750 steps, 728 goals): last touch
1.25 m from the goal (10/90 %: 1.04 / 1.52), 3.8 goals, 0.44 falls and 0.00 balls out per 20 s. The ball starts
~6 m out, so it is carried ~4.7 m.

**Discount.** Training rewards, alone, no noise, 256 worlds, return over 1100 steps: the teacher's mean
discounted return at kickoff is 3.3 / 10.2 / 19.1 for gamma 0.99 / 0.995 / 0.997. Standing perfectly still earns
at most upright + pose = 2 per s, i.e. 4.0 / 8.0 / 13.3 (a bound, not a measurement: the zero action falls). So
gamma is 0.995 for the match tasks. That the student would have stood still at 0.99 is an inference.

Plan: solo stage `Joga-Match` to iteration 3500 (before the rule bot appears), then `Joga-Match-Self` from it.
Rates per episode are now per 30 s; nothing is comparable with v1-v6.

## Open

- Open-pitch solo stage, then self-play: does the student dribble, and does the diving stop? Fallback for falls: random ball knocks. Fallback for cycling or passivity: past copies as opponents.
- Rule-bot fall rate (~5–6 per 20 s): a weak, fragile opponent.
- MS-d: snapshot pool + Elo. Not built.
- The rule-bot fall rate, and the dribble fine-tune on a wider reset range if
  MS-c stalls in far-ball states.
