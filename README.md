# selfplay-soccer

1v1 humanoid soccer on a simulated 29-DoF Unitree G1, trained with reinforcement learning in
[mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp, GPU-parallel). It starts as a
reimplementation of MIT's *Joga* recipe: separate skill experts are distilled into one match policy.
It then goes further, to two-player self-play with a single shared policy.

Simulation only. The Python package is named `joga` after the paper it starts from.

## Pipeline

| Stage | Task id | What it learns |
|---|---|---|
| 1. Dribble expert | `Joga-Dribble` | Move the ball along a commanded velocity |
| 2. Shoot expert | `Joga-Shoot`, `Joga-Shoot-Dsc` | Strike the ball to a commanded heading and speed. `-Dsc` starts half its episodes from states the dribbler actually reaches (distributional skill chaining) |
| 3. Solo match | `Joga-Match` | One student policy (29 joint targets) imitates a teacher: the two frozen experts plus a hand-written selector. The teacher fades out, PPO takes over, and a rule-based opponent built from the same experts is then phased in |
| 4. Self-play | `Joga-Match-Self` | One shared policy controls both robots and learns from both sides of every match |

### Self-play design

- **Shared policy, mirrored view:** player two observes the pitch rotated by π. The same network
  plays either side, and every world gives two trajectories.
- **Zero-sum possession, capped below a goal:** holding the ball is rewarded, but it can never be worth more than
  scoring.
- **Potential-based approach shaping:** this reward leaves the optimal policy unchanged. Its discount is the same as PPO's
  (γ = 0.995, so a goal about 5 s away still outweighs standing still).
- **Falls respawn the robot without ending its trajectory:** falling costs a penalty, and it can't
  be used to avoid a goal conceded straight after.
- **Open 12 × 6 m pitch, no walls:** the last robot to touch the ball before it goes out is
  penalised, and the opponent restarts with a free kick from the line (a corner over the goal line).
  This rewards dribbling and close-range finishing over long shots and wall rebounds.
- **Bounded observations:** every learned input is limited, so simulator glitches can't corrupt
  the running normalisation statistics.

## Results so far

All results are from simulation. The method behind each number is written up in [notes/](notes/).

- **Dribble:** follows the commanded ball velocity at 88% of command speed, falling in under 1% of
  episodes ([notes/M2.md](notes/M2.md)).
- **Shoot:** strikes in ≥ 99.5% of first episodes from both standing and dribble starts. Median
  heading error is ≤ 1.2° and the median speed ratio is 1.00 at 6–12 m/s ([notes/M4.md](notes/M4.md)).
- **Solo match student:** tested alone on the 12 × 6 m pitch, with no exploration noise, 256 worlds and 15 s.
  - It scores 5.6 goals per 20 s; the teacher scores 3.8.
  - The median ball distance to goal at its last touch is 1.4 m, and 98% of goals come from inside 2 m, after carrying the ball from midfield.
  - Details are in [notes/MS.md](notes/MS.md).
- **Self-play:** in progress, with no evaluated result yet.

## Setup

Requires Linux, an NVIDIA GPU (driver ≥ 525), Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
uv run list-envs        # shows the Joga-* tasks
uv run pytest           # contract and environment tests
uv run joga-smoke       # builds every task and steps it
```

## Training

Training uses mjlab's `train` entry point. The full runs used 16,384 parallel worlds on an L40S. Smaller
GPUs work with fewer worlds.

```bash
uv run train Joga-Dribble --env.scene.num-envs 16384 --agent.max-iterations 30000
uv run joga-collect-bank --help   # dribble states for Joga-Shoot-Dsc
uv run train Joga-Shoot-Dsc --env.scene.num-envs 16384 --agent.max-iterations 20000
```

The match tasks load the frozen experts from `data/skills/dribble.pt` and `data/skills/shoot.pt`:

```bash
uv run train Joga-Match --env.scene.num-envs 16384 --agent.max-iterations 3500
uv run train Joga-Match-Self --env.scene.num-envs 16384 --agent.max-iterations 10000 \
  --agent.resume True --agent.load-run <solo run folder> --agent.load-checkpoint model_3499.pt
```

Slurm launch scripts for the USC CARC cluster are in [workflows/carc/](workflows/carc/).

## Watch and evaluate

```bash
uv run joga-play Joga-Match-Self --num-envs 1 --checkpoint-file <path/to/model.pt>
uv run joga-eval-match --help      # goals, falls and episode length against the rule bot
uv run joga-eval-strike --help     # shooting accuracy
```

## Layout

```
src/joga/
  core/      task-agnostic pieces: actions, observations, PPO and distillation (rl.py), two-player wrapper
  assets/    G1, ball, pitch and goals
  tasks/     dribble/, strike/, match/: one config per skill
  cli/       joga-* executables
tests/       layer contract, rewards, match rules, self-play
notes/       per-milestone results
PLAN.md        design and milestones
ASSUMPTIONS.md values the paper leaves unspecified, and what was chosen
```

## Differences from the paper

- The ball position is given to the policy directly. The paper's head-camera perception (active vision) is deferred.
- The actuated neck is dropped.
- The 1v1 self-play stage is this project's own extension.

Every other unspecified value is listed in [ASSUMPTIONS.md](ASSUMPTIONS.md).
