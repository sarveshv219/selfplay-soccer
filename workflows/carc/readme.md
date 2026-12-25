# USC CARC Discovery — joga

Adapted from vibe's `workflows/carc` (`/mnt/ssd500/gyms2/vibe-distill/workflows/carc`). There's
no container: mjlab is pure pip wheels, so the setup is a uv venv on `/scratch1` plus `sbatch`.
joga has no git remote, so the code travels by `rsync` and the venv is rebuilt from `uv.lock`.

| tool | what |
|---|---|
| `scout.py` | login-node traffic scout → ranked (gpu, count) ask (copied from vibe unchanged) |
| `train.sh` | push / setup / bench / submit / sweep / pull |
| `runs.tsv` | example manifest |

## Once

```bash
# local
bash workflows/carc/train.sh push                 # CARC_USER=<login> if it differs from $USER

# CARC, on a COMPUTE node (the login cgroup kills big installs)
salloc -p main -c 8 --mem=32G -t 2:00:00
cd /scratch1/$USER/joga && bash workflows/carc/train.sh setup
```

Re-run `push` after every code change. Re-run `setup` only when `uv.lock` changes. The venv
(`/scratch1/$USER/venvs/joga`) and `logs/` sit outside what `push --delete` mirrors.

## Loop

```bash
python3 workflows/carc/scout.py                    # which gpu starts soonest; l40s ≫ a40 > a100 for MJWarp
bash workflows/carc/train.sh submit -g l40s -t 48 -i 30000 -- Joga-Dribble m2_paper
bash workflows/carc/train.sh bench -g l40s -- --num-envs 4096 8192 16384   # optional, 1 h: steps/s + VRAM
bash workflows/carc/train.sh sweep  -g l40s -t 48 -i 30000 --manifest workflows/carc/runs.tsv
bash workflows/carc/train.sh pull                  # local: logs back into logs/rsl_rl, logs/slurm
```

Flags: `-g` gpu type (l40s) · `-t` hours (48, the CARC max) · `-e` num_envs (16384, Table I) · `-i` max
iterations (30000) · `-l` logger (tensorboard; `wandb` needs `wandb login` on CARC) · `-p`
partition (gpu) · `-A` account · `--dry-run` prints the command and does nothing. Anything after
`--` is `TASK RUN_NAME [mjlab tyro overrides]`. A repeated override flag takes its last value
(checked with tyro). Seed: `--agent.seed` (default 42); mjlab's `train` copies it
over `--env.seed`, so the latter does nothing.

## Monitor

```bash
tail -f logs/slurm/<JID>/train.out           # sweep elements: logs/slurm/<JID>_<i>/
srun --jobid=<JID> --overlap nvidia-smi
```

Healthy means `train.out` ticks `Learning iteration`. Checkpoints go to
`logs/rsl_rl/joga_dribble/<ts>_<RUN_NAME>/`.

## Notes carried over from vibe

- MJWarp is FP32 CUDA-core bound: L40S (91.6 TF) ≫ A40 (37.4) > A100 (19.5).
- Billing per hour = CPU×1 + Mem(GB)×0.25 + l40s×8. The default ask is 4 CPU + 24 GB.
- `--constraint=l40s` silently breaks scheduling; use `--gres` only, as `train.sh` does.
- Warp's JIT cache is at `/scratch1/$USER/cache/warp`. The first job compiles; later jobs reload.
- vibe measured that reward per iteration is nearly flat from 4096 to 16384 envs on its task
  (`docs/infra_optimization.md`). That was a dense-reward tracking task. joga defaults to the
  paper's 16384 instead.
- 48 h is the cap. A timeout keeps every 500-iteration checkpoint; continue with `submit ...
  --agent.resume True --agent.load-run <ts>_<RUN_NAME>`, which also restores the curriculum
  step counter (mjlab `MjlabOnPolicyRunner.load`).
