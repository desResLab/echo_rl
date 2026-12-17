# echo_rl

Simulation, rule-based policies, Dueling Double DQN and perfect-information lower bound for
sonographer/room allocation in the LPCH pediatric echocardiography laboratory.
One simulator (`echo_env.py`) is shared by all policies; every comparison is paired on common test days.

## Layout

| File | Role |
|---|---|
| `config.py` | All parameters: settings (normal / scarce / abundant), sensitivity variants, seed ranges |
| `echo_env.py` | Unified simulator (rule-based and RL), common random numbers, observation, reward |
| `rule_policies.py` | Rule-based Policies 1–6 |
| `metrics.py` | Day-level metrics (waiting-time definitions, quotas, JACC QI metrics) |
| `agent.py` | Dueling Double DQN, masked targets, sum-tree prioritized replay |
| `train.py` | Train one agent: `--setting --obs base|augmented --decision minute|event --seed` |
| `evaluate.py` | Evaluate rules and agents on test days, sensitivity variants, input bootstrap; export days |
| `state_compare.py` | Agent vs Policy 2 decisions on identical states (paper Section 7) |
| `mip_bound.py` | Perfect-information (wait-and-see) lower bound per day, OR-Tools CP-SAT |
| `stats.py` | Paired bootstrap CIs, Wilcoxon tests, seed IQM, MIP gaps, LaTeX tables |
| `plots.py` | Quick-look figures from the CSV outputs |
| `tools/make_figs.py` | Result figures from `outputs.tgz` |
| `tools/input_figs.py`, `tools/sample_flow_fig.py`, `tools/fetal_schedule_fig.py` | Data and model-input figures |
| `data_prep.py` | Whiteboard data: sample flow, no-show definition, input fits, input bootstrap |
| `gym_env.py` | Gymnasium wrapper (`EchoLab-v0`) with parameter overrides; optional, not used by the pipeline |
| `tests/` | Invariants (CRN, feasibility, masks) |
| `run_all.sh`, `crc/` | One-shot submission on the Notre Dame CRC (UGE) |

## Quick start

```bash
pip install -r requirements.txt
python tests/test_env.py                                   # invariants
python train.py --setting normal --seed 0 --episodes 30000 --out runs
python evaluate.py --setting normal --days 365 --rules all --models "runs/normal_*" --out results/normal.csv
python stats.py --results results/normal.csv --out tables/normal
```

## Changing parameters

Any configuration entry can be overridden from the command line (nested dicts are merged key by key;
misspelled keys raise an error). Use `--name` so the run directory does not collide with the main runs.

```bash
python train.py --setting normal --decision event --seed 0 \
    --override '{"noshow": 0.2, "reward": {"idle": 5}}' --name ns20_idle5
python evaluate.py --setting normal --override '{"noshow": 0.2}' --models "runs/*_ns20_idle5" --out results/ns20.csv
```

Or through Gymnasium:

```python
import gymnasium as gym, gym_env
env = gym.make("EchoLab-v0", setting="scarce", obs_mode="augmented", decision="event",
               overrides={"noshow": 0.2, "duration": {"scale": 1.2}})
obs, info = env.reset(seed=950_000_000)        # seed = day; info["action_mask"] lists valid actions
obs, r, terminated, truncated, info = env.step(0)
```

## Full pipeline on the CRC

```bash
cp "Whiteboard Data-Training.xlsx" data/      # the de-identified records at the repository root
EPISODES=200 SEEDS_MAIN=2 SEEDS_SUB=1 DAYS=30 BOOT_N=5 bash run_all.sh   # dry run (~1 h)
bash run_all.sh                                                         # full run
```

`run_all.sh` submits, with dependencies: training array → evaluation array → statistics/figures,
and in parallel the day export and MIP array. Defaults: 30 000 episodes; 10 seeds per configuration in every setting,
per-minute and event-driven decisions (`RUN_EVENT=0` to skip the latter); both observation types; 365 test days;
100 MIP days; 50 input-bootstrap replicates. Everything ends up in `outputs.tgz`.

## Seeds

Training days `10_000_000 + 1_000_000·seed + episode`, validation days `900_000_000 + i` (i < 50,
checkpoint selection by mean penalty), test days `950_000_000 + i`. The three ranges never overlap.
