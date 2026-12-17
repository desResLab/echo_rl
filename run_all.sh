#!/bin/bash
# One-shot submission of the whole pipeline on the Notre Dame CRC (UGE/SGE).
#   bash run_all.sh              # everything
#   EPISODES=200 SEEDS_MAIN=2 SEEDS_SUB=1 DAYS=30 BOOT_N=5 bash run_all.sh   # quick dry run first!
# Output: runs/ (models), results/ (per-day CSVs), tables/ (stats, LaTeX), figures/ (PDF), logs/
set -euo pipefail
cd "$(dirname "$0")"
EPISODES=${EPISODES:-30000}; SEEDS_MAIN=${SEEDS_MAIN:-10}; SEEDS_SUB=${SEEDS_SUB:-10}
DAYS=${DAYS:-365}; MIP_DAYS=${MIP_DAYS:-365}; MIP_DAYS_SCARCE=${MIP_DAYS_SCARCE:-100}; BOOT_N=${BOOT_N:-50}; RUN_EVENT=${RUN_EVENT:-1}
SEEDS_GAMMA=${SEEDS_GAMMA:-3}   # ablation: event, base state, normal, gamma 0.999
SEEDS_SENS=${SEEDS_SENS:-5}     # sensitivity scenarios (agents trained in each scenario): event, base state, normal resources
DATA=${DATA:-"data/Whiteboard Data-Training.xlsx"}
# outputs of an earlier round are moved aside (never deleted) so no stale model or result can be mixed in
if [ -n "$(ls -A runs results 2>/dev/null)" ]; then
  ARCH=archive_$(date +%Y%m%d_%H%M); mkdir -p "$ARCH"
  for d in runs runs_ablation runs_sens results tables figures logs jobs days; do [ -e "$d" ] && mv "$d" "$ARCH/"; done
  [ -e outputs.tgz ] && mv outputs.tgz "$ARCH/"
  echo "earlier outputs moved to $ARCH/"
fi
mkdir -p jobs logs runs runs_ablation runs_sens results tables figures days data/out
source crc/env.sh 2>/dev/null || true
python -c "import torch, simpy, ortools, sklearn, openpyxl" 2>/dev/null \
  || { echo "Python environment not found or incomplete: run  bash crc/setup_env.sh  first"; exit 1; }
command -v qsub >/dev/null || { echo "qsub not found: run this on a CRC front end (e.g. crcfe01)"; exit 1; }

echo "[0] data preparation (runs here, < 1 min)"
python data_prep.py "$DATA" data/out > data/out/data_prep.log

echo "[1] training job list"
: > jobs/train_jobs.txt
for dec in minute event; do
  [ "$dec" = event ] && [ "$RUN_EVENT" != 1 ] && continue
  for obs in base augmented; do
    for s in $(seq 0 $((SEEDS_MAIN-1))); do echo "--setting normal --obs $obs --decision $dec --seed $s --episodes $EPISODES --out runs" >> jobs/train_jobs.txt; done
    for set in scarce abundant; do
      for s in $(seq 0 $((SEEDS_SUB-1))); do echo "--setting $set --obs $obs --decision $dec --seed $s --episodes $EPISODES --out runs" >> jobs/train_jobs.txt; done
    done
  done
done
for s in $(seq 0 $((SEEDS_GAMMA-1))); do echo "--setting normal --obs base --decision event --gamma 0.999 --seed $s --episodes $EPISODES --out runs_ablation --name g0999" >> jobs/train_jobs.txt; done
# train the main RL configuration in every sensitivity scenario except reservation spacing (affects P5/P6 only)
SENS_RT=$(python -c "from config import SENSITIVITY; print(' '.join(v for v in SENSITIVITY if not v.startswith('spacing')))")
for v in $SENS_RT; do for s in $(seq 0 $((SEEDS_SENS-1))); do
  echo "--setting normal --sens $v --obs base --decision event --seed $s --episodes $EPISODES --out runs_sens" >> jobs/train_jobs.txt
done; done
NT=$(wc -l < jobs/train_jobs.txt)
TJ=$(qsub -terse -t 1-$NT crc/train.job | cut -d. -f1); echo "    $NT training jobs: $TJ"

echo "[2] day export + perfect-information bound (independent of training)"
: > jobs/mip_cmds.txt
for set in normal scarce; do
  ND=$MIP_DAYS; [ "$set" = scarce ] && ND=$MIP_DAYS_SCARCE   # scarce days are rarely solved to optimality
  python evaluate.py --setting $set --days $ND --export_days days/$set
  for c in $(seq 0 10 $((ND-1))); do
    echo "python mip_bound.py --days days/$set --start $c --stop $((c+10)) --out results/mip_parts/${set}_$c.csv" >> jobs/mip_cmds.txt
  done
done
NM=$(wc -l < jobs/mip_cmds.txt)
MJ=$(qsub -terse -t 1-$NM crc/cmd.job jobs/mip_cmds.txt | cut -d. -f1); echo "    $NM MIP jobs: $MJ"

echo "[3] evaluation job list (starts after training)"
E="python evaluate.py --days $DAYS --rules all"
: > jobs/eval_cmds.txt
echo "$E --setting normal --models 'runs/normal_*' --out results/normal.csv" >> jobs/eval_cmds.txt
for set in scarce abundant; do   # agents trained in each setting + normal-trained agents (zero-shot)
  echo "$E --setting $set --models 'runs/${set}_*' --out results/$set.csv" >> jobs/eval_cmds.txt
  echo "python evaluate.py --days $DAYS --rules P1,P2 --setting $set --models 'runs/normal_*' --out results/${set}_zeroshot.csv" >> jobs/eval_cmds.txt
done
for v in $(python -c "from config import SENSITIVITY; print(' '.join(SENSITIVITY))"); do
  echo "$E --setting normal --sens $v --models 'runs/normal_*' --out results/sens_$v.csv" >> jobs/eval_cmds.txt
done
for s in $(seq 0 $((SEEDS_MAIN-1))); do for obs in base augmented; do for dec in minute event; do
  [ "$dec" = event ] && [ "$RUN_EVENT" != 1 ] && continue
  echo "python state_compare.py --run runs/normal_${obs}_${dec}_s$s --days 50 --out results/state_compare/normal_${obs}_${dec}_s$s.csv" >> jobs/eval_cmds.txt
done; done; done
echo "python evaluate.py --setting normal --refit data/out/data_summary.json --boot data/out/input_bootstrap.json --boot_n $BOOT_N --days 100 --rules P1,P2,P3,P4,P5_a1_b0.5,P6_a1_b1.0 --models 'runs/normal_*' --out results/bootstrap.csv" >> jobs/eval_cmds.txt
for v in $SENS_RT; do   # agents trained in the scenario, paired with policy 2 in the same scenario
  echo "python evaluate.py --days $DAYS --rules P2 --setting normal --sens $v --models 'runs_sens/normal+${v}_base_event_s*' --out results/sensrt_$v.csv" >> jobs/eval_cmds.txt
done
[ "$SEEDS_GAMMA" -gt 0 ] && echo "python evaluate.py --days $DAYS --rules P2 --setting normal --models 'runs_ablation/normal_base_event_*_g0999' --out results/ablation_gamma.csv" >> jobs/eval_cmds.txt
NE=$(wc -l < jobs/eval_cmds.txt)
EJ=$(qsub -terse -hold_jid $TJ -t 1-$NE crc/cmd.job jobs/eval_cmds.txt | cut -d. -f1); echo "    $NE evaluation jobs: $EJ"

echo "[4] statistics and tables (after evaluation and MIP); figures are made offline with plots.py"
cat > jobs/post_cmds.sh <<POST
set -x
mkdir -p results/mip_parts
for set in normal scarce; do python -c "import pandas as pd,glob; pd.concat(pd.read_csv(f) for f in sorted(glob.glob('results/mip_parts/\${set}_*.csv'))).to_csv('results/mip_\$set.csv',index=False)"; done
for set in normal scarce abundant; do
  python stats.py --results results/\$set.csv --mip results/mip_\$set.csv --runs "runs/\${set}_*" --out tables/\$set
done
python stats.py --sens "results/sens_*.csv" --out tables/sensitivity
python stats.py --sens "results/sensrt_*.csv" --out tables/sensitivity_retrained
python stats.py --boot results/bootstrap.csv --out tables/bootstrap
[ -e results/ablation_gamma.csv ] && python stats.py --results results/ablation_gamma.csv --out tables/ablation_gamma
for set in scarce abundant; do python stats.py --results results/\${set}_zeroshot.csv --out tables/\${set}_zeroshot; done
tar czf outputs.tgz tables results/*.csv results/state_compare data/out/data_summary.json runs/*/meta.json runs/*/val.csv runs/*/curve.csv runs_ablation/*/meta.json runs_ablation/*/val.csv runs_ablation/*/curve.csv runs_sens/*/meta.json runs_sens/*/val.csv runs_sens/*/curve.csv
POST
PJ=$(qsub -terse -hold_jid $EJ,$MJ crc/post.job | cut -d. -f1); echo "    post-processing job: $PJ"
echo "Done. Monitor with: qstat -u \$USER   Final bundle: outputs.tgz"
