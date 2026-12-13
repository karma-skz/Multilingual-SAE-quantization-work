#!/bin/bash
# CPU job for the Q3 lid + analysis stages (the login node has a 2 GB memory cgroup and OOM-kills the GlotLID stage; u22-cpu is not allowed for -A nlp, so u22 without gres). sbatch -A nlp scripts/g0/srw_ada/q3_lid_cpu.sbatch   (from the snapshot or anywhere; paths are absolute)
#SBATCH -A nlp
#SBATCH -p u22
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH -J q3lid
#SBATCH -o /home2/karma/duan-verify/logs/%x-%j.out
echo "node $(hostname) job $SLURM_JOB_ID"
bash /home2/karma/duan-verify/phase1/repo_srw_20261208f/scripts/g0/srw_ada/q3_lid_chain.sh
echo "chain exit $?"
