#!/bin/bash
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --time=70:58:58
#SBATCH --job-name=run_mol
#SBATCH --cpus-per-task=1
#SBATCH --ntasks=48
#SBATCH --output=o_run_mol.%j
#SBATCH --error=e_run_mol.%j
srun vasp_std
exit