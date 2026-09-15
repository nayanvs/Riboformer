#!/bin/bash
#SBATCH --job-name=ribo_gpu
#SBATCH --output=ribo_train_%j.out
#SBATCH --error=ribo_train_%j.err
#SBATCH --partition=gpu
#SBATCH --account=RB260003
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00

# 1. Load your miniconda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate riboformer

# 2. Bind TensorFlow to the exact CUDA 11.2 / cuDNN 8.1 binaries you just installed
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

# 3. Navigate to the execution folder
cd /lustre/home/nayan/Riboformer/Riboformer

# 4. CPU thread fallback limit safety
export OMP_NUM_THREADS=8

# 5. Run the training pipeline
#python training.py -e 15 -l 0.0001 -s 0.7 -b 64 --save -i marmo_trascripts/O1 -o marmo_model/O1
#python training.py -e 15 -l 0.0001 -s 0.7 -b 64 --save -i marmo_trascripts/O2 -o marmo_model/O2
#python training.py -e 15 -l 0.0001 -s 0.7 -b 64 --save -i marmo_trascripts/O3 -o marmo_model/O3
#python training.py -e 15 -l 0.0001 -s 0.7 -b 64 --save -i marmo_trascripts/YO1 -o marmo_model/YO1
#python training.py -e 15 -l 0.0001 -s 0.7 -b 64 --save -i marmo_trascripts/YO2 -o marmo_model/YO2
python training.py -e 15 -l 0.0001 -s 0.7 -b 64 --save -i marmo_trascripts/YO3 -o marmo_model/YO3
