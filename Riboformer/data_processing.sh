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
#python data_processing.py -d ../datasets/marmo_trascripts/ -r MCHLY4-Young_1_2830 -t MHCLO4-Old_1_2830 --psite 15 -th 0
#python data_processing.py -d ../datasets/marmo_trascripts/ -r MHCLY2-Young_1_2830 -t MHCLO2-Old_1_2830 --psite 15 -th 0
#python data_processing.py -d ../datasets/marmo_trascripts/ -r MCHLY3-Young_1_2830 -t MHCLO3-Old_1_2830 --psite 15 -th 0
#python data_processing.py -d ../datasets/marmo_trascripts/ -r MHCLO4-Old_1_2830 -t MHCLO4-Old_1_1416 --psite 15 -th 0
#python data_processing.py -d ../datasets/marmo_trascripts/ -r MHCLO3-Old_1_2830 -t MHCLO3-Old_1_1416 --psite 15 -th 0
#python data_processing.py -d ../datasets/marmo_trascripts/ -r MHCLO2-Old_1_2830 -t MHCLO2-Old_1_1416 --psite 15 -th 0
#python data_processing.py -d ../datasets/marmo_trascripts/YO1/ -r Young1-Young1_2830 -t Old1-Old1_2830 --psite 15 -th 0
#python data_processing.py -d ../datasets/marmo_trascripts/YO2/ -r Young2-Young1_2830 -t Old2-Old1_2830 --psite 15 -th 0
#python data_processing.py -d ../datasets/marmo_trascripts/YO3/ -r Young3-Young1_2830 -t Old3-Old1_2830 --psite 15 -th 0
#python data_processing.py -d ../datasets/marmo_trascripts/O1/ -r Old1-Old1_2830 -t Old1-Old1_1418 --psite 15 -th 0
#python data_processing.py -d ../datasets/marmo_trascripts/O2/ -r Old2-Old1_2830 -t Old2-Old1_1418 --psite 15 -th 0
python data_processing.py -d ../datasets/marmo_trascripts/O3/ -r Old3-Old1_2830 -t Old3-Old1_1418 --psite 15 -th 0
