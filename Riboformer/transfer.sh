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

# 5. Copy xc.txt to transfer subdirectories (preserves original model_prediction.txt)
mkdir ../datasets/marmo_trascripts/YO1/transfer/
cp ../datasets/marmo_trascripts/YO1/xc.txt ../datasets/marmo_trascripts/YO1/transfer/
mkdir ../datasets/marmo_trascripts/YO2/transfer/
cp ../datasets/marmo_trascripts/YO2/xc.txt ../datasets/marmo_trascripts/YO2/transfer/
mkdir ../datasets/marmo_trascripts/YO3/transfer/
cp ../datasets/marmo_trascripts/YO3/xc.txt ../datasets/marmo_trascripts/YO3/transfer/
mkdir ../datasets/marmo_trascripts/O1/transfer/
cp ../datasets/marmo_trascripts/O1/xc.txt ../datasets/marmo_trascripts/O1/transfer/
mkdir ../datasets/marmo_trascripts/O2/transfer/
cp ../datasets/marmo_trascripts/O2/xc.txt ../datasets/marmo_trascripts/O2/transfer/
mkdir ../datasets/marmo_trascripts/O3/transfer/
cp ../datasets/marmo_trascripts/O3/xc.txt ../datasets/marmo_trascripts/O3/transfer/

# 6. Run transfer.py for each pair (outputs to transfer/ subdirectories)
#python transfer.py -i marmo_trascripts/YO1/transfer -m marmo_model/YO1
python transfer.py -i marmo_trascripts/YO2/transfer -m marmo_model/YO1
#python transfer.py -i marmo_trascripts/YO3/transfer -m marmo_model/YO3
#python transfer.py -i marmo_trascripts/O1/transfer -m marmo_model/O1
python transfer.py -i marmo_trascripts/O2/transfer -m marmo_model/O1
#python transfer.py -i marmo_trascripts/O3/transfer -m marmo_model/O3

#echo "Transfer predictions saved in YO1/transfer/, YO2/transfer/, YO3/transfer/"
