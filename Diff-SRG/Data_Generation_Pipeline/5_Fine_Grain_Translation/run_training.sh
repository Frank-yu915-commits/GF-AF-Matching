#!/bin/bash

# 激活 conda 环境
source ~/anaconda3/etc/profile.d/conda.sh
conda activate encoderdecoder_clean

# 设置 CUDA 库路径
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

# 运行训练脚本
python custom_train_encoder_decoder.py "$@"
