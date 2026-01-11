#!/bin/bash


ckpt_dir=exp
gpus=0

python -B ./train.py \
    --gpu_ids=$gpus \
    --tr_file=../datasets/train/ \
    --cv_file=../datasets/cv/ \
    --ckpt_dir=$ckpt_dir \
    --logging_period=1000 \
    --clip_norm=5.0 \
    --lr=0.001 \
    --batch_size=32 \
    --max_n_epochs=10 \
    --model_version=v1