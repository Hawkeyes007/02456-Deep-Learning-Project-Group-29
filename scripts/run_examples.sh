#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../src"

mkdir -p ../ckpt ../reports

# CIFAR-10 classification
python train.py --task cls --dataset cifar10 --epochs 15 --batch-size 128 --lr 1e-3 --save ../ckpt/cifar_cnn.pt
python evaluate.py --task cls --dataset cifar10 --ckpt ../ckpt/cifar_cnn.pt --cp aps  --alpha 0.1
python evaluate.py --task cls --dataset cifar10 --ckpt ../ckpt/cifar_cnn.pt --cp raps --alpha 0.1 --lambda-raps 0.5

# California Housing regression
python train.py --task reg --dataset calhousing --epochs 30 --batch-size 256 --lr 2e-3 --save ../ckpt/cal_mlp.pt
python evaluate.py --task reg --dataset calhousing --ckpt ../ckpt/cal_mlp.pt --cp split --alpha 0.1
python evaluate.py --task reg --dataset calhousing --ckpt ../ckpt/cal_mlp.pt --cp cqr   --alpha 0.1

# OGBG-MOLHIV graph classification (GNN)
python train.py --task gcls --dataset ogbg-molhiv --epochs 30 --batch-size 64 --lr 1e-3 --save ../ckpt/molhiv_gin.pt
python evaluate.py --task gcls --dataset ogbg-molhiv --ckpt ../ckpt/molhiv_gin.pt --cp aps  --alpha 0.1
python evaluate.py --task gcls --dataset ogbg-molhiv --ckpt ../ckpt/molhiv_gin.pt --cp raps --alpha 0.1 --lambda-raps 0.2
