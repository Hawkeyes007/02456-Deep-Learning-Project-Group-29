# Deep Learning Project: Conformal Prediction

This project implements reliable uncertainty estimation for neural networks using conformal prediction on:

- Image classification (CIFAR-10, CNN, APS/RAPS)
- Regression (California Housing, MLP, Split CP + CQR)
- Graph classification (OGBG-MOLHIV, GNN (GIN), APS/RAPS)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

Run examples
cd src
bash ../scripts/run_examples.sh

Or run individual tasks, e.g.:
cd src

# CIFAR-10 classification
python train.py   --task cls  --dataset cifar10      --epochs 15 --batch-size 128 --lr 1e-3 --save ../ckpt/cifar_cnn.pt
python evaluate.py --task cls --dataset cifar10 --ckpt ../ckpt/cifar_cnn.pt --cp aps  --alpha 0.1
python evaluate.py --task cls --dataset cifar10 --ckpt ../ckpt/cifar_cnn.pt --cp raps --alpha 0.1 --lambda-raps 0.5

# California Housing regression
python train.py   --task reg  --dataset calhousing   --epochs 30 --batch-size 256 --lr 2e-3 --save ../ckpt/cal_mlp.pt
python evaluate.py --task reg --dataset calhousing --ckpt ../ckpt/cal_mlp.pt --cp split --alpha 0.1
python evaluate.py --task reg --dataset calhousing --ckpt ../ckpt/cal_mlp.pt --cp cqr   --alpha 0.1

# Graph classification (OGBG-MOLHIV, GNN)
python train.py   --task gcls --dataset ogbg-molhiv  --epochs 30 --batch-size 64 --lr 1e-3 --save ../ckpt/molhiv_gin.pt
python evaluate.py --task gcls --dataset ogbg-molhiv --ckpt ../ckpt/molhiv_gin.pt --cp aps  --alpha 0.1
python evaluate.py --task gcls --dataset ogbg-molhiv --ckpt ../ckpt/molhiv_gin.pt --cp raps --alpha 0.1 --lambda-raps 0.2

Plots are saved in reports/, checkpoints in ckpt/.
