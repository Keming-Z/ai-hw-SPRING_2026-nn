# MNIST Neural Network Image Recognition

This project trains and tests small image recognition neural networks on MNIST.

## Dataset Sources

This repo supports two MNIST loading methods:

1. Torchvision MNIST  
   https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html

2. HuggingFace MNIST  
   https://huggingface.co/datasets/ylecun/mnist

The model is trained only on the training split and tested only on the test split.

## Models

The project includes:

1. Shallow Multi-Layer Perceptron
2. Convolutional Neural Network
3. Transformer Encoder

## Install

```bash
python3 -m pip install -r requirements.txt
```

## Train

```bash
python3 train.py --data_source huggingface --model mlp
python3 train.py --data_source huggingface --model cnn
python3 train.py --data_source huggingface --model transformer
```
## Test

```bash
python3 test.py --data_source huggingface --model mlp
python3 test.py --data_source huggingface --model cnn
python3 test.py --data_source huggingface --model transformer

python3 test.py --data_source huggingface --model cnn --augmentation rotation
python3 test.py --data_source huggingface --model cnn --augmentation shift
```

## 📄 Report

The detailed analysis and results can be found here:

👉 [REPORT.md](./REPORT.md)
