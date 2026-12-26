# Avalanche
The submissions:  
[Write-up](./writeup.md) · [Demo video](https://youtu.be/JcVcEOi7bjk) · [GPU notebook (Colab)](https://colab.research.google.com/drive/1SZA77VDAxazVv0i5zD1NOCQff2yKXyNc?usp=sharing) · [Training curves](./results/) · [PyTorch comparison](./pytorch_comparison/) · [Tests](./tests/)

A small deep learning library written from scratch with NumPy. It has an autograd
engine, linear and convolution layers, and SGD/Adam, and it's used here to train
an MLP on MNIST and a CNN on Fashion-MNIST.

```python
from avalanche import Tensor

w = Tensor([2.0], requires_grad=True)
loss = ((w * 3 - 12) ** 2).sum()
loss.backward()
print(w.grad)   # [-36.]
```

## Setup

```
python -m pip install -r requirements.txt
python -m pytest
```

The library only needs NumPy. PyTorch is used in the tests and the comparison,
matplotlib for the plots.

## Training

```
python examples/train_mnist.py
python examples/try_mnist.py

python examples/train_fashion.py
python examples/try_fashion.py
```

Datasets are downloaded on the first run. Settings are at the top of each train
script. Every run is saved in `results/` with its history, training curves and the
weights from the epoch with the best validation accuracy. The test set is only
used once, on those weights.

| Model | Layers | Training |
|---|---|---|
| MNIST MLP | 784-448-224-112-10, ReLU | Adam, lr 0.001, batch 64, 20 epochs |
| Fashion-MNIST CNN | 2x (3x3 conv, ReLU, 2x2 max pool) with 24 and 56 filters, then 156-10 | Adam, lr 0.001, batch 64, 10 epochs |

The learning rate drops linearly every epoch.

## Comparison with PyTorch

```
python pytorch_comparison/train_torch.py mnist
python pytorch_comparison/train_torch.py fashion
python pytorch_comparison/compare.py
```

`train_torch.py` takes the settings from the newest Avalanche run and uses the same
starting weights and batches, so the only difference is the library.

Results on a 4-core Linux machine, CPU only:

| Model | Library | Test accuracy | Training time | Per epoch |
|---|---|---|---|---|
| MNIST MLP | Avalanche | 98.53% | 35.7s | 1.79s |
| MNIST MLP | PyTorch | 98.26% | 19.9s | 1.00s |
| Fashion-MNIST CNN | Avalanche | 92.22% | 285.1s | 28.51s |
| Fashion-MNIST CNN | PyTorch | 92.21% | 72.7s | 7.27s |

![MNIST](results/comparison_mnist.png)
![Fashion-MNIST](results/comparison_fashion.png)

Accuracy is about the same in both. Avalanche takes about 1.8x as long as PyTorch
on the MLP and about 4x as long on the CNN, mostly because of the convolution and
pooling layers.

## Files

```
avalanche/            the library
  tensor.py           autograd
  nn.py               Linear, ReLU, Sequential, cross-entropy
  conv.py             im2col, Conv2D, MaxPool2D, Flatten
  optim.py            SGD, Adam
examples/             training scripts
pytorch_comparison/   same models in PyTorch
tests/                gradients and training steps checked against PyTorch
```
