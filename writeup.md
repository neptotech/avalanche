# Avalanche: project write-up

Avalanche is a small deep learning library written with only NumPy, about 400 lines in total. I used it to train an MLP on MNIST and a CNN on Fashion-MNIST, then trained the same two models in PyTorch to compare. I did this on the CPU, and again on a GPU with a CuPy version.

## How close did it get to PyTorch?

Accuracy is basically the same, since configuration is same. Speed is not: on the CPU, PyTorch is about 1.8 times faster on the MLP and about 4 times faster on the CNN. The GPU results are further down.

| Model | Library | Test accuracy | Training time | Time per epoch |
| --- | --- | --- | --- | --- |
| MNIST MLP | Avalanche | 98.53% | 35.7 s | 1.79 s |
| MNIST MLP | PyTorch | 98.26% | 19.9 s | 1.00 s |
| Fashion-MNIST CNN | Avalanche | 92.22% | 285.1 s | 28.51 s |
| Fashion-MNIST CNN | PyTorch | 92.21% | 72.7 s | 7.27 s |

Both models pass the targets in the brief, which were 97% on MNIST and 90% on Fashion-MNIST. Everything in this table ran on the CPU of the same computer (CPU model: Ryzen 5 8600g). The times include checking the training and validation accuracy after every epoch, for both libraries.

To keep it fair, the PyTorch script reads its settings from the Avalanche run. It uses the same train/validation split, the same starting weights and the same batches in the same order.

The 0.27 point lead on MNIST doesn’t mean Avalanche is better. It is 27 images out of 10,000, from one run each. When I trained one MLP twice and changed only the random seed, the test accuracy moved by 0.2 points. On the GPU it was PyTorch that came out slightly ahead. Tiny rounding differences between the two libraries also add up over thousands of steps, so the runs drift apart even from the same start.

![Validation loss and accuracy on MNIST, Avalanche against PyTorch](images/image-e8d2fd4a8c489aa0.png)

![Validation loss and accuracy on Fashion-MNIST, Avalanche against PyTorch](images/image-f751e8c1fb5683ac.png)

## How the library works

### Autograd

Everything is built on the `Tensor` class. It holds a NumPy array, its gradient, the tensors it was made from, and a small function that knows how to pass the gradient back through that one operation.

```python
w = Tensor([2.0], requires_grad=True)
loss = ((w * 3 - 12) ** 2).sum()
loss.backward()
print(w.grad)   # [-36.]
```

The forward pass builds a graph without you noticing. `backward()` sorts that graph so every tensor comes after its parents, sets the gradient of the loss to 1, and walks through it in reverse. Each operation multiplies the gradient it receives by its own derivative and adds the result to its inputs. It has to add, not overwrite, because the same tensor can be used more than once.

Two details needed some care:

- **Broadcasting.** If a bias of shape `(128,)` is added to a batch of shape `(64, 128)`, NumPy stretches the bias. Its gradient then comes back with the big shape, so `unbroadcast` sums it back down to the original one.
- **Deep graphs.** The sort uses its own stack instead of recursion, because Python’s recursion limit would break it on long graphs. One of the tests runs a chain of 5,000 additions.

### Layers and loss

`Linear` is just `x @ weight + bias`, so its gradients come free from the operations it uses. Weights start with He initialisation, which suits ReLU. `Sequential` runs the layers in order.

Softmax and cross-entropy are done together. Taking `exp` of a large score overflows, so the largest score is subtracted first, which doesn’t change the answer (the log-sum-exp trick). Combining them also gives a very simple gradient: the predicted probabilities minus the correct answer, divided by the batch size.

### Convolution and pooling

Looping over every position of every image in Python would be far too slow. `im2col` copies each patch of the image into a column of one big matrix, and then the whole convolution is a single matrix multiplication. The only Python loop left runs over the positions inside the filter, which is 9 steps for a 3x3 filter. `col2im` does the reverse in the backward pass and sums the pixels that several patches share.

Max pooling uses the same `im2col`. It remembers which pixel won in each patch, and only that pixel gets a gradient.

### Optimizers

There are two: SGD, with optional momentum, and Adam with bias correction. The training scripts also lower the learning rate in a straight line, a little every epoch.

## Tests

All 92 tests pass. Most of them run the same calculation in Avalanche and in PyTorch, using float64, and check that the outputs and gradients match to within 1e-10. They cover:

- every operation, with seven different broadcasting shapes for add, subtract, multiply and divide
- `Conv2D` and `MaxPool2D` with different filter sizes, strides and padding, including images that don’t divide evenly
- SGD, momentum and Adam, where the weights still match PyTorch to within 1e-8 after 50 training steps
- scores as large as 1,000 in the loss, to check that nothing overflows
- the library’s own imports, to check that it uses nothing except NumPy

PyTorch is used only in the tests and in the comparison.

## MNIST

The final model has layers 784-448-224-112-10 with ReLU between them, about 479,000 weights. It was trained with Adam for 20 epochs, with batch size 64 and learning rate 0.001, and reached 98.53% on the test set.

For every run, 5,000 of the 60,000 training images were kept aside for validation. The weights from the best validation epoch are the ones that get tested. I did 15 runs, and the final model is the one with the highest validation accuracy (98.56%). These are some of the others:

| Hidden layers | Optimizer | Learning rate | Batch | Epochs | Test accuracy | Time |
| --- | --- | --- | --- | --- | --- | --- |
| 256-128 | Adam | 0.001 | 128 | 15 | 98.08% | 8.7 s |
| 500-150 | SGD + momentum | 0.05 | 128 | 15 | 98.16% | 12.4 s |
| 500-150 | Adam | 0.001 | 128 | 15 | 98.29% | 21.4 s |
| 500-150 | Adam | 0.001 | 64 | 15 | 98.49% | 33.0 s |
| 500-150 | Adam | 0.0002 | 64 | 15 | 98.04% | 30.1 s |
| 500-256-150 | Adam | 0.001 | 128 | 15 | 98.51% | 22.2 s |
| 448-224-112 (final) | Adam | 0.001 | 64 | 20 | 98.53% | 35.7 s |

Even the smallest network passed 98%, and everything after that was a gain of less than half a point. Smaller batches helped a little and took longer.

The curves show overfitting. Training accuracy reaches 100%, while validation loss is lowest at epoch 7 and then goes up. Validation accuracy still creeps upwards, so the model gets a few more digits right but is more confident when it is wrong.

![Training curves of the final Avalanche MLP on MNIST](images/image-d0b1f8798ca4d402.png)

The same model trained in PyTorch:

![Training curves of the PyTorch MLP on MNIST](images/image-956c1d34dfad3060.png)

## Fashion-MNIST

The final CNN has two blocks of 3x3 convolution, ReLU and 2x2 max pooling, with 24 and 56 filters. After that come a hidden layer of 156 and the 10 outputs, about 442,000 weights in total. It was trained with Adam for 10 epochs, with batch size 64 and learning rate 0.001, and reached 92.22%.

| Filters | Hidden layer | Best validation accuracy | Test accuracy | Time |
| --- | --- | --- | --- | --- |
| 16, 64 | 128 | 92.50% | 91.88% | 261.5 s |
| 16, 64 | 160 | 92.70% | 91.69% | 233.4 s |
| 24, 56 | 128 | 92.90% | 91.95% | 289.0 s |
| 24, 56 (final) | 156 | 92.84% | 92.22% | 285.1 s |

All four are within about half a point of each other, so I wouldn’t read much into which one came first. The third run was actually slightly ahead on validation. A fair summary is that this kind of CNN gets around 92%.

This one overfits less than the MLP. Training accuracy ends near 98% and validation near 93%, and validation loss levels off instead of climbing.

![Training curves of the final Avalanche CNN on Fashion-MNIST](images/image-e13b3c707ecb1971.png)

The same model trained in PyTorch:

![Training curves of the PyTorch CNN on Fashion-MNIST](images/image-bf0253c122e37e28.png)

## Why the CNN is slower

Most of the time goes into pooling and convolution. This is a profile of 60 training batches of the final CNN, measured on a separate 4-core machine:

| Part | Share of the time |
| --- | --- |
| Max pooling | 47% |
| Convolution | 36% |
| Adam | 7% |
| Everything else | 10% |

Pooling being the biggest part is surprising, since it has no weights. But it copies every patch into a new matrix and then searches each column for the maximum, and that search alone takes 17% of the time. PyTorch does this in compiled code without the extra copies. The first thing to speed up would be a special case for 2x2 pooling, where the patches don’t overlap and a plain reshape would do.

## GPU version

For the bonus there is a Colab notebook that runs the same library on a GPU using CuPy. CuPy has nearly the same functions as NumPy, so most of the change was replacing `np` with `cp`. The starting weights still come from NumPy’s random generator, so they match the CPU version.

I ran it in Colab on a Tesla T4, with the same two models and settings as the final CPU runs. PyTorch ran on the same GPU.

| Model | Library | Test accuracy | GPU time | CPU time |
| --- | --- | --- | --- | --- |
| MNIST MLP | Avalanche | 98.40% | 78.3 s | 35.7 s |
| MNIST MLP | PyTorch | 98.50% | 29.9 s | 19.9 s |
| Fashion-MNIST CNN | Avalanche | 92.12% | 74.8 s | 285.1 s |
| Fashion-MNIST CNN | PyTorch | 91.94% | 18.7 s | 72.7 s |

The CNN trains 3.8 times faster on the GPU. PyTorch speeds up by almost the same amount (3.9 times), so it is still about 4 times faster than Avalanche.

The MLP goes the other way. It takes more than twice as long on the GPU, and PyTorch gets slower too. Python has to start every operation on the GPU one at a time, and with only 64 small images in a batch, starting the work probably takes longer than the maths itself. The CNN has much more maths in each step, so there the GPU pays off. On this GPU, PyTorch is 2.6 times faster than Avalanche on the MLP.

The CPU and GPU runs were on different computers, so the last two columns are only a rough comparison. The GPU times also leave out the first few steps, when CuPy compiles its code, and copying the images to the GPU.

Accuracy again comes out the same, with each library ahead on one model by less than 0.2 points.

![Validation loss and accuracy on MNIST on the GPU, Avalanche against PyTorch](images/image-3a4e9237e217666f.png)

![Validation loss and accuracy on Fashion-MNIST on the GPU, Avalanche against PyTorch](images/image-3f50a9e33857a30a.png)

### Training curves on the GPU

MNIST, Avalanche and then PyTorch:

![Training curves of the Avalanche MLP on MNIST, GPU](images/image-64a2bdf660342fd8.png)

![Training curves of the PyTorch MLP on MNIST, GPU](images/image-c2f2e20b7ac41199.png)

Fashion-MNIST, Avalanche and then PyTorch:

![Training curves of the Avalanche CNN on Fashion-MNIST, GPU](images/image-d798758a890c68b0.png)

![Training curves of the PyTorch CNN on Fashion-MNIST, GPU](images/image-a5fb3cfcd559d1bd.png)

## What’s not done
- Each PyTorch comparison is a single run. Several seeds would show the real difference in accuracy better.
- CIFAR-10 and self-attention from the bonus list weren’t done.

## Running it

```
python -m pip install -r requirements.txt
python -m pytest

python examples/train_mnist.py
python examples/try_mnist.py
python examples/train_fashion.py
python examples/try_fashion.py

python pytorch_comparison/train_torch.py mnist
python pytorch_comparison/train_torch.py fashion
python pytorch_comparison/compare.py
```

The datasets download on the first run. Each run saves its history, curves and best weights in `results/`.
