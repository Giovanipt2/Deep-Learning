# Deep Learning Coursework: from NumPy backprop to transfer learning and RNNs

Neural networks implemented from scratch in NumPy, then built, trained and evaluated in PyTorch and Hugging Face: MLPs, CNNs, transfer learning, robustness to distribution shift and recurrent networks, with reusable training infrastructure and documented experiments.

*Deep Learning course, IMT Mines Alès (France), September–December 2026.*

## Highlights

- **Transfer learning that works**: a pretrained ResNet-18 fine-tuned on ~1 000 bean-leaf photos reaches **96.1 % test accuracy**, against 91.4 % from scratch and 88.3 % with linear probing; its robustness to Gaussian noise and blur is then measured.
- **Using a pretrained backbone correctly**: feeding a frozen ImageNet ResNet-18 with 224 × 224 inputs and fixed BatchNorm statistics raises CIFAR-10 accuracy from **48.6 % to 87.3 %**, with the same weights and the same 67 k-parameter head.
- **CNN vs. MLP on MNIST under identical conditions**: LeNet-5 reaches **98.5 %** with 2.3× fewer parameters than an MLP (95.6 %).
- **Character-level RNNs** for 18-language name classification: **81.4 % accuracy** (2-layer RNN). The analysis shows that the GRU/LSTM variants *underfit* under SGD and that class imbalance and duplicate names drive the gap between overall and macro accuracy (48.0 %).
- **Reusable training package** ([`utils/`](utils)): trainer with early stopping, resumable checkpoints, AMP and gradient accumulation, metrics (accuracy, macro F1, ROC-AUC, Cohen's κ), parameter/GFLOP counting, TensorBoard logging and plotting.

## Contents

| # | Notebook | Topic | Key methods / libraries |
|---|---|---|---|
| 00 | [MLP from scratch](00-mlp-numpy/mlp_from_scratch_numpy.ipynb) | Forward pass, manual backpropagation, train/validation/test | NumPy, gradient descent |
| 01 | [PyTorch fundamentals](01-pytorch-fundamentals/pytorch_fundamentals_mnist_cifar10.ipynb) | Tensors, autograd, `nn`, `optim`; MLPs on MNIST and CIFAR-10 | PyTorch, residual MLP, TensorBoard, data augmentation |
| 02 | [CNNs](02-cnn-pytorch/cnn_lenet5_resnet_transfer.ipynb) | Convolution arithmetic, LeNet-5, ResNet-18 transfer, feature extraction | PyTorch, torchvision, frozen backbones, feature caching |
| 03 | [Transfer learning with Hugging Face](03-transfer-learning-huggingface/resnet_transfer_learning_beans.ipynb) | Inference pipelines, linear probing vs. fine-tuning vs. scratch, distribution shift | `transformers`, `datasets`, ResNet-18/50/101 |
| 04 | [Character-level RNNs](04-rnn-name-classification/char_rnn_name_classification.ipynb) | Name → language classification, RNN vs. GRU vs. LSTM | PyTorch `nn.RNN/GRU/LSTM`, macro accuracy |
| 05 | [PyTorch recap](05-pytorch-recap/pytorch_recap.ipynb) | Training loops, `Dataset`/`DataLoader`, checkpoints, schedulers, freezing | AdamW, StepLR, gradient clipping |
| 06 | [U-Net](06-unet-segmentation) *(in progress)* | Image segmentation: implementing U-Net from the original paper | PyTorch, encoder–decoder, skip connections |
| 07 | [NLP with Transformers](07-nlp-transformers) *(in progress)* | Encoder-only Transformer from scratch, then Hugging Face for NLP tasks | PyTorch, self-attention, `transformers` |

## Projects

### 00 · Neural network from scratch in NumPy
**Problem**: learn an unknown 3-D rotation $f:\mathbb{R}^3 \to \mathbb{R}^3$ from 1 000 samples with a one-hidden-layer ReLU network.
**Approach**: forward pass and hand-derived gradients in NumPy, refactored into `SimpleANN` / `Trainer` classes, then a trainer that monitors a validation set.
**Result**: training loss decreases monotonically. The validation loss reaches its minimum (2 131.8) at step 4 000 and then rises while the training loss keeps falling, a textbook case where early stopping helps.

<img src="00-mlp-numpy/figures/train_vs_validation_loss.png" width="480" alt="Training vs validation loss">

### 01 · PyTorch fundamentals: MLPs on MNIST and CIFAR-10
**Approach**: the same network rewritten with tensors, autograd, `nn` and `optim`; a CPU-vs-GPU benchmark; MLP classifiers with a 54k/6k train/validation split, early stopping on the validation set, TensorBoard logging and residual (skip-connection) blocks.

| Model | Dataset | Parameters | Test accuracy |
|---|---|---|---|
| MLP 784-50-15-10 | MNIST | 40 175 | 96.18 % |
| Residual MLP | MNIST | 56 400 | 96.98 % |
| Residual MLP + augmentation + cosine LR | CIFAR-10 | 1.75 M | 53.47 % |

The GPU (Apple MPS) is *slower* than the CPU for the small network (×0.79) and only pays off for wide layers (×2.90 at 20 000 hidden units). On CIFAR-10 the MLP underfits: fully connected layers have no translation invariance, which motivates CNNs.

### 02 · Convolutional networks and transfer learning
**Approach**: convolution arithmetic checked by hand, LeNet-5 (average vs. max pooling, extra FC layers) against an MLP trained under identical conditions, ResNet-18 on MNIST (scratch vs. pretrained, full vs. frozen), and a frozen ResNet-18 as a feature extractor on CIFAR-10.

| Experiment | Test accuracy |
|---|---|
| MLP (140 k params) / LeNet-5 avg / LeNet-5 max (61.7 k params) / LeNet-5 + 2 FC | 95.62 / 98.13 / **98.53** / 98.40 % |
| ResNet-18 on MNIST: random init / ImageNet init (5 epochs) | 98.63 / 98.52 % |
| Frozen ResNet-18 + MLP head on CIFAR-10: 32 × 32 / **224 × 224, eval-mode backbone** | 48.57 / **87.25 %** |

Pretraining brings no gain on MNIST (large, simple, far from ImageNet), but resolution and BatchNorm mode are decisive when the backbone is frozen.

<img src="02-cnn-pytorch/figures/MNIST_cnn_vs_mlp/model_comparison.png" width="720" alt="Accuracy vs parameters and GFLOPs">

### 03 · Transfer learning with Hugging Face: bean-leaf disease classification
**Problem**: classify bean-leaf photos into *angular leaf spot*, *bean rust* or *healthy* ([`AI-Lab-Makerere/beans`](https://huggingface.co/datasets/AI-Lab-Makerere/beans), 1 034 training images).
**Approach**: compare `microsoft/resnet-18/50/101` inference pipelines (latency and behaviour on easy, ambiguous and out-of-distribution images), then three training regimes for ResNet-18, followed by a robustness study with corruptions applied in pixel space before normalisation.

| Regime | Test accuracy |
|---|---|
| Linear probing (head only) | 88.28 % |
| **Full fine-tuning** | **96.09 %** |
| From scratch | 91.41 % |

The fine-tuned model is unaffected by mild noise but falls to 56 % at noise σ = 0.2. Under heavy blur the model trained from scratch degrades less (57 % vs. 39 % at σ = 6 px).

<img src="03-transfer-learning-huggingface/figures/beans_robustness.png" width="720" alt="Accuracy under Gaussian noise and blur">

### 04 · Character-level RNNs: which language is this surname from?
**Problem**: classify 20 074 surnames into 18 languages from their spelling (strongly imbalanced: 1 892 Russian vs. 12 Vietnamese test names).
**Approach**: one-hot characters fed to `nn.RNN`, `nn.GRU` or `nn.LSTM` (1–2 layers, 128–256 units), SGD training, overall and macro (mean per-class) accuracy, per-class confusion matrices.
**Result**: best model, a 2-layer vanilla RNN: **81.39 %** overall, **47.98 %** macro accuracy. The gated models reach a *higher* training loss (0.61–0.79 vs. 0.27–0.49), i.e. they underfit with this optimiser and budget. Duplicates (2 000 Arabic lines but only 108 distinct names) inflate the per-class scores.

<img src="04-rnn-name-classification/figures/comparison/overall_vs_macro.png" width="720" alt="Overall vs macro accuracy of the seven RNNs">

### 05 · PyTorch recap
Short exercises covering training loops, mini-batching with validation, TensorBoard, custom `Dataset`s, saving/resuming checkpoints, model composition, residual blocks, CNN shape and parameter counting, AdamW + StepLR + gradient clipping, and head-only training of a frozen ResNet-18.

### 06 · U-Net for image segmentation *(in progress)*
Reading the original U-Net paper ([Ronneberger et al., 2015](https://arxiv.org/abs/1505.04597)), implementing its encoder–decoder with skip connections in PyTorch from the specification, and training it on a segmentation use case. Results will be added when the activity is finished.

### 07 · NLP with Transformers *(in progress)*
Building an encoder-only (BERT-like) Transformer from scratch: token and position embeddings, BERT and Llama feed-forward blocks, self-attention and masked multi-head attention checked against PyTorch's fused `scaled_dot_product_attention`; then applying Hugging Face `transformers` to NLP tasks. Results will be added when the activity is finished.

## Tech stack

Python 3.12 · PyTorch 2.14 · torchvision · Hugging Face `transformers` and `datasets` · NumPy · pandas · scikit-learn · Matplotlib/seaborn · TensorBoard · torchinfo · Jupyter · uv. Experiments were run on an Apple-silicon GPU (MPS); the code also runs on CUDA or CPU.

## Installation and usage

```bash
git clone https://github.com/Giovanipt2/Deep-Learning.git && cd Deep-Learning
uv sync                      # creates .venv with all dependencies (utils/ is installed as a package)
uv run jupyter lab           # open any notebook, then "Run All"
```

MNIST, CIFAR-10 and the beans dataset are downloaded automatically (into `data/` or the Hugging Face cache); the names dataset of notebook 04 is fetched from the PyTorch tutorial archive on first run. Trained weights are not versioned. Notebooks 02 and 04 retrain their models, which takes from a few minutes up to about 1.5 hours for the seven RNNs on a laptop GPU.

## Repository structure

```
.
├── 00-mlp-numpy/                      # NumPy MLP and manual backprop
├── 01-pytorch-fundamentals/           # autograd, nn, optim, MLPs on MNIST/CIFAR-10
├── 02-cnn-pytorch/                    # LeNet-5, ResNet-18 transfer, feature extraction
├── 03-transfer-learning-huggingface/  # HF pipelines, fine-tuning regimes, robustness
├── 04-rnn-name-classification/        # RNN / GRU / LSTM name classifier
├── 05-pytorch-recap/                  # PyTorch recap exercises
├── 06-unet-segmentation/              # U-Net (in progress)
├── 07-nlp-transformers/               # Transformers for NLP (in progress)
│   └── figures/                       # (in each folder) plots referenced above
├── utils/                             # trainer, checkpoints, early stopping, metrics, plots
├── data/                              # datasets (git-ignored, downloaded on demand)
├── pyproject.toml / uv.lock           # uv environment
└── README.md
```

## Author and acknowledgements

**Giovani Mambrim Leme**, student at IMT Mines Alès.

The notebooks follow the practical sessions of the IMT Mines Alès *Deep Learning* course: the course team wrote the exercise statements and the starter code (including the AI-generated code critically reviewed in notebook 03, the names dataset loader adapted from the PyTorch "NLP from scratch" tutorial and the professor's `train_optim` loop). The solutions, experiments, analyses and the `utils/` package are my coursework. The final review (bug fixes, re-runs, some of the remaining exercises and this README) was done with the help of an AI coding assistant (Claude).
