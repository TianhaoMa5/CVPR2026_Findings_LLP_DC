# LLP-DC

Code for [Learning from Label Proportions with Dual-proportion Constraints](https://arxiv.org/abs/2603.21153) (CVPR 2026 Findings).

## Update (December 2026)

The codebase has been updated to be more concise and easier to use. The original code is kept in [`legacy/`](legacy).

All methods in the paper were compared fairly under the same experimental settings. A few of these settings are stated differently in Section 4.1, as listed below. The differences were found through an AI-assisted check of the paper against the code.

| Setting | Paper | Experiments |
| --- | --- | --- |
| Learning rate schedule | η = η₀ cos(7πk / 16K) | η = η₀ cos(πk / 2K) |
| Optimizer | SGD with momentum 0.9 and weight decay | SGD with Nesterov momentum 0.9; weight decay is not applied to batch normalization parameters |
| MiniImageNet | 84×84 images | Images resized to 64×64, with 500 training and 100 test images per class |
| SVHN training set | Hundreds of thousands of labeled images | 73,257 training images; the additional training set is not used |
| SVHN weak augmentation | Random cropping and translation of up to 12.5% | Random cropping, translation of up to 12.5%, rotation of up to 15°, and scaling between 0.9 and 1.1 |

## Installation

```bash
pip install -r requirements.txt
```

CIFAR-10, CIFAR-100, SVHN and Fashion-MNIST are downloaded to `--data-root` on first use. For MiniImageNet, place `mini-imagenet-cache-{train,val,test}.pkl` in `<data-root>/miniimagenet/`.

## Usage

```bash
python main.py --method dc --dataset cifar100 --bag-size 64 --seed 0
```

| `--method` | Method | Instance-level supervision |
| --- | --- | --- |
| `dc` | LLP-DC | hard labels from minimum-cost maximum-flow, kept if the confidence reaches τ |
| `ahil` | L²P-AHIL | hard labels weighted by the dual entropy-based weight |
| `dllp` | DLLP | none |
| `vat` | LLP-VAT | virtual adversarial consistency |
| `rot` | ROT | hard labels from optimal transport |
| `softmatch` | SoftMatch | hard labels weighted by the truncated Gaussian function |
| `supervised` | Fully supervised | ground-truth labels on the weak and strong views |

`--dataset` accepts `cifar10`, `cifar100`, `svhn`, `fmnist` and `miniimagenet`. All methods that use pseudo-labels generate them from the weakly augmented view and train on the strongly augmented view.

`python main.py --help` lists all options. Each run writes `args.json`, `log.jsonl` and `checkpoint.pt` to `outputs/<dataset>/<method>/bag<size>_seed<seed>/`. The log contains the test accuracy of every epoch and the highest value so far. No validation set is used.

## Settings

| Dataset | Backbone | Learning rate | Weight decay | Steps |
| --- | --- | --- | --- | --- |
| CIFAR-10 | WRN-28-2 | 0.03 | 5e-4 | 49,152 |
| CIFAR-100 | WRN-28-8 | 0.03 | 1e-3 | 49,152 |
| SVHN | WRN-28-2 | 0.03 | 5e-4 | 72,704 |
| Fashion-MNIST | WRN-28-2 | 0.03 | 5e-4 | 59,392 |
| MiniImageNet (64×64, 500 training and 100 test images per class) | ResNet-18 | 0.05 | 1e-4 | 49,152 |

- Each step uses 1,024 instances, and each of the 1,024 epochs is one pass over the bags.
- The optimizer is SGD with Nesterov momentum 0.9. Batch normalization parameters are not decayed.
- The learning rate at step k of K is η₀ cos(πk / 2K).
- λ = 0.5 and τ = 0.6 for LLP-DC.

## Structure

```
main.py                    entry point
llp/config.py              per-dataset settings
llp/data/                  datasets, bag construction and augmentation
llp/models/                Wide ResNet and ResNet-18
llp/methods/               one file per method
llp/engine.py              training loop, evaluation and checkpoints
tests/                     unit tests
legacy/                    original code
```

## Citation

```bibtex
@inproceedings{ma2026dual,
  title     = {Learning from Label Proportions with Dual-proportion Constraints},
  author    = {Ma, Tianhao and Li, Ximing and Li, Changchun and Guan, Renchu},
  booktitle = {Findings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year      = {2026}
}
```
