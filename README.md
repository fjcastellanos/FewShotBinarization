# Few-Shot Document Image Binarization from Partial Pixel Annotations

<p align="center">
  <img src="https://img.shields.io/badge/python-3.8%20%7C%203.10-orange" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-2.9-white?logo=tensorflow&logoColor=orange" alt="TensorFlow">
  <img src="https://img.shields.io/badge/PyTorch-2.x-white?logo=pytorch&logoColor=EE4C2C" alt="PyTorch">
  <img src="https://img.shields.io/badge/License-MIT-blue" alt="License">
</p>

<p align="center">
  <a href="#about">About</a> •
  <a href="#repository-structure">Structure</a> •
  <a href="#installation">Installation</a> •
  <a href="#datasets">Datasets</a> •
  <a href="#usage-fsae-tensorflow">FSAE usage</a> •
  <a href="#usage-modern-architectures-pytorch">Modern architectures</a> •
  <a href="#citation">Citation</a> •
  <a href="#acknowledgments">Acknowledgments</a> •
  <a href="#license">License</a>
</p>

This repository contains the source code for the paper **"Few-Shot Document Image Binarization from Partial Pixel Annotations"** by Francisco J. Castellanos, Alejandro Galan-Cuenca, Juan P. Martinez-Esteso, Josmar Suarez and Antonio Javier Gallego (University of Alicante).

## About

Learning-based document binarization usually needs dense, pixel-level annotations of whole pages, which are costly to produce for high-resolution historical documents. This work trains a binarization network from only a **few partially annotated regions** of a page, for example a single 256×256 patch.

The training strategy has two components:

1. **Oversampling.** Many random crops (γ, e.g. 1024 per epoch) are extracted *around* the few annotated patches. This increases sample diversity and stabilises learning when labels are scarce.
2. **Masking with a masked loss.** Crops also contain unlabelled pixels. A binary annotation mask makes the loss ignore them, so unlabelled ink is never treated as background.

The strategy is architecture-agnostic. The main model is the Selectional Auto-Encoder (SAE), which we call **FSAE** when it is trained with this strategy. The repository also applies the strategy to pretrained SegFormer and DeepLabV3 models.

### How annotated patches are chosen

Partial annotation is simulated from fully annotated ground truth:

- **Training pages.** Training images are sorted by resolution (width × height, largest first) and the first `-pages_train` pages are used. The validation pages are the ones that follow in that order (up to 20% of the training set).
- **Annotated patches.** Each training page is scanned in a grid of non-overlapping `window_w × window_h` patches, top-to-bottom and left-to-right. The first `-n_annotated_patches` patches whose ink proportion reaches `-ink_rate` are kept as annotated. The rest of the page is treated as unlabelled.
- **Budget.** `-n_annotated_patches` is applied **per page**.

## Repository structure

```text
main.py, util.py, utilIO.py, CNNmodel.py, ...   FSAE / SAE implementation (TensorFlow/Keras)
sae_sampling.py, sae_mixing.py                  Alternative sampling (centred context, output masking) and MixUp/CutMix for the SAE
info.py                                         Dataset statistics (ink/background ratios of annotated regions)
main_modern.py, modern_fewshot/                 Same strategy for SegFormer / DeepLabV3 (PyTorch)
sh_*.sh, scripts/                               Launchers used for the experiments in the paper
pytest_tests/                                   Unit tests for the PyTorch pipeline
Dockerfile                                      TensorFlow environment for the SAE
Dockerfile.modern                               TensorFlow environment + a separate PyTorch conda env ("modern")
```

## Installation

Docker is the easiest way to reproduce the environment. Both images need the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/) to use the GPU.

### SAE / FSAE only (TensorFlow)

```bash
docker build -t fewshot-binarization .
docker run --rm -it --gpus all -v "$PWD":/workspace -w /workspace fewshot-binarization bash
```

The image is based on `tensorflow/tensorflow:2.9.0-gpu` and adds OpenCV, scikit-learn and the other dependencies used by the code.

### SAE + modern architectures (TensorFlow and PyTorch)

```bash
docker build -f Dockerfile.modern -t fewshot-binarization-modern .
docker run --rm -it --gpus all -v "$PWD":/workspace -w /workspace fewshot-binarization-modern
```

Inside this container, the system `python` runs the TensorFlow code (`main.py`). The PyTorch code (`main_modern.py`) runs in a separate conda environment:

```bash
/opt/conda/envs/modern/bin/python main_modern.py --help
# or, for the launchers:
export MODERN_PYTHON=/opt/conda/envs/modern/bin/python
```

The image installs PyTorch 2.7.1 with CUDA 12.8 (needed for recent GPUs such as Blackwell). To use your own virtual environment instead, install the PyTorch dependencies with:

```bash
pip install -r requirements-modern.txt
pip install pytest
pytest -q          # runs the tests in pytest_tests/
```

Pretrained SegFormer weights are downloaded from Hugging Face on first use.

## Datasets

The paper uses seven public datasets: DIBCO (2009–2016 editions, with 2016 as test), Palm-leaf (ICFHR 2016, first ground truth), PHI (Persian Heritage Image), Einsiedeln, Salzinnes, Bickley Diary and the ISOS Bleed-Through Database. They are **not** included in this repository. Download them from their original sources (cited in the paper) and arrange them as follows:

```text
datasets/
  <DatasetName>/            e.g. Dibco, Palm, PHI, Einsiedeln, Salzinnes, Bickley, ISOS
    train/
      SRC/                  source images (RGB)
      GT/                   ground-truth images
    test/
      SRC/
      GT/
```

- Files in `SRC/` and `GT/` must have **the same file names**. They are paired in alphabetical order.
- Ground-truth images are binary: **ink is black** (pixel value < 128) and background is white.
- The launchers expect the dataset folder names listed above.

## Usage: FSAE (TensorFlow)

`main.py` trains a model and, with `--test`, evaluates it. The model path is derived from the hyper-parameters, so the test run must use the same arguments as training.

### Train

FSAE (oversampling + masking) with one training page and one annotated 256×256 patch:

```bash
python -u main.py \
    -db_train_src datasets/Dibco/train/SRC \
    -db_train_gt  datasets/Dibco/train/GT \
    -db_test_src  datasets/Dibco/test/SRC \
    -db_test_gt   datasets/Dibco/test/GT \
    -aug random flipH flipV rot scale \
    -window_w 256 -window_h 256 \
    -l 4 -f 32 -k 3 -drop 0.2 \
    -pages_train 1 \
    -n_annotated_patches 1 \
    -npatches 1024 \
    -ink_rate 0.02 \
    -e 200 -b 32 \
    -gpu 0
```

### Test

Add `--test` to the same command. `-res` appends one `;`-separated line of metrics (F1, precision, recall, IoU, specificity, TP/TN/FP/FN, time per page) to the given file:

```bash
python -u main.py <same arguments as above> --test -res results/dibco_fsae.txt
```

### Main arguments

| Argument | Description |
|---|---|
| `-db_train_src`, `-db_train_gt` | Training images and ground truth. |
| `-db_test_src`, `-db_test_gt` | Test images and ground truth. |
| `-pages_train` | Number of training pages (`-1` = all). See [How annotated patches are chosen](#how-annotated-patches-are-chosen). |
| `-n_annotated_patches` | Annotated patches per page (λ). `-1` annotates the whole page. |
| `-ink_rate` | Minimum proportion of ink pixels for a patch to be annotated (σ). |
| `-aug` | `random` enables **oversampling** (random crops around the annotated patches). `flipH`, `flipV`, `rot` and `scale` add data augmentation. `none` disables both. |
| `-npatches` | Number of random crops (γ) extracted per page and epoch when oversampling is enabled. |
| `-no_mask` | Disables the masking mechanism (unlabelled pixels count as background). |
| `-window_w`, `-window_h` | Patch size. |
| `-l`, `-f`, `-k`, `-drop` | SAE depth, filters, kernel size and dropout. |
| `-e`, `-b` | Maximum epochs (with early stopping on validation) and batch size. |
| `--test`, `-res` | Evaluate a trained model and append the results to a file. |
| `--sae_sampling` | Alternatives to oversampling: `centered_context` or `output_masking` (use with `-aug none`). |
| `--sae_mix` | `mixup` or `cutmix` augmentation. |
| `-gpu` | GPU index. |

Run `python main.py --help` for the full list.

### Outputs

```text
models/modelCNN/<config>.h5     trained model
train/<config>/...              predictions on training/validation pages
tests/<config>/...              predictions on test pages (_gr, _gt, _pred, _pred_th, _annotated_regions)
```

### Reproducing the paper experiments

The `sh_train_models_<N>pages.sh` and `sh_test_models_<N>pages.sh` scripts (with `_cross` variants for cross-domain tests) contain the loops used in the paper. Edit the variables at the top of each script (datasets, number of annotated patches, etc.) before running them. `sh_test_models_palm_distorted.sh` runs the photometric robustness study on Palm. The `scripts/run_sae_*` files run the ablations, MixUp/CutMix experiments and alternative sampling strategies.

## Usage: modern architectures (PyTorch)

`main_modern.py` applies the same oversampling and masking to pretrained segmentation models:

| `--model` | Description |
|---|---|
| `segformer_b0`, `segformer_b1`, `segformer_b2` | SegFormer, encoders pretrained on ImageNet-1K and fine-tuned on ADE20K. |
| `segformer_doc_b3` | SegFormer-B3 pretrained for document binarization (transfer-learning reference). |
| `deeplabv3_resnet50`, `deeplabv3_resnet101` | DeepLabV3 (torchvision) with an ImageNet-pretrained ResNet backbone. |

`--experiment` selects the ablation condition. All conditions use the same number of crops per epoch:

| `--experiment` | Oversampling | Masked loss |
|---|:---:|:---:|
| `baseline` | no | no |
| `oversampling` | yes | no |
| `masking` | no | yes |
| `full` | yes | yes |

Single run:

```bash
python main_modern.py \
    -db_train_src datasets/Dibco/train/SRC -db_train_gt datasets/Dibco/train/GT \
    -db_test_src  datasets/Dibco/test/SRC  -db_test_gt  datasets/Dibco/test/GT \
    --model segformer_b0 --experiment full \
    -pages_train 1 -n_annotated_patches 8 -npatches 1024 \
    -res results/modern/segformer_b0/full.txt
```

Add `--test` (with the same arguments) to evaluate an existing checkpoint.

Launcher for one model on all seven datasets:

```bash
./sh_modern_models.sh train segformer_b0     # train
./sh_modern_models.sh test  segformer_b0     # in-domain test
./sh_modern_models.sh cross segformer_b0     # cross-domain test
./sh_modern_models.sh all   segformer_b0     # everything
```

Settings can be overridden with environment variables, e.g. `GPU=1 ANNOTATED_PATCHES=32 EPOCHS=30 ./sh_modern_models.sh train segformer_b2`. Other launchers in `scripts/` run the 2×2 ablation (`run_modern_2x2_ablation.sh`), MixUp/CutMix (`run_modern_mix_experiments.sh`) and the alternative sampling strategies (`run_modern_alt_sampling.sh`).

Outputs are kept separate per model and experiment:

```text
models/modern/<model>/<experiment>/<dataset>__...pt   checkpoint (+ .history.json, .summary.json)
results/modern/<model>/<experiment>.txt               metrics, same columns as main.py -res
tests/modern/<model>/<experiment>/...                 test predictions
```

## Citation

The paper is currently under review. The BibTeX entry will be added here once it is published.

## Acknowledgments

This work was supported by the Generalitat Valenciana (GV), Conselleria d'Educació, Cultura, Universitats i Ocupació, through the SmallOMR project (CIAICO/2023/255). Alejandro Galan-Cuenca and Josmar Suarez also acknowledge the support from Programa I+D+i de la GV through grants CIACIF/2023/090 and CIGRIS/2023/006, respectively.

## License

This project is released under the [MIT License](LICENSE).
