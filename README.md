# TuLaBM: Tumor-Biased Latent Bridge Matching for Contrast-Enhanced MRI Synthesis

<p align="center">
  <img src="assets/architecture.png" alt="TuLaBM Architecture" width="800"/>
</p>

## Overview

**TuLaBM** (Tumor-Biased Latent Bridge Matching) is a novel framework for synthesizing contrast-enhanced MRI (CE-MRI) from non-contrast MRI (NC-MRI), eliminating the need for gadolinium-based contrast agents (GBCAs).

Contrast-enhanced magnetic resonance imaging (CE-MRI) plays a crucial role in brain tumor assessment; however, its acquisition requires GBCAs, which increase costs and raise safety concerns. Early GAN-based approaches suffered from instability and mode collapse, while diffusion models, despite impressive synthesis quality, remain computationally expensive and often fail to faithfully reproduce critical tumor contrast patterns.

TuLaBM formulates NC-to-CE MRI translation as **Brownian bridge transport** between source and target distributions in a learned **latent space**, enabling efficient training and inference. Key contributions include:

- **Latent Formulation:** Substantially reduces computational cost and inference time compared to pixel-space bridge matching.
- **Tumor-Biased Attention Mechanism (TuBAM):** Amplifies tumor-relevant latent features during bridge evolution.
- **Boundary-Aware Loss:** Constrains tumor interfaces to improve margin sharpness.


---

## Usage

### Environment Setup

```bash
conda create -n tulabm python=3.10
conda activate tulabm
pip install --upgrade pip
pip install -e .
```

---

### Dataset Preparation

Download the **BraTS 2023 GLI** training and validation datasets from [Synapse](https://www.synapse.org/Synapse:syn51156910/wiki/621282) into the `data/` directory.

Then preprocess the data to fit the TuLaBM training and inference pipeline:

```bash
python construct_dataset.py
```

---

### Training

```bash
python examples/training/train_tulabm.py examples/training/config/brats.yaml
```

Update `examples/training/config/brats.yaml` to configure:
- Hyperparameters
- Input directory location
- Checkpoint directory

This can be logged on **WandB**.

---

### Inference

First, generate the test dataset:

```bash
python construct_test_dataset.py
```

This generates the valid test dataset for inference in `data/BraTS2023_GLI_test`.

Then run inference:

```bash
python examples/inference/inference_tulabm.py \
  --config examples/inference/config/brats.yaml \
  --ckpt_path /path/to/BraTS2023_GLI_ckpts/last.ckpt \
  --source_dir data/BraTS2023_GLI_test/source \
  --target_dir data/BraTS2023_GLI_test/target \
  --final_dir /path/to/BraTS2023_GLI_infer_out \
  --num_inference_steps 1
```


---

## Results

<p align="center">
  <img src="assets/results.png" alt="TuLaBM Results" width="800"/>
</p>


---

## Acknowledgement

Our code was implemented based on [LBM (Latent Bridge Matching)](https://github.com/gojasper/LBM). We thank the authors for their excellent work.
