# DIFFUSION IMAGE TRAIN
### TEXT-TO-IMAGE Diffusion Model · For Learning Purposes

---

**DIFFUSION IMAGE TRAIN** is an educational implementation of a Text-to-Image diffusion model built with PyTorch.

This repository is intended for learning and experimentation, providing a practical codebase for understanding the internal architecture and training pipeline of diffusion-based image generation models.

The project focuses on implementing the core components of a diffusion model, including text and image encoders, transformer-based network architecture, positional embeddings, feature fusion, and the training process.

> **Project Purpose**
>
> This repository is designed for educational and research purposes. It aims to make the implementation and training workflow of a Text-to-Image diffusion model easier to understand, explore, and extend.

---

## Preview

![UI Preview](assets/ui.png)

---

## Project Structure

```text
diffusion-image-train/
├── configs
│   ├── batchloader_settings.json
│   ├── caption_settings.json
│   ├── ema_settings.json
│   ├── finetuning_setting.json
│   ├── latent_state.json
│   ├── model_settings.json
│   ├── path_config.json
│   ├── sigma_settings.json
│   ├── train_settings.json
│   └── validation_settings.json
├── src/
│   ├── engine/
│   │   ├── __init__.py
│   │   └── train_root.py              # Training CLI
│   │
│   ├── external/
│   │   ├── __init__.py
│   │   ├── image_decoder.py           # Image decoder
│   │   └── text_encoder.py            # Text encoder
│   │
│   ├── network/                       # Model architecture
│   │   ├── __init__.py
│   │   ├── block.py                   # Transformer blocks
│   │   ├── ema.py                     # Exponential Moving Average
│   │   ├── fusion.py                  # Feature fusion
│   │   ├── model.py                   # Main diffusion model
│   │   ├── patchify_convert.py        # Patch conversion
│   │   ├── rope.py                    # Rotary Positional Embedding
│   │   └── sinusoidal_pos_emb.py      # Sinusoidal embeddings
│   │
│   └── train/
│       ├── __init__.py
│       ├── train_engine.py            # Training engine
│       └── train_one_step.py          # Single training step
│
├── main.py
├── README.md
└── requirements.txt
```

---

## Configuration

Most training and model parameters can be customized through the JSON configuration files located in the `configs/` directory.

This allows users to adjust various settings without directly modifying the source code.

Available configuration categories include:

| Configuration | Description |
|---|---|
| `batchloader_settings.json` | Batch loading and dataset settings |
| `caption_settings.json` | Caption and text processing settings |
| `ema_settings.json` | Exponential Moving Average settings |
| `finetuning_setting.json` | Fine-tuning parameters |
| `latent_state.json` | Latent representation settings |
| `model_settings.json` | Model architecture and hyperparameters |
| `path_config.json` | Dataset, checkpoint, and directory paths |
| `sigma_settings.json` | Noise and sigma scheduling parameters |
| `train_settings.json` | Training parameters and optimization settings |
| `validation_settings.json` | Validation and evaluation settings |

You can customize various parameters, including model dimensions, training batch size, learning rate, EMA, noise scheduling, dataset paths, and validation options, depending on the available configuration fields.

**No need to modify the source code for most configuration changes.**

## Core Components

| Component | Description |
|---|---|
| `network/` | Core diffusion model architecture |
| `external/` | External text and image processing modules |
| `engine/` | Training entry point and CLI |
| `train/` | Training loop and optimization steps |
| `ema.py` | Exponential Moving Average implementation |
| `rope.py` | Rotary positional embeddings |
| `fusion.py` | Feature fusion mechanism |

---

## Learning Objectives

This project provides an opportunity to explore:

- Text-conditioned image generation.
- Diffusion model architecture and training.
- Transformer-based image generation networks.
- Text and image feature representations.
- Rotary and sinusoidal positional embeddings.
- Feature fusion and attention mechanisms.
- EMA-based model weight averaging.
- Training pipeline implementation using PyTorch.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/USERNAME/diffusion-image-train.git
cd diffusion-image-train
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the training entry point:

```bash
python main.py
```

For additional training options and configuration details, refer to the source code.

---

## License & Disclaimer

This project is provided for **educational and learning purposes**.

It is intended to help developers understand how Text-to-Image diffusion models are structured and trained. It is not necessarily intended to be a production-ready image generation system.

---

**Built for learning, experimentation, and understanding diffusion models.**

## Contact

For further information, technical inquiries, collaboration, or other questions regarding this project, please feel free to contact me via email.

**Email:** [icarose135@gmail.com](mailto:icarose135@gmail.com)

## Support the Project

If you find this project useful and would like to support its development, consider supporting me on Ko-fi.

Your support is greatly appreciated and helps make future development and open-source contributions possible.

<a href="https://ko-fi.com/savana_ai">☕ Support me on Ko-fi</a>

---

Thank you for your interest and support!