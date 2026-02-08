# RGA-Net: A Vision Enhancement Framework for Robotic Surgical Systems Using Reciprocal Attention Mechanisms

[![ICRA2026](https://img.shields.io/badge/ICRA-2026-blue)](https://www.ieee-ras.org/conferences-workshops/fully-sponsored/icra)

**RGA-Net** is a vision enhancement framework designed for robotic surgical systems, utilizing reciprocal attention mechanisms to improve image quality in challenging surgical environments.

This paper has been **accepted to ICRA 2026**.

## 📖 Citation

If you find this work useful in your research, please cite:

```bibtex
@inproceedings{rganet2026,
  title={RGA-Net: A Vision Enhancement Framework for Robotic Surgical Systems Using Reciprocal Attention Mechanisms},
  author={Your Name and Co-authors},
  booktitle={2026 IEEE International Conference on Robotics and Automation (ICRA)},
  year={2026}
}
```

## 🚀 Quick Start

### 1. Environment Setup

#### 1.1 Create Conda Environment

```bash
conda create -n rganet python=3.10.12
conda activate rganet
```

#### 1.2 Install PyTorch (CUDA 11.8 example)

```bash
pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu118
```

#### 1.3 Install Python Dependencies

```bash
pip install yacs albumentations torchmetrics einops timm

# (optional) if you need a specific albumentations version
pip install albumentations==1.4.1 --force-reinstall -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 2. Dataset Download

Download the dataset from the following link:

**🔗 Dataset Link:** [https://pan.quark.cn/s/cee286ffb4bd](https://pan.quark.cn/s/cee286ffb4bd)

After downloading, extract the dataset and organize it as follows:

```
dataset/
├── DesmokeData/
│   ├── train/
│   │   ├── input/      # Input images
│   │   └── target/     # Ground truth images
│   └── test/
│       ├── input/
│       └── target/
└── LSD3K/              # (Optional) Additional dataset
    ├── train/
    └── test/
```

Place the `dataset` and `checkpoints` folders at the same level as the `RGA-Net` project directory:

```

.
├── dataset/                    # Dataset directory (same level as RGA-Net)
│   └── DesmokeData/
│       ├── train/
│       └── test/
├── checkpoints/                # Checkpoint directory (same level as RGA-Net)
│   ├── Model_DesmokeData.pth
│   └── Model_LSD3K.pth
└── RGA-Net/                    # Project source code (uploaded to GitHub)
    ├── train.py
    ├── test.py
    ├── config.yml
    └── ...

```

### 3. Pre-trained Models

Download pre-trained checkpoints from:

**🔗 Checkpoint Link:** [https://pan.quark.cn/s/ae076437aa35](https://pan.quark.cn/s/ae076437aa35)

After downloading, place the checkpoint files in the `checkpoints/` directory (at the same level as `RGA-Net`):

```bash
# Create the checkpoints directory at the same level as RGA-Net
mkdir -p ../checkpoints
# Copy downloaded .pth files to ../checkpoints/
```

Available checkpoints:
- `Model_DesmokeData.pth` - Model trained on DesmokeData dataset
- `Model_LSD3K.pth` - Model trained on LSD3K dataset (if available)

**Important:** The `checkpoints/` and `dataset/` directories should be placed **outside** the `RGA-Net/` folder (at the same level), as only the `RGA-Net/` folder will be uploaded to GitHub.

## 📁 Project Structure

**Note:** Only the `RGA-Net/` folder should be uploaded to GitHub. The `checkpoints/` and `dataset/` folders should be placed at the same level as `RGA-Net/`.

```
RGA-Net/                      # Project code directory (upload to GitHub)
├── config/
│   ├── config.py             # Configuration wrapper
│   └── __init__.py
├── config.yml                 # Main configuration file
├── data/
│   ├── data_RGB.py           # Dataset builders
│   ├── dataset_RGB.py        # Dataset implementation
│   └── __init__.py
├── models/
│   ├── model.py              # Model definition (RGANet)
│   └── __init__.py
├── utils/
│   ├── utils.py               # Utility functions (seed, checkpoint I/O)
│   └── __init__.py
├── train.py                   # Training script (supports DDP for multi-GPU)
├── test.py                    # Testing/inference script
└── README.md
```

## ⚙️ Configuration

Edit `config.yml` to configure training and testing parameters:

### Key Configuration Parameters

- **MODEL Settings:**
  - `MODEL.MODEL_NAME`: Model name (default: 'RGANet')
  - `MODEL.SESSION`: Dataset name (default: 'DesmokeData')
  - `MODEL.TARGET`: Ground-truth folder name (default: 'target')

- **Training Settings:**
  - `OPTIM.BATCH_SIZE`: Batch size per GPU (default: 32)
  - `OPTIM.NUM_EPOCHS`: Number of training epochs (default: 300)
  - `OPTIM.LR_INITIAL`: Initial learning rate (default: 2e-4)
  - `OPTIM.LR_MIN`: Minimum learning rate (default: 1e-6)
  - `TRAINING.PS_W`, `TRAINING.PS_H`: Patch size for training (default: 256x256)
  - `TRAINING.PRETRAINED_WEIGHT`: Path to pre-trained weights (optional)
  - `TRAINING.SAVE_DIR`: Directory to save checkpoints (default: '../checkpoints/') - relative to RGA-Net folder
  - `TRAINING.VAL_AFTER_EVERY`: Validation frequency (default: 5)

- **Testing Settings:**
  - `TESTING.WEIGHT`: Path to checkpoint for testing
  - `TESTING.TARGET`: Target folder name
  - `TESTING.SAVE_IMAGES`: Whether to save output images (default: True)

## 🏃 Training

### Single GPU Training

```bash
python train.py
```

### Multi-GPU Training (DDP)

The training script automatically uses **Distributed Data Parallel (DDP)** for multi-GPU training. By default, it uses 2 GPUs. To modify the number of GPUs, edit `world_size` in `train.py`:

```python
# In train.py, main() function
world_size = 2  # Change this to the number of GPUs you want to use
```

**Note:** The effective batch size = `BATCH_SIZE × world_size`. For example, with `BATCH_SIZE=32` and `world_size=2`, the effective batch size is 64.

### Training with Pre-trained Weights

Set `TRAINING.PRETRAINED_WEIGHT` in `config.yml`:

```yaml
TRAINING:
  PRETRAINED_WEIGHT: '../checkpoints/Model_DesmokeData.pth'  # Path to pre-trained weights (relative to RGA-Net folder)
```

If the path is set to `None` or the file doesn't exist, training will start from scratch.

### Checkpoint Saving

Checkpoints are automatically saved when validation PSNR improves. Saved checkpoints follow the naming pattern:

```
{TRAINING.SAVE_DIR}/{MODEL.MODEL_NAME}_{MODEL.SESSION}.pth
```

For example: `../checkpoints/RGANet_DesmokeData.pth` (saved in the checkpoints folder at the same level as RGA-Net)

## 🧪 Testing / Inference

### 1. Configure Testing

Set the checkpoint path in `config.yml`:

```yaml
TESTING:
  WEIGHT: '../checkpoints/Model_DesmokeData.pth'  # Path relative to RGA-Net folder
  TARGET: 'target'
  SAVE_IMAGES: True
```

### 2. Run Testing

```bash
python test.py
```

### 3. Output

- **Metrics:** PSNR and SSIM scores are printed to console
- **Images:** If `TESTING.SAVE_IMAGES: True`, restored images are saved to:
  ```
  {MODEL.MODEL_NAME}/{SESSION}/
  ```
  For example: `RGANet/DesmokeData/`

### Full Resolution Testing

The test script supports full-resolution testing. Images are automatically padded to meet the model's window size requirements (4×16) and cropped back to original size after inference.

## 📊 Results

The model achieves state-of-the-art performance on surgical image enhancement tasks. For detailed quantitative and qualitative results, please refer to the paper.

## 🔧 Common Issues

### Issue 1: Dataset Path Not Found

**Error:** `FileNotFoundError` or dataset not found

**Solution:** 
- Ensure the dataset folder is placed at `../dataset/` relative to the RGA-Net folder (same level as RGA-Net)
- Ensure the checkpoints folder is placed at `../checkpoints/` relative to the RGA-Net folder (same level as RGA-Net)
- Check that `MODEL.SESSION` in `config.yml` matches your dataset folder name
- Verify the folder structure matches the expected format (see Section 2)

### Issue 2: CUDA Out of Memory

**Solution:**
- Reduce `BATCH_SIZE` in `config.yml`
- Reduce `TRAINING.PS_W` and `TRAINING.PS_H` (patch size)
- Use gradient accumulation if needed

### Issue 3: DDP Training Errors

**Solution:**
- Ensure you have at least 2 GPUs available
- Check that CUDA is properly installed
- Verify NCCL backend is available: `python -c "import torch; print(torch.distributed.is_nccl_available())"`

### Issue 4: Pre-trained Weight Loading Failed

**Solution:**
- Verify the checkpoint file exists and is not corrupted
- Check that the model architecture matches the checkpoint
- Ensure the checkpoint was saved with the same model structure

## 📝 License

See `LICENSE` file for details.

## 🙏 Acknowledgments

We thank the contributors and the open-source community for their valuable tools and libraries.

## 📧 Contact

For questions or issues, please open an issue on GitHub or contact the authors.

---

**Note:** This implementation uses PyTorch Distributed Data Parallel (DDP) for efficient multi-GPU training. The code has been tested with PyTorch 2.3.0 and CUDA 11.8.
