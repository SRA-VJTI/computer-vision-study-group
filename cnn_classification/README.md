# CNN Image Classification on CIFAR-10

A CNN implementation for CIFAR-10 using PyTorch.

## Quick Start

```bash
pip install torch torchvision numpy matplotlib tqdm

python train.py --epochs 50
python eval.py --weights model.pth
```

## Files

- `dataset.py` - Data loading and augmentation
- `model.py` - CNN architecture  
- `train.py` - Training script
- `eval.py` - Evaluation script
- `visualize_features.py` - Visualize filters & activations

## Training

```bash
python train.py --epochs 50 --batch-size 64 --lr 0.01
```

- Checkpoints saved every 10 epochs to `checkpoints/`
- Training curve saved as `training_curve.png`
- Final model saved as `model.pth`

## Results

### Baseline (Basic Augmentation)

Augmentations used:
- Random Crop (32×32 with 4px padding)
- Random Horizontal Flip
- Normalization

![Training Curve](training_curve_0.png)

**Accuracy: 83% (8360/10000)**

### Basic Augmentation + Random Rotation

Augmentations used:
- Random Crop (32×32 with 4px padding)
- Random Horizontal Flip
- Random Rotation (±15°)
- Normalization

![Training Curve](training_curve_1.png)

**Accuracy: 81% (8114/10000)**

**Possible reasons for drop:**
- Simple CNN architecture (3 conv layers) lacks capacity to learn from diverse rotations
- 50 epochs insufficient for harder augmented data - model needs more training time 
- Small 32×32 images lose features when rotated (corners get cut off)

## CLI Reference

### Train

```bash
python train.py [OPTIONS]
```

**Parameters:**
- `--epochs` : Number of training epochs (default: 50)
- `--lr` : Learning rate (default: 0.01)
- `--batch-size` : Batch size for training (default: 64)
- `--save` : Path to save final model (default: model.pth)

**Example:**
```bash
python train.py --epochs 50 --lr 0.01 --batch-size 64 --save my_model.pth
```

### Evaluate

```bash
python eval.py --weights model.pth
```

**Parameters:**
- `--weights` : Path to model weights file (default: model.pth)

### Visualize

```bash
python visualize_features.py --weights model.pth --layer conv1
```

**Parameters:**
- `--weights` : Path to model weights (default: model.pth)
- `--layer` : Layer to visualize - conv1, conv2, or conv3 (default: conv1)
- `--mode` : What to show - filters, activations, or both (default: both)

## Common Problems

**CUDA not available:**
Training runs on CPU automatically (slower). Install CUDA-enabled PyTorch for GPU acceleration.

**Out of memory:**
Reduce batch size: `python train.py --batch-size 32`

**No model.pth:**
Run training first: `python train.py`

**Import errors:**
Install dependencies: `pip install torch torchvision numpy matplotlib tqdm`

## Project Structure

```
cnn_classification/
├── dataset.py
├── model.py
├── train.py
├── eval.py
├── visualize_features.py
├── model.pth
├── training_curve.png
├── checkpoints/
└── visualized/
```
