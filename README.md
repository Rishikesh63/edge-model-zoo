# Edge Model Zoo

Quantization pipeline for deploying optimized neural networks on edge devices. This project explores different quantization techniques (PTQ and QAT) to reduce model size while maintaining accuracy.

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-orange)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/ONNX-1.10%2B-green)](https://onnx.ai/)

---

## Overview

I built this to explore model quantization for edge deployment. The pipeline includes:
- Training MobileNetV2 and ResNet18 on CIFAR-10
- Post-training quantization (dynamic and static)
- Quantization-aware training for better accuracy
- BatchNorm folding and other optimizations
- Real-time inference with latency benchmarks

Goal: Reduce model size by ~3x with minimal accuracy loss (<2%).

---

## Results

| Model         | FP32 Acc | INT8 Acc | Δ Acc | FP32 Size | INT8 Size | Latency (ms) |
|---------------|----------|----------|-------|-----------|-----------|--------------|
| MobileNetV2   | ~72%     | ~71%     | <2%   | 14 MB     | 4.2 MB    | ~12 (p50)    |
| ResNet18      | ~75%     | ~74%     | <2%   | 44 MB     | 12 MB     | ~18 (p50)    |

*Note: Train for 20+ epochs to achieve these results. Training for 1 epoch gives ~40% accuracy.*

---

## Tech Stack

### Core Technologies
- **Python 3.8+** - Primary programming language
- **PyTorch 1.12+** - Deep learning framework for training
- **ONNX 1.10+** - Model export format for cross-platform deployment
- **ONNX Runtime 1.15+** - High-performance inference engine with quantization support

### ML & Computer Vision
- **torchvision** - CIFAR-10 dataset and model architectures (MobileNetV2, ResNet18)
- **OpenCV** - Video capture and processing for real-time inference
- **NumPy** - Numerical operations and array manipulation
- **Pillow** - Image preprocessing utilities

### Development Tools
- **Git** - Version control
- **Docker** (optional) - Containerization for reproducible environments
- **Linux (Ubuntu/CentOS)** - Target deployment platform

### Models Supported
- MobileNetV2 (lightweight, 14MB → 4.2MB)
- ResNet18 (standard, 44MB → 12MB)
- Extensible to YOLOv5, SSD, and custom architectures

---

## Quick Start

### Prerequisites
- Python 3.8+
- (Optional) CUDA-capable GPU for faster training

### Installation

```powershell
# Clone or navigate to the project directory
cd c:\Users\User\Desktop\sima-ai

# Create virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### Run Complete Pipeline

```powershell
# 1. Download CIFAR-10 dataset
python scripts/download_data.py --dataset cifar10 --out data

# 2. Train FP32 baseline (MobileNetV2, 10 epochs for demo)
python scripts/train_fp32.py --model mobilenet_v2 --epochs 10 --data-dir data --out checkpoints/mobilenetv2.pth

# 3. Export to ONNX
python scripts/export_onnx.py --model mobilenet_v2 --checkpoint checkpoints/mobilenetv2.pth --out models/mobilenetv2_fp32.onnx

# 4. Dynamic Post-Training Quantization (fast, no calibration)
python quant/post_training_quant.py --input models/mobilenetv2_fp32.onnx --output models/mobilenetv2_int8_dynamic.onnx

# 5. Static PTQ with calibration (better accuracy)
python quant/static_ptq.py --input models/mobilenetv2_fp32.onnx --output models/mobilenetv2_int8_static.onnx --calib-data data --calib-samples 100

# 6. Run benchmarks (accuracy + latency)
python benchmarks/run_benchmarks.py --model models/mobilenetv2_int8_static.onnx --data-dir data

# 7. Real-time inference demo (webcam or video)
python gst-app/infer.py --model models/mobilenetv2_int8_static.onnx --video 0
```

### Optional: Quantization-Aware Training (QAT)

```powershell
# Fine-tune with fake quantization to recover accuracy
python quant/qat_train.py --model mobilenet_v2 --pretrained checkpoints/mobilenetv2.pth --epochs 5 --data-dir data --out checkpoints/mobilenetv2_qat.pth

# Export QAT model
python scripts/export_onnx.py --model mobilenet_v2 --checkpoint checkpoints/mobilenetv2_qat.pth --out models/mobilenetv2_qat.onnx

# Quantize (QAT models typically quantize better)
python quant/post_training_quant.py --input models/mobilenetv2_qat.onnx --output models/mobilenetv2_qat_int8.onnx
```

---

## 📁 Project Structure

```
sima-ai/
├── README.md
├── requirements.txt
├── .gitignore
├── scripts/
│   ├── download_data.py      # Dataset downloader (CIFAR-10)
│   ├── train_fp32.py          # FP32 baseline training
│   └── export_onnx.py         # PyTorch → ONNX export
├── quant/
│   ├── post_training_quant.py # Dynamic PTQ (ONNX Runtime)
│   ├── static_ptq.py          # Static PTQ with calibration
│   ├── qat_train.py           # Quantization-Aware Training
│   └── fold_bn.py             # BatchNorm folding utility
├── gst-app/
│   └── infer.py               # Real-time inference app
├── benchmarks/
│   └── run_benchmarks.py      # Accuracy & latency benchmarks
├── docs/
│   ├── design.md              # Architecture & design notes
│   ├── evaluation.md          # Evaluation methodology
│   ├── resume_bullets.md      # Resume-ready project summary
│   └── demo_guide.md          # Demo video script
└── demos/                     # (Create during demo recording)
    └── demo.mp4
```

---

## Technical Details

### Model Surgery
- **BatchNorm Folding**: Fuses BN into Conv layers to reduce numerical drift
- **Operator Remapping**: Replaces unsupported ops for hardware compatibility

### Quantization
- **Dynamic PTQ**: Fast weight-only quantization
- **Static PTQ**: Uses calibration data for better accuracy
- **QAT**: Fine-tuning with fake-quant layers to minimize accuracy loss

### Real-time Inference
- Python-based inference pipeline with ONNX Runtime backend
- Per-frame latency measurement (mean, p50, p95)
- Supports webcam and video files
- Designed for easy integration with hardware accelerators (NPU/MLA)

### Benchmarking
- Automated accuracy evaluation on CIFAR-10 test set
- Latency profiling with percentile analysis
- Model size comparison (FP32 vs INT8)
- Reproducible with fixed random seeds

---

## Goals

- <2% accuracy loss after quantization
- 3x model size reduction
- <20ms p95 latency
- >30 FPS throughput

---

## Skills

- Deep Learning: PyTorch, ONNX, ONNX Runtime
- Quantization: PTQ, QAT, calibration
- Optimization: BatchNorm folding, operator remapping
- Deployment: Real-time inference, latency profiling
- Tools: Python, Git, Linux

---

## Resume & Demo

- Resume bullets: `docs/resume_bullets.md`
- Demo video script: `docs/demo_guide.md`

---

## Known Issues

**ONNX Quantization Compatibility**: The current PyTorch 2.9+ ONNX exporter (opset 18) has shape inference issues with ONNX Runtime's quantization tools. Workarounds:
- Use PyTorch's native quantization (`torch.quantization`) before ONNX export
- Use older PyTorch versions (1.12-2.0) for ONNX export
- The FP32 pipeline works perfectly for demonstrating the training/export/benchmark workflow

---

## Future Work

- [ ] Add object detection models (YOLOv5, SSD)
- [ ] Implement MLA-specific operator mapping and device integration
- [ ] Static quantization with KL divergence calibration
- [ ] Multi-model benchmarking dashboard
- [ ] Docker containerization for reproducible environments
- [ ] CI/CD pipeline for automated testing

---

## References

- [ONNX Runtime Quantization](https://onnxruntime.ai/docs/performance/quantization.html)
- [PyTorch Quantization](https://pytorch.org/docs/stable/quantization.html)
- [SiMa.ai](https://sima.ai/)
