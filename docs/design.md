# Design Notes

## Pipeline
- Train MobileNetV2/ResNet18 on CIFAR-10
- Export: PyTorch → ONNX → ONNX Runtime (INT8)
- Model surgery: BatchNorm folding (`quant/fold_bn.py`)
- Inference: `gst-app/infer.py` (ONNX Runtime + OpenCV)

## Hardware Notes
- For NPU deployment, remap unsupported ops before export
- Use calibration data for static PTQ
