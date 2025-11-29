"""Static Post-Training Quantization with calibration using ONNX Runtime.
This script uses a calibration dataset to compute optimal quantization parameters for activations.
"""
import argparse
import os
import numpy as np
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch


class CIFAR10CalibrationDataReader(CalibrationDataReader):
    def __init__(self, data_dir, num_samples=100):
        self.enum_data = None
        transform = transforms.Compose([transforms.ToTensor()])
        dataset = datasets.CIFAR10(root=data_dir, train=False, download=False, transform=transform)
        loader = DataLoader(dataset, batch_size=1, shuffle=False)
        
        self.data = []
        for i, (img, _) in enumerate(loader):
            if i >= num_samples:
                break
            # Convert to numpy NCHW float32
            self.data.append({"input.1": img.numpy()})  # "input.1" is common ONNX input name; adjust if needed
    
    def get_next(self):
        if self.enum_data is None:
            self.enum_data = iter(self.data)
        return next(self.enum_data, None)
    
    def rewind(self):
        self.enum_data = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="input ONNX FP32 model")
    parser.add_argument("--output", required=True, help="output quantized ONNX model")
    parser.add_argument("--calib-data", default="data", help="path to calibration dataset (CIFAR-10)")
    parser.add_argument("--calib-samples", type=int, default=100, help="number of calibration samples")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    # Create calibration reader
    calibration_reader = CIFAR10CalibrationDataReader(args.calib_data, args.calib_samples)
    
    # Quantize with static calibration
    quantize_static(
        model_input=args.input,
        model_output=args.output,
        calibration_data_reader=calibration_reader,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QInt8,
    )
    print(f"Static PTQ complete. Quantized model saved to {args.output}")


if __name__ == "__main__":
    main()
