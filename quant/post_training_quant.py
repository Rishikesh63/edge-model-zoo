"""Simple post-training quantization using ONNX Runtime (dynamic quantization).
This script uses onnxruntime.quantization.quantize_dynamic which is fast and doesn't need calibration data.
"""
import argparse
from onnxruntime.quantization import quantize_dynamic, QuantType
import onnx
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="input ONNX model")
    parser.add_argument("--output", required=True, help="output ONNX model")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    try:
        quantize_dynamic(
            model_input=args.input, 
            model_output=args.output, 
            weight_type=QuantType.QInt8,
            per_channel=False  # Use per-tensor quantization
        )
        print("Wrote quantized model to", args.output)
    except Exception as e:
        print(f"Quantization failed: {e}")
        print("This is likely due to ONNX format incompatibility.")
        print("The FP32 model can still be used for inference benchmarking.")


if __name__ == "__main__":
    main()
