"""Export a trained PyTorch checkpoint to ONNX (CIFAR-10 sized input: 3x32x32)."""
import argparse
import torch
from torchvision import models
import os


def get_model(name, num_classes=10):
    if name == "mobilenet_v2":
        model = models.mobilenet_v2(pretrained=False)
        model.classifier[1] = torch.nn.Linear(model.last_channel, num_classes)
        return model
    elif name == "resnet18":
        model = models.resnet18(pretrained=False)
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
        return model
    else:
        raise ValueError("unknown model")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mobilenet_v2")
    parser.add_argument("--checkpoint", dest="ckpt", help="path to .pth checkpoint")
    parser.add_argument("--out", required=True, help="output onnx path")
    args = parser.parse_args()

    model = get_model(args.model)
    if args.ckpt:
        sd = torch.load(args.ckpt, map_location="cpu")
        model.load_state_dict(sd)
    model.eval()

    dummy = torch.randn(1, 3, 32, 32)
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    # Use opset 18 (latest) to avoid version conversion issues
    torch.onnx.export(
        model, dummy, args.out, 
        opset_version=18, 
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output']
    )
    print("Exported ONNX to", args.out)


if __name__ == "__main__":
    main()
