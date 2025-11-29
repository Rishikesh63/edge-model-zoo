"""Quantization-Aware Training (QAT) for PyTorch models on CIFAR-10.
This script fine-tunes a pre-trained FP32 model with fake quantization to minimize accuracy loss after quantization.
"""
import argparse
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets, models
from torch.utils.data import DataLoader
from torch.quantization import prepare_qat, convert


def get_model(name, num_classes=10):
    if name == "mobilenet_v2":
        model = models.mobilenet_v2(pretrained=False)
        model.classifier[1] = nn.Linear(model.last_channel, num_classes)
        return model
    elif name == "resnet18":
        model = models.resnet18(pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    else:
        raise ValueError("unknown model")


def train_one_epoch(model, loader, opt, criterion, device):
    model.train()
    total = 0
    correct = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        opt.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        opt.step()
        pred = out.argmax(1)
        total += y.size(0)
        correct += (pred == y).sum().item()
    return correct / total


def evaluate(model, loader, device):
    model.eval()
    total = 0
    correct = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            out = model(x)
            pred = out.argmax(1)
            total += y.size(0)
            correct += (pred == y).sum().item()
    return correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mobilenet_v2", choices=["mobilenet_v2", "resnet18"])
    parser.add_argument("--pretrained", required=True, help="path to pretrained FP32 checkpoint")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", default="checkpoints/model_qat.pth")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(args.model)
    
    # Load pretrained weights
    state_dict = torch.load(args.pretrained, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)

    # Configure QAT: insert fake-quant modules
    model.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')
    model_qat = prepare_qat(model, inplace=False)
    model_qat = model_qat.to(device)

    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    transform_test = transforms.Compose([transforms.ToTensor()])

    trainset = datasets.CIFAR10(root=args.data_dir, train=True, download=False, transform=transform_train)
    testset = datasets.CIFAR10(root=args.data_dir, train=False, download=False, transform=transform_test)

    train_loader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(testset, batch_size=256, shuffle=False, num_workers=2)

    criterion = nn.CrossEntropyLoss()
    opt = optim.SGD(model_qat.parameters(), lr=0.001, momentum=0.9, weight_decay=1e-4)

    best_acc = 0.0
    for epoch in range(args.epochs):
        t0 = time.time()
        train_acc = train_one_epoch(model_qat, train_loader, opt, criterion, device)
        val_acc = evaluate(model_qat, test_loader, device)
        t1 = time.time()
        print(f"QAT Epoch {epoch+1}/{args.epochs}: train_acc={train_acc:.4f} val_acc={val_acc:.4f} time={t1-t0:.1f}s")
        if val_acc > best_acc:
            best_acc = val_acc
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            # Save the QAT model (with fake-quant modules)
            torch.save(model_qat.state_dict(), args.out)
    
    print(f"QAT complete. Best val acc: {best_acc:.4f}")
    print(f"Saved QAT checkpoint to {args.out}")
    print("Export to ONNX and quantize for deployment.")


if __name__ == "__main__":
    main()
