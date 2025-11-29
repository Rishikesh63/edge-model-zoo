"""Simple FP32 training script for CIFAR-10 using torchvision models.
Keep this small for resume/demo; change epochs and hyperparams as needed.
"""
import argparse
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets, models
from torch.utils.data import DataLoader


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
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", default="checkpoints/model.pth")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(args.model)
    model = model.to(device)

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
    opt = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)

    best_acc = 0.0
    for epoch in range(args.epochs):
        t0 = time.time()
        train_acc = train_one_epoch(model, train_loader, opt, criterion, device)
        val_acc = evaluate(model, test_loader, device)
        t1 = time.time()
        print(f"Epoch {epoch+1}/{args.epochs}: train_acc={train_acc:.4f} val_acc={val_acc:.4f} time={t1-t0:.1f}s")
        if val_acc > best_acc:
            best_acc = val_acc
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            torch.save(model.state_dict(), args.out)
    print("Best val acc:", best_acc)


if __name__ == "__main__":
    main()
