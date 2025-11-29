"""Download small datasets for quick experiments (CIFAR-10 by default)."""
import argparse
from torchvision import datasets, transforms
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="cifar10", choices=["cifar10"], help="dataset to download")
    parser.add_argument("--out", default="data", help="output directory")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.dataset == "cifar10":
        transform = transforms.Compose([transforms.ToTensor()])
        datasets.CIFAR10(root=args.out, train=True, download=True, transform=transform)
        datasets.CIFAR10(root=args.out, train=False, download=True, transform=transform)
        print("CIFAR-10 downloaded to", args.out)


if __name__ == "__main__":
    main()
