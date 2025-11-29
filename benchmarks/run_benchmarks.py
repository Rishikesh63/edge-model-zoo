"""Run accuracy and latency benchmarks for an ONNX model on CIFAR-10 test set."""
import argparse
import time
import numpy as np
import onnxruntime as ort
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def preprocess_np(x):
    # x: HxWxC in [0,255]
    x = x.astype('float32') / 255.0
    x = np.transpose(x, (2, 0, 1))
    return x


def run(model_path, data_dir, batch_size=128, warmup=10):
    transform = transforms.Compose([transforms.ToTensor()])
    testset = datasets.CIFAR10(root=data_dir, train=False, download=False, transform=transform)
    loader = DataLoader(testset, batch_size=1, shuffle=False)

    sess = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    inp_name = sess.get_inputs()[0].name

    latencies = []
    correct = 0
    total = 0
    for i, (img, label) in enumerate(loader):
        img_np = (img.numpy()[0].transpose(1,2,0) * 255).astype('uint8')
        inp = np.expand_dims(preprocess_np(img_np), 0)
        t0 = time.time()
        out = sess.run(None, {inp_name: inp})
        t1 = time.time()
        latencies.append((t1 - t0) * 1000)
        pred = int(np.argmax(out[0], axis=1)[0])
        if pred == int(label.item()):
            correct += 1
        total += 1
    lat = np.array(latencies)
    acc = correct / total
    print(f"Accuracy: {acc*100:.2f}%")
    print(f"Latency ms: mean={lat.mean():.2f} p50={np.percentile(lat,50):.2f} p95={np.percentile(lat,95):.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    run(args.model, args.data_dir)


if __name__ == "__main__":
    main()
