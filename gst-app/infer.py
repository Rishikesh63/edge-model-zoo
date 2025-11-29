"""Real-time inference application using OpenCV and ONNX Runtime.
Loads a quantized ONNX model and performs per-frame inference on video input.
Displays predictions and measures latency metrics.
"""
import argparse
import time
import numpy as np
import onnxruntime as ort
import cv2
import sys

LABELS = [
    'airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck'
]


def preprocess(frame):
    # frame: BGR HxW x3
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (32, 32))
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, 0)
    return img


def run_cv_infer(model_path, source=0):
    session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("Failed to open source", source)
        return

    latencies = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        inp = preprocess(frame)
        t0 = time.time()
        out = session.run(None, {input_name: inp})
        t1 = time.time()
        latencies.append((t1 - t0) * 1000)
        pred = np.argmax(out[0], axis=1)[0]
        label = LABELS[pred] if pred < len(LABELS) else str(pred)
        cv2.putText(frame, f"{label} {latencies[-1]:.1f}ms", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.imshow("Infer", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    lat = np.array(latencies)
    print(f"Count={len(lat)} mean={lat.mean():.2f}ms p50={np.percentile(lat,50):.2f}ms p95={np.percentile(lat,95):.2f}ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="onnx model path")
    parser.add_argument("--video", default=None, help="video file or camera index")
    args = parser.parse_args()

    source = 0 if args.video is None else args.video
    try:
        run_cv_infer(args.model, source)
    except Exception as e:
        print("Inference failed:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
