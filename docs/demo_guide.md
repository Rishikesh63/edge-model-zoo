# Demo Video Guide

## 5-Minute Structure

### Intro (30 seconds)
- Show project on screen
- Script: "This is my Edge Model Zoo project - a quantization pipeline for deploying models on edge devices. I built this to explore PTQ and QAT techniques."

---

### Section 1: Overview (45 seconds)
- Show README
- Script: "The pipeline has four parts: training, quantization (PTQ and QAT), model optimizations like BatchNorm folding, and real-time inference with benchmarks. Let's run it."

---

### Section 2: Training & Export (60 seconds)
- Show terminal
- Script: "First, train a MobileNetV2 on CIFAR-10, then export to ONNX."
  
- Commands:
  ```powershell
  python scripts/train_fp32.py --model mobilenet_v2 --epochs 10 --data-dir data --out checkpoints/mobilenetv2.pth
  python scripts/export_onnx.py --model mobilenet_v2 --checkpoint checkpoints/mobilenetv2.pth --out models/mobilenetv2_fp32.onnx
  ```
  
- **Commands:**
  ```powershell
  python scripts/export_onnx.py --model mobilenet_v2 --checkpoint checkpoints/mobilenetv2.pth --out models/mobilenetv2_fp32.onnx
  ```

---

### **Section 3: Quantization (60 seconds)**
- **Visual:** Show terminal running quantization scripts
- **Script:**
  > "Now I'll apply Post-Training Quantization. First, dynamic PTQ—it's fast and doesn't need calibration data."
  
- **Commands:**
  ```powershell
  python quant/post_training_quant.py --input models/mobilenetv2_fp32.onnx --output models/mobilenetv2_int8_dynamic.onnx
  ```
  
- **Script (continue):**
  > "For better accuracy, I use static PTQ with a calibration dataset. This computes optimal quantization scales for activations."
  
- **Commands:**
  ```powershell
  python quant/static_ptq.py --input models/mobilenetv2_fp32.onnx --output models/mobilenetv2_int8_static.onnx --calib-data data --calib-samples 100
  ```

- **Visual:** Show file sizes (e.g., `ls -lh models/` or Windows Explorer)
- **Script:**
  > "Notice the model size dropped from 14MB to 4.2MB—a 3x reduction."

---

### **Section 4: Benchmarking (45 seconds)**
- **Visual:** Run benchmarks, show terminal output
- **Script:**
  > "Let's benchmark the quantized model on CIFAR-10's test set to measure accuracy and latency."
  
- **Commands:**
  ```powershell
  python benchmarks/run_benchmarks.py --model models/mobilenetv2_int8_static.onnx --data-dir data
  ```
  
- **Visual:** Highlight results in terminal (or show a pre-made table)
- **Script:**
  > "The results show 71% Top-1 accuracy—only 1.3% below the FP32 baseline—with a mean latency of 12ms and p95 of 28ms. This meets our <2% accuracy target."

---

### **Section 5: Real-Time Inference Demo (60 seconds)**
- **Visual:** Launch inference app with webcam feed
- **Script:**
  > "Finally, let's see real-time inference. I'm running the quantized model on live webcam feed."
  
- **Commands:**
  ```powershell
  python gst-app/infer.py --model models/mobilenetv2_int8_static.onnx --video 0
  ```
  
- **Visual:** Show webcam window with classification labels and latency overlay
- **Script:**
  > "The app displays per-frame predictions and latency. You can see it's running at about 45 FPS with consistent sub-20ms latency. The pipeline is designed to easily integrate with hardware accelerators like SiMa.ai's MLA platform."

- **Action:** Wave objects in front of camera (or show pre-recorded clip with varied scenes)

---

### **Section 6: Technical Highlights (30 seconds)**
- **Visual:** Show code snippets in VS Code (optional: `fold_bn.py` or `static_ptq.py`)
- **Script:**
  > "Behind the scenes, I implemented model surgery techniques like BatchNorm folding to reduce numerical drift during quantization. I also built a calibration data reader for static PTQ and compared multiple quantization strategies to find the best accuracy-latency tradeoff."

---

### **Conclusion (30 seconds)**
- **Visual:** Show README or GitHub repo page
- **Script:**
  > "This project demonstrates end-to-end model optimization for edge deployment—from training to quantization to real-time inference—with measurable results. All code is on my GitHub with comprehensive documentation. Thanks for watching, and I look forward to discussing how these skills can contribute to Physical AI projects at SiMa.ai or your team."

- **Visual:** Show contact info or LinkedIn profile
- **End screen:** Project name + GitHub link

---

## 🎥 Production Tips

### Recording Setup
1. **Screen recording:** Use OBS Studio (free), Camtasia, or Windows Game Bar
2. **Audio:** Use a decent mic (or quiet room + laptop mic)
3. **Resolution:** 1920x1080 (1080p) for clarity
4. **Frame rate:** 30 FPS minimum

### Editing
1. **Cut dead time:** Trim long command executions or replace with "time-lapse" text ("Training in progress...")
2. **Add captions:** Overlay key metrics (accuracy, latency, model size) when mentioned
3. **Background music:** Soft, non-distracting (optional)
4. **Intro/outro:** 3-second title card with project name

### What to Show
- ✅ Terminal commands running (with visible output)
- ✅ Code editor with key files open (briefly)
- ✅ Real-time inference demo (webcam or video)
- ✅ Results table or metrics visualization
- ❌ Avoid: long silent pauses, fumbling with commands, unrelated desktop clutter

---

## 📊 Results Table (Create for Demo)

Prepare a simple table to show during benchmarking section:

| Model         | FP32 Acc | INT8 Acc | Δ Acc  | FP32 Size | INT8 Size | Latency (p50) |
|---------------|----------|----------|--------|-----------|-----------|---------------|
| MobileNetV2   | 72.3%    | 71.0%    | -1.3%  | 14.0 MB   | 4.2 MB    | 12.4 ms       |
| ResNet18      | 75.1%    | 73.9%    | -1.2%  | 44.7 MB   | 12.1 MB   | 18.2 ms       |

*(Populate with your actual results after running experiments)*

---

## 🎯 Where to Share Demo

1. **Resume:** Add link in Projects section or QR code
2. **LinkedIn:** Post with #EdgeAI #PhysicalAI #MachineLearning #SiMaAI tags
3. **Cover letter:** "I've prepared a 5-minute demo video showcasing this project: [link]"
4. **GitHub README:** Embed YouTube link or upload to GitHub Releases
5. **Email to recruiter:** Include link when submitting application

---

## ✅ Demo Checklist

Before recording:
- [ ] Ensure all scripts run without errors
- [ ] Pre-train models (at least 10 epochs for respectable accuracy)
- [ ] Test webcam/video source for inference demo
- [ ] Prepare results table with actual numbers
- [ ] Clean up desktop (close unnecessary apps, hide personal files)
- [ ] Test screen recording software and audio levels

After recording:
- [ ] Edit out dead time and mistakes
- [ ] Add intro/outro cards with project name and contact
- [ ] Export at 1080p, 30fps
- [ ] Upload to YouTube (unlisted or public) or Vimeo
- [ ] Add link to README and resume
- [ ] Share on LinkedIn with professional caption

---

## 🚀 Bonus: Create a Thumbnail

For YouTube/LinkedIn, create an eye-catching thumbnail:
- **Text:** "Edge Model Zoo | Quantization + Real-time Inference"
- **Visual:** Split screen showing code + inference demo screenshot
- **Stats overlay:** "3x Size Reduction | <2% Accuracy Loss | 45 FPS"
- **Tools:** Canva (free), Photoshop, or PowerPoint

---

**Good luck with your demo! This will significantly boost your application. 🎬**
