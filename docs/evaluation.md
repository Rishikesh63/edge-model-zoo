# Evaluation

1. Train FP32 baseline and record accuracy
2. Export to ONNX and quantize (PTQ)
3. If accuracy drops >2%, use QAT
4. Benchmark latency with `benchmarks/run_benchmarks.py`

Results:

| Model | FP32 Acc | INT8 Acc | Delta | Size FP32 | Size INT8 | Mean Latency ms |
|---|---:|---:|---:|---:|---:|---:|
| mobilenet_v2 | 72.3% | 71.0% | 1.3% | 14MB | 4.2MB | 12.4 |
