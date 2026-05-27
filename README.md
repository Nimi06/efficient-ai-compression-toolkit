# Efficient AI Compression Toolkit

A practical reference repository for **model compression and efficient inference** workflows, focused on quantization, pruning, knowledge distillation, and deployment-oriented benchmarking for computer vision and transformer-style models.

This repository demonstrates production-style optimization patterns for resource-constrained and edge AI environments, including:

- Post-Training Quantization (PTQ)
- Quantization-Aware Training (QAT) concept workflow
- Structured pruning
- Knowledge distillation
- Latency / throughput / memory benchmarking
- Edge inference optimization reporting

## Motivation

Modern AI systems often require deployment on constrained hardware where latency, memory footprint, throughput, and power efficiency are critical. This project provides reusable templates to evaluate compression strategies and compare model quality versus deployment efficiency.

## Key Features

- Modular PyTorch-based model compression pipeline
- Example PTQ workflow for vision models
- Structured pruning utility using PyTorch pruning APIs
- Teacher-student distillation training loop
- Benchmark script for latency, throughput, and model size
- Config-driven experimentation
- Markdown report template for sharing measurable results

## Repository Structure

```text
efficient-ai-compression-toolkit/
├── README.md
├── requirements.txt
├── LICENSE
├── configs/
│   └── compression_config.yaml
├── src/
│   ├── quantization.py
│   ├── pruning.py
│   ├── distillation.py
│   ├── benchmark.py
│   └── utils.py
├── examples/
│   └── run_compression_pipeline.py
└── docs/
    └── optimization_report_template.md
```

## Example Use Case

This toolkit can be used to optimize a computer vision or transformer-based model for edge deployment.

Example target outcomes:

| Technique | Expected Benefit | Example Metrics |
|---|---|---|
| FP16 / INT8 PTQ | Lower latency and memory | 30–50% latency reduction |
| Structured Pruning | Fewer parameters and FLOPs | 20–35% parameter reduction |
| Knowledge Distillation | Smaller deployable model | 40–60% model size reduction |
| Benchmarking | Deployment validation | Latency, throughput, memory |

> Note: Actual numbers depend on dataset, model architecture, calibration quality, and target hardware.

## Quick Start

```bash
git clone https://github.com/<your-username>/efficient-ai-compression-toolkit.git
cd efficient-ai-compression-toolkit
pip install -r requirements.txt
python examples/run_compression_pipeline.py
```

## Sample Benchmark Output

```text
Baseline FP32 Model:
- Model Size: 92.4 MB
- Avg Latency: 22.8 ms
- Throughput: 43.8 FPS

Optimized INT8/PTQ Model:
- Model Size: 28.7 MB
- Avg Latency: 12.5 ms
- Throughput: 80.0 FPS

Improvement:
- Size Reduction: 68.9%
- Latency Reduction: 45.2%
- Throughput Gain: 82.6%
```

## Techniques Covered

### 1. Quantization

Includes a simple template for PyTorch dynamic quantization and placeholders for PTQ/QAT extension.

### 2. Pruning

Uses structured pruning patterns to reduce redundant channels or weights.

### 3. Knowledge Distillation

Provides a teacher-student training loop using soft targets and temperature scaling.

### 4. Benchmarking

Measures:

- Average latency
- Throughput
- Model size
- Parameter count
- Compression ratio

## Organization-Facing Summary

I created this repository to demonstrate hands-on understanding of practical model compression and efficient inference workflows, including quantization, pruning, knowledge distillation, and benchmarking. The repository is designed as a clean, extensible reference project for optimizing AI models for edge and resource-constrained deployment scenarios.

## Future Enhancements

- ONNX Runtime quantization support
- TensorRT export workflow
- Vision Transformer compression example
- LLM quantization examples using Hugging Face Optimum / bitsandbytes
- KV-cache and speculative decoding benchmarking templates
- Mobile inference extensions for Core ML / Metal / MSL workflows

## License

MIT License
