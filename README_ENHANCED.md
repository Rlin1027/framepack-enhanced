# FramePack Enhanced

Enhanced analysis, optimization, and benchmarking toolkit for [FramePack](https://github.com/lllyasviel/FramePack) — lllyasviel's next-frame prediction framework for video diffusion with constant VRAM usage.

## Overview

FramePack Enhanced adds 15 tools across 3 modules to help understand, optimize, and benchmark FramePack's video generation pipeline. All original FramePack files remain untouched.

## Modules

### Analysis (`framepack_enhanced.analysis`)

Deep inspection of FramePack's architecture and internals.

| Class | Description |
|-------|-------------|
| `ArchitectureAnalyzer` | Analyze multi-component architecture (VAE, text encoders, transformer, image encoder) with parameter counts and memory estimates |
| `MemoryProfiler` | Profile VRAM requirements across pipeline stages, compare high/low VRAM modes, estimate DynamicSwap overhead |
| `LatentSpaceAnalyzer` | Analyze latent space dimensions, frame packing geometry, multi-scale conditioning structure |
| `SamplingAnalyzer` | Examine flux time shift scheduling, sigma distributions, guidance scale effects, UniPC sampler behavior |
| `BucketAnalyzer` | Evaluate resolution bucket system — 14 buckets at 640p, aspect ratio matching, pixel efficiency |

### Optimization (`framepack_enhanced.optimization`)

Tools for tuning generation speed, memory usage, and quality.

| Class | Description |
|-------|-------------|
| `MemoryOptimizer` | Recommend VRAM mode (high/low), plan offload strategy, estimate DynamicSwap benefit per component |
| `SamplingOptimizer` | Optimize step count and guidance scale for speed/quality tradeoff, analyze sigma schedule efficiency |
| `ResolutionOptimizer` | Select optimal resolution bucket, plan frame counts, estimate generation time for target duration |
| `TeaCacheAnalyzer` | Analyze TeaCache hit rates, quality impact per content type, recommend cache thresholds |
| `FrameBudgetPlanner` | Plan section decomposition, padding strategy, overlap frames, inverted generation order analysis |

### Benchmark (`framepack_enhanced.benchmark`)

Comprehensive benchmarking and performance reporting.

| Class | Description |
|-------|-------------|
| `PipelineBenchmark` | Benchmark full pipeline timing, per-section throughput, FLOPs estimation, component breakdown |
| `MemoryBenchmark` | Compare VRAM usage across modes, resolutions, and frame counts with swap overhead measurement |
| `QualityBenchmark` | Evaluate quality vs steps, guidance, TeaCache threshold, resolution, and duration tradeoffs |
| `ScalingBenchmark` | Test scaling behavior across resolutions, durations, step counts, find optimal configurations |
| `BenchmarkReporter` | Orchestrate full benchmark suites, generate summaries, hardware comparison, recommendations |

## Installation

```bash
git clone https://github.com/Rlin1027/framepack-enhanced.git
cd framepack-enhanced
pip install -r requirements.txt
```

## Quick Start

```python
from framepack_enhanced import (
    ArchitectureAnalyzer,
    MemoryOptimizer,
    PipelineBenchmark,
)

# Analyze architecture
analyzer = ArchitectureAnalyzer()
report = analyzer.analyze_full_architecture()
print(f"Total parameters: {report['total_parameters']:,}")
print(f"Components: {len(report['components'])}")

# Optimize memory for your GPU
optimizer = MemoryOptimizer(available_vram_gb=8.0)
strategy = optimizer.recommend_vram_mode()
print(f"Recommended mode: {strategy['recommended_mode']}")
print(f"Estimated peak VRAM: {strategy['estimated_peak_gb']:.1f} GB")

# Benchmark pipeline
bench = PipelineBenchmark()
result = bench.benchmark_pipeline(width=832, height=480, num_frames=33, steps=25)
print(f"Estimated time: {result['total_time_seconds']:.1f}s")
print(f"Throughput: {result['frames_per_second']:.2f} fps")
```

## Key Concepts

- **Inverted Sampling**: FramePack generates ending actions before starting actions, enabling infinite-length video with constant VRAM
- **Latent Window**: Default window_size=9 produces (9*4-3)=33 frames per section at 30fps (~1.1s)
- **Multi-scale Conditioning**: Uses 1x, 2x, and 4x scale clean latents (19 total history frames) for temporal coherence
- **DynamicSwap**: Monkey-patches `__getattr__` for lazy GPU transfer — 3x faster than HuggingFace offloading
- **TeaCache**: Caches transformer intermediate results to skip redundant computation (up to 2x speedup)
- **Resolution Buckets**: 14 pre-defined buckets at 640p total pixels, from (416,960) to (960,416)

## Testing

```bash
python3 -m pytest tests/ -v
```

227 tests across 3 test files — all passing.

## Project Structure

```
framepack-enhanced/
  diffusers_helper/          # Original FramePack code (untouched)
  demo_gradio.py             # Original Gradio demo (untouched)
  framepack_enhanced/        # Enhanced toolkit
    __init__.py              # Package exports (15 classes)
    analysis.py              # Architecture & pipeline analysis
    optimization.py          # Memory, sampling & resolution optimization
    benchmark.py             # Performance benchmarking & reporting
  tests/
    test_analysis.py         # 65 tests
    test_optimization.py     # 85 tests
    test_benchmark.py        # 77 tests
```

## License

Apache-2.0 (same as original FramePack)
