"""FramePack Enhanced - Analysis, Optimization & Benchmarking Tools for FramePack.

Enhanced toolkit for analyzing, optimizing, and benchmarking
lllyasviel's FramePack video diffusion framework.
"""

from .analysis import (
    ArchitectureAnalyzer,
    MemoryProfiler,
    LatentSpaceAnalyzer,
    SamplingAnalyzer,
    BucketAnalyzer,
)
from .optimization import (
    MemoryOptimizer,
    SamplingOptimizer,
    ResolutionOptimizer,
    TeaCacheAnalyzer,
    FrameBudgetPlanner,
)
from .benchmark import (
    PipelineBenchmark,
    MemoryBenchmark,
    QualityBenchmark,
    ScalingBenchmark,
    BenchmarkReporter,
)

__version__ = "1.0.0"

__all__ = [
    # Analysis
    "ArchitectureAnalyzer",
    "MemoryProfiler",
    "LatentSpaceAnalyzer",
    "SamplingAnalyzer",
    "BucketAnalyzer",
    # Optimization
    "MemoryOptimizer",
    "SamplingOptimizer",
    "ResolutionOptimizer",
    "TeaCacheAnalyzer",
    "FrameBudgetPlanner",
    # Benchmark
    "PipelineBenchmark",
    "MemoryBenchmark",
    "QualityBenchmark",
    "ScalingBenchmark",
    "BenchmarkReporter",
]
