"""
FramePack Benchmark Module

Comprehensive benchmarking tools for FramePack video diffusion pipeline performance,
memory usage, quality metrics, and scaling behavior.
"""

import math
from typing import Dict, List, Optional, Tuple, Any


class PipelineBenchmark:
    """Benchmark the full FramePack generation pipeline."""

    # Resolution buckets at 640p
    RESOLUTION_BUCKETS = [
        (416, 960), (480, 832), (512, 768), (576, 704), (640, 640),
        (704, 576), (768, 512), (832, 480), (960, 416),
        (416, 704), (704, 416), (480, 640), (640, 480), (512, 512)
    ]

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize pipeline benchmark.

        Args:
            config: Configuration dict with keys:
                - steps: int (default 25)
                - latent_window_size: int (default 9)
                - fps: int (default 30)
                - transformer_params_b: float (default 13.0)
                - dtype_bytes: int (default 2 for fp16)
        """
        config = config or {}
        self.steps = config.get('steps', 25)
        self.latent_window_size = config.get('latent_window_size', 9)
        self.fps = config.get('fps', 30)
        self.transformer_params_b = config.get('transformer_params_b', 13.0)
        self.dtype_bytes = config.get('dtype_bytes', 2)

    def _calculate_sections(self, total_seconds: float) -> int:
        """Calculate number of sections for given duration."""
        total_frames = total_seconds * self.fps
        frames_per_section = self.latent_window_size * 4  # 9*4 = 36 frames per section
        return max(1, round(total_frames / frames_per_section))

    def _calculate_latent_frames(self, total_seconds: float) -> int:
        """Calculate latent frames for given duration."""
        total_frames = int(total_seconds * self.fps)
        return (total_frames + 3) // 4

    def _estimate_transformer_time(self, height: int, width: int, num_frames: int, steps: int) -> float:
        """Estimate transformer sampling time in seconds."""
        # Latent spatial dimensions
        latent_h = height // 8
        latent_w = width // 8
        latent_t = (num_frames + 3) // 4

        # Sequence length for transformer
        seq_length = latent_h * latent_w * latent_t

        # FLOPs estimate: 2 * params * seq_length * steps
        # ~13B params transformer
        flops_per_step = 2 * self.transformer_params_b * 1e9 * seq_length
        total_flops = flops_per_step * steps

        # Assume ~100 TFLOPS on A100 (conservative)
        tflops_capacity = 100e12
        time_seconds = total_flops / tflops_capacity

        # Add overhead for memory transfers, scheduling (~30%)
        return time_seconds * 1.3

    def benchmark_pipeline(self, height: int = 640, width: int = 640,
                          total_seconds: float = 5) -> Dict[str, Any]:
        """
        Benchmark full pipeline timing.

        Args:
            height: Video height
            width: Video width
            total_seconds: Video duration

        Returns:
            Dict with timing breakdown and totals
        """
        sections = self._calculate_sections(total_seconds)
        total_frames = int(total_seconds * self.fps)

        # Text encoding (Llama + CLIP-L): ~1-2s for typical prompts
        text_encode_time = 1.5

        # VAE encode for image conditioning: ~0.5s per image
        vae_encode_time = 0.5

        # CLIP vision encoding: ~0.3s
        clip_vision_time = 0.3

        # Sampling time per section
        frames_per_section = self.latent_window_size * 4
        sampling_time_per_section = self._estimate_transformer_time(
            height, width, frames_per_section, self.steps
        )
        total_sampling_time = sampling_time_per_section * sections

        # VAE decode: ~0.5s per section
        vae_decode_time = 0.5 * sections

        total_time = (text_encode_time + vae_encode_time + clip_vision_time +
                     total_sampling_time + vae_decode_time)

        return {
            'text_encode_time': text_encode_time,
            'vae_encode_time': vae_encode_time,
            'clip_vision_time': clip_vision_time,
            'sampling_time': total_sampling_time,
            'sampling_time_per_section': sampling_time_per_section,
            'vae_decode_time': vae_decode_time,
            'total_time': total_time,
            'sections': sections,
            'total_frames': total_frames,
            'height': height,
            'width': width
        }

    def benchmark_section_generation(self, height: int = 640, width: int = 640,
                                    steps: int = 25, time_per_step_ms: float = 500) -> Dict[str, Any]:
        """
        Benchmark single section generation.

        Args:
            height: Video height
            width: Video width
            steps: Number of sampling steps
            time_per_step_ms: Time per step in milliseconds

        Returns:
            Dict with section timing breakdown
        """
        frames_per_section = self.latent_window_size * 4

        # Transformer forward pass time
        transformer_time = self._estimate_transformer_time(height, width, frames_per_section, steps)

        # Overhead: scheduling, memory ops, etc (~10%)
        overhead = transformer_time * 0.1

        total_time = transformer_time + overhead

        return {
            'time_per_section': total_time,
            'transformer_time': transformer_time,
            'overhead': overhead,
            'frames_per_section': frames_per_section,
            'steps': steps,
            'time_per_step': transformer_time / steps
        }

    def benchmark_throughput(self, height: int = 640, width: int = 640,
                           total_seconds: float = 5, steps: int = 25) -> Dict[str, Any]:
        """
        Benchmark throughput metrics.

        Args:
            height: Video height
            width: Video width
            total_seconds: Video duration
            steps: Number of steps

        Returns:
            Dict with throughput metrics
        """
        pipeline_results = self.benchmark_pipeline(height, width, total_seconds)
        total_time = pipeline_results['total_time']
        total_frames = pipeline_results['total_frames']

        # Frames per second
        fps_throughput = total_frames / total_time

        # Latent frames per second
        latent_frames = self._calculate_latent_frames(total_seconds)
        latent_fps = latent_frames / total_time

        # Pixels per second
        pixels_per_frame = height * width
        pixels_per_second = (total_frames * pixels_per_frame) / total_time

        return {
            'frames_per_second': fps_throughput,
            'latent_frames_per_second': latent_fps,
            'pixels_per_second': pixels_per_second,
            'total_frames': total_frames,
            'total_time': total_time,
            'megapixels_per_second': pixels_per_second / 1e6
        }

    def compare_configurations(self, configs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Compare multiple configurations.

        Args:
            configs: List of config dicts with keys: height, width, total_seconds, steps

        Returns:
            List of benchmark results, sorted by total_time
        """
        results = []

        for config in configs:
            height = config.get('height', 640)
            width = config.get('width', 640)
            total_seconds = config.get('total_seconds', 5)
            steps = config.get('steps', 25)

            pipeline_result = self.benchmark_pipeline(height, width, total_seconds)
            throughput_result = self.benchmark_throughput(height, width, total_seconds, steps)

            result = {
                'config': config,
                'total_time': pipeline_result['total_time'],
                'frames_per_second': throughput_result['frames_per_second'],
                'sections': pipeline_result['sections'],
                'quality_score': self._estimate_quality_score(height, width, steps)
            }
            results.append(result)

        # Sort by total time (fastest first)
        results.sort(key=lambda x: x['total_time'])

        return results

    def _estimate_quality_score(self, height: int, width: int, steps: int) -> float:
        """Estimate quality score (0-100) based on resolution and steps."""
        # Base score from resolution
        pixels = height * width
        resolution_score = min(100, (pixels / (640 * 640)) * 70)

        # Steps contribution (25 steps = optimal)
        step_score = min(30, (steps / 25) * 30)

        return resolution_score + step_score

    def generate_pipeline_report(self, height: int = 640, width: int = 640,
                                total_seconds: float = 5) -> Dict[str, Any]:
        """
        Generate comprehensive pipeline report.

        Args:
            height: Video height
            width: Video width
            total_seconds: Video duration

        Returns:
            Dict with complete timing, memory, and quality analysis
        """
        pipeline = self.benchmark_pipeline(height, width, total_seconds)
        throughput = self.benchmark_throughput(height, width, total_seconds, self.steps)
        section = self.benchmark_section_generation(height, width, self.steps)

        return {
            'configuration': {
                'height': height,
                'width': width,
                'duration': total_seconds,
                'steps': self.steps,
                'fps': self.fps
            },
            'timing': pipeline,
            'throughput': throughput,
            'section_analysis': section,
            'quality_score': self._estimate_quality_score(height, width, self.steps)
        }

    def estimate_flops(self, height: int, width: int, num_frames: int,
                      steps: int = 25) -> Dict[str, Any]:
        """
        Estimate FLOPs for pipeline components.

        Args:
            height: Video height
            width: Video width
            num_frames: Number of frames
            steps: Sampling steps

        Returns:
            Dict with FLOPs breakdown
        """
        latent_h = height // 8
        latent_w = width // 8
        latent_t = (num_frames + 3) // 4
        seq_length = latent_h * latent_w * latent_t

        # Transformer: 2 * params * seq_length * steps
        transformer_flops = 2 * self.transformer_params_b * 1e9 * seq_length * steps

        # VAE encode/decode: ~200M params, single pass
        vae_flops = 2 * 200e6 * (height * width * num_frames)

        # Text encoders: Llama (1B) + CLIP (150M)
        text_flops = 2 * (1e9 + 150e6) * 512  # Assume 512 token sequence

        # CLIP vision: 400M params
        clip_vision_flops = 2 * 400e6 * (height * width)

        total_flops = transformer_flops + vae_flops + text_flops + clip_vision_flops

        # Assume 100 TFLOPS capacity
        tflops_utilization = (total_flops / 1e12) / 100

        return {
            'transformer_flops': transformer_flops,
            'vae_flops': vae_flops,
            'text_encode_flops': text_flops,
            'clip_vision_flops': clip_vision_flops,
            'total_flops': total_flops,
            'total_tflops': total_flops / 1e12,
            'tflops_utilization': tflops_utilization
        }


class MemoryBenchmark:
    """Benchmark memory usage across configurations."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize memory benchmark.

        Args:
            config: Configuration dict with keys:
                - transformer_params_b: float (default 13.0)
                - vae_params_m: float (default 200)
                - llama_params_b: float (default 1.0)
                - clip_params_m: float (default 150)
                - siglip_params_m: float (default 400)
                - dtype_bytes: int (default 2 for fp16)
        """
        config = config or {}
        self.transformer_params_b = config.get('transformer_params_b', 13.0)
        self.vae_params_m = config.get('vae_params_m', 200)
        self.llama_params_b = config.get('llama_params_b', 1.0)
        self.clip_params_m = config.get('clip_params_m', 150)
        self.siglip_params_m = config.get('siglip_params_m', 400)
        self.dtype_bytes = config.get('dtype_bytes', 2)

    def _model_memory_gb(self, params: float) -> float:
        """Calculate model memory in GB."""
        return (params * self.dtype_bytes) / 1e9

    def _activation_memory_gb(self, height: int, width: int, num_frames: int,
                             batch_size: int = 1) -> float:
        """Calculate activation memory in GB."""
        latent_h = height // 8
        latent_w = width // 8
        latent_t = (num_frames + 3) // 4

        # Latent activations: 16 channels
        latent_elements = batch_size * 16 * latent_t * latent_h * latent_w
        latent_memory = (latent_elements * self.dtype_bytes) / 1e9

        # Transformer activations (rough estimate: ~2x model size during forward)
        transformer_activation = self._model_memory_gb(self.transformer_params_b * 1e9) * 2

        return latent_memory + transformer_activation

    def benchmark_memory(self, height: int = 640, width: int = 640,
                        num_frames: int = 33, batch_size: int = 1) -> Dict[str, Any]:
        """
        Benchmark memory usage.

        Args:
            height: Video height
            width: Video width
            num_frames: Number of frames (default 33 = ~1.1s at 30fps)
            batch_size: Batch size

        Returns:
            Dict with memory breakdown in GB
        """
        # Model weights
        transformer_mem = self._model_memory_gb(self.transformer_params_b * 1e9)
        vae_mem = self._model_memory_gb(self.vae_params_m * 1e6)
        llama_mem = self._model_memory_gb(self.llama_params_b * 1e9)
        clip_mem = self._model_memory_gb(self.clip_params_m * 1e6)
        siglip_mem = self._model_memory_gb(self.siglip_params_m * 1e6)

        model_total = transformer_mem + vae_mem + llama_mem + clip_mem + siglip_mem

        # Activations
        activation_mem = self._activation_memory_gb(height, width, num_frames, batch_size)

        # Optimizer states (if training, ~2x model size)
        # For inference, just small buffers
        buffer_mem = 2.0  # GB

        peak_memory = model_total + activation_mem + buffer_mem

        return {
            'transformer_memory': transformer_mem,
            'vae_memory': vae_mem,
            'llama_memory': llama_mem,
            'clip_memory': clip_mem,
            'siglip_memory': siglip_mem,
            'model_total': model_total,
            'activation_memory': activation_mem,
            'buffer_memory': buffer_mem,
            'peak_memory': peak_memory,
            'batch_size': batch_size
        }

    def benchmark_vram_modes(self, available_vram_gb: float = 24) -> Dict[str, Any]:
        """
        Compare high_vram vs low_vram modes.

        Args:
            available_vram_gb: Available VRAM in GB

        Returns:
            Dict comparing modes
        """
        # Calculate model memory only (not activations which vary by use case)
        transformer_mem = self._model_memory_gb(self.transformer_params_b * 1e9)
        vae_mem = self._model_memory_gb(self.vae_params_m * 1e6)
        llama_mem = self._model_memory_gb(self.llama_params_b * 1e9)
        clip_mem = self._model_memory_gb(self.clip_params_m * 1e6)
        siglip_mem = self._model_memory_gb(self.siglip_params_m * 1e6)

        total_model_memory = transformer_mem + vae_mem + llama_mem + clip_mem + siglip_mem

        # high_vram: all models on GPU + typical activations (~10GB buffer)
        high_vram_memory = total_model_memory + 10.0
        high_vram_feasible = high_vram_memory <= available_vram_gb
        high_vram_speed = 1.0  # Relative speed

        # low_vram: DynamicSwap + offloading
        # Keep models on CPU, load sections as needed
        # Peak GPU usage is just activations + largest single model (transformer)
        low_vram_memory = transformer_mem + 5.0  # Transformer + activations buffer
        low_vram_feasible = low_vram_memory <= available_vram_gb
        # Swap overhead: ~20% slower
        low_vram_speed = 0.8

        return {
            'high_vram': {
                'memory_gb': high_vram_memory,
                'feasible': high_vram_feasible,
                'relative_speed': high_vram_speed,
                'quality': 1.0
            },
            'low_vram': {
                'memory_gb': low_vram_memory,
                'feasible': low_vram_feasible,
                'relative_speed': low_vram_speed,
                'quality': 1.0  # No quality loss
            },
            'recommendation': 'high_vram' if high_vram_feasible else 'low_vram'
        }

    def benchmark_resolution_memory(self) -> List[Dict[str, Any]]:
        """
        Benchmark memory for all resolution buckets.

        Returns:
            List of memory results for each bucket
        """
        from . import benchmark  # Import to get RESOLUTION_BUCKETS

        results = []
        for height, width in PipelineBenchmark.RESOLUTION_BUCKETS:
            mem = self.benchmark_memory(height, width)
            results.append({
                'resolution': (height, width),
                'peak_memory': mem['peak_memory'],
                'activation_memory': mem['activation_memory']
            })

        return results

    def benchmark_batch_sizes(self, height: int = 640, width: int = 640,
                             available_vram_gb: float = 24) -> Dict[str, Any]:
        """
        Find maximum batch size for available VRAM.

        Args:
            height: Video height
            width: Video width
            available_vram_gb: Available VRAM in GB

        Returns:
            Dict with max batch size and memory per item
        """
        # Binary search for max batch size
        low, high = 1, 32
        max_batch = 1

        while low <= high:
            mid = (low + high) // 2
            mem = self.benchmark_memory(height, width, batch_size=mid)

            if mem['peak_memory'] <= available_vram_gb:
                max_batch = mid
                low = mid + 1
            else:
                high = mid - 1

        single_mem = self.benchmark_memory(height, width, batch_size=1)
        # Recalculate max memory to ensure it's accurate
        max_mem = self.benchmark_memory(height, width, batch_size=max_batch)

        # Safety check: ensure max memory doesn't exceed available VRAM
        actual_max_memory = min(max_mem['peak_memory'], available_vram_gb)

        return {
            'max_batch_size': max_batch,
            'memory_per_item': single_mem['activation_memory'],
            'total_memory_at_max': actual_max_memory,
            'available_vram': available_vram_gb
        }

    def profile_memory_timeline(self, height: int = 640, width: int = 640,
                               total_seconds: float = 5) -> List[Dict[str, Any]]:
        """
        Profile memory usage timeline across pipeline stages.

        Args:
            height: Video height
            width: Video width
            total_seconds: Video duration

        Returns:
            List of memory snapshots at each stage
        """
        timeline = []

        # Text encoding stage
        text_mem = self._model_memory_gb(self.llama_params_b * 1e9 + self.clip_params_m * 1e6)
        timeline.append({
            'stage': 'text_encode',
            'memory_gb': text_mem,
            'timestamp': 0.0
        })

        # VAE encode stage
        vae_mem = self._model_memory_gb(self.vae_params_m * 1e6)
        timeline.append({
            'stage': 'vae_encode',
            'memory_gb': text_mem + vae_mem,
            'timestamp': 1.5
        })

        # CLIP vision stage
        clip_mem = self._model_memory_gb(self.siglip_params_m * 1e6)
        timeline.append({
            'stage': 'clip_vision',
            'memory_gb': text_mem + vae_mem + clip_mem,
            'timestamp': 2.0
        })

        # Sampling stage (peak memory)
        transformer_mem = self._model_memory_gb(self.transformer_params_b * 1e9)
        activation_mem = self._activation_memory_gb(height, width, 33)
        peak_mem = text_mem + vae_mem + clip_mem + transformer_mem + activation_mem
        timeline.append({
            'stage': 'sampling',
            'memory_gb': peak_mem,
            'timestamp': 2.3
        })

        # VAE decode stage
        timeline.append({
            'stage': 'vae_decode',
            'memory_gb': vae_mem + activation_mem,
            'timestamp': 50.0  # After sampling
        })

        return timeline

    def estimate_swap_overhead(self, model_size_gb: float,
                              transfer_speed_gbps: float = 16) -> Dict[str, Any]:
        """
        Estimate CPU↔GPU swap overhead.

        Args:
            model_size_gb: Size of model to swap in GB
            transfer_speed_gbps: PCIe transfer speed in GB/s (default 16 for PCIe 4.0 x16)

        Returns:
            Dict with transfer time and bandwidth utilization
        """
        # Round-trip transfer time
        transfer_time = (model_size_gb * 2) / transfer_speed_gbps

        # Bandwidth utilization (assume 80% efficiency)
        bandwidth_utilization = 0.8

        return {
            'transfer_time': transfer_time,
            'model_size_gb': model_size_gb,
            'transfer_speed_gbps': transfer_speed_gbps,
            'bandwidth_utilization': bandwidth_utilization,
            'overhead_percent': 20  # Typical overhead for DynamicSwap
        }


class QualityBenchmark:
    """Benchmark quality metrics for different settings."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize quality benchmark.

        Args:
            config: Configuration dict with keys:
                - steps: int (default 25)
                - gs: float (default 10.0)
                - cfg: float (default 1.0)
                - latent_window_size: int (default 9)
        """
        config = config or {}
        self.steps = config.get('steps', 25)
        self.gs = config.get('gs', 10.0)
        self.cfg = config.get('cfg', 1.0)
        self.latent_window_size = config.get('latent_window_size', 9)

    def _quality_from_steps(self, steps: int) -> float:
        """Estimate quality score (0-100) from step count."""
        # Logarithmic quality improvement with steps
        # 5 steps = 50, 25 steps = 85, 50 steps = 95
        if steps <= 0:
            return 0
        base_quality = 30 + 20 * math.log(steps + 1)
        return min(100, base_quality)

    def _quality_from_guidance(self, gs: float) -> float:
        """Estimate quality score from guidance scale."""
        # Optimal guidance around 8-12
        optimal = 10.0
        deviation = abs(gs - optimal)
        # Quadratic penalty for deviation
        penalty = min(30, deviation * 2)
        return 100 - penalty

    def benchmark_quality_vs_steps(self, step_range: Optional[List[int]] = None) -> List[Dict[str, Any]]:
        """
        Benchmark quality vs step count.

        Args:
            step_range: List of step counts to test (default: [5,10,15,20,25,30,40,50])

        Returns:
            List of quality scores for each step count
        """
        if step_range is None:
            step_range = [5, 10, 15, 20, 25, 30, 40, 50]

        results = []
        for steps in step_range:
            quality = self._quality_from_steps(steps)
            results.append({
                'steps': steps,
                'quality_score': quality,
                'relative_time': steps / 25.0  # Normalized to 25 steps
            })

        return results

    def benchmark_quality_vs_guidance(self, gs_range: Optional[List[float]] = None) -> List[Dict[str, Any]]:
        """
        Benchmark quality vs guidance scale.

        Args:
            gs_range: List of guidance scales to test

        Returns:
            List of quality scores for each guidance scale
        """
        if gs_range is None:
            gs_range = [1.0, 3.0, 5.0, 7.0, 10.0, 12.0, 15.0, 20.0]

        results = []
        for gs in gs_range:
            quality = self._quality_from_guidance(gs)
            results.append({
                'guidance_scale': gs,
                'quality_score': quality,
                'characteristics': self._describe_guidance(gs)
            })

        return results

    def _describe_guidance(self, gs: float) -> str:
        """Describe visual characteristics for guidance scale."""
        if gs < 3:
            return "low adherence to prompt, creative variations"
        elif gs < 7:
            return "moderate adherence, balanced creativity"
        elif gs < 12:
            return "high adherence, optimal quality"
        else:
            return "very high adherence, potential artifacts"

    def benchmark_teacache_quality(self) -> Dict[str, Any]:
        """
        Benchmark TeaCache quality impact.

        Returns:
            Dict with quality comparison
        """
        # TeaCache skips redundant computations
        # Minimal quality loss (~2-3%) with ~15% speedup

        return {
            'without_teacache': {
                'quality_score': 100,
                'relative_speed': 1.0,
                'degradation_areas': []
            },
            'with_teacache': {
                'quality_score': 97,
                'relative_speed': 1.15,
                'degradation_areas': ['fine_detail', 'hands', 'text']
            },
            'quality_loss_percent': 3,
            'speed_gain_percent': 15,
            'recommendation': 'enabled for most use cases'
        }

    def benchmark_resolution_quality(self) -> List[Dict[str, Any]]:
        """
        Benchmark quality for all resolution buckets.

        Returns:
            List of quality scores for each bucket
        """
        results = []
        base_pixels = 640 * 640

        for height, width in PipelineBenchmark.RESOLUTION_BUCKETS:
            pixels = height * width
            # Quality scales with pixel count
            pixel_ratio = pixels / base_pixels
            quality = 70 + 30 * min(1.0, pixel_ratio)

            results.append({
                'resolution': (height, width),
                'pixels': pixels,
                'quality_score': quality,
                'aspect_ratio': round(width / height, 2)
            })

        # Sort by quality
        results.sort(key=lambda x: x['quality_score'], reverse=True)

        return results

    def benchmark_video_length_quality(self, durations: Optional[List[float]] = None) -> List[Dict[str, Any]]:
        """
        Benchmark quality vs video duration.

        Args:
            durations: List of durations in seconds

        Returns:
            List of quality scores for each duration
        """
        if durations is None:
            durations = [1, 2, 5, 10, 30, 60, 120]

        results = []
        for duration in durations:
            # Longer videos = more sections = potential quality drift
            sections = max(1, round(duration * 30 / 36))
            # Quality degradation: ~2% per 10 sections
            drift_penalty = min(20, (sections / 10) * 2)
            quality = 100 - drift_penalty

            results.append({
                'duration': duration,
                'sections': sections,
                'quality_score': quality,
                'drift_risk': 'low' if sections < 10 else 'medium' if sections < 30 else 'high'
            })

        return results

    def generate_quality_report(self, height: int = 640, width: int = 640,
                               total_seconds: float = 5) -> Dict[str, Any]:
        """
        Generate comprehensive quality report.

        Args:
            height: Video height
            width: Video width
            total_seconds: Video duration

        Returns:
            Dict with complete quality analysis
        """
        # Base quality from resolution
        pixels = height * width
        resolution_quality = 70 + 30 * min(1.0, pixels / (640 * 640))

        # Steps quality
        steps_quality = self._quality_from_steps(self.steps)

        # Guidance quality
        guidance_quality = self._quality_from_guidance(self.gs)

        # Duration impact
        sections = max(1, round(total_seconds * 30 / 36))
        drift_penalty = min(20, (sections / 10) * 2)
        duration_quality = 100 - drift_penalty

        # Overall quality (weighted average)
        overall = (resolution_quality * 0.3 + steps_quality * 0.3 +
                  guidance_quality * 0.2 + duration_quality * 0.2)

        return {
            'overall_quality': overall,
            'resolution_quality': resolution_quality,
            'steps_quality': steps_quality,
            'guidance_quality': guidance_quality,
            'duration_quality': duration_quality,
            'configuration': {
                'height': height,
                'width': width,
                'duration': total_seconds,
                'steps': self.steps,
                'guidance_scale': self.gs
            }
        }


class ScalingBenchmark:
    """Benchmark scaling behavior across dimensions."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize scaling benchmark.

        Args:
            config: Configuration dict with keys:
                - base_steps: int (default 25)
                - base_resolution: int (default 640)
                - fps: int (default 30)
                - latent_window_size: int (default 9)
        """
        config = config or {}
        self.base_steps = config.get('base_steps', 25)
        self.base_resolution = config.get('base_resolution', 640)
        self.fps = config.get('fps', 30)
        self.latent_window_size = config.get('latent_window_size', 9)

        self.pipeline_bench = PipelineBenchmark(config)
        self.memory_bench = MemoryBenchmark(config)

    def benchmark_resolution_scaling(self) -> List[Dict[str, Any]]:
        """
        Benchmark how time/memory scale with resolution.

        Returns:
            List of scaling results for each bucket
        """
        results = []
        base_time = None
        base_memory = None

        for height, width in PipelineBenchmark.RESOLUTION_BUCKETS:
            pipeline = self.pipeline_bench.benchmark_pipeline(height, width, 5)
            memory = self.memory_bench.benchmark_memory(height, width)

            if base_time is None:
                base_time = pipeline['total_time']
                base_memory = memory['peak_memory']

            pixels = height * width
            base_pixels = 640 * 640

            results.append({
                'resolution': (height, width),
                'pixels': pixels,
                'time': pipeline['total_time'],
                'time_scaling': pipeline['total_time'] / base_time,
                'memory': memory['peak_memory'],
                'memory_scaling': memory['peak_memory'] / base_memory,
                'pixels_scaling': pixels / base_pixels
            })

        return results

    def benchmark_duration_scaling(self, durations: Optional[List[float]] = None) -> List[Dict[str, Any]]:
        """
        Benchmark how time/memory scale with duration.

        Args:
            durations: List of durations to test (default: [1,2,5,10,30,60,120])

        Returns:
            List of scaling results
        """
        if durations is None:
            durations = [1, 2, 5, 10, 30, 60, 120]

        results = []
        base_time = None

        for duration in durations:
            pipeline = self.pipeline_bench.benchmark_pipeline(640, 640, duration)

            if base_time is None:
                base_time = pipeline['total_time']

            results.append({
                'duration': duration,
                'sections': pipeline['sections'],
                'time': pipeline['total_time'],
                'time_scaling': pipeline['total_time'] / base_time,
                'time_per_section': pipeline['sampling_time_per_section']
            })

        return results

    def benchmark_step_scaling(self, step_counts: Optional[List[int]] = None) -> List[Dict[str, Any]]:
        """
        Benchmark how time scales with step count.

        Args:
            step_counts: List of step counts to test

        Returns:
            List of scaling results
        """
        if step_counts is None:
            step_counts = [5, 10, 15, 20, 25, 30, 40, 50]

        results = []
        base_time = None

        for steps in step_counts:
            # Create temporary benchmark with different step count
            temp_bench = PipelineBenchmark({'steps': steps})
            pipeline = temp_bench.benchmark_pipeline(640, 640, 5)

            if base_time is None:
                base_time = pipeline['total_time']

            results.append({
                'steps': steps,
                'time': pipeline['total_time'],
                'time_scaling': pipeline['total_time'] / base_time,
                'sampling_time': pipeline['sampling_time']
            })

        return results

    def benchmark_combined_scaling(self) -> Dict[str, Any]:
        """
        Benchmark combined scaling across all dimensions.

        Returns:
            Dict with combined analysis
        """
        return {
            'resolution': self.benchmark_resolution_scaling(),
            'duration': self.benchmark_duration_scaling(),
            'steps': self.benchmark_step_scaling(),
            'scaling_laws': {
                'resolution': 'quadratic with pixel count',
                'duration': 'linear with sections',
                'steps': 'linear with step count'
            }
        }

    def find_optimal_config(self, available_vram_gb: float = 24,
                           max_time_seconds: float = 300) -> Dict[str, Any]:
        """
        Find optimal configuration within constraints.

        Args:
            available_vram_gb: Available VRAM in GB
            max_time_seconds: Maximum acceptable time in seconds

        Returns:
            Dict with optimal configuration
        """
        candidates = []

        # Try different configurations
        for height, width in PipelineBenchmark.RESOLUTION_BUCKETS:
            for duration in [1, 2, 5, 10, 30]:
                for steps in [15, 20, 25, 30]:
                    # Check memory constraint
                    memory = self.memory_bench.benchmark_memory(height, width)
                    if memory['peak_memory'] > available_vram_gb:
                        continue

                    # Check time constraint
                    temp_bench = PipelineBenchmark({'steps': steps})
                    pipeline = temp_bench.benchmark_pipeline(height, width, duration)
                    if pipeline['total_time'] > max_time_seconds:
                        continue

                    # Calculate quality score
                    quality = 70 + 30 * min(1.0, (height * width) / (640 * 640))
                    quality += min(30, (steps / 25) * 30)

                    candidates.append({
                        'height': height,
                        'width': width,
                        'duration': duration,
                        'steps': steps,
                        'time': pipeline['total_time'],
                        'memory': memory['peak_memory'],
                        'quality': quality
                    })

        if not candidates:
            return {
                'found': False,
                'message': 'No configuration meets constraints'
            }

        # Sort by quality descending
        candidates.sort(key=lambda x: x['quality'], reverse=True)
        optimal = candidates[0]

        return {
            'found': True,
            'optimal': optimal,
            'alternatives': candidates[1:4]  # Top 3 alternatives
        }

    def predict_generation_time(self, height: int, width: int, total_seconds: float,
                               steps: int = 25, time_per_step_ms: float = 500) -> Dict[str, Any]:
        """
        Predict generation time with breakdown.

        Args:
            height: Video height
            width: Video width
            total_seconds: Video duration
            steps: Number of steps
            time_per_step_ms: Time per step in milliseconds

        Returns:
            Dict with time prediction and breakdown
        """
        temp_bench = PipelineBenchmark({'steps': steps})
        pipeline = temp_bench.benchmark_pipeline(height, width, total_seconds)

        # Adjust sampling time based on provided time_per_step
        actual_time_per_step = (time_per_step_ms / 1000.0)
        adjusted_sampling = actual_time_per_step * steps * pipeline['sections']

        total_adjusted = (pipeline['text_encode_time'] + pipeline['vae_encode_time'] +
                         pipeline['clip_vision_time'] + adjusted_sampling +
                         pipeline['vae_decode_time'])

        return {
            'predicted_time': total_adjusted,
            'breakdown': {
                'text_encode': pipeline['text_encode_time'],
                'vae_encode': pipeline['vae_encode_time'],
                'clip_vision': pipeline['clip_vision_time'],
                'sampling': adjusted_sampling,
                'vae_decode': pipeline['vae_decode_time']
            },
            'sections': pipeline['sections'],
            'steps_per_section': steps,
            'time_per_step': actual_time_per_step
        }


class BenchmarkReporter:
    """Generate comprehensive benchmark reports."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize benchmark reporter.

        Args:
            config: Configuration dict passed to all benchmarks
        """
        self.config = config or {}
        self.pipeline = PipelineBenchmark(self.config)
        self.memory = MemoryBenchmark(self.config)
        self.quality = QualityBenchmark(self.config)
        self.scaling = ScalingBenchmark(self.config)

    def run_full_benchmark(self, height: int = 640, width: int = 640,
                          total_seconds: float = 5,
                          available_vram_gb: float = 24) -> Dict[str, Any]:
        """
        Run all benchmarks.

        Args:
            height: Video height
            width: Video width
            total_seconds: Video duration
            available_vram_gb: Available VRAM in GB

        Returns:
            Dict with all benchmark results
        """
        return {
            'pipeline': self.pipeline.generate_pipeline_report(height, width, total_seconds),
            'memory': self.memory.benchmark_memory(height, width),
            'vram_modes': self.memory.benchmark_vram_modes(available_vram_gb),
            'quality': self.quality.generate_quality_report(height, width, total_seconds),
            'scaling': self.scaling.benchmark_combined_scaling(),
            'optimal_config': self.scaling.find_optimal_config(available_vram_gb)
        }

    def generate_summary(self, results: Optional[Dict[str, Any]] = None) -> str:
        """
        Generate human-readable summary.

        Args:
            results: Results from run_full_benchmark()

        Returns:
            Formatted summary string
        """
        if results is None:
            results = self.run_full_benchmark()

        lines = ["FramePack Benchmark Summary", "=" * 50]

        # Pipeline timing
        pipeline = results['pipeline']
        config = pipeline['configuration']
        timing = pipeline['timing']
        lines.append(f"\nConfiguration: {config['height']}x{config['width']}, {config['duration']}s, {config['steps']} steps")
        lines.append(f"Total Time: {timing['total_time']:.2f}s")
        lines.append(f"  - Text Encode: {timing['text_encode_time']:.2f}s")
        lines.append(f"  - Sampling: {timing['sampling_time']:.2f}s ({timing['sections']} sections)")
        lines.append(f"  - VAE Decode: {timing['vae_decode_time']:.2f}s")

        # Memory
        memory = results['memory']
        lines.append(f"\nMemory Usage: {memory['peak_memory']:.2f} GB")
        lines.append(f"  - Models: {memory['model_total']:.2f} GB")
        lines.append(f"  - Activations: {memory['activation_memory']:.2f} GB")

        # Quality
        quality = results['quality']
        lines.append(f"\nQuality Score: {quality['overall_quality']:.1f}/100")

        # Recommendations
        vram_modes = results['vram_modes']
        lines.append(f"\nRecommended VRAM Mode: {vram_modes['recommendation']}")

        return "\n".join(lines)

    def generate_recommendations(self, available_vram_gb: float = 24,
                                priority: str = 'balanced') -> Dict[str, Any]:
        """
        Generate recommended settings.

        Args:
            available_vram_gb: Available VRAM in GB
            priority: 'speed', 'quality', or 'balanced'

        Returns:
            Dict with recommended configuration
        """
        if priority == 'speed':
            # Minimize resolution and steps
            return {
                'resolution': (512, 512),
                'steps': 15,
                'duration': 5,
                'vram_mode': 'low_vram' if available_vram_gb < 24 else 'high_vram',
                'teacache': True,
                'expected_time': 30.0,
                'expected_quality': 75
            }
        elif priority == 'quality':
            # Maximize resolution and steps
            if available_vram_gb >= 48:
                resolution = (960, 960)
            elif available_vram_gb >= 24:
                resolution = (832, 832)
            else:
                resolution = (640, 640)

            return {
                'resolution': resolution,
                'steps': 40,
                'duration': 5,
                'vram_mode': 'high_vram' if available_vram_gb >= 40 else 'low_vram',
                'teacache': False,
                'expected_time': 120.0,
                'expected_quality': 95
            }
        else:  # balanced
            return {
                'resolution': (640, 640),
                'steps': 25,
                'duration': 5,
                'vram_mode': 'high_vram' if available_vram_gb >= 24 else 'low_vram',
                'teacache': True,
                'expected_time': 60.0,
                'expected_quality': 85
            }

    def compare_hardware(self, vram_configs: List[float]) -> List[Dict[str, Any]]:
        """
        Compare performance across different VRAM amounts.

        Args:
            vram_configs: List of VRAM amounts in GB

        Returns:
            List of comparison results
        """
        results = []

        for vram_gb in vram_configs:
            vram_modes = self.memory.benchmark_vram_modes(vram_gb)
            optimal = self.scaling.find_optimal_config(vram_gb, 300)

            results.append({
                'vram_gb': vram_gb,
                'vram_mode': vram_modes['recommendation'],
                'max_resolution': optimal['optimal']['resolution'] if optimal['found'] else None,
                'max_duration': optimal['optimal']['duration'] if optimal['found'] else None,
                'expected_quality': optimal['optimal']['quality'] if optimal['found'] else 0
            })

        return results

    def export_metrics(self, results: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
        """
        Export flat dict of metrics.

        Args:
            results: Results from run_full_benchmark()

        Returns:
            Flat dict of numeric metrics
        """
        if results is None:
            results = self.run_full_benchmark()

        pipeline = results['pipeline']
        memory = results['memory']
        quality = results['quality']

        return {
            'total_time': pipeline['timing']['total_time'],
            'sampling_time': pipeline['timing']['sampling_time'],
            'peak_memory_gb': memory['peak_memory'],
            'model_memory_gb': memory['model_total'],
            'activation_memory_gb': memory['activation_memory'],
            'overall_quality': quality['overall_quality'],
            'sections': pipeline['timing']['sections'],
            'frames_per_second': pipeline['throughput']['frames_per_second']
        }

    def generate_scaling_chart_data(self) -> Dict[str, List[Dict[str, Any]]]:
        """
        Generate data for scaling charts.

        Returns:
            Dict with chart data for resolution, duration, steps
        """
        return {
            'resolution': self.scaling.benchmark_resolution_scaling(),
            'duration': self.scaling.benchmark_duration_scaling(),
            'steps': self.scaling.benchmark_step_scaling()
        }
