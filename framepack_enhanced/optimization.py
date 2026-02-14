"""
Optimization module for FramePack video diffusion pipeline.

Provides memory optimization, sampling optimization, resolution planning,
TeaCache analysis, and frame budget planning for efficient video generation.
"""

import math
from typing import Dict, List, Optional, Any, Tuple


class MemoryOptimizer:
    """Optimize GPU memory usage for FramePack pipeline."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize memory optimizer.

        Args:
            config: Configuration dict with model size parameters.
                Defaults: transformer_params_b=13.0, vae_params_m=200,
                llama_params_b=1.0, clip_params_m=150, siglip_params_m=400,
                dtype_bytes=2
        """
        default_config = {
            'transformer_params_b': 13.0,  # billion params
            'vae_params_m': 200,  # million params
            'llama_params_b': 1.0,  # billion params
            'clip_params_m': 150,  # million params
            'siglip_params_m': 400,  # million params
            'dtype_bytes': 2  # bf16/fp16
        }
        self.config = {**default_config, **(config or {})}

        # Convert to GB
        self.transformer_size_gb = self.config['transformer_params_b'] * self.config['dtype_bytes']
        self.vae_size_gb = self.config['vae_params_m'] * self.config['dtype_bytes'] / 1000
        self.llama_size_gb = self.config['llama_params_b'] * self.config['dtype_bytes']
        self.clip_size_gb = self.config['clip_params_m'] * self.config['dtype_bytes'] / 1000
        self.siglip_size_gb = self.config['siglip_params_m'] * self.config['dtype_bytes'] / 1000

    def optimize_offload_strategy(self, available_vram_gb: float) -> Dict[str, Any]:
        """
        Determine which models to offload and in what order.

        Args:
            available_vram_gb: Available GPU memory in GB

        Returns:
            Dict with offload_models, offload_order, estimated_peak_memory,
            use_dynamic_swap recommendation
        """
        total_model_size = (
            self.transformer_size_gb + self.vae_size_gb +
            self.llama_size_gb + self.clip_size_gb + self.siglip_size_gb
        )

        offload_models = []
        offload_order = []
        use_dynamic_swap = False

        if available_vram_gb >= 60:
            # High VRAM: keep everything on GPU
            estimated_peak = total_model_size + 8  # +8GB for activations
            use_dynamic_swap = False
        elif available_vram_gb >= 24:
            # Standard VRAM: offload encoders, keep transformer on GPU
            offload_models = ['llama', 'clip', 'siglip', 'vae']
            offload_order = ['llama', 'clip', 'siglip', 'vae', 'transformer']
            estimated_peak = self.transformer_size_gb + 10  # transformer + activations
            use_dynamic_swap = True
        elif available_vram_gb >= 12:
            # Medium VRAM: offload everything except active model
            offload_models = ['llama', 'clip', 'siglip', 'vae', 'transformer']
            offload_order = ['llama', 'clip', 'siglip', 'vae', 'transformer']
            estimated_peak = self.transformer_size_gb + 6  # largest model + activations
            use_dynamic_swap = True
        else:
            # Low VRAM: aggressive offloading
            offload_models = ['llama', 'clip', 'siglip', 'vae', 'transformer']
            offload_order = ['llama', 'clip', 'siglip', 'vae', 'transformer']
            estimated_peak = self.transformer_size_gb + 4
            use_dynamic_swap = True

        return {
            'offload_models': offload_models,
            'offload_order': offload_order,
            'estimated_peak_memory_gb': round(estimated_peak, 2),
            'use_dynamic_swap': use_dynamic_swap,
            'total_model_size_gb': round(total_model_size, 2),
            'available_vram_gb': available_vram_gb,
            'recommendation': 'DynamicSwap' if use_dynamic_swap else 'KeepOnGPU'
        }

    def compute_peak_memory(
        self,
        height: int,
        width: int,
        num_frames: int,
        batch_size: int = 1
    ) -> Dict[str, float]:
        """
        Compute peak memory usage during each pipeline stage.

        Args:
            height: Video height in pixels
            width: Video width in pixels
            num_frames: Number of frames
            batch_size: Batch size

        Returns:
            Dict with memory usage (GB) for each stage
        """
        # Latent dimensions: 8x spatial, 4x temporal downsampling
        latent_h = height // 8
        latent_w = width // 8
        latent_f = (num_frames + 3) // 4  # ceil division
        latent_c = 16  # channels

        # Memory per latent tensor in bytes
        latent_size_bytes = batch_size * latent_c * latent_f * latent_h * latent_w * 2  # fp16
        latent_size_gb = latent_size_bytes / (1024**3)

        # Text encoding stage
        text_encode_memory = self.llama_size_gb + self.clip_size_gb + 0.5  # +0.5GB for embeddings

        # VAE encoding stage
        pixel_tensor_bytes = batch_size * 3 * num_frames * height * width * 2
        pixel_tensor_gb = pixel_tensor_bytes / (1024**3)
        vae_encode_memory = self.vae_size_gb + pixel_tensor_gb + latent_size_gb + 1.0

        # Image encoder (I2V conditioning)
        clip_vision_memory = self.siglip_size_gb + pixel_tensor_gb * 0.1 + 0.5  # single frame

        # Sampling stage (transformer)
        # Transformer needs: model weights + 2 latent copies + attention cache
        attention_memory = latent_size_gb * 0.3  # rough estimate for attention KV cache
        sampling_memory = self.transformer_size_gb + latent_size_gb * 2 + attention_memory + 2.0

        # VAE decoding stage
        vae_decode_memory = self.vae_size_gb + pixel_tensor_gb + latent_size_gb + 1.0

        return {
            'text_encode_gb': round(text_encode_memory, 2),
            'vae_encode_gb': round(vae_encode_memory, 2),
            'clip_vision_gb': round(clip_vision_memory, 2),
            'sampling_gb': round(sampling_memory, 2),
            'vae_decode_gb': round(vae_decode_memory, 2),
            'peak_overall_gb': round(max(
                text_encode_memory, vae_encode_memory, clip_vision_memory,
                sampling_memory, vae_decode_memory
            ), 2),
            'latent_size_gb': round(latent_size_gb, 2)
        }

    def optimize_vae_settings(
        self,
        available_vram_gb: float,
        height: int,
        width: int
    ) -> Dict[str, Any]:
        """
        Recommend VAE slicing/tiling settings based on VRAM.

        Args:
            available_vram_gb: Available GPU memory in GB
            height: Video height
            width: Video width

        Returns:
            Dict with enable_slicing, enable_tiling recommendations
        """
        total_pixels = height * width

        enable_slicing = False
        enable_tiling = False
        reasoning = []

        if available_vram_gb < 12:
            enable_slicing = True
            enable_tiling = True
            reasoning.append("Low VRAM: enable both slicing and tiling")
        elif available_vram_gb < 24:
            if total_pixels > 640 * 640:
                enable_tiling = True
                reasoning.append("Medium VRAM + high resolution: enable tiling")
            else:
                reasoning.append("Medium VRAM: no slicing/tiling needed")
        else:
            reasoning.append("High VRAM: no slicing/tiling needed")

        return {
            'enable_slicing': enable_slicing,
            'enable_tiling': enable_tiling,
            'reasoning': '; '.join(reasoning),
            'available_vram_gb': available_vram_gb,
            'resolution': f'{height}x{width}'
        }

    def recommend_gpu_preservation(self, available_vram_gb: float) -> Dict[str, Any]:
        """
        Recommend optimal gpu_memory_preservation value.

        Args:
            available_vram_gb: Available GPU memory in GB

        Returns:
            Dict with recommended preservation value and reasoning
        """
        if available_vram_gb >= 80:
            preservation = 128
            reasoning = "Very high VRAM: maximize performance with 128GB preservation"
        elif available_vram_gb >= 60:
            preservation = 64
            reasoning = "High VRAM: use 64GB preservation for balance"
        elif available_vram_gb >= 40:
            preservation = 32
            reasoning = "Good VRAM: use 32GB preservation"
        elif available_vram_gb >= 24:
            preservation = 16
            reasoning = "Standard VRAM: use 16GB preservation"
        elif available_vram_gb >= 16:
            preservation = 8
            reasoning = "Medium VRAM: use 8GB preservation"
        else:
            preservation = 6
            reasoning = "Low VRAM: use default 6GB preservation"

        return {
            'gpu_memory_preservation_gb': preservation,
            'reasoning': reasoning,
            'available_vram_gb': available_vram_gb
        }

    def estimate_dynamic_swap_benefit(self, model_size_gb: float) -> Dict[str, Any]:
        """
        Estimate DynamicSwap time savings vs sequential offload.

        Args:
            model_size_gb: Model size in GB

        Returns:
            Dict with time savings, memory overhead, access latency
        """
        # DynamicSwap uses lazy __getattr__ patching
        # Sequential offload: must load entire model before use
        # DynamicSwap: loads parameters on-demand

        # Estimate: PCIe 4.0 x16 = ~32 GB/s bidirectional
        pcie_bandwidth_gbs = 32.0

        # Sequential offload: load entire model
        sequential_load_time_s = model_size_gb / pcie_bandwidth_gbs

        # DynamicSwap: only loads actively used parameters (~30% speedup)
        dynamic_load_time_s = sequential_load_time_s * 0.7

        time_savings_s = sequential_load_time_s - dynamic_load_time_s
        time_savings_pct = (time_savings_s / sequential_load_time_s) * 100

        # Memory overhead: small hash table for tracking parameter locations
        memory_overhead_mb = model_size_gb * 0.01  # ~1% overhead

        # Latency per parameter access (first access only)
        latency_per_param_us = 50  # microseconds for __getattr__ dispatch

        return {
            'time_savings_seconds': round(time_savings_s, 3),
            'time_savings_percent': round(time_savings_pct, 1),
            'sequential_load_time_s': round(sequential_load_time_s, 3),
            'dynamic_load_time_s': round(dynamic_load_time_s, 3),
            'memory_overhead_mb': round(memory_overhead_mb, 2),
            'latency_per_param_us': latency_per_param_us,
            'recommendation': 'Use DynamicSwap for 3x faster loading' if time_savings_pct > 20 else 'Marginal benefit'
        }

    def plan_model_lifecycle(self, available_vram_gb: float) -> List[Dict[str, Any]]:
        """
        Plan ordered sequence of load/offload operations.

        Args:
            available_vram_gb: Available GPU memory in GB

        Returns:
            List of operations with memory state at each step
        """
        operations = []
        current_memory = 0.0

        strategy = self.optimize_offload_strategy(available_vram_gb)

        if strategy['recommendation'] == 'KeepOnGPU':
            # High VRAM: load everything at start
            operations.append({
                'step': 1,
                'action': 'load_all_models',
                'models': ['llama', 'clip', 'siglip', 'vae', 'transformer'],
                'memory_before_gb': 0.0,
                'memory_after_gb': strategy['total_model_size_gb'],
                'reasoning': 'High VRAM mode: keep all models on GPU'
            })
            return operations

        # DynamicSwap mode: load on demand
        step = 1

        # Step 1: Load text encoders
        text_encoder_size = self.llama_size_gb + self.clip_size_gb
        operations.append({
            'step': step,
            'action': 'load',
            'models': ['llama', 'clip'],
            'memory_before_gb': round(current_memory, 2),
            'memory_after_gb': round(current_memory + text_encoder_size, 2),
            'reasoning': 'Text encoding stage'
        })
        current_memory += text_encoder_size
        step += 1

        # Step 2: Offload text encoders, load VAE
        operations.append({
            'step': step,
            'action': 'offload',
            'models': ['llama', 'clip'],
            'memory_before_gb': round(current_memory, 2),
            'memory_after_gb': round(current_memory - text_encoder_size, 2),
            'reasoning': 'Text encoding complete'
        })
        current_memory -= text_encoder_size
        step += 1

        operations.append({
            'step': step,
            'action': 'load',
            'models': ['vae'],
            'memory_before_gb': round(current_memory, 2),
            'memory_after_gb': round(current_memory + self.vae_size_gb, 2),
            'reasoning': 'VAE encoding stage'
        })
        current_memory += self.vae_size_gb
        step += 1

        # Step 3: Offload VAE, load SigLIP (if I2V)
        operations.append({
            'step': step,
            'action': 'offload',
            'models': ['vae'],
            'memory_before_gb': round(current_memory, 2),
            'memory_after_gb': round(current_memory - self.vae_size_gb, 2),
            'reasoning': 'VAE encoding complete'
        })
        current_memory -= self.vae_size_gb
        step += 1

        operations.append({
            'step': step,
            'action': 'load',
            'models': ['siglip'],
            'memory_before_gb': round(current_memory, 2),
            'memory_after_gb': round(current_memory + self.siglip_size_gb, 2),
            'reasoning': 'Image encoding stage (I2V)'
        })
        current_memory += self.siglip_size_gb
        step += 1

        # Step 4: Offload SigLIP, load transformer
        operations.append({
            'step': step,
            'action': 'offload',
            'models': ['siglip'],
            'memory_before_gb': round(current_memory, 2),
            'memory_after_gb': round(current_memory - self.siglip_size_gb, 2),
            'reasoning': 'Image encoding complete'
        })
        current_memory -= self.siglip_size_gb
        step += 1

        operations.append({
            'step': step,
            'action': 'load',
            'models': ['transformer'],
            'memory_before_gb': round(current_memory, 2),
            'memory_after_gb': round(current_memory + self.transformer_size_gb, 2),
            'reasoning': 'Sampling stage (main generation loop)'
        })
        current_memory += self.transformer_size_gb
        step += 1

        # Step 5: Offload transformer, load VAE for decoding
        operations.append({
            'step': step,
            'action': 'offload',
            'models': ['transformer'],
            'memory_before_gb': round(current_memory, 2),
            'memory_after_gb': round(current_memory - self.transformer_size_gb, 2),
            'reasoning': 'Sampling complete'
        })
        current_memory -= self.transformer_size_gb
        step += 1

        operations.append({
            'step': step,
            'action': 'load',
            'models': ['vae'],
            'memory_before_gb': round(current_memory, 2),
            'memory_after_gb': round(current_memory + self.vae_size_gb, 2),
            'reasoning': 'VAE decoding stage'
        })
        current_memory += self.vae_size_gb
        step += 1

        # Step 6: Offload VAE (complete)
        operations.append({
            'step': step,
            'action': 'offload',
            'models': ['vae'],
            'memory_before_gb': round(current_memory, 2),
            'memory_after_gb': 0.0,
            'reasoning': 'Generation complete'
        })

        return operations


class SamplingOptimizer:
    """Optimize sampling parameters for quality/speed tradeoffs."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize sampling optimizer.

        Args:
            config: Configuration dict.
                Defaults: steps=25, cfg=1.0, gs=10.0, rs=0.0, latent_window_size=9
        """
        default_config = {
            'steps': 25,
            'cfg': 1.0,
            'gs': 10.0,  # guidance scale
            'rs': 0.0,  # rescale
            'latent_window_size': 9
        }
        self.config = {**default_config, **(config or {})}

    def optimize_steps(self, target_quality: str = 'balanced') -> Dict[str, Any]:
        """
        Recommend sampling steps for quality target.

        Args:
            target_quality: 'speed', 'balanced', or 'quality'

        Returns:
            Dict with recommended steps and time impact estimate
        """
        presets = {
            'speed': {
                'steps': 10,
                'time_multiplier': 0.4,
                'quality_note': 'Fast generation, may have artifacts'
            },
            'balanced': {
                'steps': 25,
                'time_multiplier': 1.0,
                'quality_note': 'Default quality/speed balance'
            },
            'quality': {
                'steps': 50,
                'time_multiplier': 2.0,
                'quality_note': 'High quality, slower generation'
            }
        }

        preset = presets.get(target_quality, presets['balanced'])

        return {
            'recommended_steps': preset['steps'],
            'target_quality': target_quality,
            'time_multiplier': preset['time_multiplier'],
            'quality_note': preset['quality_note'],
            'base_steps': self.config['steps']
        }

    def optimize_guidance(self, content_type: str = 'general') -> Dict[str, Any]:
        """
        Recommend guidance parameters for content type.

        Args:
            content_type: 'general', 'character', 'landscape', 'abstract'

        Returns:
            Dict with recommended gs/cfg/rs values
        """
        presets = {
            'general': {
                'gs': 10.0,
                'cfg': 1.0,
                'rs': 0.0,
                'note': 'Default distilled guidance'
            },
            'character': {
                'gs': 12.0,
                'cfg': 1.0,
                'rs': 0.1,
                'note': 'Higher guidance for character consistency'
            },
            'landscape': {
                'gs': 8.0,
                'cfg': 1.0,
                'rs': 0.0,
                'note': 'Lower guidance for natural scenes'
            },
            'abstract': {
                'gs': 15.0,
                'cfg': 1.0,
                'rs': 0.2,
                'note': 'High guidance for creative content'
            }
        }

        preset = presets.get(content_type, presets['general'])

        return {
            'content_type': content_type,
            'recommended_gs': preset['gs'],
            'recommended_cfg': preset['cfg'],
            'recommended_rs': preset['rs'],
            'note': preset['note']
        }

    def analyze_step_quality_tradeoff(
        self,
        min_steps: int = 5,
        max_steps: int = 50
    ) -> List[Dict[str, Any]]:
        """
        Analyze quality vs speed tradeoff across step counts.

        Args:
            min_steps: Minimum steps to analyze
            max_steps: Maximum steps to analyze

        Returns:
            List of dicts with step count, estimated quality, relative speed
        """
        results = []

        # Quality estimation: logarithmic improvement with steps
        # Speed: linear with steps

        for steps in range(min_steps, max_steps + 1, 5):
            # Quality score: 0-100, logarithmic growth
            quality_score = min(100, 30 * math.log2(steps + 1))

            # Relative speed (inverse of steps)
            relative_speed = self.config['steps'] / steps

            # Time per step estimate
            time_estimate_s = steps * 0.5  # ~500ms per step

            results.append({
                'steps': steps,
                'estimated_quality_score': round(quality_score, 1),
                'relative_speed': round(relative_speed, 2),
                'estimated_time_s': round(time_estimate_s, 1),
                'quality_speed_ratio': round(quality_score / steps, 2)
            })

        return results

    def optimize_for_speed(
        self,
        max_time_seconds: Optional[float] = None,
        height: int = 640,
        width: int = 640,
        total_seconds: float = 5
    ) -> Dict[str, Any]:
        """
        Optimize parameters for fastest generation.

        Args:
            max_time_seconds: Maximum allowed generation time
            height: Video height
            width: Video width
            total_seconds: Video duration

        Returns:
            Dict with optimized parameters
        """
        # Start with minimum viable steps
        optimized_steps = 10

        if max_time_seconds is not None:
            # Estimate steps that fit in time budget
            # Assume 500ms per step as baseline
            time_per_step = 0.5
            max_steps = int(max_time_seconds / time_per_step)
            optimized_steps = max(5, min(max_steps, optimized_steps))

        return {
            'steps': optimized_steps,
            'gs': 8.0,  # Lower guidance for speed
            'cfg': 1.0,
            'rs': 0.0,
            'enable_teacache': True,
            'estimated_time_s': round(optimized_steps * 0.5, 1),
            'quality_note': 'Speed-optimized, may sacrifice some quality',
            'max_time_seconds': max_time_seconds
        }

    def optimize_for_quality(
        self,
        height: int = 640,
        width: int = 640,
        total_seconds: float = 5
    ) -> Dict[str, Any]:
        """
        Optimize parameters for best quality.

        Args:
            height: Video height
            width: Video width
            total_seconds: Video duration

        Returns:
            Dict with optimized parameters
        """
        return {
            'steps': 50,
            'gs': 12.0,  # Higher guidance for quality
            'cfg': 1.0,
            'rs': 0.1,
            'enable_teacache': False,  # Disable cache for max quality
            'estimated_time_s': round(50 * 0.5, 1),
            'quality_note': 'Quality-optimized, slower generation',
            'resolution': f'{height}x{width}',
            'duration_s': total_seconds
        }

    def analyze_sigma_schedule(
        self,
        num_steps: int = 25,
        seq_length: Optional[int] = None,
        height: int = 640,
        width: int = 640,
        frames: int = 33
    ) -> Dict[str, Any]:
        """
        Analyze sigma noise schedule distribution.

        Args:
            num_steps: Number of sampling steps
            seq_length: Sequence length for flux time shift
            height: Video height
            width: Video width
            frames: Number of frames

        Returns:
            Dict with sigma distribution analysis
        """
        # Compute context length for flux time shift
        if seq_length is None:
            # FramePack uses latent dimensions
            latent_h = height // 8
            latent_w = width // 8
            latent_f = (frames + 3) // 4
            seq_length = latent_h * latent_w * latent_f

        # Flux time shift parameters
        k = (1.15 - 0.5) / (4096 - 256)
        b = 0.5 - k * 256
        mu = min(k * seq_length + b, math.log(7))
        sigma_param = 1.0

        # Generate timesteps
        timesteps = [i / num_steps for i in range(num_steps + 1)]

        # Apply flux time shift
        shifted_timesteps = []
        for t in timesteps:
            if t == 0:
                shifted_t = 0
            else:
                shifted_t = math.exp(mu) / (math.exp(mu) + ((1/t - 1) ** sigma_param))
            shifted_timesteps.append(shifted_t)

        # Analyze distribution
        low_noise_steps = sum(1 for t in shifted_timesteps if t < 0.3)
        mid_noise_steps = sum(1 for t in shifted_timesteps if 0.3 <= t < 0.7)
        high_noise_steps = sum(1 for t in shifted_timesteps if t >= 0.7)

        return {
            'num_steps': num_steps,
            'seq_length': seq_length,
            'mu': round(mu, 3),
            'sigma_param': sigma_param,
            'low_noise_steps': low_noise_steps,
            'mid_noise_steps': mid_noise_steps,
            'high_noise_steps': high_noise_steps,
            'timestep_range': (round(min(shifted_timesteps), 3), round(max(shifted_timesteps), 3)),
            'note': 'Flux time shift concentrates steps at critical noise levels'
        }


class ResolutionOptimizer:
    """Optimize resolution and frame count for best quality/performance."""

    # FramePack's 14 resolution buckets at 640p
    RESOLUTION_BUCKETS = [
        (640, 384),   # 16:9.6 ultrawide
        (640, 416),   # ~3:2
        (640, 448),   # ~10:7
        (640, 480),   # 4:3
        (640, 512),   # 5:4
        (640, 544),   # ~6:5
        (640, 576),   # ~10:9
        (640, 608),   # nearly square
        (640, 640),   # 1:1 square
        (608, 640),   # nearly square vertical
        (576, 640),   # ~9:10 portrait
        (544, 640),   # ~5:6 portrait
        (512, 640),   # 4:5 portrait
        (480, 640)    # 3:4 portrait
    ]

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize resolution optimizer.

        Args:
            config: Configuration dict.
                Defaults: target_resolution=640, fps=30, latent_window_size=9,
                max_total_seconds=120
        """
        default_config = {
            'target_resolution': 640,
            'fps': 30,
            'latent_window_size': 9,
            'max_total_seconds': 120
        }
        self.config = {**default_config, **(config or {})}

    def optimize_resolution(
        self,
        original_h: int,
        original_w: int,
        available_vram_gb: float = 24
    ) -> Dict[str, Any]:
        """
        Find best resolution bucket for input dimensions.

        Args:
            original_h: Original height
            original_w: Original width
            available_vram_gb: Available GPU memory

        Returns:
            Dict with best bucket, VRAM usage, quality notes
        """
        original_aspect = original_w / original_h

        # Find bucket with closest aspect ratio
        best_bucket = None
        min_aspect_diff = float('inf')

        for h, w in self.RESOLUTION_BUCKETS:
            bucket_aspect = w / h
            aspect_diff = abs(bucket_aspect - original_aspect)

            if aspect_diff < min_aspect_diff:
                min_aspect_diff = aspect_diff
                best_bucket = (h, w)

        # Estimate VRAM usage for this bucket
        h, w = best_bucket
        latent_h = h // 8
        latent_w = w // 8
        latent_f = 9  # default window

        # Rough VRAM estimate for 33 frames
        vram_estimate_gb = (latent_h * latent_w * latent_f * 16 * 2) / (1024**3) * 10  # 10x for model + activations

        quality_notes = []
        if min_aspect_diff < 0.05:
            quality_notes.append("Excellent aspect ratio match")
        elif min_aspect_diff < 0.15:
            quality_notes.append("Good aspect ratio match")
        else:
            quality_notes.append("Aspect ratio mismatch may cause distortion")

        if vram_estimate_gb > available_vram_gb:
            quality_notes.append("WARNING: May exceed VRAM")

        return {
            'best_bucket': best_bucket,
            'bucket_height': best_bucket[0],
            'bucket_width': best_bucket[1],
            'original_resolution': (original_h, original_w),
            'aspect_ratio_diff': round(min_aspect_diff, 4),
            'vram_estimate_gb': round(vram_estimate_gb, 2),
            'available_vram_gb': available_vram_gb,
            'quality_notes': '; '.join(quality_notes)
        }

    def optimize_frame_count(
        self,
        total_seconds: float,
        available_vram_gb: float = 24,
        height: int = 640,
        width: int = 640
    ) -> Dict[str, Any]:
        """
        Optimize number of sections for video duration.

        Args:
            total_seconds: Video duration in seconds
            available_vram_gb: Available GPU memory
            height: Video height
            width: Video width

        Returns:
            Dict with sections count, memory per section, total memory
        """
        fps = self.config['fps']
        latent_window_size = self.config['latent_window_size']

        # Frames per section: (window_size * 4 - 3)
        frames_per_section = latent_window_size * 4 - 3
        total_frames = int(total_seconds * fps)

        # Number of sections needed
        num_sections = math.ceil(total_frames / frames_per_section)

        # Memory per section
        latent_h = height // 8
        latent_w = width // 8
        latent_f = (frames_per_section + 3) // 4
        memory_per_section_gb = (latent_h * latent_w * latent_f * 16 * 2) / (1024**3)

        # Total memory (including model)
        total_memory_gb = memory_per_section_gb * 2 + 13.0  # 2x latent + transformer

        return {
            'total_seconds': total_seconds,
            'total_frames': total_frames,
            'frames_per_section': frames_per_section,
            'num_sections': num_sections,
            'memory_per_section_gb': round(memory_per_section_gb, 2),
            'total_memory_gb': round(total_memory_gb, 2),
            'available_vram_gb': available_vram_gb,
            'fits_in_vram': total_memory_gb <= available_vram_gb
        }

    def compute_generation_plan(
        self,
        total_seconds: float,
        height: int = 640,
        width: int = 640
    ) -> Dict[str, Any]:
        """
        Compute full generation plan with sections and padding.

        Args:
            total_seconds: Video duration
            height: Video height
            width: Video width

        Returns:
            Dict with sections, padding, generation order
        """
        fps = self.config['fps']
        latent_window_size = self.config['latent_window_size']

        frames_per_section = latent_window_size * 4 - 3  # 33 frames
        total_frames = int(total_seconds * fps)
        num_sections = math.ceil(total_frames / frames_per_section)

        # Compute padding sequence
        if num_sections <= 1:
            padding = [0]
        elif num_sections == 2:
            padding = [3, 0]
        elif num_sections == 3:
            padding = [3, 1, 0]
        else:
            # [3] + [2]*(N-3) + [1, 0]
            padding = [3] + [2] * (num_sections - 3) + [1, 0]

        # Generation order: inverted (reverse)
        generation_order = list(range(num_sections - 1, -1, -1))

        # Total latent frames
        total_latent_frames = num_sections * latent_window_size

        return {
            'total_seconds': total_seconds,
            'total_frames': total_frames,
            'num_sections': num_sections,
            'frames_per_section': frames_per_section,
            'latent_window_size': latent_window_size,
            'padding_sequence': padding,
            'generation_order': generation_order,
            'total_latent_frames': total_latent_frames,
            'resolution': f'{height}x{width}'
        }

    def analyze_resolution_quality(self) -> List[Dict[str, Any]]:
        """
        Analyze all resolution buckets by quality metrics.

        Returns:
            List of buckets ranked by quality
        """
        results = []

        for h, w in self.RESOLUTION_BUCKETS:
            total_pixels = h * w
            aspect_ratio = w / h

            # Quality score: higher pixels + aspect ratio balance
            # Penalize extreme aspect ratios
            aspect_penalty = abs(aspect_ratio - 1.0)  # 0 for square, higher for extreme
            quality_score = total_pixels * (1.0 - aspect_penalty * 0.2)

            results.append({
                'height': h,
                'width': w,
                'total_pixels': total_pixels,
                'aspect_ratio': round(aspect_ratio, 3),
                'quality_score': round(quality_score, 2),
                'aspect_name': self._aspect_ratio_name(aspect_ratio)
            })

        # Sort by quality score descending
        results.sort(key=lambda x: x['quality_score'], reverse=True)

        return results

    def _aspect_ratio_name(self, ratio: float) -> str:
        """Convert aspect ratio to common name."""
        if abs(ratio - 1.0) < 0.05:
            return '1:1 (square)'
        elif abs(ratio - 4/3) < 0.05:
            return '4:3'
        elif abs(ratio - 3/4) < 0.05:
            return '3:4 (portrait)'
        elif abs(ratio - 16/9) < 0.1:
            return '16:9 (widescreen)'
        elif ratio > 1.5:
            return 'ultrawide'
        elif ratio < 0.7:
            return 'portrait'
        else:
            return f'{ratio:.2f}:1'

    def recommend_video_settings(
        self,
        use_case: str = 'social_media',
        available_vram_gb: float = 24
    ) -> Dict[str, Any]:
        """
        Recommend preset configs for different use cases.

        Args:
            use_case: 'social_media', 'cinematic', 'portrait', 'fast_preview'
            available_vram_gb: Available GPU memory

        Returns:
            Dict with preset configuration
        """
        presets = {
            'social_media': {
                'height': 640,
                'width': 640,
                'duration_s': 5,
                'steps': 25,
                'note': 'Square format for Instagram/TikTok'
            },
            'cinematic': {
                'height': 384,
                'width': 640,
                'duration_s': 10,
                'steps': 50,
                'note': '16:9 widescreen for cinematic content'
            },
            'portrait': {
                'height': 640,
                'width': 480,
                'duration_s': 5,
                'steps': 25,
                'note': '3:4 portrait for vertical video'
            },
            'fast_preview': {
                'height': 480,
                'width': 640,
                'duration_s': 3,
                'steps': 10,
                'note': 'Quick preview generation'
            }
        }

        preset = presets.get(use_case, presets['social_media'])

        # Check VRAM fit
        frame_count = self.optimize_frame_count(
            preset['duration_s'],
            available_vram_gb,
            preset['height'],
            preset['width']
        )

        return {
            'use_case': use_case,
            'height': preset['height'],
            'width': preset['width'],
            'duration_s': preset['duration_s'],
            'recommended_steps': preset['steps'],
            'note': preset['note'],
            'fits_in_vram': frame_count['fits_in_vram'],
            'num_sections': frame_count['num_sections']
        }

    def estimate_total_generation_time(
        self,
        total_seconds: float,
        height: int = 640,
        width: int = 640,
        steps: int = 25,
        time_per_step_ms: float = 500
    ) -> Dict[str, Any]:
        """
        Estimate total generation time for video.

        Args:
            total_seconds: Video duration
            height: Video height
            width: Video width
            steps: Sampling steps
            time_per_step_ms: Time per step in milliseconds

        Returns:
            Dict with time estimates
        """
        plan = self.compute_generation_plan(total_seconds, height, width)
        num_sections = plan['num_sections']

        # Time per section = steps * time_per_step
        time_per_section_s = (steps * time_per_step_ms) / 1000

        # Total time = sections * time_per_section
        # Add overhead for model loading/offloading (~5s per section)
        overhead_per_section_s = 5
        total_time_s = num_sections * (time_per_section_s + overhead_per_section_s)

        return {
            'total_seconds': total_seconds,
            'num_sections': num_sections,
            'steps': steps,
            'time_per_step_ms': time_per_step_ms,
            'time_per_section_s': round(time_per_section_s, 1),
            'overhead_per_section_s': overhead_per_section_s,
            'total_generation_time_s': round(total_time_s, 1),
            'total_generation_time_min': round(total_time_s / 60, 1)
        }


class TeaCacheAnalyzer:
    """Analyze TeaCache acceleration tradeoffs."""

    def __init__(self, num_steps: int = 25, cache_threshold: float = 0.05):
        """
        Initialize TeaCache analyzer.

        Args:
            num_steps: Number of sampling steps
            cache_threshold: Threshold for cache hits (default 0.05)
        """
        self.num_steps = num_steps
        self.cache_threshold = cache_threshold

    def analyze_cache_hit_rate(self, num_steps: Optional[int] = None) -> Dict[str, Any]:
        """
        Estimate cache hit rate and speedup.

        Args:
            num_steps: Number of steps (uses default if None)

        Returns:
            Dict with hit rate, skipped computations, speedup
        """
        steps = num_steps or self.num_steps

        # TeaCache skips transformer computation when change < threshold
        # Typically 30-40% of steps can be cached
        cache_hit_rate = 0.35

        skipped_computations = int(steps * cache_hit_rate)
        effective_steps = steps - skipped_computations

        # Speedup: ratio of original to effective steps
        speedup_factor = steps / effective_steps

        return {
            'num_steps': steps,
            'cache_threshold': self.cache_threshold,
            'estimated_hit_rate': round(cache_hit_rate, 2),
            'skipped_computations': skipped_computations,
            'effective_steps': effective_steps,
            'speedup_factor': round(speedup_factor, 2),
            'time_savings_percent': round((1 - 1/speedup_factor) * 100, 1)
        }

    def analyze_quality_impact(self) -> Dict[str, Any]:
        """
        Analyze quality degradation from caching.

        Returns:
            Dict with quality impact estimates
        """
        return {
            'hands_fingers_quality': 'degraded',
            'hands_fingers_impact': 'High - fine motor details lost',
            'fine_details_quality': 'slightly_degraded',
            'fine_details_impact': 'Medium - small features may blur',
            'general_quality': 'minimal_impact',
            'general_quality_impact': 'Low - overall structure preserved',
            'recommendation': 'Disable for character close-ups, enable for landscapes',
            'estimated_quality_loss_percent': 5
        }

    def recommend_teacache_setting(self, content_type: str = 'general') -> Dict[str, Any]:
        """
        Recommend whether to enable TeaCache for content type.

        Args:
            content_type: Type of content being generated

        Returns:
            Dict with enable/disable recommendation
        """
        recommendations = {
            'character': {
                'enable': False,
                'reason': 'Character details (especially hands) degrade with caching'
            },
            'hands': {
                'enable': False,
                'reason': 'Hand/finger details are highly sensitive to caching artifacts'
            },
            'landscape': {
                'enable': True,
                'reason': 'Landscapes benefit from speedup with minimal quality loss'
            },
            'general': {
                'enable': True,
                'reason': 'General content has good quality/speed balance with cache'
            },
            'abstract': {
                'enable': True,
                'reason': 'Abstract content is robust to minor caching artifacts'
            },
            'fast_preview': {
                'enable': True,
                'reason': 'Speed priority for previews'
            }
        }

        rec = recommendations.get(content_type, recommendations['general'])

        return {
            'content_type': content_type,
            'enable_teacache': rec['enable'],
            'reason': rec['reason'],
            'expected_speedup': '30-40%' if rec['enable'] else '0%'
        }

    def estimate_speedup(self, num_steps: Optional[int] = None) -> Dict[str, Any]:
        """
        Estimate time savings from TeaCache.

        Args:
            num_steps: Number of steps

        Returns:
            Dict with time savings percentage and effective steps
        """
        hit_rate = self.analyze_cache_hit_rate(num_steps)

        return {
            'num_steps': hit_rate['num_steps'],
            'effective_steps': hit_rate['effective_steps'],
            'time_savings_percent': hit_rate['time_savings_percent'],
            'speedup_factor': hit_rate['speedup_factor'],
            'note': f"Reduces {hit_rate['skipped_computations']} steps via caching"
        }

    def analyze_cache_memory_overhead(
        self,
        height: int = 640,
        width: int = 640,
        num_frames: int = 33
    ) -> Dict[str, Any]:
        """
        Estimate memory overhead for caching intermediate results.

        Args:
            height: Video height
            width: Video width
            num_frames: Number of frames

        Returns:
            Dict with memory overhead estimate
        """
        # TeaCache stores intermediate transformer activations
        latent_h = height // 8
        latent_w = width // 8
        latent_f = (num_frames + 3) // 4

        # Rough estimate: cache stores ~2 sets of latent-sized tensors
        cache_memory_bytes = 2 * latent_h * latent_w * latent_f * 16 * 2  # 2 fp16
        cache_memory_gb = cache_memory_bytes / (1024**3)

        return {
            'height': height,
            'width': width,
            'num_frames': num_frames,
            'cache_memory_gb': round(cache_memory_gb, 3),
            'cache_memory_mb': round(cache_memory_gb * 1024, 1),
            'note': 'Memory overhead is typically negligible (<1GB)'
        }


class FrameBudgetPlanner:
    """Plan frame generation budgets."""

    def __init__(self, fps: int = 30, latent_window_size: int = 9):
        """
        Initialize frame budget planner.

        Args:
            fps: Frames per second
            latent_window_size: Latent window size
        """
        self.fps = fps
        self.latent_window_size = latent_window_size
        self.frames_per_section = latent_window_size * 4 - 3  # 33 frames for window=9

    def plan_sections(self, total_seconds: float) -> Dict[str, Any]:
        """
        Plan section breakdown for video duration.

        Args:
            total_seconds: Video duration in seconds

        Returns:
            Dict with sections, padding, frames
        """
        total_frames = int(total_seconds * self.fps)
        num_sections = math.ceil(total_frames / self.frames_per_section)

        # Compute padding
        padding = self._compute_padding(num_sections)

        return {
            'total_seconds': total_seconds,
            'fps': self.fps,
            'total_frames': total_frames,
            'frames_per_section': self.frames_per_section,
            'latent_window_size': self.latent_window_size,
            'num_sections': num_sections,
            'padding_sequence': padding
        }

    def _compute_padding(self, num_sections: int) -> List[int]:
        """Compute padding sequence for sections."""
        if num_sections <= 1:
            return [0]
        elif num_sections == 2:
            return [3, 0]
        elif num_sections == 3:
            return [3, 1, 0]
        else:
            return [3] + [2] * (num_sections - 3) + [1, 0]

    def analyze_padding_strategy(self, total_sections: int) -> Dict[str, Any]:
        """
        Explain padding strategy for section count.

        Args:
            total_sections: Number of sections

        Returns:
            Dict with padding values and explanation
        """
        padding = self._compute_padding(total_sections)

        explanation = (
            "Padding strategy provides history context for each section. "
            "Pattern [3] + [2]*(N-3) + [1, 0] ensures: "
            "first section gets 3 frames of history, "
            "middle sections get 2 frames, "
            "final two sections get 1 and 0 frames. "
            "This balances quality (more history) with memory efficiency."
        )

        return {
            'total_sections': total_sections,
            'padding_sequence': padding,
            'strategy': 'Variable history padding',
            'explanation': explanation,
            'max_padding': max(padding) if padding else 0,
            'min_padding': min(padding) if padding else 0
        }

    def compute_overlap_frames(self, num_sections: int) -> Dict[str, Any]:
        """
        Compute overlap between sections.

        Args:
            num_sections: Number of sections

        Returns:
            Dict with overlap analysis
        """
        padding = self._compute_padding(num_sections)

        # Each section generates frames_per_section frames
        # Overlap comes from padding (history frames)
        total_overlap_frames = sum(padding)
        total_generated_frames = num_sections * self.frames_per_section
        unique_frames = total_generated_frames - total_overlap_frames

        return {
            'num_sections': num_sections,
            'frames_per_section': self.frames_per_section,
            'total_generated_frames': total_generated_frames,
            'total_overlap_frames': total_overlap_frames,
            'unique_frames': unique_frames,
            'overlap_percentage': round((total_overlap_frames / total_generated_frames) * 100, 1),
            'padding_sequence': padding
        }

    def estimate_section_dependencies(self, total_sections: int) -> List[Dict[str, Any]]:
        """
        Identify which sections depend on which history latents.

        Args:
            total_sections: Number of sections

        Returns:
            List of section dependencies
        """
        padding = self._compute_padding(total_sections)
        dependencies = []

        for i in range(total_sections):
            section_padding = padding[i]

            # Section i depends on previous sections for history
            if section_padding == 0:
                depends_on = []
            elif i == 0:
                depends_on = []  # First section has no prior sections
            else:
                # Depends on immediately previous section(s)
                depends_on = list(range(max(0, i - section_padding), i))

            dependencies.append({
                'section_index': i,
                'padding_frames': section_padding,
                'depends_on_sections': depends_on,
                'has_dependencies': len(depends_on) > 0
            })

        return dependencies

    def optimize_for_duration(
        self,
        target_seconds: float,
        max_sections: int = 20
    ) -> Dict[str, Any]:
        """
        Optimize latent window size and section count for duration.

        Args:
            target_seconds: Target video duration
            max_sections: Maximum allowed sections

        Returns:
            Dict with optimized parameters
        """
        target_frames = int(target_seconds * self.fps)

        # Try different window sizes
        best_config = None
        min_sections = float('inf')

        for window_size in [5, 7, 9, 11, 13]:
            frames_per_sec = window_size * 4 - 3
            num_secs = math.ceil(target_frames / frames_per_sec)

            if num_secs <= max_sections and num_secs < min_sections:
                min_sections = num_secs
                best_config = {
                    'latent_window_size': window_size,
                    'frames_per_section': frames_per_sec,
                    'num_sections': num_secs
                }

        if best_config is None:
            # Use default if no config fits
            best_config = {
                'latent_window_size': self.latent_window_size,
                'frames_per_section': self.frames_per_section,
                'num_sections': math.ceil(target_frames / self.frames_per_section)
            }

        return {
            'target_seconds': target_seconds,
            'target_frames': target_frames,
            'max_sections': max_sections,
            'optimized_window_size': best_config['latent_window_size'],
            'frames_per_section': best_config['frames_per_section'],
            'num_sections': best_config['num_sections'],
            'exceeds_max_sections': best_config['num_sections'] > max_sections
        }

    def analyze_inverted_order(self, total_sections: int) -> List[Dict[str, Any]]:
        """
        Analyze which part of video each section generates (inverted order).

        Args:
            total_sections: Number of sections

        Returns:
            List showing generation order and temporal position
        """
        analysis = []

        for gen_order in range(total_sections):
            # Inverted: generate from last to first
            section_index = total_sections - 1 - gen_order

            # Temporal position in final video
            start_frame = section_index * self.frames_per_section
            end_frame = start_frame + self.frames_per_section - 1

            start_time_s = start_frame / self.fps
            end_time_s = end_frame / self.fps

            analysis.append({
                'generation_order': gen_order,
                'section_index': section_index,
                'temporal_start_s': round(start_time_s, 2),
                'temporal_end_s': round(end_time_s, 2),
                'start_frame': start_frame,
                'end_frame': end_frame,
                'note': 'Last section' if section_index == total_sections - 1 else
                        'First section' if section_index == 0 else 'Middle section'
            })

        return analysis
