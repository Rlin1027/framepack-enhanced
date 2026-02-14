"""
FramePack Enhanced - Analysis Module

Provides deep analysis of FramePack's architecture, memory requirements,
latent space operations, sampling schedules, and resolution bucketing.
"""

import math


class ArchitectureAnalyzer:
    """Analyze FramePack's multi-component architecture."""

    def __init__(self, config=None):
        """Initialize with model configuration.

        Args:
            config: Dict with model params. Defaults:
                - latent_channels: 16
                - spatial_downsample: 8
                - temporal_downsample: 4
                - vae_scaling_factor: 0.7
                - latent_window_size: 9
                - max_seq_len: 2048
                - num_text_encoders: 2
                - image_encoder_dim: 1152
                - llama_hidden_dim: 4096
                - clip_dim: 768
        """
        defaults = {
            'latent_channels': 16,
            'spatial_downsample': 8,
            'temporal_downsample': 4,
            'vae_scaling_factor': 0.7,
            'latent_window_size': 9,
            'max_seq_len': 2048,
            'num_text_encoders': 2,
            'image_encoder_dim': 1152,
            'llama_hidden_dim': 4096,
            'clip_dim': 768
        }
        self.config = {**defaults, **(config or {})}

    def analyze(self):
        """Full architecture report.

        Returns:
            dict: Complete architecture analysis
        """
        vae = self.analyze_vae()
        text = self.analyze_text_encoders()
        transformer = self.analyze_transformer()
        image = self.analyze_image_encoder()

        return {
            'components': {
                'vae': vae,
                'text_encoders': text,
                'transformer': transformer,
                'image_encoder': image
            },
            'component_count': 5,  # VAE + 2 text encoders + transformer + image encoder
            'total_text_dim': text['total_dim'],
            'latent_compression': vae['compression_ratio'],
            'max_frames_per_section': (self.config['latent_window_size'] * 4 - 3)
        }

    def analyze_vae(self):
        """Analyze VAE configuration.

        Returns:
            dict: VAE details
        """
        spatial = self.config['spatial_downsample']
        temporal = self.config['temporal_downsample']

        return {
            'latent_channels': self.config['latent_channels'],
            'spatial_downsample': spatial,
            'temporal_downsample': temporal,
            'compression_ratio': spatial * spatial * temporal,
            'scaling_factor': self.config['vae_scaling_factor']
        }

    def analyze_text_encoders(self):
        """Analyze text encoder configuration.

        Returns:
            dict: Text encoder details
        """
        return {
            'encoder_count': self.config['num_text_encoders'],
            'llama_dim': self.config['llama_hidden_dim'],
            'clip_dim': self.config['clip_dim'],
            'total_dim': self.config['llama_hidden_dim'] + self.config['clip_dim'],
            'llama_layer': -3,  # hidden_states[-3]
            'clip_output': 'pooler_output',
            'prompt_template': 'A video of [PROMPT]'
        }

    def analyze_transformer(self):
        """Analyze transformer configuration.

        Returns:
            dict: Transformer details
        """
        return {
            'type': 'HunyuanVideoTransformer3DModelPacked',
            'architecture': 'Packed 3D Transformer',
            'max_seq_len': self.config['max_seq_len'],
            'latent_window_size': self.config['latent_window_size'],
            'multi_scale_conditioning': {
                '1x': 1,  # 1 frame
                '2x': 2,  # 2 frames
                '4x': 16  # 16 frames
            },
            'total_history_frames': 19,  # 1 + 2 + 16
            'inverted_sampling': True
        }

    def analyze_image_encoder(self):
        """Analyze image encoder configuration.

        Returns:
            dict: Image encoder details
        """
        return {
            'type': 'SigLIP',
            'dimension': self.config['image_encoder_dim'],
            'role': 'image-to-video conditioning'
        }

    def get_latent_shape(self, height, width, num_frames):
        """Compute latent tensor shape after VAE encoding.

        Args:
            height: Video height in pixels
            width: Video width in pixels
            num_frames: Number of frames

        Returns:
            dict: Latent dimensions
        """
        spatial_ds = self.config['spatial_downsample']
        temporal_ds = self.config['temporal_downsample']

        latent_h = height // spatial_ds
        latent_w = width // spatial_ds
        latent_t = (num_frames + temporal_ds - 1) // temporal_ds

        return {
            'batch': 1,
            'channels': self.config['latent_channels'],
            'temporal': latent_t,
            'height': latent_h,
            'width': latent_w,
            'shape': (1, self.config['latent_channels'], latent_t, latent_h, latent_w)
        }

    def compare_configs(self, config_a, config_b):
        """Compare two configurations.

        Args:
            config_a: First config dict
            config_b: Second config dict

        Returns:
            dict: Configuration differences
        """
        all_keys = set(config_a.keys()) | set(config_b.keys())
        differences = {}

        for key in all_keys:
            val_a = config_a.get(key)
            val_b = config_b.get(key)
            if val_a != val_b:
                differences[key] = {'config_a': val_a, 'config_b': val_b}

        return {
            'different_keys': list(differences.keys()),
            'differences': differences,
            'num_differences': len(differences)
        }


class MemoryProfiler:
    """Profile memory requirements for FramePack pipeline."""

    def __init__(self, config=None):
        """Initialize with model sizes.

        Args:
            config: Dict with model params. Defaults:
                - transformer_params_b: 13.0 (HunyuanVideo ~13B)
                - vae_params_m: 200
                - llama_params_b: 1.0
                - clip_params_m: 150
                - siglip_params_m: 400
                - dtype_bytes: 2 (bf16/fp16)
        """
        defaults = {
            'transformer_params_b': 13.0,
            'vae_params_m': 200,
            'llama_params_b': 1.0,
            'clip_params_m': 150,
            'siglip_params_m': 400,
            'dtype_bytes': 2
        }
        self.config = {**defaults, **(config or {})}

    def profile_memory(self, height=640, width=640, num_frames=33):
        """Profile total memory requirements.

        Args:
            height: Video height
            width: Video width
            num_frames: Number of frames

        Returns:
            dict: Memory breakdown per component
        """
        model_mem = self.estimate_model_memory()
        activation_mem = self.estimate_activation_memory(height, width, num_frames)
        latent_mem = self.estimate_latent_memory(height, width, num_frames)

        total = (model_mem['total_mb'] +
                activation_mem['total_mb'] +
                latent_mem['total_mb'])

        return {
            'model_memory_mb': model_mem,
            'activation_memory_mb': activation_mem,
            'latent_memory_mb': latent_mem,
            'total_mb': total,
            'total_gb': total / 1024
        }

    def estimate_model_memory(self):
        """Estimate model parameter memory.

        Returns:
            dict: Memory per model in MB
        """
        dtype_bytes = self.config['dtype_bytes']

        transformer_mb = self.config['transformer_params_b'] * 1000 * dtype_bytes
        vae_mb = self.config['vae_params_m'] * dtype_bytes
        llama_mb = self.config['llama_params_b'] * 1000 * dtype_bytes
        clip_mb = self.config['clip_params_m'] * dtype_bytes
        siglip_mb = self.config['siglip_params_m'] * dtype_bytes

        return {
            'transformer_mb': transformer_mb,
            'vae_mb': vae_mb,
            'llama_mb': llama_mb,
            'clip_mb': clip_mb,
            'siglip_mb': siglip_mb,
            'total_mb': transformer_mb + vae_mb + llama_mb + clip_mb + siglip_mb
        }

    def estimate_activation_memory(self, height, width, num_frames, batch_size=1):
        """Estimate activation memory during forward pass.

        Args:
            height: Video height
            width: Video width
            num_frames: Number of frames
            batch_size: Batch size

        Returns:
            dict: Activation memory breakdown
        """
        dtype_bytes = self.config['dtype_bytes']

        # VAE activations (RGB pixels)
        vae_pixels = batch_size * 3 * num_frames * height * width * dtype_bytes
        vae_mb = vae_pixels / (1024 * 1024)

        # Transformer activations (latent space, rough estimate)
        latent_h = height // 8
        latent_w = width // 8
        latent_t = (num_frames + 3) // 4
        transformer_elements = batch_size * 16 * latent_t * latent_h * latent_w
        # Multiply by 4 for intermediate activations
        transformer_mb = transformer_elements * dtype_bytes * 4 / (1024 * 1024)

        return {
            'vae_mb': vae_mb,
            'transformer_mb': transformer_mb,
            'total_mb': vae_mb + transformer_mb
        }

    def estimate_latent_memory(self, height, width, num_frames):
        """Estimate latent tensor memory.

        Args:
            height: Video height
            width: Video width
            num_frames: Number of frames

        Returns:
            dict: Latent memory breakdown
        """
        dtype_bytes = self.config['dtype_bytes']
        latent_h = height // 8
        latent_w = width // 8
        latent_t = (num_frames + 3) // 4

        # Current latent
        current_elements = 16 * latent_t * latent_h * latent_w
        current_mb = current_elements * dtype_bytes / (1024 * 1024)

        # History latents (19 frames)
        history_elements = 16 * 19 * latent_h * latent_w
        history_mb = history_elements * dtype_bytes / (1024 * 1024)

        return {
            'current_latent_mb': current_mb,
            'history_latent_mb': history_mb,
            'total_mb': current_mb + history_mb
        }

    def recommend_vram_mode(self, available_vram_gb):
        """Recommend VRAM mode based on available memory.

        Args:
            available_vram_gb: Available VRAM in GB

        Returns:
            dict: Recommended configuration
        """
        if available_vram_gb > 60:
            return {
                'mode': 'high_vram',
                'offload': False,
                'gpu_memory_preservation': 6,
                'description': 'All models on GPU, no offloading'
            }
        elif available_vram_gb > 24:
            return {
                'mode': 'medium_vram',
                'offload': True,
                'offload_strategy': 'DynamicSwap',
                'gpu_memory_preservation': min(6, available_vram_gb * 0.1),
                'description': 'DynamicSwap offloading for transformers'
            }
        else:
            return {
                'mode': 'low_vram',
                'offload': True,
                'offload_strategy': 'Aggressive',
                'gpu_memory_preservation': max(4, available_vram_gb * 0.15),
                'description': 'Aggressive offloading, sequential loading'
            }

    def estimate_offload_savings(self):
        """Estimate memory saved by DynamicSwap offloading.

        Returns:
            dict: Offload savings analysis
        """
        model_mem = self.estimate_model_memory()

        # DynamicSwap keeps only active layers on GPU
        # Estimate 20% of transformer on GPU at once
        transformer_on_gpu = model_mem['transformer_mb'] * 0.2
        transformer_savings = model_mem['transformer_mb'] - transformer_on_gpu

        # Other models can be offloaded when not in use
        encoder_savings = (model_mem['llama_mb'] +
                          model_mem['clip_mb'] +
                          model_mem['siglip_mb']) * 0.7

        total_savings = transformer_savings + encoder_savings

        return {
            'transformer_savings_mb': transformer_savings,
            'encoder_savings_mb': encoder_savings,
            'total_savings_mb': total_savings,
            'total_savings_gb': total_savings / 1024,
            'speedup_vs_sequential': 3.0  # DynamicSwap is 3x faster
        }


class LatentSpaceAnalyzer:
    """Analyze FramePack's latent space and frame packing."""

    def __init__(self, latent_channels=16, spatial_downsample=8,
                 temporal_downsample=4, latent_window_size=9):
        """Initialize with latent space parameters.

        Args:
            latent_channels: Number of latent channels (default: 16)
            spatial_downsample: Spatial downsampling factor (default: 8)
            temporal_downsample: Temporal downsampling factor (default: 4)
            latent_window_size: Window size for latent sections (default: 9)
        """
        self.latent_channels = latent_channels
        self.spatial_downsample = spatial_downsample
        self.temporal_downsample = temporal_downsample
        self.latent_window_size = latent_window_size

    def analyze_frame_packing(self, total_seconds, fps=30):
        """Analyze frame packing strategy.

        Args:
            total_seconds: Video duration in seconds
            fps: Frames per second

        Returns:
            dict: Frame packing analysis
        """
        total_frames = total_seconds * fps
        frames_per_section = self.latent_window_size * 4 - 3

        num_sections = math.ceil(total_frames / frames_per_section)
        total_generated = num_sections * frames_per_section
        padding = total_generated - total_frames

        return {
            'total_frames': total_frames,
            'frames_per_section': frames_per_section,
            'latent_frames_per_section': self.latent_window_size,
            'total_sections': num_sections,
            'total_generated_frames': total_generated,
            'padding_frames': padding,
            'padding_strategy': 'end-padding'
        }

    def analyze_history_buffer(self):
        """Analyze multi-scale history buffer structure.

        Returns:
            dict: History buffer breakdown
        """
        return {
            'scale_1x_frames': 1,
            'scale_2x_frames': 2,
            'scale_4x_frames': 16,
            'total_history_frames': 19,
            'multi_scale_structure': '1 + 2 + 16',
            'conditioning_role': 'Multi-resolution temporal context',
            'latent_shape': (1, self.latent_channels, 19, 'H//8', 'W//8')
        }

    def analyze_inverted_sampling(self, total_seconds, fps=30):
        """Analyze inverted sampling order.

        Args:
            total_seconds: Video duration in seconds
            fps: Frames per second

        Returns:
            dict: Inverted sampling analysis
        """
        packing = self.analyze_frame_packing(total_seconds, fps)
        num_sections = packing['total_sections']

        # Inverted: last section first, first section last
        generation_order = list(range(num_sections - 1, -1, -1))

        return {
            'strategy': 'inverted',
            'description': 'Generate ending actions before starting actions',
            'num_sections': num_sections,
            'generation_order': generation_order,
            'first_generated_section': num_sections - 1,
            'last_generated_section': 0,
            'padding_in_section': packing['padding_frames']
        }

    def compute_latent_dimensions(self, height, width, num_frames):
        """Compute exact latent tensor dimensions.

        Args:
            height: Video height
            width: Video width
            num_frames: Number of frames

        Returns:
            dict: Latent dimensions
        """
        latent_h = height // self.spatial_downsample
        latent_w = width // self.spatial_downsample
        latent_t = (num_frames + self.temporal_downsample - 1) // self.temporal_downsample

        total_elements = self.latent_channels * latent_t * latent_h * latent_w

        return {
            'channels': self.latent_channels,
            'temporal': latent_t,
            'height': latent_h,
            'width': latent_w,
            'shape': (1, self.latent_channels, latent_t, latent_h, latent_w),
            'total_elements': total_elements
        }

    def analyze_overlap_blending(self, latent_window_size=None):
        """Analyze overlap blending between sections.

        Args:
            latent_window_size: Override window size (default: use instance value)

        Returns:
            dict: Overlap blending analysis
        """
        window_size = latent_window_size or self.latent_window_size
        frames_per_section = window_size * 4 - 3

        # Overlap is implicit in the windowed generation
        # Each section overlaps with history buffer
        overlap_frames = 3  # From formula: overlap = 3 frames

        return {
            'frames_per_section': frames_per_section,
            'overlap_frames': overlap_frames,
            'blending_method': 'linear_interpolation',
            'blend_region': 'section_boundaries',
            'weights': 'gradual_transition'
        }

    def estimate_compression_ratio(self, height, width, num_frames):
        """Estimate pixel-to-latent compression ratio.

        Args:
            height: Video height
            width: Video width
            num_frames: Number of frames

        Returns:
            dict: Compression analysis
        """
        pixel_elements = 3 * num_frames * height * width

        latent_dims = self.compute_latent_dimensions(height, width, num_frames)
        latent_elements = latent_dims['total_elements']

        compression_ratio = pixel_elements / latent_elements

        spatial_compression = self.spatial_downsample * self.spatial_downsample
        temporal_compression = self.temporal_downsample
        channel_expansion = self.latent_channels / 3

        return {
            'pixel_elements': pixel_elements,
            'latent_elements': latent_elements,
            'compression_ratio': compression_ratio,
            'spatial_compression': spatial_compression,
            'temporal_compression': temporal_compression,
            'channel_expansion': channel_expansion,
            'effective_compression': compression_ratio / channel_expansion
        }


class SamplingAnalyzer:
    """Analyze the K-diffusion sampling process."""

    def __init__(self, num_steps=25, guidance_scale=10.0, cfg_scale=1.0, shift=None):
        """Initialize sampling analyzer.

        Args:
            num_steps: Number of sampling steps (default: 25)
            guidance_scale: Distilled guidance scale (default: 10.0)
            cfg_scale: Classifier-free guidance scale (default: 1.0)
            shift: Time shift override (default: None, auto-compute)
        """
        self.num_steps = num_steps
        self.guidance_scale = guidance_scale
        self.cfg_scale = cfg_scale
        self.shift = shift

    def analyze_schedule(self, seq_length=None, height=640, width=640, frames=33):
        """Analyze complete sampling schedule.

        Args:
            seq_length: Sequence length for mu calculation (default: compute from dims)
            height: Video height
            width: Video width
            frames: Number of frames

        Returns:
            dict: Full schedule analysis
        """
        if seq_length is None:
            # Estimate sequence length from latent dimensions
            latent_h = height // 8
            latent_w = width // 8
            latent_t = (frames + 3) // 4
            seq_length = latent_t * latent_h * latent_w

        mu = self.compute_mu(seq_length)
        sigmas = self.compute_sigmas(self.num_steps, mu)

        return {
            'num_steps': self.num_steps,
            'seq_length': seq_length,
            'mu': mu,
            'sigma_start': sigmas[0],
            'sigma_end': sigmas[-1],
            'sigmas': sigmas,
            'time_shift': 'flux_time_shift',
            'guidance': self.analyze_guidance()
        }

    def compute_flux_time_shift(self, t, mu=1.15, sigma=1.0):
        """Compute flux time shift transformation.

        Args:
            t: Original time value
            mu: Shift parameter
            sigma: Scale parameter

        Returns:
            float: Shifted time value
        """
        # Flux time shift formula
        return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)

    def compute_mu(self, seq_length):
        """Compute mu from sequence length.

        Args:
            seq_length: Latent sequence length

        Returns:
            float: Mu value
        """
        # Linear interpolation capped at log(7)
        # Based on FramePack's formula
        base_seq = 512 * 512 // 4  # Base sequence length
        max_mu = math.log(7)

        if seq_length <= base_seq:
            return 0.0

        mu = (seq_length - base_seq) / base_seq * max_mu
        return min(mu, max_mu)

    def compute_sigmas(self, num_steps, mu):
        """Compute sigma schedule.

        Args:
            num_steps: Number of steps
            mu: Mu parameter

        Returns:
            list[float]: Sigma values
        """
        # Linspace from 1 to 0
        sigmas = []
        for i in range(num_steps + 1):
            t = 1.0 - i / num_steps
            sigma = self.compute_flux_time_shift(max(t, 1e-7), mu)
            sigmas.append(sigma)

        return sigmas

    def analyze_guidance(self):
        """Analyze guidance configuration.

        Returns:
            dict: Guidance analysis
        """
        return {
            'cfg_scale': self.cfg_scale,
            'guidance_scale': self.guidance_scale,
            'real_guidance': self.cfg_scale,
            'distilled_guidance': self.guidance_scale,
            'rescale': 0.0,
            'effective_guidance': self.cfg_scale * self.guidance_scale,
            'type': 'dual_guidance'
        }

    def estimate_sampling_cost(self, height, width, num_frames, num_steps=None):
        """Estimate computational cost of sampling.

        Args:
            height: Video height
            width: Video width
            num_frames: Number of frames
            num_steps: Override step count (default: use instance value)

        Returns:
            dict: Cost estimation
        """
        steps = num_steps or self.num_steps

        latent_h = height // 8
        latent_w = width // 8
        latent_t = (num_frames + 3) // 4

        # Rough FLOP estimate for transformer forward pass
        # 13B params * 2 (FMA) * seq_length
        seq_length = latent_t * latent_h * latent_w
        flops_per_step = 13e9 * 2 * seq_length

        total_flops = flops_per_step * steps

        # Memory per step (activations)
        elements_per_step = 16 * latent_t * latent_h * latent_w
        memory_per_step_mb = elements_per_step * 2 / (1024 * 1024)

        return {
            'flops_per_step': flops_per_step,
            'total_flops': total_flops,
            'tflops': total_flops / 1e12,
            'memory_per_step_mb': memory_per_step_mb,
            'num_steps': steps,
            'seq_length': seq_length
        }


class BucketAnalyzer:
    """Analyze resolution bucket system."""

    def __init__(self, resolution=640):
        """Initialize bucket analyzer.

        Args:
            resolution: Target resolution (default: 640)
        """
        self.resolution = resolution

        # FramePack's 640p buckets (14 aspect ratios)
        self.bucket_options = {
            (416, 960): 16/9,
            (448, 896): 16/9,
            (480, 832): 16/9,
            (512, 768): 4/3,
            (544, 736): 4/3,
            (576, 704): 4/3,
            (608, 672): 1/1,
            (640, 640): 1/1,
            (672, 608): 1/1,
            (704, 576): 3/4,
            (736, 544): 3/4,
            (768, 512): 3/4,
            (832, 480): 9/16,
            (896, 448): 9/16,
            (960, 416): 9/16
        }

    def find_nearest_bucket(self, h, w):
        """Find nearest bucket for given dimensions.

        Args:
            h: Target height
            w: Target width

        Returns:
            tuple: Best (height, width) bucket
        """
        target_aspect = w / h
        target_pixels = h * w

        best_bucket = None
        best_score = float('inf')

        for (bh, bw) in self.bucket_options.keys():
            bucket_aspect = bw / bh
            bucket_pixels = bh * bw

            # Score based on aspect ratio and pixel difference
            aspect_diff = abs(bucket_aspect - target_aspect)
            pixel_diff = abs(bucket_pixels - target_pixels) / target_pixels

            score = aspect_diff + pixel_diff * 0.5

            if score < best_score:
                best_score = score
                best_bucket = (bh, bw)

        return best_bucket

    def analyze_all_buckets(self):
        """Analyze all available buckets.

        Returns:
            list[dict]: Bucket details
        """
        buckets = []
        target_pixels = self.resolution * self.resolution

        for (h, w), aspect in self.bucket_options.items():
            pixels = h * w
            deviation = (pixels - target_pixels) / target_pixels * 100

            buckets.append({
                'height': h,
                'width': w,
                'aspect_ratio': w / h,
                'total_pixels': pixels,
                'deviation_percent': deviation
            })

        return sorted(buckets, key=lambda x: x['aspect_ratio'])

    def analyze_aspect_ratio_coverage(self):
        """Analyze aspect ratio coverage.

        Returns:
            dict: Coverage analysis
        """
        aspects = [w / h for (h, w) in self.bucket_options.keys()]

        return {
            'min_aspect': min(aspects),
            'max_aspect': max(aspects),
            'aspect_range': max(aspects) - min(aspects),
            'num_buckets': len(self.bucket_options),
            'supported_orientations': ['landscape', 'square', 'portrait'],
            'coverage_gaps': self._find_coverage_gaps(aspects)
        }

    def _find_coverage_gaps(self, aspects):
        """Find gaps in aspect ratio coverage.

        Args:
            aspects: List of aspect ratios

        Returns:
            list[tuple]: Gap ranges
        """
        sorted_aspects = sorted(aspects)
        gaps = []

        for i in range(len(sorted_aspects) - 1):
            gap_size = sorted_aspects[i + 1] - sorted_aspects[i]
            if gap_size > 0.2:  # Significant gap threshold
                gaps.append((sorted_aspects[i], sorted_aspects[i + 1]))

        return gaps

    def compute_bucket_efficiency(self, original_h, original_w):
        """Compute efficiency of bucket selection.

        Args:
            original_h: Original height
            original_w: Original width

        Returns:
            dict: Efficiency metrics
        """
        bucket_h, bucket_w = self.find_nearest_bucket(original_h, original_w)

        original_aspect = original_w / original_h
        bucket_aspect = bucket_w / bucket_h

        original_pixels = original_h * original_w
        bucket_pixels = bucket_h * bucket_w

        pixel_waste = abs(bucket_pixels - original_pixels) / original_pixels
        aspect_distortion = abs(bucket_aspect - original_aspect) / original_aspect

        return {
            'selected_bucket': (bucket_h, bucket_w),
            'original_size': (original_h, original_w),
            'pixel_waste_ratio': pixel_waste,
            'aspect_distortion_ratio': aspect_distortion,
            'efficiency_score': 1.0 - (pixel_waste + aspect_distortion) / 2
        }

    def recommend_input_resolution(self, target_aspect_ratio):
        """Recommend best input resolution for target aspect ratio.

        Args:
            target_aspect_ratio: Desired aspect ratio (width/height)

        Returns:
            dict: Recommendation
        """
        best_bucket = None
        best_diff = float('inf')

        for (h, w) in self.bucket_options.keys():
            bucket_aspect = w / h
            diff = abs(bucket_aspect - target_aspect_ratio)

            if diff < best_diff:
                best_diff = diff
                best_bucket = (h, w)

        h, w = best_bucket

        return {
            'recommended_height': h,
            'recommended_width': w,
            'bucket_aspect_ratio': w / h,
            'target_aspect_ratio': target_aspect_ratio,
            'aspect_difference': best_diff,
            'quality_trade_off': 'minimal' if best_diff < 0.05 else 'moderate'
        }

    def analyze_latent_shapes_for_buckets(self):
        """Compute latent shapes for all buckets.

        Returns:
            list[dict]: Latent dimensions per bucket
        """
        results = []

        for (h, w) in self.bucket_options.keys():
            latent_h = h // 8
            latent_w = w // 8

            results.append({
                'bucket': (h, w),
                'latent_height': latent_h,
                'latent_width': latent_w,
                'latent_spatial_elements': latent_h * latent_w
            })

        return results
