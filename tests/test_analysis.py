"""
Comprehensive tests for FramePack Enhanced analysis module.
"""

import pytest
import math
from framepack_enhanced.analysis import (
    ArchitectureAnalyzer,
    MemoryProfiler,
    LatentSpaceAnalyzer,
    SamplingAnalyzer,
    BucketAnalyzer
)


class TestArchitectureAnalyzer:
    """Test ArchitectureAnalyzer class."""

    def test_default_initialization(self):
        """Test default config initialization."""
        analyzer = ArchitectureAnalyzer()
        assert analyzer.config['latent_channels'] == 16
        assert analyzer.config['spatial_downsample'] == 8
        assert analyzer.config['temporal_downsample'] == 4
        assert analyzer.config['latent_window_size'] == 9

    def test_custom_config(self):
        """Test custom configuration."""
        config = {'latent_channels': 32, 'spatial_downsample': 16}
        analyzer = ArchitectureAnalyzer(config)
        assert analyzer.config['latent_channels'] == 32
        assert analyzer.config['spatial_downsample'] == 16
        # Defaults should still apply
        assert analyzer.config['temporal_downsample'] == 4

    def test_analyze_full_report(self):
        """Test full architecture analysis."""
        analyzer = ArchitectureAnalyzer()
        report = analyzer.analyze()

        assert 'components' in report
        assert 'vae' in report['components']
        assert 'text_encoders' in report['components']
        assert 'transformer' in report['components']
        assert 'image_encoder' in report['components']
        assert report['component_count'] == 5
        assert report['max_frames_per_section'] == 33  # 9*4-3

    def test_analyze_vae(self):
        """Test VAE analysis."""
        analyzer = ArchitectureAnalyzer()
        vae = analyzer.analyze_vae()

        assert vae['latent_channels'] == 16
        assert vae['spatial_downsample'] == 8
        assert vae['temporal_downsample'] == 4
        assert vae['compression_ratio'] == 256  # 8*8*4
        assert vae['scaling_factor'] == 0.7

    def test_analyze_text_encoders(self):
        """Test text encoder analysis."""
        analyzer = ArchitectureAnalyzer()
        text = analyzer.analyze_text_encoders()

        assert text['encoder_count'] == 2
        assert text['llama_dim'] == 4096
        assert text['clip_dim'] == 768
        assert text['total_dim'] == 4864  # 4096 + 768
        assert text['llama_layer'] == -3
        assert text['clip_output'] == 'pooler_output'

    def test_analyze_transformer(self):
        """Test transformer analysis."""
        analyzer = ArchitectureAnalyzer()
        transformer = analyzer.analyze_transformer()

        assert transformer['type'] == 'HunyuanVideoTransformer3DModelPacked'
        assert transformer['max_seq_len'] == 2048
        assert transformer['latent_window_size'] == 9
        assert transformer['total_history_frames'] == 19
        assert transformer['inverted_sampling'] is True
        assert transformer['multi_scale_conditioning']['1x'] == 1
        assert transformer['multi_scale_conditioning']['2x'] == 2
        assert transformer['multi_scale_conditioning']['4x'] == 16

    def test_analyze_image_encoder(self):
        """Test image encoder analysis."""
        analyzer = ArchitectureAnalyzer()
        image = analyzer.analyze_image_encoder()

        assert image['type'] == 'SigLIP'
        assert image['dimension'] == 1152
        assert 'conditioning' in image['role']

    def test_get_latent_shape_640p(self):
        """Test latent shape for 640p video."""
        analyzer = ArchitectureAnalyzer()
        shape = analyzer.get_latent_shape(640, 640, 33)

        assert shape['batch'] == 1
        assert shape['channels'] == 16
        assert shape['height'] == 80  # 640/8
        assert shape['width'] == 80
        assert shape['temporal'] == 9  # (33+3)/4
        assert shape['shape'] == (1, 16, 9, 80, 80)

    def test_get_latent_shape_edge_cases(self):
        """Test latent shape with unusual dimensions."""
        analyzer = ArchitectureAnalyzer()

        # Non-divisible dimensions
        shape = analyzer.get_latent_shape(641, 641, 34)
        assert shape['height'] == 80  # 641//8
        assert shape['width'] == 80
        assert shape['temporal'] == 9  # (34+3)//4 = 37//4 = 9

        # Single frame
        shape = analyzer.get_latent_shape(640, 640, 1)
        assert shape['temporal'] == 1  # (1+3)//4 = 4//4 = 1

    def test_compare_configs_identical(self):
        """Test config comparison with identical configs."""
        config_a = {'latent_channels': 16, 'spatial_downsample': 8}
        config_b = {'latent_channels': 16, 'spatial_downsample': 8}

        analyzer = ArchitectureAnalyzer()
        diff = analyzer.compare_configs(config_a, config_b)

        assert diff['num_differences'] == 0
        assert len(diff['different_keys']) == 0

    def test_compare_configs_different(self):
        """Test config comparison with differences."""
        config_a = {'latent_channels': 16, 'spatial_downsample': 8}
        config_b = {'latent_channels': 32, 'spatial_downsample': 8}

        analyzer = ArchitectureAnalyzer()
        diff = analyzer.compare_configs(config_a, config_b)

        assert diff['num_differences'] == 1
        assert 'latent_channels' in diff['different_keys']
        assert diff['differences']['latent_channels']['config_a'] == 16
        assert diff['differences']['latent_channels']['config_b'] == 32

    def test_compare_configs_missing_keys(self):
        """Test config comparison with missing keys."""
        config_a = {'latent_channels': 16}
        config_b = {'spatial_downsample': 8}

        analyzer = ArchitectureAnalyzer()
        diff = analyzer.compare_configs(config_a, config_b)

        assert diff['num_differences'] == 2
        assert 'latent_channels' in diff['different_keys']
        assert 'spatial_downsample' in diff['different_keys']


class TestMemoryProfiler:
    """Test MemoryProfiler class."""

    def test_default_initialization(self):
        """Test default initialization."""
        profiler = MemoryProfiler()
        assert profiler.config['transformer_params_b'] == 13.0
        assert profiler.config['vae_params_m'] == 200
        assert profiler.config['dtype_bytes'] == 2

    def test_custom_config(self):
        """Test custom configuration."""
        config = {'transformer_params_b': 20.0, 'dtype_bytes': 4}
        profiler = MemoryProfiler(config)
        assert profiler.config['transformer_params_b'] == 20.0
        assert profiler.config['dtype_bytes'] == 4

    def test_estimate_model_memory(self):
        """Test model memory estimation."""
        profiler = MemoryProfiler()
        mem = profiler.estimate_model_memory()

        assert 'transformer_mb' in mem
        assert 'vae_mb' in mem
        assert 'llama_mb' in mem
        assert 'clip_mb' in mem
        assert 'siglip_mb' in mem
        assert mem['transformer_mb'] == 13.0 * 1000 * 2  # 26,000 MB
        assert mem['total_mb'] > 0

    def test_estimate_activation_memory(self):
        """Test activation memory estimation."""
        profiler = MemoryProfiler()
        mem = profiler.estimate_activation_memory(640, 640, 33)

        assert 'vae_mb' in mem
        assert 'transformer_mb' in mem
        assert 'total_mb' in mem
        assert mem['total_mb'] > 0

    def test_estimate_latent_memory(self):
        """Test latent memory estimation."""
        profiler = MemoryProfiler()
        mem = profiler.estimate_latent_memory(640, 640, 33)

        assert 'current_latent_mb' in mem
        assert 'history_latent_mb' in mem
        assert 'total_mb' in mem
        assert mem['total_mb'] > 0

    def test_profile_memory_complete(self):
        """Test complete memory profile."""
        profiler = MemoryProfiler()
        profile = profiler.profile_memory(640, 640, 33)

        assert 'model_memory_mb' in profile
        assert 'activation_memory_mb' in profile
        assert 'latent_memory_mb' in profile
        assert 'total_mb' in profile
        assert 'total_gb' in profile
        assert profile['total_gb'] == profile['total_mb'] / 1024

    def test_profile_memory_different_resolutions(self):
        """Test memory profiling with different resolutions."""
        profiler = MemoryProfiler()

        mem_640 = profiler.profile_memory(640, 640, 33)
        mem_960 = profiler.profile_memory(960, 960, 33)

        # Higher resolution should use more memory
        assert mem_960['total_mb'] > mem_640['total_mb']

    def test_recommend_vram_mode_high(self):
        """Test VRAM mode recommendation for high VRAM."""
        profiler = MemoryProfiler()
        rec = profiler.recommend_vram_mode(80)

        assert rec['mode'] == 'high_vram'
        assert rec['offload'] is False
        assert rec['gpu_memory_preservation'] == 6

    def test_recommend_vram_mode_medium(self):
        """Test VRAM mode recommendation for medium VRAM."""
        profiler = MemoryProfiler()
        rec = profiler.recommend_vram_mode(40)

        assert rec['mode'] == 'medium_vram'
        assert rec['offload'] is True
        assert rec['offload_strategy'] == 'DynamicSwap'

    def test_recommend_vram_mode_low(self):
        """Test VRAM mode recommendation for low VRAM."""
        profiler = MemoryProfiler()
        rec = profiler.recommend_vram_mode(16)

        assert rec['mode'] == 'low_vram'
        assert rec['offload'] is True
        assert rec['offload_strategy'] == 'Aggressive'

    def test_estimate_offload_savings(self):
        """Test offload savings estimation."""
        profiler = MemoryProfiler()
        savings = profiler.estimate_offload_savings()

        assert 'transformer_savings_mb' in savings
        assert 'encoder_savings_mb' in savings
        assert 'total_savings_mb' in savings
        assert 'total_savings_gb' in savings
        assert savings['speedup_vs_sequential'] == 3.0
        assert savings['total_savings_mb'] > 0


class TestLatentSpaceAnalyzer:
    """Test LatentSpaceAnalyzer class."""

    def test_default_initialization(self):
        """Test default initialization."""
        analyzer = LatentSpaceAnalyzer()
        assert analyzer.latent_channels == 16
        assert analyzer.spatial_downsample == 8
        assert analyzer.temporal_downsample == 4
        assert analyzer.latent_window_size == 9

    def test_custom_initialization(self):
        """Test custom initialization."""
        analyzer = LatentSpaceAnalyzer(
            latent_channels=32,
            spatial_downsample=16,
            temporal_downsample=8,
            latent_window_size=12
        )
        assert analyzer.latent_channels == 32
        assert analyzer.spatial_downsample == 16
        assert analyzer.temporal_downsample == 8
        assert analyzer.latent_window_size == 12

    def test_analyze_frame_packing_short_video(self):
        """Test frame packing for short video."""
        analyzer = LatentSpaceAnalyzer()
        packing = analyzer.analyze_frame_packing(1, fps=30)

        assert packing['total_frames'] == 30
        assert packing['frames_per_section'] == 33  # 9*4-3
        assert packing['total_sections'] == 1
        assert packing['padding_frames'] == 3  # 33 - 30

    def test_analyze_frame_packing_long_video(self):
        """Test frame packing for long video."""
        analyzer = LatentSpaceAnalyzer()
        packing = analyzer.analyze_frame_packing(10, fps=30)

        assert packing['total_frames'] == 300
        assert packing['frames_per_section'] == 33
        assert packing['total_sections'] == 10  # ceil(300/33)
        assert packing['total_generated_frames'] >= packing['total_frames']

    def test_analyze_frame_packing_zero_duration(self):
        """Test frame packing with zero duration."""
        analyzer = LatentSpaceAnalyzer()
        packing = analyzer.analyze_frame_packing(0, fps=30)

        assert packing['total_frames'] == 0
        assert packing['total_sections'] == 0

    def test_analyze_history_buffer(self):
        """Test history buffer analysis."""
        analyzer = LatentSpaceAnalyzer()
        history = analyzer.analyze_history_buffer()

        assert history['scale_1x_frames'] == 1
        assert history['scale_2x_frames'] == 2
        assert history['scale_4x_frames'] == 16
        assert history['total_history_frames'] == 19
        assert history['multi_scale_structure'] == '1 + 2 + 16'

    def test_analyze_inverted_sampling(self):
        """Test inverted sampling analysis."""
        analyzer = LatentSpaceAnalyzer()
        inverted = analyzer.analyze_inverted_sampling(3, fps=30)

        assert inverted['strategy'] == 'inverted'
        assert inverted['first_generated_section'] == inverted['num_sections'] - 1
        assert inverted['last_generated_section'] == 0
        assert inverted['generation_order'][0] > inverted['generation_order'][-1]

    def test_compute_latent_dimensions_640p(self):
        """Test latent dimension computation for 640p."""
        analyzer = LatentSpaceAnalyzer()
        dims = analyzer.compute_latent_dimensions(640, 640, 33)

        assert dims['channels'] == 16
        assert dims['height'] == 80  # 640/8
        assert dims['width'] == 80
        assert dims['temporal'] == 9  # (33+3)/4
        assert dims['shape'] == (1, 16, 9, 80, 80)

    def test_compute_latent_dimensions_various_sizes(self):
        """Test latent dimensions with various input sizes."""
        analyzer = LatentSpaceAnalyzer()

        # Tall video
        dims = analyzer.compute_latent_dimensions(960, 416, 33)
        assert dims['height'] == 120
        assert dims['width'] == 52

        # Wide video
        dims = analyzer.compute_latent_dimensions(416, 960, 33)
        assert dims['height'] == 52
        assert dims['width'] == 120

    def test_analyze_overlap_blending(self):
        """Test overlap blending analysis."""
        analyzer = LatentSpaceAnalyzer()
        overlap = analyzer.analyze_overlap_blending()

        assert overlap['frames_per_section'] == 33
        assert overlap['overlap_frames'] == 3
        assert overlap['blending_method'] == 'linear_interpolation'

    def test_analyze_overlap_blending_custom_window(self):
        """Test overlap blending with custom window size."""
        analyzer = LatentSpaceAnalyzer()
        overlap = analyzer.analyze_overlap_blending(latent_window_size=12)

        assert overlap['frames_per_section'] == 45  # 12*4-3

    def test_estimate_compression_ratio(self):
        """Test compression ratio estimation."""
        analyzer = LatentSpaceAnalyzer()
        compression = analyzer.estimate_compression_ratio(640, 640, 33)

        assert compression['pixel_elements'] > 0
        assert compression['latent_elements'] > 0
        assert compression['compression_ratio'] > 1  # Should compress
        assert compression['spatial_compression'] == 64  # 8*8
        assert compression['temporal_compression'] == 4
        assert compression['channel_expansion'] == pytest.approx(16/3)


class TestSamplingAnalyzer:
    """Test SamplingAnalyzer class."""

    def test_default_initialization(self):
        """Test default initialization."""
        analyzer = SamplingAnalyzer()
        assert analyzer.num_steps == 25
        assert analyzer.guidance_scale == 10.0
        assert analyzer.cfg_scale == 1.0

    def test_custom_initialization(self):
        """Test custom initialization."""
        analyzer = SamplingAnalyzer(
            num_steps=50,
            guidance_scale=7.5,
            cfg_scale=2.0
        )
        assert analyzer.num_steps == 50
        assert analyzer.guidance_scale == 7.5
        assert analyzer.cfg_scale == 2.0

    def test_compute_flux_time_shift(self):
        """Test flux time shift computation."""
        analyzer = SamplingAnalyzer()

        # Test various time values
        shifted_1 = analyzer.compute_flux_time_shift(1.0)
        shifted_0 = analyzer.compute_flux_time_shift(0.5)

        assert 0 <= shifted_1 <= 1
        assert 0 <= shifted_0 <= 1

    def test_compute_mu_base_sequence(self):
        """Test mu computation for base sequence."""
        analyzer = SamplingAnalyzer()

        base_seq = 512 * 512 // 4
        mu = analyzer.compute_mu(base_seq)
        assert mu == 0.0

    def test_compute_mu_large_sequence(self):
        """Test mu computation for large sequence."""
        analyzer = SamplingAnalyzer()

        large_seq = 512 * 512 * 4
        mu = analyzer.compute_mu(large_seq)
        assert 0 < mu <= math.log(7)

    def test_compute_sigmas(self):
        """Test sigma schedule computation."""
        analyzer = SamplingAnalyzer()
        sigmas = analyzer.compute_sigmas(25, mu=1.15)

        assert len(sigmas) == 26  # num_steps + 1
        assert all(0 <= s <= 1 for s in sigmas)

    def test_analyze_schedule_complete(self):
        """Test complete schedule analysis."""
        analyzer = SamplingAnalyzer()
        schedule = analyzer.analyze_schedule(height=640, width=640, frames=33)

        assert 'num_steps' in schedule
        assert 'seq_length' in schedule
        assert 'mu' in schedule
        assert 'sigmas' in schedule
        assert 'guidance' in schedule
        assert schedule['time_shift'] == 'flux_time_shift'

    def test_analyze_schedule_custom_seq_length(self):
        """Test schedule analysis with custom sequence length."""
        analyzer = SamplingAnalyzer()
        # Use large sequence length to get mu > 0
        # Base sequence is 512*512//4 = 65536
        schedule = analyzer.analyze_schedule(seq_length=100000)

        assert schedule['seq_length'] == 100000
        assert schedule['mu'] > 0

    def test_analyze_guidance(self):
        """Test guidance analysis."""
        analyzer = SamplingAnalyzer(guidance_scale=10.0, cfg_scale=1.0)
        guidance = analyzer.analyze_guidance()

        assert guidance['cfg_scale'] == 1.0
        assert guidance['guidance_scale'] == 10.0
        assert guidance['real_guidance'] == 1.0
        assert guidance['distilled_guidance'] == 10.0
        assert guidance['effective_guidance'] == 10.0
        assert guidance['type'] == 'dual_guidance'

    def test_estimate_sampling_cost(self):
        """Test sampling cost estimation."""
        analyzer = SamplingAnalyzer(num_steps=25)
        cost = analyzer.estimate_sampling_cost(640, 640, 33)

        assert 'flops_per_step' in cost
        assert 'total_flops' in cost
        assert 'tflops' in cost
        assert 'memory_per_step_mb' in cost
        assert cost['num_steps'] == 25
        assert cost['total_flops'] > 0

    def test_estimate_sampling_cost_different_steps(self):
        """Test cost estimation with different step counts."""
        analyzer = SamplingAnalyzer(num_steps=25)

        cost_25 = analyzer.estimate_sampling_cost(640, 640, 33, num_steps=25)
        cost_50 = analyzer.estimate_sampling_cost(640, 640, 33, num_steps=50)

        # More steps should cost more
        assert cost_50['total_flops'] > cost_25['total_flops']


class TestBucketAnalyzer:
    """Test BucketAnalyzer class."""

    def test_default_initialization(self):
        """Test default initialization."""
        analyzer = BucketAnalyzer()
        assert analyzer.resolution == 640
        assert len(analyzer.bucket_options) == 15  # 14 buckets + 1

    def test_custom_resolution(self):
        """Test custom resolution initialization."""
        analyzer = BucketAnalyzer(resolution=1024)
        assert analyzer.resolution == 1024

    def test_find_nearest_bucket_square(self):
        """Test finding nearest bucket for square input."""
        analyzer = BucketAnalyzer()
        bucket = analyzer.find_nearest_bucket(640, 640)
        assert bucket == (640, 640)

    def test_find_nearest_bucket_landscape(self):
        """Test finding nearest bucket for landscape input."""
        analyzer = BucketAnalyzer()
        bucket = analyzer.find_nearest_bucket(400, 800)
        assert bucket is not None
        assert bucket[1] > bucket[0]  # Width > height

    def test_find_nearest_bucket_portrait(self):
        """Test finding nearest bucket for portrait input."""
        analyzer = BucketAnalyzer()
        bucket = analyzer.find_nearest_bucket(800, 400)
        assert bucket is not None
        assert bucket[0] > bucket[1]  # Height > width

    def test_find_nearest_bucket_extreme_aspect(self):
        """Test finding nearest bucket for extreme aspect ratio."""
        analyzer = BucketAnalyzer()
        bucket = analyzer.find_nearest_bucket(200, 1000)
        assert bucket is not None
        # Should find widest available bucket
        assert bucket[1] / bucket[0] >= 2.0

    def test_analyze_all_buckets(self):
        """Test analysis of all buckets."""
        analyzer = BucketAnalyzer()
        buckets = analyzer.analyze_all_buckets()

        assert len(buckets) == 15
        for bucket in buckets:
            assert 'height' in bucket
            assert 'width' in bucket
            assert 'aspect_ratio' in bucket
            assert 'total_pixels' in bucket
            assert 'deviation_percent' in bucket

    def test_analyze_aspect_ratio_coverage(self):
        """Test aspect ratio coverage analysis."""
        analyzer = BucketAnalyzer()
        coverage = analyzer.analyze_aspect_ratio_coverage()

        assert 'min_aspect' in coverage
        assert 'max_aspect' in coverage
        assert 'aspect_range' in coverage
        assert 'num_buckets' in coverage
        assert 'supported_orientations' in coverage
        assert coverage['num_buckets'] == 15

    def test_compute_bucket_efficiency_perfect_match(self):
        """Test efficiency computation with perfect match."""
        analyzer = BucketAnalyzer()
        efficiency = analyzer.compute_bucket_efficiency(640, 640)

        assert efficiency['selected_bucket'] == (640, 640)
        assert efficiency['pixel_waste_ratio'] == 0.0
        assert efficiency['aspect_distortion_ratio'] == 0.0
        assert efficiency['efficiency_score'] == 1.0

    def test_compute_bucket_efficiency_imperfect_match(self):
        """Test efficiency computation with imperfect match."""
        analyzer = BucketAnalyzer()
        efficiency = analyzer.compute_bucket_efficiency(700, 500)

        assert 'selected_bucket' in efficiency
        assert efficiency['pixel_waste_ratio'] >= 0
        assert efficiency['aspect_distortion_ratio'] >= 0
        assert 0 <= efficiency['efficiency_score'] <= 1

    def test_recommend_input_resolution_square(self):
        """Test resolution recommendation for square aspect."""
        analyzer = BucketAnalyzer()
        rec = analyzer.recommend_input_resolution(1.0)

        assert rec['recommended_height'] == rec['recommended_width']
        assert rec['quality_trade_off'] in ['minimal', 'moderate']

    def test_recommend_input_resolution_widescreen(self):
        """Test resolution recommendation for widescreen."""
        analyzer = BucketAnalyzer()
        rec = analyzer.recommend_input_resolution(16/9)

        assert rec['recommended_width'] > rec['recommended_height']
        aspect = rec['recommended_width'] / rec['recommended_height']
        assert abs(aspect - 16/9) < 0.5

    def test_recommend_input_resolution_portrait(self):
        """Test resolution recommendation for portrait."""
        analyzer = BucketAnalyzer()
        rec = analyzer.recommend_input_resolution(9/16)

        assert rec['recommended_height'] > rec['recommended_width']

    def test_analyze_latent_shapes_for_buckets(self):
        """Test latent shape analysis for all buckets."""
        analyzer = BucketAnalyzer()
        shapes = analyzer.analyze_latent_shapes_for_buckets()

        assert len(shapes) == 15
        for shape in shapes:
            assert 'bucket' in shape
            assert 'latent_height' in shape
            assert 'latent_width' in shape
            assert 'latent_spatial_elements' in shape

            # Verify division by 8
            h, w = shape['bucket']
            assert shape['latent_height'] == h // 8
            assert shape['latent_width'] == w // 8


class TestIntegration:
    """Integration tests across multiple analyzers."""

    def test_end_to_end_640p_1s_video(self):
        """Test complete analysis pipeline for 640p 1s video."""
        arch = ArchitectureAnalyzer()
        mem = MemoryProfiler()
        latent = LatentSpaceAnalyzer()
        sampling = SamplingAnalyzer()
        bucket = BucketAnalyzer()

        # Architecture
        arch_report = arch.analyze()
        assert arch_report['component_count'] == 5

        # Memory
        mem_profile = mem.profile_memory(640, 640, 33)
        assert mem_profile['total_gb'] > 0

        # Latent space
        packing = latent.analyze_frame_packing(1, fps=30)
        assert packing['total_sections'] == 1

        # Sampling
        schedule = sampling.analyze_schedule(height=640, width=640, frames=33)
        assert len(schedule['sigmas']) == 26

        # Bucket
        bucket_h, bucket_w = bucket.find_nearest_bucket(640, 640)
        assert (bucket_h, bucket_w) == (640, 640)

    def test_latent_shape_consistency(self):
        """Test latent shape consistency across analyzers."""
        arch = ArchitectureAnalyzer()
        latent = LatentSpaceAnalyzer()

        arch_shape = arch.get_latent_shape(640, 640, 33)
        latent_dims = latent.compute_latent_dimensions(640, 640, 33)

        assert arch_shape['channels'] == latent_dims['channels']
        assert arch_shape['temporal'] == latent_dims['temporal']
        assert arch_shape['height'] == latent_dims['height']
        assert arch_shape['width'] == latent_dims['width']

    def test_memory_scaling_with_resolution(self):
        """Test memory scaling with different resolutions."""
        mem = MemoryProfiler()

        mem_small = mem.profile_memory(416, 960, 33)
        mem_medium = mem.profile_memory(640, 640, 33)
        mem_large = mem.profile_memory(960, 416, 33)

        # All should have memory usage
        assert mem_small['total_mb'] > 0
        assert mem_medium['total_mb'] > 0
        assert mem_large['total_mb'] > 0

    def test_bucket_and_latent_integration(self):
        """Test bucket selection and latent computation integration."""
        bucket = BucketAnalyzer()
        latent = LatentSpaceAnalyzer()

        # Find bucket
        bucket_h, bucket_w = bucket.find_nearest_bucket(700, 500)

        # Compute latent for that bucket
        dims = latent.compute_latent_dimensions(bucket_h, bucket_w, 33)

        assert dims['height'] == bucket_h // 8
        assert dims['width'] == bucket_w // 8

    def test_sampling_cost_vs_memory(self):
        """Test relationship between sampling cost and memory."""
        sampling = SamplingAnalyzer(num_steps=25)
        mem = MemoryProfiler()

        cost = sampling.estimate_sampling_cost(640, 640, 33)
        profile = mem.profile_memory(640, 640, 33)

        # Cost should have memory estimate
        assert cost['memory_per_step_mb'] > 0
        # Profile should have total memory
        assert profile['total_mb'] > 0
