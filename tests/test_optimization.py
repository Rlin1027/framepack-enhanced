"""
Comprehensive tests for optimization module.

Tests all classes: MemoryOptimizer, SamplingOptimizer, ResolutionOptimizer,
TeaCacheAnalyzer, FrameBudgetPlanner.
"""

import pytest
import math
from framepack_enhanced.optimization import (
    MemoryOptimizer,
    SamplingOptimizer,
    ResolutionOptimizer,
    TeaCacheAnalyzer,
    FrameBudgetPlanner
)


class TestMemoryOptimizer:
    """Test MemoryOptimizer class."""

    def test_init_default_config(self):
        """Test initialization with default config."""
        optimizer = MemoryOptimizer()
        assert optimizer.config['transformer_params_b'] == 13.0
        assert optimizer.config['dtype_bytes'] == 2
        assert optimizer.transformer_size_gb == 26.0

    def test_init_custom_config(self):
        """Test initialization with custom config."""
        config = {'transformer_params_b': 7.0, 'dtype_bytes': 4}
        optimizer = MemoryOptimizer(config)
        assert optimizer.config['transformer_params_b'] == 7.0
        assert optimizer.transformer_size_gb == 28.0

    def test_optimize_offload_high_vram(self):
        """Test offload strategy for high VRAM (>60GB)."""
        optimizer = MemoryOptimizer()
        result = optimizer.optimize_offload_strategy(80)
        assert result['offload_models'] == []
        assert result['use_dynamic_swap'] is False
        assert result['recommendation'] == 'KeepOnGPU'
        assert result['available_vram_gb'] == 80

    def test_optimize_offload_standard_vram(self):
        """Test offload strategy for standard VRAM (24GB)."""
        optimizer = MemoryOptimizer()
        result = optimizer.optimize_offload_strategy(24)
        assert 'llama' in result['offload_models']
        assert 'clip' in result['offload_models']
        assert result['use_dynamic_swap'] is True
        assert result['recommendation'] == 'DynamicSwap'

    def test_optimize_offload_low_vram(self):
        """Test offload strategy for low VRAM (<12GB)."""
        optimizer = MemoryOptimizer()
        result = optimizer.optimize_offload_strategy(8)
        assert 'transformer' in result['offload_models']
        assert result['use_dynamic_swap'] is True
        assert len(result['offload_order']) > 0

    def test_compute_peak_memory_basic(self):
        """Test peak memory computation for basic resolution."""
        optimizer = MemoryOptimizer()
        result = optimizer.compute_peak_memory(640, 640, 33)
        assert 'text_encode_gb' in result
        assert 'vae_encode_gb' in result
        assert 'sampling_gb' in result
        assert 'vae_decode_gb' in result
        assert 'peak_overall_gb' in result
        assert result['peak_overall_gb'] > 0

    def test_compute_peak_memory_high_res(self):
        """Test peak memory for high resolution."""
        optimizer = MemoryOptimizer()
        result = optimizer.compute_peak_memory(1280, 1280, 66)
        # Higher resolution should use more memory
        result_low = optimizer.compute_peak_memory(640, 640, 33)
        assert result['peak_overall_gb'] > result_low['peak_overall_gb']

    def test_compute_peak_memory_batch_size(self):
        """Test peak memory with batch size > 1."""
        optimizer = MemoryOptimizer()
        result = optimizer.compute_peak_memory(640, 640, 33, batch_size=4)
        result_single = optimizer.compute_peak_memory(640, 640, 33, batch_size=1)
        assert result['latent_size_gb'] > result_single['latent_size_gb']

    def test_optimize_vae_settings_high_vram(self):
        """Test VAE settings for high VRAM."""
        optimizer = MemoryOptimizer()
        result = optimizer.optimize_vae_settings(32, 640, 640)
        assert result['enable_slicing'] is False
        assert result['enable_tiling'] is False

    def test_optimize_vae_settings_low_vram(self):
        """Test VAE settings for low VRAM."""
        optimizer = MemoryOptimizer()
        result = optimizer.optimize_vae_settings(8, 640, 640)
        assert result['enable_slicing'] is True
        assert result['enable_tiling'] is True
        assert 'Low VRAM' in result['reasoning']

    def test_optimize_vae_settings_high_res(self):
        """Test VAE settings for high resolution."""
        optimizer = MemoryOptimizer()
        result = optimizer.optimize_vae_settings(20, 1920, 1080)
        assert result['enable_tiling'] is True

    def test_recommend_gpu_preservation_very_high(self):
        """Test GPU preservation for very high VRAM."""
        optimizer = MemoryOptimizer()
        result = optimizer.recommend_gpu_preservation(80)
        assert result['gpu_memory_preservation_gb'] == 128

    def test_recommend_gpu_preservation_standard(self):
        """Test GPU preservation for standard VRAM."""
        optimizer = MemoryOptimizer()
        result = optimizer.recommend_gpu_preservation(24)
        assert result['gpu_memory_preservation_gb'] == 16

    def test_recommend_gpu_preservation_low(self):
        """Test GPU preservation for low VRAM."""
        optimizer = MemoryOptimizer()
        result = optimizer.recommend_gpu_preservation(10)
        assert result['gpu_memory_preservation_gb'] == 6

    def test_estimate_dynamic_swap_benefit(self):
        """Test DynamicSwap benefit estimation."""
        optimizer = MemoryOptimizer()
        result = optimizer.estimate_dynamic_swap_benefit(26.0)
        assert result['time_savings_seconds'] > 0
        assert result['time_savings_percent'] > 0
        assert result['sequential_load_time_s'] > result['dynamic_load_time_s']
        assert 'memory_overhead_mb' in result

    def test_plan_model_lifecycle_high_vram(self):
        """Test model lifecycle planning for high VRAM."""
        optimizer = MemoryOptimizer()
        operations = optimizer.plan_model_lifecycle(80)
        assert len(operations) == 1
        assert operations[0]['action'] == 'load_all_models'

    def test_plan_model_lifecycle_standard_vram(self):
        """Test model lifecycle planning for standard VRAM."""
        optimizer = MemoryOptimizer()
        operations = optimizer.plan_model_lifecycle(24)
        # Should have multiple load/offload operations
        assert len(operations) > 5
        actions = [op['action'] for op in operations]
        assert 'load' in actions
        assert 'offload' in actions

    def test_plan_model_lifecycle_sequence(self):
        """Test model lifecycle sequence is correct."""
        optimizer = MemoryOptimizer()
        operations = optimizer.plan_model_lifecycle(16)
        # Should follow: text encoders -> vae -> siglip -> transformer -> vae
        models_loaded = []
        for op in operations:
            if op['action'] == 'load':
                models_loaded.extend(op['models'])
        assert 'llama' in models_loaded or 'clip' in models_loaded
        assert 'transformer' in models_loaded
        assert 'vae' in models_loaded


class TestSamplingOptimizer:
    """Test SamplingOptimizer class."""

    def test_init_default_config(self):
        """Test initialization with default config."""
        optimizer = SamplingOptimizer()
        assert optimizer.config['steps'] == 25
        assert optimizer.config['gs'] == 10.0

    def test_optimize_steps_speed(self):
        """Test step optimization for speed."""
        optimizer = SamplingOptimizer()
        result = optimizer.optimize_steps('speed')
        assert result['recommended_steps'] == 10
        assert result['time_multiplier'] < 1.0

    def test_optimize_steps_balanced(self):
        """Test step optimization for balanced quality."""
        optimizer = SamplingOptimizer()
        result = optimizer.optimize_steps('balanced')
        assert result['recommended_steps'] == 25
        assert result['time_multiplier'] == 1.0

    def test_optimize_steps_quality(self):
        """Test step optimization for quality."""
        optimizer = SamplingOptimizer()
        result = optimizer.optimize_steps('quality')
        assert result['recommended_steps'] == 50
        assert result['time_multiplier'] > 1.0

    def test_optimize_guidance_general(self):
        """Test guidance optimization for general content."""
        optimizer = SamplingOptimizer()
        result = optimizer.optimize_guidance('general')
        assert result['recommended_gs'] == 10.0
        assert result['recommended_cfg'] == 1.0

    def test_optimize_guidance_character(self):
        """Test guidance optimization for character content."""
        optimizer = SamplingOptimizer()
        result = optimizer.optimize_guidance('character')
        assert result['recommended_gs'] > 10.0
        assert result['content_type'] == 'character'

    def test_optimize_guidance_landscape(self):
        """Test guidance optimization for landscape content."""
        optimizer = SamplingOptimizer()
        result = optimizer.optimize_guidance('landscape')
        assert result['recommended_gs'] < 10.0

    def test_analyze_step_quality_tradeoff(self):
        """Test step quality tradeoff analysis."""
        optimizer = SamplingOptimizer()
        results = optimizer.analyze_step_quality_tradeoff(5, 50)
        assert len(results) > 0
        # Quality should increase with steps
        assert results[-1]['estimated_quality_score'] >= results[0]['estimated_quality_score']

    def test_optimize_for_speed_no_time_limit(self):
        """Test speed optimization without time limit."""
        optimizer = SamplingOptimizer()
        result = optimizer.optimize_for_speed()
        assert result['steps'] <= 10
        assert result['enable_teacache'] is True
        assert result['gs'] <= 10.0

    def test_optimize_for_speed_with_time_limit(self):
        """Test speed optimization with time limit."""
        optimizer = SamplingOptimizer()
        result = optimizer.optimize_for_speed(max_time_seconds=3.0)
        assert result['steps'] >= 5
        assert result['estimated_time_s'] <= 5.0

    def test_optimize_for_quality(self):
        """Test quality optimization."""
        optimizer = SamplingOptimizer()
        result = optimizer.optimize_for_quality()
        assert result['steps'] == 50
        assert result['enable_teacache'] is False
        assert result['gs'] >= 10.0

    def test_analyze_sigma_schedule_default(self):
        """Test sigma schedule analysis with defaults."""
        optimizer = SamplingOptimizer()
        result = optimizer.analyze_sigma_schedule()
        assert 'mu' in result
        assert 'low_noise_steps' in result
        assert 'mid_noise_steps' in result
        assert 'high_noise_steps' in result
        total_steps = result['low_noise_steps'] + result['mid_noise_steps'] + result['high_noise_steps']
        assert total_steps == 26  # num_steps + 1

    def test_analyze_sigma_schedule_custom_seq_length(self):
        """Test sigma schedule with custom sequence length."""
        optimizer = SamplingOptimizer()
        result = optimizer.analyze_sigma_schedule(num_steps=25, seq_length=2048)
        assert result['seq_length'] == 2048
        assert result['mu'] > 0


class TestResolutionOptimizer:
    """Test ResolutionOptimizer class."""

    def test_init_default_config(self):
        """Test initialization with default config."""
        optimizer = ResolutionOptimizer()
        assert optimizer.config['target_resolution'] == 640
        assert optimizer.config['fps'] == 30
        assert len(optimizer.RESOLUTION_BUCKETS) == 14

    def test_optimize_resolution_square(self):
        """Test resolution optimization for square input."""
        optimizer = ResolutionOptimizer()
        result = optimizer.optimize_resolution(1080, 1080, 24)
        assert result['best_bucket'] == (640, 640)
        assert result['aspect_ratio_diff'] < 0.01

    def test_optimize_resolution_widescreen(self):
        """Test resolution optimization for widescreen input."""
        optimizer = ResolutionOptimizer()
        result = optimizer.optimize_resolution(1080, 1920, 24)
        # Should pick a wide aspect ratio bucket
        h, w = result['best_bucket']
        assert w > h

    def test_optimize_resolution_portrait(self):
        """Test resolution optimization for portrait input."""
        optimizer = ResolutionOptimizer()
        result = optimizer.optimize_resolution(1920, 1080, 24)
        # Should pick a portrait aspect ratio bucket
        h, w = result['best_bucket']
        assert h > w

    def test_optimize_frame_count_short_video(self):
        """Test frame count optimization for short video."""
        optimizer = ResolutionOptimizer()
        result = optimizer.optimize_frame_count(5, 24, 640, 640)
        assert result['total_seconds'] == 5
        assert result['num_sections'] >= 1
        assert 'frames_per_section' in result

    def test_optimize_frame_count_long_video(self):
        """Test frame count optimization for long video."""
        optimizer = ResolutionOptimizer()
        result = optimizer.optimize_frame_count(60, 24, 640, 640)
        assert result['num_sections'] > 10

    def test_optimize_frame_count_vram_check(self):
        """Test VRAM fit checking."""
        optimizer = ResolutionOptimizer()
        result = optimizer.optimize_frame_count(5, 100, 640, 640)
        # Should fit in 100GB VRAM
        assert result['fits_in_vram'] is True

    def test_compute_generation_plan_basic(self):
        """Test generation plan computation."""
        optimizer = ResolutionOptimizer()
        result = optimizer.compute_generation_plan(5, 640, 640)
        assert result['num_sections'] >= 1
        assert len(result['padding_sequence']) == result['num_sections']
        assert result['generation_order'][-1] == 0  # Inverted order

    def test_compute_generation_plan_padding_single_section(self):
        """Test padding for single section."""
        optimizer = ResolutionOptimizer()
        result = optimizer.compute_generation_plan(1, 640, 640)
        assert result['padding_sequence'] == [0]

    def test_compute_generation_plan_padding_two_sections(self):
        """Test padding for two sections."""
        optimizer = ResolutionOptimizer()
        result = optimizer.compute_generation_plan(3, 640, 640)
        # Should have 2-3 sections
        if result['num_sections'] == 2:
            assert result['padding_sequence'] == [3, 0]

    def test_compute_generation_plan_padding_many_sections(self):
        """Test padding for many sections."""
        optimizer = ResolutionOptimizer()
        result = optimizer.compute_generation_plan(30, 640, 640)
        # Should follow pattern [3] + [2]*(N-3) + [1, 0]
        padding = result['padding_sequence']
        if len(padding) > 4:
            assert padding[0] == 3
            assert padding[-1] == 0
            assert padding[-2] == 1

    def test_analyze_resolution_quality(self):
        """Test resolution quality analysis."""
        optimizer = ResolutionOptimizer()
        results = optimizer.analyze_resolution_quality()
        assert len(results) == 14
        # Should be sorted by quality score
        for i in range(len(results) - 1):
            assert results[i]['quality_score'] >= results[i + 1]['quality_score']

    def test_recommend_video_settings_social_media(self):
        """Test video settings for social media."""
        optimizer = ResolutionOptimizer()
        result = optimizer.recommend_video_settings('social_media', 24)
        assert result['height'] == 640
        assert result['width'] == 640
        assert result['use_case'] == 'social_media'

    def test_recommend_video_settings_cinematic(self):
        """Test video settings for cinematic."""
        optimizer = ResolutionOptimizer()
        result = optimizer.recommend_video_settings('cinematic', 24)
        assert result['width'] > result['height']  # Widescreen

    def test_recommend_video_settings_portrait(self):
        """Test video settings for portrait."""
        optimizer = ResolutionOptimizer()
        result = optimizer.recommend_video_settings('portrait', 24)
        assert result['height'] > result['width']  # Portrait orientation

    def test_estimate_total_generation_time(self):
        """Test total generation time estimation."""
        optimizer = ResolutionOptimizer()
        result = optimizer.estimate_total_generation_time(5, 640, 640, 25, 500)
        assert result['total_generation_time_s'] > 0
        assert result['num_sections'] >= 1
        assert result['time_per_section_s'] > 0

    def test_estimate_total_generation_time_long_video(self):
        """Test time estimation for long video."""
        optimizer = ResolutionOptimizer()
        result = optimizer.estimate_total_generation_time(120, 640, 640, 25, 500)
        # 120 second video should take significant time
        assert result['total_generation_time_min'] > 5


class TestTeaCacheAnalyzer:
    """Test TeaCacheAnalyzer class."""

    def test_init_default(self):
        """Test initialization with defaults."""
        analyzer = TeaCacheAnalyzer()
        assert analyzer.num_steps == 25
        assert analyzer.cache_threshold == 0.05

    def test_init_custom(self):
        """Test initialization with custom parameters."""
        analyzer = TeaCacheAnalyzer(num_steps=50, cache_threshold=0.1)
        assert analyzer.num_steps == 50
        assert analyzer.cache_threshold == 0.1

    def test_analyze_cache_hit_rate_default(self):
        """Test cache hit rate analysis with default steps."""
        analyzer = TeaCacheAnalyzer()
        result = analyzer.analyze_cache_hit_rate()
        assert result['num_steps'] == 25
        assert 0 < result['estimated_hit_rate'] < 1
        assert result['speedup_factor'] > 1.0

    def test_analyze_cache_hit_rate_custom_steps(self):
        """Test cache hit rate with custom steps."""
        analyzer = TeaCacheAnalyzer()
        result = analyzer.analyze_cache_hit_rate(num_steps=50)
        assert result['num_steps'] == 50
        assert result['effective_steps'] < 50

    def test_analyze_quality_impact(self):
        """Test quality impact analysis."""
        analyzer = TeaCacheAnalyzer()
        result = analyzer.analyze_quality_impact()
        assert result['hands_fingers_quality'] == 'degraded'
        assert result['general_quality'] == 'minimal_impact'
        assert 'estimated_quality_loss_percent' in result

    def test_recommend_teacache_character(self):
        """Test TeaCache recommendation for character content."""
        analyzer = TeaCacheAnalyzer()
        result = analyzer.recommend_teacache_setting('character')
        assert result['enable_teacache'] is False
        assert 'character' in result['reason'].lower()

    def test_recommend_teacache_landscape(self):
        """Test TeaCache recommendation for landscape content."""
        analyzer = TeaCacheAnalyzer()
        result = analyzer.recommend_teacache_setting('landscape')
        assert result['enable_teacache'] is True

    def test_recommend_teacache_hands(self):
        """Test TeaCache recommendation for hands content."""
        analyzer = TeaCacheAnalyzer()
        result = analyzer.recommend_teacache_setting('hands')
        assert result['enable_teacache'] is False

    def test_estimate_speedup(self):
        """Test speedup estimation."""
        analyzer = TeaCacheAnalyzer()
        result = analyzer.estimate_speedup()
        assert result['speedup_factor'] > 1.0
        assert result['time_savings_percent'] > 0

    def test_analyze_cache_memory_overhead_basic(self):
        """Test cache memory overhead for basic resolution."""
        analyzer = TeaCacheAnalyzer()
        result = analyzer.analyze_cache_memory_overhead(640, 640, 33)
        assert result['cache_memory_gb'] > 0
        assert result['cache_memory_gb'] < 2  # Should be < 2GB

    def test_analyze_cache_memory_overhead_high_res(self):
        """Test cache memory overhead for high resolution."""
        analyzer = TeaCacheAnalyzer()
        result_high = analyzer.analyze_cache_memory_overhead(1280, 1280, 66)
        result_low = analyzer.analyze_cache_memory_overhead(640, 640, 33)
        assert result_high['cache_memory_gb'] > result_low['cache_memory_gb']


class TestFrameBudgetPlanner:
    """Test FrameBudgetPlanner class."""

    def test_init_default(self):
        """Test initialization with defaults."""
        planner = FrameBudgetPlanner()
        assert planner.fps == 30
        assert planner.latent_window_size == 9
        assert planner.frames_per_section == 33

    def test_init_custom(self):
        """Test initialization with custom parameters."""
        planner = FrameBudgetPlanner(fps=60, latent_window_size=11)
        assert planner.fps == 60
        assert planner.latent_window_size == 11
        assert planner.frames_per_section == 41  # 11*4-3

    def test_plan_sections_short_video(self):
        """Test section planning for short video."""
        planner = FrameBudgetPlanner()
        result = planner.plan_sections(1.0)
        assert result['total_seconds'] == 1.0
        assert result['total_frames'] == 30
        assert result['num_sections'] == 1

    def test_plan_sections_medium_video(self):
        """Test section planning for medium video."""
        planner = FrameBudgetPlanner()
        result = planner.plan_sections(5.0)
        assert result['total_seconds'] == 5.0
        assert result['num_sections'] >= 1

    def test_plan_sections_long_video(self):
        """Test section planning for long video."""
        planner = FrameBudgetPlanner()
        result = planner.plan_sections(120.0)
        assert result['num_sections'] > 50

    def test_analyze_padding_strategy_single_section(self):
        """Test padding strategy for single section."""
        planner = FrameBudgetPlanner()
        result = planner.analyze_padding_strategy(1)
        assert result['padding_sequence'] == [0]

    def test_analyze_padding_strategy_two_sections(self):
        """Test padding strategy for two sections."""
        planner = FrameBudgetPlanner()
        result = planner.analyze_padding_strategy(2)
        assert result['padding_sequence'] == [3, 0]

    def test_analyze_padding_strategy_three_sections(self):
        """Test padding strategy for three sections."""
        planner = FrameBudgetPlanner()
        result = planner.analyze_padding_strategy(3)
        assert result['padding_sequence'] == [3, 1, 0]

    def test_analyze_padding_strategy_many_sections(self):
        """Test padding strategy for many sections."""
        planner = FrameBudgetPlanner()
        result = planner.analyze_padding_strategy(10)
        padding = result['padding_sequence']
        assert padding[0] == 3
        assert padding[-1] == 0
        assert padding[-2] == 1
        assert all(p == 2 for p in padding[1:-2])  # Middle sections = 2

    def test_compute_overlap_frames(self):
        """Test overlap frames computation."""
        planner = FrameBudgetPlanner()
        result = planner.compute_overlap_frames(5)
        assert result['total_overlap_frames'] >= 0
        assert result['unique_frames'] > 0
        assert result['total_generated_frames'] > result['total_overlap_frames']

    def test_estimate_section_dependencies_first_section(self):
        """Test section dependencies for first section."""
        planner = FrameBudgetPlanner()
        dependencies = planner.estimate_section_dependencies(5)
        first_section = dependencies[0]
        # First section has no dependencies
        assert len(first_section['depends_on_sections']) == 0

    def test_estimate_section_dependencies_middle_section(self):
        """Test section dependencies for middle sections."""
        planner = FrameBudgetPlanner()
        dependencies = planner.estimate_section_dependencies(5)
        # Some middle sections should have dependencies
        has_dependencies = any(d['has_dependencies'] for d in dependencies[1:])
        assert has_dependencies

    def test_optimize_for_duration_short(self):
        """Test optimization for short duration."""
        planner = FrameBudgetPlanner()
        result = planner.optimize_for_duration(3.0, max_sections=20)
        assert result['num_sections'] <= 20
        assert not result['exceeds_max_sections']

    def test_optimize_for_duration_long(self):
        """Test optimization for long duration."""
        planner = FrameBudgetPlanner()
        result = planner.optimize_for_duration(60.0, max_sections=30)
        # May exceed max sections for very long videos
        assert 'num_sections' in result

    def test_analyze_inverted_order_basic(self):
        """Test inverted order analysis."""
        planner = FrameBudgetPlanner()
        analysis = planner.analyze_inverted_order(5)
        assert len(analysis) == 5
        # First generation should be last section
        assert analysis[0]['section_index'] == 4
        # Last generation should be first section
        assert analysis[-1]['section_index'] == 0

    def test_analyze_inverted_order_temporal_positions(self):
        """Test temporal positions in inverted order."""
        planner = FrameBudgetPlanner()
        analysis = planner.analyze_inverted_order(3)
        # Each section should have valid temporal positions
        for item in analysis:
            assert item['temporal_start_s'] >= 0
            assert item['temporal_end_s'] > item['temporal_start_s']
            assert item['start_frame'] >= 0
            assert item['end_frame'] >= item['start_frame']


class TestEdgeCases:
    """Test edge cases across all classes."""

    def test_memory_optimizer_tiny_vram(self):
        """Test memory optimizer with very low VRAM."""
        optimizer = MemoryOptimizer()
        result = optimizer.optimize_offload_strategy(4)
        assert result['use_dynamic_swap'] is True

    def test_memory_optimizer_huge_vram(self):
        """Test memory optimizer with very high VRAM."""
        optimizer = MemoryOptimizer()
        result = optimizer.optimize_offload_strategy(256)
        assert result['recommendation'] == 'KeepOnGPU'

    def test_resolution_optimizer_one_second_video(self):
        """Test resolution optimizer with 1-second video."""
        optimizer = ResolutionOptimizer()
        result = optimizer.compute_generation_plan(1)
        assert result['num_sections'] >= 1

    def test_resolution_optimizer_max_duration(self):
        """Test resolution optimizer with max duration (120s)."""
        optimizer = ResolutionOptimizer()
        result = optimizer.compute_generation_plan(120)
        assert result['num_sections'] > 50

    def test_sampling_optimizer_extreme_steps(self):
        """Test sampling optimizer with extreme step counts."""
        optimizer = SamplingOptimizer()
        result_min = optimizer.analyze_step_quality_tradeoff(1, 5)
        result_max = optimizer.analyze_step_quality_tradeoff(100, 200)
        assert len(result_min) > 0
        assert len(result_max) > 0

    def test_teacache_zero_steps(self):
        """Test TeaCache analyzer with zero steps edge case."""
        analyzer = TeaCacheAnalyzer(num_steps=0)
        # Should handle gracefully
        result = analyzer.analyze_cache_hit_rate(num_steps=1)
        assert result['num_steps'] == 1

    def test_frame_budget_planner_fractional_second(self):
        """Test frame budget planner with fractional seconds."""
        planner = FrameBudgetPlanner()
        result = planner.plan_sections(0.5)
        assert result['total_frames'] == 15
        assert result['num_sections'] >= 1

    def test_resolution_extreme_aspect_ratios(self):
        """Test resolution optimizer with extreme aspect ratios."""
        optimizer = ResolutionOptimizer()
        result_ultrawide = optimizer.optimize_resolution(1080, 3840, 24)
        result_portrait = optimizer.optimize_resolution(3840, 1080, 24)
        assert result_ultrawide['best_bucket'] is not None
        assert result_portrait['best_bucket'] is not None

    def test_memory_peak_extreme_resolution(self):
        """Test memory computation with extreme resolution."""
        optimizer = MemoryOptimizer()
        result = optimizer.compute_peak_memory(4096, 4096, 100)
        assert result['peak_overall_gb'] > 20  # Should be significantly higher than default

    def test_frame_budget_max_sections(self):
        """Test frame budget with section limit."""
        planner = FrameBudgetPlanner()
        result = planner.optimize_for_duration(1000, max_sections=5)
        # Should find a config even with tight constraint
        assert result['num_sections'] >= 1
