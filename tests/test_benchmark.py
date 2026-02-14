"""
Comprehensive tests for FramePack benchmark module.

Tests all benchmark classes and methods with various configurations,
edge cases, and VRAM scenarios.
"""

import pytest
import math
from framepack_enhanced.benchmark import (
    PipelineBenchmark,
    MemoryBenchmark,
    QualityBenchmark,
    ScalingBenchmark,
    BenchmarkReporter
)


class TestPipelineBenchmark:
    """Test PipelineBenchmark class."""

    def test_init_default_config(self):
        """Test initialization with default config."""
        bench = PipelineBenchmark()
        assert bench.steps == 25
        assert bench.latent_window_size == 9
        assert bench.fps == 30
        assert bench.transformer_params_b == 13.0
        assert bench.dtype_bytes == 2

    def test_init_custom_config(self):
        """Test initialization with custom config."""
        config = {
            'steps': 40,
            'latent_window_size': 12,
            'fps': 24,
            'transformer_params_b': 15.0,
            'dtype_bytes': 4
        }
        bench = PipelineBenchmark(config)
        assert bench.steps == 40
        assert bench.latent_window_size == 12
        assert bench.fps == 24
        assert bench.transformer_params_b == 15.0
        assert bench.dtype_bytes == 4

    def test_calculate_sections(self):
        """Test section calculation."""
        bench = PipelineBenchmark()
        # 5 seconds at 30fps = 150 frames
        # 150 / 36 = 4.17 -> rounds to 4 sections
        sections = bench._calculate_sections(5)
        assert sections == 4

        # 1 second -> 1 section
        sections = bench._calculate_sections(1)
        assert sections == 1

        # 120 seconds -> many sections
        sections = bench._calculate_sections(120)
        assert sections == 100

    def test_calculate_latent_frames(self):
        """Test latent frame calculation."""
        bench = PipelineBenchmark()
        # 5 seconds at 30fps = 150 frames
        # (150 + 3) // 4 = 38 latent frames
        latent_frames = bench._calculate_latent_frames(5)
        assert latent_frames == 38

        # 1 second = 30 frames -> 8 latent frames
        latent_frames = bench._calculate_latent_frames(1)
        assert latent_frames == 8

    def test_benchmark_pipeline_basic(self):
        """Test basic pipeline benchmark."""
        bench = PipelineBenchmark()
        result = bench.benchmark_pipeline(640, 640, 5)

        assert 'text_encode_time' in result
        assert 'vae_encode_time' in result
        assert 'clip_vision_time' in result
        assert 'sampling_time' in result
        assert 'vae_decode_time' in result
        assert 'total_time' in result
        assert 'sections' in result
        assert 'total_frames' in result

        assert result['sections'] == 4
        assert result['total_frames'] == 150
        assert result['total_time'] > 0

    def test_benchmark_pipeline_different_resolutions(self):
        """Test pipeline with different resolutions."""
        bench = PipelineBenchmark()

        # Small resolution should be faster
        small = bench.benchmark_pipeline(416, 416, 5)
        large = bench.benchmark_pipeline(960, 960, 5)

        assert small['total_time'] < large['total_time']

    def test_benchmark_pipeline_different_durations(self):
        """Test pipeline with different durations."""
        bench = PipelineBenchmark()

        short = bench.benchmark_pipeline(640, 640, 1)
        long = bench.benchmark_pipeline(640, 640, 30)

        # Longer duration should take more time
        assert long['total_time'] > short['total_time']
        assert long['sections'] > short['sections']

    def test_benchmark_section_generation(self):
        """Test section generation benchmark."""
        bench = PipelineBenchmark()
        result = bench.benchmark_section_generation(640, 640, 25)

        assert 'time_per_section' in result
        assert 'transformer_time' in result
        assert 'overhead' in result
        assert 'frames_per_section' in result
        assert 'steps' in result
        assert 'time_per_step' in result

        assert result['frames_per_section'] == 36
        assert result['steps'] == 25
        assert result['time_per_section'] > 0

    def test_benchmark_section_generation_different_steps(self):
        """Test section generation with different step counts."""
        bench = PipelineBenchmark()

        few_steps = bench.benchmark_section_generation(640, 640, 10)
        many_steps = bench.benchmark_section_generation(640, 640, 50)

        assert many_steps['transformer_time'] > few_steps['transformer_time']

    def test_benchmark_throughput(self):
        """Test throughput benchmark."""
        bench = PipelineBenchmark()
        result = bench.benchmark_throughput(640, 640, 5, 25)

        assert 'frames_per_second' in result
        assert 'latent_frames_per_second' in result
        assert 'pixels_per_second' in result
        assert 'total_frames' in result
        assert 'total_time' in result
        assert 'megapixels_per_second' in result

        assert result['frames_per_second'] > 0
        assert result['total_frames'] == 150

    def test_compare_configurations(self):
        """Test configuration comparison."""
        bench = PipelineBenchmark()

        configs = [
            {'height': 512, 'width': 512, 'total_seconds': 5, 'steps': 20},
            {'height': 640, 'width': 640, 'total_seconds': 5, 'steps': 25},
            {'height': 832, 'width': 832, 'total_seconds': 5, 'steps': 30}
        ]

        results = bench.compare_configurations(configs)

        assert len(results) == 3
        # Results should be sorted by total_time (fastest first)
        for i in range(len(results) - 1):
            assert results[i]['total_time'] <= results[i + 1]['total_time']

        # All results should have required fields
        for result in results:
            assert 'config' in result
            assert 'total_time' in result
            assert 'frames_per_second' in result
            assert 'sections' in result
            assert 'quality_score' in result

    def test_generate_pipeline_report(self):
        """Test pipeline report generation."""
        bench = PipelineBenchmark()
        report = bench.generate_pipeline_report(640, 640, 5)

        assert 'configuration' in report
        assert 'timing' in report
        assert 'throughput' in report
        assert 'section_analysis' in report
        assert 'quality_score' in report

        assert report['configuration']['height'] == 640
        assert report['configuration']['width'] == 640
        assert report['configuration']['duration'] == 5

    def test_estimate_flops(self):
        """Test FLOPs estimation."""
        bench = PipelineBenchmark()
        result = bench.estimate_flops(640, 640, 150, 25)

        assert 'transformer_flops' in result
        assert 'vae_flops' in result
        assert 'text_encode_flops' in result
        assert 'clip_vision_flops' in result
        assert 'total_flops' in result
        assert 'total_tflops' in result
        assert 'tflops_utilization' in result

        assert result['total_flops'] > 0
        assert result['total_tflops'] > 0

    def test_resolution_buckets(self):
        """Test all resolution buckets."""
        bench = PipelineBenchmark()

        for height, width in PipelineBenchmark.RESOLUTION_BUCKETS:
            result = bench.benchmark_pipeline(height, width, 5)
            assert result['total_time'] > 0
            assert result['height'] == height
            assert result['width'] == width

    def test_extreme_durations(self):
        """Test extreme duration values."""
        bench = PipelineBenchmark()

        # Very short (0.5s)
        short = bench.benchmark_pipeline(640, 640, 0.5)
        assert short['sections'] >= 1

        # Very long (120s)
        long = bench.benchmark_pipeline(640, 640, 120)
        assert long['sections'] == 100
        assert long['total_time'] > short['total_time']


class TestMemoryBenchmark:
    """Test MemoryBenchmark class."""

    def test_init_default_config(self):
        """Test initialization with defaults."""
        bench = MemoryBenchmark()
        assert bench.transformer_params_b == 13.0
        assert bench.vae_params_m == 200
        assert bench.llama_params_b == 1.0
        assert bench.clip_params_m == 150
        assert bench.siglip_params_m == 400
        assert bench.dtype_bytes == 2

    def test_init_custom_config(self):
        """Test initialization with custom config."""
        config = {
            'transformer_params_b': 15.0,
            'vae_params_m': 250,
            'dtype_bytes': 4
        }
        bench = MemoryBenchmark(config)
        assert bench.transformer_params_b == 15.0
        assert bench.vae_params_m == 250
        assert bench.dtype_bytes == 4

    def test_benchmark_memory_basic(self):
        """Test basic memory benchmark."""
        bench = MemoryBenchmark()
        result = bench.benchmark_memory(640, 640, 33, 1)

        assert 'transformer_memory' in result
        assert 'vae_memory' in result
        assert 'llama_memory' in result
        assert 'clip_memory' in result
        assert 'siglip_memory' in result
        assert 'model_total' in result
        assert 'activation_memory' in result
        assert 'buffer_memory' in result
        assert 'peak_memory' in result
        assert 'batch_size' in result

        assert result['peak_memory'] > 0
        assert result['model_total'] > 0

    def test_benchmark_memory_different_resolutions(self):
        """Test memory with different resolutions."""
        bench = MemoryBenchmark()

        small = bench.benchmark_memory(416, 416, 33)
        large = bench.benchmark_memory(960, 960, 33)

        # Larger resolution should use more memory
        assert large['activation_memory'] > small['activation_memory']
        assert large['peak_memory'] > small['peak_memory']

    def test_benchmark_memory_batch_sizes(self):
        """Test memory with different batch sizes."""
        bench = MemoryBenchmark()

        batch1 = bench.benchmark_memory(640, 640, 33, 1)
        batch4 = bench.benchmark_memory(640, 640, 33, 4)

        # Larger batch should use more memory
        assert batch4['peak_memory'] > batch1['peak_memory']

    def test_benchmark_vram_modes(self):
        """Test VRAM mode comparison."""
        bench = MemoryBenchmark()

        # Test with 24GB VRAM
        result = bench.benchmark_vram_modes(24)

        assert 'high_vram' in result
        assert 'low_vram' in result
        assert 'recommendation' in result

        assert 'memory_gb' in result['high_vram']
        assert 'feasible' in result['high_vram']
        assert 'relative_speed' in result['high_vram']
        assert 'quality' in result['high_vram']

        # Low VRAM should use less memory
        assert result['low_vram']['memory_gb'] < result['high_vram']['memory_gb']

        # High VRAM should be faster
        assert result['high_vram']['relative_speed'] > result['low_vram']['relative_speed']

    def test_benchmark_vram_modes_different_amounts(self):
        """Test VRAM modes with different VRAM amounts."""
        bench = MemoryBenchmark()

        # 4GB - should recommend low_vram
        low = bench.benchmark_vram_modes(4)
        assert low['recommendation'] == 'low_vram'

        # 80GB - should recommend high_vram
        high = bench.benchmark_vram_modes(80)
        assert high['recommendation'] == 'high_vram'

    def test_benchmark_resolution_memory(self):
        """Test memory for all resolution buckets."""
        bench = MemoryBenchmark()
        results = bench.benchmark_resolution_memory()

        assert len(results) == len(PipelineBenchmark.RESOLUTION_BUCKETS)

        for result in results:
            assert 'resolution' in result
            assert 'peak_memory' in result
            assert 'activation_memory' in result

    def test_benchmark_batch_sizes(self):
        """Test batch size optimization."""
        bench = MemoryBenchmark()

        # 24GB VRAM
        result = bench.benchmark_batch_sizes(640, 640, 24)

        assert 'max_batch_size' in result
        assert 'memory_per_item' in result
        assert 'total_memory_at_max' in result
        assert 'available_vram' in result

        assert result['max_batch_size'] >= 1
        assert result['total_memory_at_max'] <= 24

        # More VRAM should allow larger batches
        result_48 = bench.benchmark_batch_sizes(640, 640, 48)
        assert result_48['max_batch_size'] >= result['max_batch_size']

    def test_profile_memory_timeline(self):
        """Test memory timeline profiling."""
        bench = MemoryBenchmark()
        timeline = bench.profile_memory_timeline(640, 640, 5)

        assert len(timeline) == 5  # 5 stages
        assert timeline[0]['stage'] == 'text_encode'
        assert timeline[1]['stage'] == 'vae_encode'
        assert timeline[2]['stage'] == 'clip_vision'
        assert timeline[3]['stage'] == 'sampling'
        assert timeline[4]['stage'] == 'vae_decode'

        # Each entry should have memory and timestamp
        for entry in timeline:
            assert 'memory_gb' in entry
            assert 'timestamp' in entry
            assert entry['memory_gb'] > 0

        # Sampling should have peak memory
        sampling_memory = timeline[3]['memory_gb']
        for entry in timeline:
            assert entry['memory_gb'] <= sampling_memory

    def test_estimate_swap_overhead(self):
        """Test swap overhead estimation."""
        bench = MemoryBenchmark()

        result = bench.estimate_swap_overhead(13.0, 16)

        assert 'transfer_time' in result
        assert 'model_size_gb' in result
        assert 'transfer_speed_gbps' in result
        assert 'bandwidth_utilization' in result
        assert 'overhead_percent' in result

        assert result['transfer_time'] > 0
        assert result['model_size_gb'] == 13.0

        # Faster transfer should reduce time
        fast = bench.estimate_swap_overhead(13.0, 32)
        assert fast['transfer_time'] < result['transfer_time']

    def test_memory_extreme_cases(self):
        """Test memory with extreme configurations."""
        bench = MemoryBenchmark()

        # Minimum resolution
        min_res = bench.benchmark_memory(416, 416, 8)
        assert min_res['peak_memory'] > 0

        # Maximum resolution
        max_res = bench.benchmark_memory(960, 960, 480)  # 120s at 30fps
        assert max_res['peak_memory'] > min_res['peak_memory']


class TestQualityBenchmark:
    """Test QualityBenchmark class."""

    def test_init_default_config(self):
        """Test initialization with defaults."""
        bench = QualityBenchmark()
        assert bench.steps == 25
        assert bench.gs == 10.0
        assert bench.cfg == 1.0
        assert bench.latent_window_size == 9

    def test_init_custom_config(self):
        """Test initialization with custom config."""
        config = {
            'steps': 40,
            'gs': 12.0,
            'cfg': 1.5,
            'latent_window_size': 12
        }
        bench = QualityBenchmark(config)
        assert bench.steps == 40
        assert bench.gs == 12.0
        assert bench.cfg == 1.5

    def test_benchmark_quality_vs_steps(self):
        """Test quality vs steps benchmark."""
        bench = QualityBenchmark()
        results = bench.benchmark_quality_vs_steps()

        assert len(results) == 8  # Default range
        assert results[0]['steps'] == 5
        assert results[-1]['steps'] == 50

        # Quality should increase with steps
        for i in range(len(results) - 1):
            assert results[i + 1]['quality_score'] >= results[i]['quality_score']

        # Each entry should have all fields
        for result in results:
            assert 'steps' in result
            assert 'quality_score' in result
            assert 'relative_time' in result

    def test_benchmark_quality_vs_steps_custom_range(self):
        """Test quality vs steps with custom range."""
        bench = QualityBenchmark()
        results = bench.benchmark_quality_vs_steps([10, 20, 30])

        assert len(results) == 3
        assert results[0]['steps'] == 10
        assert results[1]['steps'] == 20
        assert results[2]['steps'] == 30

    def test_benchmark_quality_vs_guidance(self):
        """Test quality vs guidance scale."""
        bench = QualityBenchmark()
        results = bench.benchmark_quality_vs_guidance()

        assert len(results) == 8  # Default range

        # Each entry should have all fields
        for result in results:
            assert 'guidance_scale' in result
            assert 'quality_score' in result
            assert 'characteristics' in result

        # Optimal guidance (~10) should have best quality
        optimal_idx = next(i for i, r in enumerate(results) if r['guidance_scale'] == 10.0)
        optimal_quality = results[optimal_idx]['quality_score']

        for i, result in enumerate(results):
            if i != optimal_idx:
                # Quality should be lower away from optimal
                deviation = abs(result['guidance_scale'] - 10.0)
                if deviation > 5:
                    assert result['quality_score'] < optimal_quality

    def test_benchmark_quality_vs_guidance_custom_range(self):
        """Test quality vs guidance with custom range."""
        bench = QualityBenchmark()
        results = bench.benchmark_quality_vs_guidance([5.0, 10.0, 15.0])

        assert len(results) == 3
        assert results[0]['guidance_scale'] == 5.0

    def test_benchmark_teacache_quality(self):
        """Test TeaCache quality impact."""
        bench = QualityBenchmark()
        result = bench.benchmark_teacache_quality()

        assert 'without_teacache' in result
        assert 'with_teacache' in result
        assert 'quality_loss_percent' in result
        assert 'speed_gain_percent' in result
        assert 'recommendation' in result

        # TeaCache should be faster but slightly lower quality
        assert result['with_teacache']['relative_speed'] > result['without_teacache']['relative_speed']
        assert result['with_teacache']['quality_score'] < result['without_teacache']['quality_score']

    def test_benchmark_resolution_quality(self):
        """Test quality for all resolutions."""
        bench = QualityBenchmark()
        results = bench.benchmark_resolution_quality()

        assert len(results) == len(PipelineBenchmark.RESOLUTION_BUCKETS)

        # Results should be sorted by quality (descending)
        for i in range(len(results) - 1):
            assert results[i]['quality_score'] >= results[i + 1]['quality_score']

        # Each entry should have all fields
        for result in results:
            assert 'resolution' in result
            assert 'pixels' in result
            assert 'quality_score' in result
            assert 'aspect_ratio' in result

    def test_benchmark_video_length_quality(self):
        """Test quality vs video length."""
        bench = QualityBenchmark()
        results = bench.benchmark_video_length_quality()

        assert len(results) == 7  # Default range

        # Quality should decrease with longer videos
        for i in range(len(results) - 1):
            assert results[i + 1]['quality_score'] <= results[i]['quality_score']

        # Each entry should have all fields
        for result in results:
            assert 'duration' in result
            assert 'sections' in result
            assert 'quality_score' in result
            assert 'drift_risk' in result

    def test_benchmark_video_length_quality_custom_range(self):
        """Test quality vs video length with custom durations."""
        bench = QualityBenchmark()
        results = bench.benchmark_video_length_quality([1, 5, 10])

        assert len(results) == 3
        assert results[0]['duration'] == 1

    def test_generate_quality_report(self):
        """Test quality report generation."""
        bench = QualityBenchmark()
        report = bench.generate_quality_report(640, 640, 5)

        assert 'overall_quality' in report
        assert 'resolution_quality' in report
        assert 'steps_quality' in report
        assert 'guidance_quality' in report
        assert 'duration_quality' in report
        assert 'configuration' in report

        assert 0 <= report['overall_quality'] <= 100

    def test_quality_edge_cases(self):
        """Test quality with edge case values."""
        bench = QualityBenchmark()

        # Zero steps
        zero_steps = bench._quality_from_steps(0)
        assert zero_steps == 0

        # Very high steps
        high_steps = bench._quality_from_steps(100)
        assert 0 <= high_steps <= 100

        # Extreme guidance scales
        low_gs = bench._quality_from_guidance(0.1)
        high_gs = bench._quality_from_guidance(50.0)
        assert 0 <= low_gs <= 100
        assert 0 <= high_gs <= 100


class TestScalingBenchmark:
    """Test ScalingBenchmark class."""

    def test_init_default_config(self):
        """Test initialization with defaults."""
        bench = ScalingBenchmark()
        assert bench.base_steps == 25
        assert bench.base_resolution == 640
        assert bench.fps == 30
        assert bench.latent_window_size == 9

    def test_init_custom_config(self):
        """Test initialization with custom config."""
        config = {
            'base_steps': 30,
            'base_resolution': 512,
            'fps': 24
        }
        bench = ScalingBenchmark(config)
        assert bench.base_steps == 30
        assert bench.base_resolution == 512
        assert bench.fps == 24

    def test_benchmark_resolution_scaling(self):
        """Test resolution scaling benchmark."""
        bench = ScalingBenchmark()
        results = bench.benchmark_resolution_scaling()

        assert len(results) == len(PipelineBenchmark.RESOLUTION_BUCKETS)

        # Each entry should have all fields
        for result in results:
            assert 'resolution' in result
            assert 'pixels' in result
            assert 'time' in result
            assert 'time_scaling' in result
            assert 'memory' in result
            assert 'memory_scaling' in result
            assert 'pixels_scaling' in result

        # Larger resolutions should take more time
        max_pixels_result = max(results, key=lambda x: x['pixels'])
        min_pixels_result = min(results, key=lambda x: x['pixels'])
        assert max_pixels_result['time'] > min_pixels_result['time']

    def test_benchmark_duration_scaling(self):
        """Test duration scaling benchmark."""
        bench = ScalingBenchmark()
        results = bench.benchmark_duration_scaling()

        assert len(results) == 7  # Default range

        # Time should scale linearly with duration
        for i in range(len(results) - 1):
            assert results[i + 1]['time'] > results[i]['time']

        # Each entry should have all fields
        for result in results:
            assert 'duration' in result
            assert 'sections' in result
            assert 'time' in result
            assert 'time_scaling' in result
            assert 'time_per_section' in result

    def test_benchmark_duration_scaling_custom_range(self):
        """Test duration scaling with custom range."""
        bench = ScalingBenchmark()
        results = bench.benchmark_duration_scaling([2, 10, 30])

        assert len(results) == 3
        assert results[0]['duration'] == 2

    def test_benchmark_step_scaling(self):
        """Test step count scaling benchmark."""
        bench = ScalingBenchmark()
        results = bench.benchmark_step_scaling()

        assert len(results) == 8  # Default range

        # Time should scale linearly with steps
        for i in range(len(results) - 1):
            assert results[i + 1]['time'] > results[i]['time']

        # Each entry should have all fields
        for result in results:
            assert 'steps' in result
            assert 'time' in result
            assert 'time_scaling' in result
            assert 'sampling_time' in result

    def test_benchmark_step_scaling_custom_range(self):
        """Test step scaling with custom range."""
        bench = ScalingBenchmark()
        results = bench.benchmark_step_scaling([10, 25, 40])

        assert len(results) == 3
        assert results[0]['steps'] == 10

    def test_benchmark_combined_scaling(self):
        """Test combined scaling analysis."""
        bench = ScalingBenchmark()
        results = bench.benchmark_combined_scaling()

        assert 'resolution' in results
        assert 'duration' in results
        assert 'steps' in results
        assert 'scaling_laws' in results

        assert len(results['resolution']) > 0
        assert len(results['duration']) > 0
        assert len(results['steps']) > 0

    def test_find_optimal_config_feasible(self):
        """Test finding optimal config with feasible constraints."""
        bench = ScalingBenchmark()
        result = bench.find_optimal_config(24, 300)

        assert 'found' in result

        if result['found']:
            assert 'optimal' in result
            assert 'alternatives' in result
            assert result['optimal']['time'] <= 300
            assert result['optimal']['memory'] <= 24

    def test_find_optimal_config_tight_constraints(self):
        """Test finding optimal config with very tight constraints."""
        bench = ScalingBenchmark()
        result = bench.find_optimal_config(4, 10)

        # Might not find a solution with very tight constraints
        assert 'found' in result

    def test_find_optimal_config_different_vram(self):
        """Test optimal config with different VRAM amounts."""
        bench = ScalingBenchmark()

        low_vram = bench.find_optimal_config(8, 300)
        high_vram = bench.find_optimal_config(48, 300)

        # High VRAM should allow better quality
        if low_vram['found'] and high_vram['found']:
            assert high_vram['optimal']['quality'] >= low_vram['optimal']['quality']

    def test_predict_generation_time(self):
        """Test generation time prediction."""
        bench = ScalingBenchmark()
        result = bench.predict_generation_time(640, 640, 5, 25, 500)

        assert 'predicted_time' in result
        assert 'breakdown' in result
        assert 'sections' in result
        assert 'steps_per_section' in result
        assert 'time_per_step' in result

        breakdown = result['breakdown']
        assert 'text_encode' in breakdown
        assert 'vae_encode' in breakdown
        assert 'clip_vision' in breakdown
        assert 'sampling' in breakdown
        assert 'vae_decode' in breakdown

        # Sum of breakdown should equal predicted time
        total = sum(breakdown.values())
        assert abs(total - result['predicted_time']) < 0.01

    def test_predict_generation_time_different_speeds(self):
        """Test time prediction with different step speeds."""
        bench = ScalingBenchmark()

        slow = bench.predict_generation_time(640, 640, 5, 25, 1000)
        fast = bench.predict_generation_time(640, 640, 5, 25, 250)

        assert slow['predicted_time'] > fast['predicted_time']


class TestBenchmarkReporter:
    """Test BenchmarkReporter class."""

    def test_init_default_config(self):
        """Test initialization with defaults."""
        reporter = BenchmarkReporter()
        assert reporter.config == {}
        assert isinstance(reporter.pipeline, PipelineBenchmark)
        assert isinstance(reporter.memory, MemoryBenchmark)
        assert isinstance(reporter.quality, QualityBenchmark)
        assert isinstance(reporter.scaling, ScalingBenchmark)

    def test_init_custom_config(self):
        """Test initialization with custom config."""
        config = {'steps': 40}
        reporter = BenchmarkReporter(config)
        assert reporter.config == config
        assert reporter.pipeline.steps == 40

    def test_run_full_benchmark(self):
        """Test running full benchmark suite."""
        reporter = BenchmarkReporter()
        results = reporter.run_full_benchmark(640, 640, 5, 24)

        assert 'pipeline' in results
        assert 'memory' in results
        assert 'vram_modes' in results
        assert 'quality' in results
        assert 'scaling' in results
        assert 'optimal_config' in results

    def test_generate_summary_with_results(self):
        """Test summary generation with provided results."""
        reporter = BenchmarkReporter()
        results = reporter.run_full_benchmark(640, 640, 5, 24)
        summary = reporter.generate_summary(results)

        assert isinstance(summary, str)
        assert len(summary) > 0
        assert 'FramePack Benchmark Summary' in summary
        assert 'Configuration:' in summary
        assert 'Total Time:' in summary
        assert 'Memory Usage:' in summary
        assert 'Quality Score:' in summary

    def test_generate_summary_without_results(self):
        """Test summary generation without results (runs benchmark)."""
        reporter = BenchmarkReporter()
        summary = reporter.generate_summary()

        assert isinstance(summary, str)
        assert len(summary) > 0
        assert 'FramePack Benchmark Summary' in summary

    def test_generate_recommendations_speed(self):
        """Test recommendations with speed priority."""
        reporter = BenchmarkReporter()
        rec = reporter.generate_recommendations(24, 'speed')

        assert 'resolution' in rec
        assert 'steps' in rec
        assert 'duration' in rec
        assert 'vram_mode' in rec
        assert 'teacache' in rec
        assert 'expected_time' in rec
        assert 'expected_quality' in rec

        # Speed priority should use fewer steps
        assert rec['steps'] <= 20

    def test_generate_recommendations_quality(self):
        """Test recommendations with quality priority."""
        reporter = BenchmarkReporter()
        rec = reporter.generate_recommendations(24, 'quality')

        assert rec['steps'] >= 30  # More steps for quality
        assert rec['expected_quality'] >= 90

    def test_generate_recommendations_balanced(self):
        """Test recommendations with balanced priority."""
        reporter = BenchmarkReporter()
        rec = reporter.generate_recommendations(24, 'balanced')

        assert rec['steps'] == 25  # Default steps
        assert rec['resolution'] == (640, 640)
        assert 75 <= rec['expected_quality'] <= 90

    def test_generate_recommendations_different_vram(self):
        """Test recommendations with different VRAM amounts."""
        reporter = BenchmarkReporter()

        low_vram = reporter.generate_recommendations(8, 'balanced')
        high_vram = reporter.generate_recommendations(48, 'balanced')

        # Low VRAM should use low_vram mode
        assert low_vram['vram_mode'] == 'low_vram'

    def test_compare_hardware(self):
        """Test hardware comparison."""
        reporter = BenchmarkReporter()
        vram_configs = [4, 8, 12, 24, 48, 80]
        results = reporter.compare_hardware(vram_configs)

        assert len(results) == 6

        for result in results:
            assert 'vram_gb' in result
            assert 'vram_mode' in result
            # max_resolution might be None if no config fits
            assert 'max_resolution' in result
            assert 'max_duration' in result
            assert 'expected_quality' in result

        # Higher VRAM should allow better quality (if configs found)
        valid_results = [r for r in results if r['max_resolution'] is not None]
        if len(valid_results) >= 2:
            assert valid_results[-1]['expected_quality'] >= valid_results[0]['expected_quality']

    def test_export_metrics_with_results(self):
        """Test metric export with provided results."""
        reporter = BenchmarkReporter()
        results = reporter.run_full_benchmark(640, 640, 5, 24)
        metrics = reporter.export_metrics(results)

        assert isinstance(metrics, dict)
        assert 'total_time' in metrics
        assert 'sampling_time' in metrics
        assert 'peak_memory_gb' in metrics
        assert 'model_memory_gb' in metrics
        assert 'activation_memory_gb' in metrics
        assert 'overall_quality' in metrics
        assert 'sections' in metrics
        assert 'frames_per_second' in metrics

        # All values should be numeric
        for key, value in metrics.items():
            assert isinstance(value, (int, float))

    def test_export_metrics_without_results(self):
        """Test metric export without results (runs benchmark)."""
        reporter = BenchmarkReporter()
        metrics = reporter.export_metrics()

        assert isinstance(metrics, dict)
        assert len(metrics) == 8  # 8 metrics

    def test_generate_scaling_chart_data(self):
        """Test scaling chart data generation."""
        reporter = BenchmarkReporter()
        data = reporter.generate_scaling_chart_data()

        assert 'resolution' in data
        assert 'duration' in data
        assert 'steps' in data

        assert isinstance(data['resolution'], list)
        assert isinstance(data['duration'], list)
        assert isinstance(data['steps'], list)

        assert len(data['resolution']) > 0
        assert len(data['duration']) > 0
        assert len(data['steps']) > 0


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_zero_duration(self):
        """Test with zero duration."""
        bench = PipelineBenchmark()
        result = bench.benchmark_pipeline(640, 640, 0)
        assert result['sections'] == 0 or result['sections'] == 1

    def test_minimum_resolution(self):
        """Test with minimum resolution."""
        bench = PipelineBenchmark()
        result = bench.benchmark_pipeline(64, 64, 1)
        assert result['total_time'] > 0

    def test_maximum_resolution(self):
        """Test with very large resolution."""
        bench = PipelineBenchmark()
        result = bench.benchmark_pipeline(2048, 2048, 1)
        assert result['total_time'] > 0

    def test_single_step(self):
        """Test with single sampling step."""
        bench = PipelineBenchmark({'steps': 1})
        result = bench.benchmark_pipeline(640, 640, 5)
        assert result['total_time'] > 0

    def test_many_steps(self):
        """Test with many sampling steps."""
        bench = PipelineBenchmark({'steps': 100})
        result = bench.benchmark_pipeline(640, 640, 5)
        assert result['total_time'] > 0

    def test_extreme_vram_amounts(self):
        """Test with extreme VRAM amounts."""
        bench = MemoryBenchmark()

        # Very low VRAM
        low = bench.benchmark_vram_modes(1)
        assert low['recommendation'] == 'low_vram'

        # Very high VRAM
        high = bench.benchmark_vram_modes(200)
        assert high['recommendation'] == 'high_vram'

    def test_all_resolution_buckets_comprehensive(self):
        """Test all resolution buckets comprehensively."""
        pipeline_bench = PipelineBenchmark()
        memory_bench = MemoryBenchmark()
        quality_bench = QualityBenchmark()

        for height, width in PipelineBenchmark.RESOLUTION_BUCKETS:
            # Pipeline
            pipeline = pipeline_bench.benchmark_pipeline(height, width, 5)
            assert pipeline['total_time'] > 0

            # Memory
            memory = memory_bench.benchmark_memory(height, width)
            assert memory['peak_memory'] > 0

            # Quality report
            quality = quality_bench.generate_quality_report(height, width, 5)
            assert 0 <= quality['overall_quality'] <= 100

    def test_vram_configurations_comprehensive(self):
        """Test comprehensive VRAM configurations."""
        reporter = BenchmarkReporter()
        vram_amounts = [4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 60, 80]

        for vram in vram_amounts:
            result = reporter.generate_recommendations(vram, 'balanced')
            assert 'resolution' in result
            assert 'expected_time' in result
            assert 'expected_quality' in result

    def test_duration_range_comprehensive(self):
        """Test comprehensive duration range."""
        bench = PipelineBenchmark()
        durations = [0.5, 1, 2, 3, 5, 10, 15, 30, 45, 60, 90, 120]

        for duration in durations:
            result = bench.benchmark_pipeline(640, 640, duration)
            assert result['total_time'] > 0
            assert result['sections'] > 0

    def test_step_count_range_comprehensive(self):
        """Test comprehensive step count range."""
        quality_bench = QualityBenchmark()
        step_counts = [1, 3, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100]

        results = quality_bench.benchmark_quality_vs_steps(step_counts)
        assert len(results) == len(step_counts)

        for result in results:
            assert 0 <= result['quality_score'] <= 100

    def test_batch_size_scaling(self):
        """Test batch size scaling behavior."""
        bench = MemoryBenchmark()

        for batch_size in [1, 2, 4, 8, 16]:
            result = bench.benchmark_memory(640, 640, 33, batch_size)
            assert result['batch_size'] == batch_size
            assert result['peak_memory'] > 0

            # Memory should scale with batch size
            if batch_size > 1:
                prev = bench.benchmark_memory(640, 640, 33, batch_size - 1)
                assert result['peak_memory'] > prev['peak_memory']

    def test_guidance_scale_extremes(self):
        """Test extreme guidance scale values."""
        bench = QualityBenchmark()

        extreme_scales = [0.1, 0.5, 1.0, 5.0, 10.0, 20.0, 50.0, 100.0]
        results = bench.benchmark_quality_vs_guidance(extreme_scales)

        assert len(results) == len(extreme_scales)

        for result in results:
            assert 0 <= result['quality_score'] <= 100
            assert 'characteristics' in result


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
