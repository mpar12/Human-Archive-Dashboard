"""
Quality Metrics Module
Computes quality metrics for validating MicroAGI data claims.
"""

import numpy as np
import cv2
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import pandas as pd

from data_loader import PairedFrame, IMUReading


@dataclass
class BlurMetrics:
    """Blur detection metrics."""
    score: float  # Laplacian variance (higher = sharper)
    is_sharp: bool  # Above threshold


@dataclass
class DepthMetrics:
    """Depth coverage metrics."""
    coverage_pct: float  # Percentage of valid pixels
    valid_pixels: int
    total_pixels: int
    min_depth: float
    max_depth: float
    mean_depth: float


@dataclass
class SyncMetrics:
    """RGB-Depth synchronization metrics."""
    mean_ms: float
    median_ms: float
    max_ms: float
    std_ms: float
    histogram: List[float]


@dataclass
class FrameGapMetrics:
    """Frame drop/discontinuity metrics."""
    num_gaps: int
    gap_locations: List[int]  # Frame indices where gaps occur
    gap_sizes_ms: List[float]  # Size of each gap
    expected_delta_ms: float


@dataclass
class IMUContinuityMetrics:
    """IMU continuity metrics."""
    continuity_pct: float
    num_gaps: int
    gap_locations: List[int]
    expected_rate_hz: float


def compute_blur_score(rgb_frame: np.ndarray) -> float:
    """
    Compute blur score using Laplacian variance method.

    Higher values indicate sharper images.
    Typical threshold: < 100 is considered blurry.

    Args:
        rgb_frame: RGB image array (HxWx3)

    Returns:
        Blur score (Laplacian variance)
    """
    # Convert to grayscale
    if len(rgb_frame.shape) == 3:
        gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
    else:
        gray = rgb_frame

    # Compute Laplacian
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)

    # Return variance
    return float(laplacian.var())


def compute_blur_metrics(rgb_frame: np.ndarray, threshold: float = 100.0) -> BlurMetrics:
    """
    Compute full blur metrics for a frame.

    Args:
        rgb_frame: RGB image array
        threshold: Blur score threshold (below = blurry)

    Returns:
        BlurMetrics object
    """
    score = compute_blur_score(rgb_frame)
    return BlurMetrics(
        score=score,
        is_sharp=score >= threshold
    )


def compute_depth_coverage(
    depth_frame: np.ndarray,
    min_valid_depth: float = 100,  # 0.1m in mm
    max_valid_depth: float = 10000  # 10m in mm
) -> float:
    """
    Compute depth coverage percentage.

    Args:
        depth_frame: Depth image array (HxW, values in mm or appropriate unit)
        min_valid_depth: Minimum valid depth value
        max_valid_depth: Maximum valid depth value

    Returns:
        Coverage percentage (0-100)
    """
    total_pixels = depth_frame.size
    if total_pixels == 0:
        return 0.0

    # Count valid pixels (non-zero and within range)
    valid_mask = (depth_frame > min_valid_depth) & (depth_frame < max_valid_depth)
    valid_pixels = np.sum(valid_mask)

    return (valid_pixels / total_pixels) * 100


def compute_depth_metrics(
    depth_frame: np.ndarray,
    min_valid_depth: float = 100,
    max_valid_depth: float = 10000
) -> DepthMetrics:
    """
    Compute full depth metrics for a frame.

    Args:
        depth_frame: Depth image array
        min_valid_depth: Minimum valid depth value
        max_valid_depth: Maximum valid depth value

    Returns:
        DepthMetrics object
    """
    total_pixels = depth_frame.size
    valid_mask = (depth_frame > min_valid_depth) & (depth_frame < max_valid_depth)
    valid_pixels = int(np.sum(valid_mask))
    coverage = (valid_pixels / total_pixels) * 100 if total_pixels > 0 else 0

    valid_depths = depth_frame[valid_mask]

    return DepthMetrics(
        coverage_pct=coverage,
        valid_pixels=valid_pixels,
        total_pixels=total_pixels,
        min_depth=float(np.min(valid_depths)) if len(valid_depths) > 0 else 0,
        max_depth=float(np.max(valid_depths)) if len(valid_depths) > 0 else 0,
        mean_depth=float(np.mean(valid_depths)) if len(valid_depths) > 0 else 0
    )


def compute_sync_metrics(paired_frames: List[PairedFrame]) -> SyncMetrics:
    """
    Compute RGB-Depth synchronization metrics.

    Args:
        paired_frames: List of paired RGB-Depth frames

    Returns:
        SyncMetrics object
    """
    if not paired_frames:
        return SyncMetrics(
            mean_ms=0,
            median_ms=0,
            max_ms=0,
            std_ms=0,
            histogram=[]
        )

    sync_deltas = [pf.sync_delta_ms for pf in paired_frames]

    return SyncMetrics(
        mean_ms=float(np.mean(sync_deltas)),
        median_ms=float(np.median(sync_deltas)),
        max_ms=float(np.max(sync_deltas)),
        std_ms=float(np.std(sync_deltas)),
        histogram=sync_deltas
    )


def compute_frame_gaps(
    timestamps: List[int],
    expected_fps: float = 30.0,
    gap_threshold_multiplier: float = 1.5
) -> FrameGapMetrics:
    """
    Detect frame drops and time discontinuities.

    Args:
        timestamps: List of frame timestamps (nanoseconds)
        expected_fps: Expected frame rate
        gap_threshold_multiplier: Multiplier for expected delta to detect gaps

    Returns:
        FrameGapMetrics object
    """
    if len(timestamps) < 2:
        return FrameGapMetrics(
            num_gaps=0,
            gap_locations=[],
            gap_sizes_ms=[],
            expected_delta_ms=1000 / expected_fps
        )

    # Sort timestamps
    sorted_ts = sorted(timestamps)

    # Compute deltas
    deltas_ns = np.diff(sorted_ts)
    deltas_ms = deltas_ns / 1e6  # Convert to milliseconds

    expected_delta_ms = 1000 / expected_fps
    gap_threshold_ms = expected_delta_ms * gap_threshold_multiplier

    # Find gaps
    gap_indices = np.where(deltas_ms > gap_threshold_ms)[0]
    gap_sizes = deltas_ms[gap_indices].tolist()

    return FrameGapMetrics(
        num_gaps=len(gap_indices),
        gap_locations=gap_indices.tolist(),
        gap_sizes_ms=gap_sizes,
        expected_delta_ms=expected_delta_ms
    )


def compute_imu_continuity(
    imu_readings: List[IMUReading],
    expected_rate_hz: float = 200.0,
    gap_threshold_multiplier: float = 2.0
) -> IMUContinuityMetrics:
    """
    Compute IMU data continuity metrics.

    Args:
        imu_readings: List of IMU readings
        expected_rate_hz: Expected IMU sampling rate
        gap_threshold_multiplier: Multiplier for expected delta to detect gaps

    Returns:
        IMUContinuityMetrics object
    """
    if len(imu_readings) < 2:
        return IMUContinuityMetrics(
            continuity_pct=100.0 if len(imu_readings) > 0 else 0.0,
            num_gaps=0,
            gap_locations=[],
            expected_rate_hz=expected_rate_hz
        )

    # Extract timestamps
    timestamps = [r.timestamp for r in imu_readings]
    sorted_ts = sorted(timestamps)

    # Compute deltas
    deltas_ns = np.diff(sorted_ts)
    deltas_ms = deltas_ns / 1e6

    expected_delta_ms = 1000 / expected_rate_hz
    gap_threshold_ms = expected_delta_ms * gap_threshold_multiplier

    # Find gaps
    gap_mask = deltas_ms > gap_threshold_ms
    num_gaps = int(np.sum(gap_mask))
    gap_locations = np.where(gap_mask)[0].tolist()

    # Compute continuity percentage
    # (percentage of readings that arrived on time)
    continuous_readings = len(deltas_ms) - num_gaps
    continuity_pct = (continuous_readings / len(deltas_ms)) * 100 if len(deltas_ms) > 0 else 100.0

    return IMUContinuityMetrics(
        continuity_pct=continuity_pct,
        num_gaps=num_gaps,
        gap_locations=gap_locations,
        expected_rate_hz=expected_rate_hz
    )


def compute_all_metrics(
    paired_frames: List[PairedFrame],
    imu_readings: List[IMUReading],
    blur_threshold: float = 100.0,
    depth_min: float = 100,
    depth_max: float = 10000,
    expected_fps: float = 30.0,
    expected_imu_hz: float = 200.0,
    all_rgb_timestamps: Optional[List[int]] = None
) -> Dict[str, Any]:
    """
    Compute all quality metrics for the dataset.

    Args:
        paired_frames: List of paired RGB-Depth frames
        imu_readings: List of IMU readings
        blur_threshold: Blur score threshold
        depth_min: Minimum valid depth
        depth_max: Maximum valid depth
        expected_fps: Expected frame rate
        expected_imu_hz: Expected IMU rate
        all_rgb_timestamps: All RGB frame timestamps (including unpaired) for gap analysis.
                           If None, uses only paired frame timestamps.

    Returns:
        Dictionary with all computed metrics
    """
    metrics = {}

    # Per-frame metrics
    blur_scores = []
    depth_coverages = []

    for pf in paired_frames:
        # Blur
        blur = compute_blur_metrics(pf.rgb.data, blur_threshold)
        blur_scores.append(blur.score)

        # Depth coverage
        depth = compute_depth_metrics(pf.depth.data, depth_min, depth_max)
        depth_coverages.append(depth.coverage_pct)

    # Aggregate blur metrics
    if blur_scores:
        metrics['blur_scores'] = blur_scores
        metrics['blur_mean'] = float(np.mean(blur_scores))
        metrics['blur_min'] = float(np.min(blur_scores))
        metrics['blur_max'] = float(np.max(blur_scores))
        sharp_count = sum(1 for s in blur_scores if s >= blur_threshold)
        metrics['blur_pass_pct'] = (sharp_count / len(blur_scores)) * 100
    else:
        metrics['blur_scores'] = []
        metrics['blur_mean'] = 0
        metrics['blur_min'] = 0
        metrics['blur_max'] = 0
        metrics['blur_pass_pct'] = 0

    # Aggregate depth metrics
    if depth_coverages:
        metrics['depth_coverages'] = depth_coverages
        metrics['depth_coverage_avg'] = float(np.mean(depth_coverages))
        metrics['depth_coverage_min'] = float(np.min(depth_coverages))
        metrics['depth_coverage_max'] = float(np.max(depth_coverages))
    else:
        metrics['depth_coverages'] = []
        metrics['depth_coverage_avg'] = 0
        metrics['depth_coverage_min'] = 0
        metrics['depth_coverage_max'] = 0

    # Sync metrics
    sync = compute_sync_metrics(paired_frames)
    metrics['sync_mean_ms'] = sync.mean_ms
    metrics['sync_median_ms'] = sync.median_ms
    metrics['sync_max_ms'] = sync.max_ms
    metrics['sync_std_ms'] = sync.std_ms
    metrics['sync_histogram'] = sync.histogram

    # Frame gap metrics — use all RGB timestamps if available (includes unpaired frames)
    rgb_timestamps = all_rgb_timestamps if all_rgb_timestamps else [pf.rgb.timestamp for pf in paired_frames]
    frame_gaps = compute_frame_gaps(rgb_timestamps, expected_fps)
    metrics['num_frame_gaps'] = frame_gaps.num_gaps
    metrics['frame_gap_locations'] = frame_gaps.gap_locations
    metrics['frame_gap_sizes_ms'] = frame_gaps.gap_sizes_ms
    metrics['expected_frame_delta_ms'] = frame_gaps.expected_delta_ms

    # Compute frame deltas for visualization
    if len(rgb_timestamps) > 1:
        sorted_ts = sorted(rgb_timestamps)
        deltas_ms = (np.diff(sorted_ts) / 1e6).tolist()
        metrics['frame_deltas'] = deltas_ms
    else:
        metrics['frame_deltas'] = []

    # IMU metrics
    imu = compute_imu_continuity(imu_readings, expected_imu_hz)
    metrics['imu_continuity_pct'] = imu.continuity_pct
    metrics['imu_num_gaps'] = imu.num_gaps
    metrics['imu_gap_locations'] = imu.gap_locations
    metrics['imu_expected_rate_hz'] = imu.expected_rate_hz

    # IMU gaps for visualization
    if len(imu_readings) > 1:
        imu_ts = sorted([r.timestamp for r in imu_readings])
        imu_deltas_ms = (np.diff(imu_ts) / 1e6).tolist()
        expected_imu_delta = 1000 / expected_imu_hz
        metrics['imu_gaps'] = [d if d > expected_imu_delta * 2 else 0 for d in imu_deltas_ms]
    else:
        metrics['imu_gaps'] = []

    # Summary stats
    metrics['total_frames'] = len(paired_frames)
    metrics['total_imu_readings'] = len(imu_readings)

    return metrics


def validate_against_claims(
    metrics: Dict[str, Any],
    thresholds: Optional[Dict[str, float]] = None
) -> Dict[str, Dict[str, Any]]:
    """
    Validate metrics against MicroAGI's quality claims.

    Args:
        metrics: Computed metrics dictionary
        thresholds: Custom thresholds (uses defaults if None)

    Returns:
        Dictionary with pass/fail status for each claim
    """
    if thresholds is None:
        thresholds = {
            'sync_tolerance_ms': 5.0,
            'blur_threshold': 100.0,
            'blur_pass_pct_min': 90.0,
            'depth_coverage_min': 85.0,
            'max_frame_gaps': 0,
            'imu_continuity_min': 95.0
        }

    results = {}

    # Claim 1: RGB-Depth Sync (< 5ms median)
    sync_median = metrics.get('sync_median_ms', float('inf'))
    results['sync'] = {
        'claim': 'Tight RGB↔Depth synchronization',
        'metric': 'Median sync delta',
        'value': f'{sync_median:.2f}ms',
        'threshold': f'< {thresholds["sync_tolerance_ms"]}ms',
        'passed': sync_median < thresholds['sync_tolerance_ms']
    }

    # Claim 2: Motion blur detection (> 90% acceptable)
    blur_pct = metrics.get('blur_pass_pct', 0)
    results['blur'] = {
        'claim': 'Motion blur / exposure failure detection',
        'metric': '% frames with acceptable sharpness',
        'value': f'{blur_pct:.1f}%',
        'threshold': f'> {thresholds["blur_pass_pct_min"]}%',
        'passed': blur_pct > thresholds['blur_pass_pct_min']
    }

    # Claim 3: Depth sanity (> 85% coverage)
    depth_avg = metrics.get('depth_coverage_avg', 0)
    results['depth'] = {
        'claim': 'Depth sanity (range/invalid ratios)',
        'metric': 'Average depth coverage',
        'value': f'{depth_avg:.1f}%',
        'threshold': f'> {thresholds["depth_coverage_min"]}%',
        'passed': depth_avg > thresholds['depth_coverage_min']
    }

    # Claim 4: Frame drops (0 detected)
    num_gaps = metrics.get('num_frame_gaps', float('inf'))
    results['frame_gaps'] = {
        'claim': 'Frame drop / time discontinuity detection',
        'metric': 'Number of dropped frames',
        'value': str(num_gaps),
        'threshold': f'<= {thresholds["max_frame_gaps"]}',
        'passed': num_gaps <= thresholds['max_frame_gaps']
    }

    # Claim 5: IMU continuity (> 95%)
    imu_cont = metrics.get('imu_continuity_pct', 0)
    results['imu'] = {
        'claim': 'IMU continuity where available',
        'metric': '% continuous IMU readings',
        'value': f'{imu_cont:.1f}%',
        'threshold': f'> {thresholds["imu_continuity_min"]}%',
        'passed': imu_cont > thresholds['imu_continuity_min']
    }

    return results


if __name__ == "__main__":
    # Test metrics computation
    print("Metrics module loaded successfully")
    print("Available functions:")
    print("  - compute_blur_score(rgb_frame)")
    print("  - compute_depth_coverage(depth_frame)")
    print("  - compute_sync_metrics(paired_frames)")
    print("  - compute_frame_gaps(timestamps)")
    print("  - compute_imu_continuity(imu_readings)")
    print("  - compute_all_metrics(paired_frames, imu_readings)")
    print("  - validate_against_claims(metrics, thresholds)")
