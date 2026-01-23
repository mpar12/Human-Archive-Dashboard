"""
Preprocessing Script
Processes MCAP files and creates cached data for the Streamlit app.
Run this locally before deploying to Streamlit Cloud.
"""

import argparse
import pickle
from pathlib import Path
from typing import Optional
import numpy as np
import cv2
from tqdm import tqdm

from data_loader import (
    extract_frames_from_mcap,
    pair_rgb_depth,
    extract_imu_from_mcap,
    colorize_depth,
    get_mcap_summary
)
from metrics import compute_all_metrics, compute_blur_score, compute_depth_coverage


def preprocess_mcap(
    mcap_path: str,
    output_dir: str = "data",
    sample_every_n: int = 10,
    max_frames: Optional[int] = None,
    rgb_topic: Optional[str] = None,
    depth_topic: Optional[str] = None,
    imu_topic: Optional[str] = None
):
    """
    Preprocess an MCAP file and create cached data for the Streamlit app.

    Args:
        mcap_path: Path to the MCAP file
        output_dir: Output directory for cached data
        sample_every_n: Sample every Nth frame for the viewer
        max_frames: Maximum frames to process (None for all)
        rgb_topic: RGB image topic (auto-detected if None)
        depth_topic: Depth image topic (auto-detected if None)
        imu_topic: IMU topic (auto-detected if None)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(exist_ok=True)

    print("=" * 60)
    print("MicroAGI00 Data Preprocessor")
    print("=" * 60)

    # Get MCAP summary
    print("\n📊 Reading MCAP summary...")
    summary = get_mcap_summary(mcap_path)
    print(f"  File: {summary['file_path']}")
    print(f"  Size: {summary['file_size_mb']:.2f} MB")
    print(f"  Duration: {summary['duration_seconds']:.2f} seconds")
    print(f"  Total messages: {summary['total_messages']:,}")
    print(f"  Channels:")
    for ch in summary['channels']:
        print(f"    - {ch['topic']} ({ch['schema']})")

    # Extract frames
    print("\n🎬 Extracting frames...")

    def progress_callback(current, total):
        if current % 1000 == 0:
            print(f"  Progress: {current:,}/{total:,} messages ({100*current/total:.1f}%)")

    rgb_frames, depth_frames = extract_frames_from_mcap(
        mcap_path,
        rgb_topic=rgb_topic,
        depth_topic=depth_topic,
        max_frames=max_frames,
        progress_callback=progress_callback
    )

    print(f"  Extracted {len(rgb_frames)} RGB frames")
    print(f"  Extracted {len(depth_frames)} depth frames")

    # Pair frames
    print("\n🔗 Pairing RGB-Depth frames...")
    paired_frames, unpaired = pair_rgb_depth(rgb_frames, depth_frames)
    print(f"  Paired: {len(paired_frames)} frames")
    print(f"  Unpaired: {len(unpaired)} frames")

    # Extract IMU
    print("\n📡 Extracting IMU data...")
    imu_readings = extract_imu_from_mcap(mcap_path, imu_topic=imu_topic)
    print(f"  Extracted {len(imu_readings)} IMU readings")

    # Compute metrics (pass all RGB timestamps for accurate frame gap analysis)
    print("\n📈 Computing quality metrics...")
    all_rgb_timestamps = [f.timestamp for f in rgb_frames]
    metrics = compute_all_metrics(paired_frames, imu_readings, all_rgb_timestamps=all_rgb_timestamps)
    print(f"  Blur: {metrics['blur_mean']:.1f} avg, {metrics['blur_pass_pct']:.1f}% pass")
    print(f"  Depth: {metrics['depth_coverage_avg']:.1f}% avg coverage")
    print(f"  Sync: {metrics['sync_median_ms']:.2f}ms median")
    print(f"  Frame gaps: {metrics['num_frame_gaps']}")
    print(f"  IMU continuity: {metrics['imu_continuity_pct']:.1f}%")

    # Sample frames for viewer
    print(f"\n💾 Saving sampled frames (every {sample_every_n}th frame)...")
    sampled_frames = []

    for i, pf in enumerate(tqdm(paired_frames[::sample_every_n], desc="Processing frames")):
        # Resize for display (save space)
        rgb_resized = cv2.resize(pf.rgb.data, (320, 240))

        # Colorize and resize depth
        depth_colorized = colorize_depth(pf.depth.data)
        depth_resized = cv2.resize(depth_colorized, (320, 240))

        # Compute per-frame metrics
        blur_score = compute_blur_score(pf.rgb.data)
        depth_coverage = compute_depth_coverage(pf.depth.data)

        frame_data = {
            'index': i * sample_every_n,
            'timestamp': pf.rgb.timestamp,
            'rgb': rgb_resized,
            'depth_colorized': depth_resized,
            'blur_score': blur_score,
            'depth_coverage': depth_coverage,
            'sync_delta_ms': pf.sync_delta_ms
        }

        sampled_frames.append(frame_data)

    # Create cache dictionary
    cache = {
        'metrics': metrics,
        'frames': sampled_frames,
        'summary': {
            'file_path': str(mcap_path),
            'total_frames': len(paired_frames),
            'sampled_frames': len(sampled_frames),
            'sample_rate': sample_every_n,
            'total_imu_readings': len(imu_readings),
            'duration_seconds': summary['duration_seconds']
        }
    }

    # Save cache
    cache_path = output_dir / "metrics_cache.pkl"
    print(f"\n💾 Saving cache to {cache_path}...")
    with open(cache_path, "wb") as f:
        pickle.dump(cache, f)

    # Calculate cache size
    cache_size_mb = cache_path.stat().st_size / (1024 * 1024)
    print(f"  Cache size: {cache_size_mb:.2f} MB")

    print("\n" + "=" * 60)
    print("✅ Preprocessing complete!")
    print("=" * 60)
    print(f"\nFiles created:")
    print(f"  - {cache_path}")
    print(f"\nYou can now run the Streamlit app:")
    print(f"  streamlit run app.py")


def download_and_preprocess(output_dir: str = "data", sample_every_n: int = 10):
    """Download MCAP from HuggingFace and preprocess it."""
    from inspect_mcap import download_from_huggingface

    print("📥 Downloading MCAP from HuggingFace...")
    mcap_path = download_from_huggingface(output_dir)

    if mcap_path:
        preprocess_mcap(mcap_path, output_dir, sample_every_n)
    else:
        print("❌ Failed to download MCAP file")


def create_demo_cache(output_dir: str = "data"):
    """Create a demo cache file with synthetic data for testing."""
    import numpy as np

    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    print("🎮 Creating demo cache with synthetic data...")

    np.random.seed(42)
    n_frames = 100

    # Generate synthetic metrics
    metrics = {
        'sync_median_ms': 2.1,
        'sync_mean_ms': 2.3,
        'sync_max_ms': 8.5,
        'sync_std_ms': 1.2,
        'sync_histogram': np.random.exponential(2, 1000).tolist(),
        'blur_pass_pct': 94.5,
        'blur_mean': 185.3,
        'blur_min': 45.2,
        'blur_max': 412.8,
        'blur_scores': np.random.normal(200, 50, 1000).tolist(),
        'depth_coverage_avg': 96.2,
        'depth_coverage_min': 82.1,
        'depth_coverage_max': 99.8,
        'depth_coverages': np.random.normal(96, 3, 1000).tolist(),
        'num_frame_gaps': 0,
        'frame_gap_locations': [],
        'frame_gap_sizes_ms': [],
        'expected_frame_delta_ms': 33.33,
        'frame_deltas': (np.ones(1000) * 33.3 + np.random.normal(0, 0.5, 1000)).tolist(),
        'imu_continuity_pct': 99.2,
        'imu_num_gaps': 8,
        'imu_gap_locations': [100, 250, 400, 550, 700, 850, 920, 980],
        'imu_expected_rate_hz': 200,
        'imu_gaps': np.zeros(1000).tolist(),
        'total_frames': 30000,
        'total_imu_readings': 200000
    }

    # Generate placeholder frames
    frames = []
    for i in range(n_frames):
        # Create gradient images as placeholders
        rgb = np.zeros((240, 320, 3), dtype=np.uint8)
        rgb[:, :, 0] = np.linspace(50, 200, 320).astype(np.uint8)  # Red gradient
        rgb[:, :, 1] = np.linspace(100, 180, 240).reshape(-1, 1).astype(np.uint8)  # Green gradient
        rgb[:, :, 2] = 150  # Blue constant

        # Add frame number text
        cv2.putText(rgb, f"Frame {i}", (100, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(rgb, "DEMO MODE", (90, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)

        # Create depth colormap
        depth = np.zeros((240, 320, 3), dtype=np.uint8)
        depth[:, :, 0] = np.linspace(0, 255, 320).astype(np.uint8)
        depth[:, :, 2] = np.linspace(255, 0, 320).astype(np.uint8)

        frames.append({
            'index': i * 10,
            'timestamp': i * 33333333,  # ~30fps in nanoseconds
            'rgb': rgb,
            'depth_colorized': depth,
            'blur_score': np.random.normal(200, 30),
            'depth_coverage': np.random.normal(96, 2),
            'sync_delta_ms': np.random.exponential(2)
        })

    cache = {
        'metrics': metrics,
        'frames': frames,
        'summary': {
            'file_path': 'demo_data',
            'total_frames': 30000,
            'sampled_frames': n_frames,
            'sample_rate': 10,
            'total_imu_readings': 200000,
            'duration_seconds': 1000
        }
    }

    cache_path = output_dir / "metrics_cache.pkl"
    with open(cache_path, "wb") as f:
        pickle.dump(cache, f)

    print(f"✅ Demo cache created: {cache_path}")
    print(f"   Size: {cache_path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess MicroAGI MCAP data")
    parser.add_argument("--mcap-path", type=str, help="Path to MCAP file")
    parser.add_argument("--download", action="store_true", help="Download from HuggingFace")
    parser.add_argument("--demo", action="store_true", help="Create demo cache with synthetic data")
    parser.add_argument("--output-dir", type=str, default="data", help="Output directory")
    parser.add_argument("--sample-every", type=int, default=10, help="Sample every Nth frame for viewer")
    parser.add_argument("--max-frames", type=int, help="Maximum frames to process")
    parser.add_argument("--rgb-topic", type=str, help="RGB image topic name")
    parser.add_argument("--depth-topic", type=str, help="Depth image topic name")
    parser.add_argument("--imu-topic", type=str, help="IMU topic name")

    args = parser.parse_args()

    if args.demo:
        create_demo_cache(args.output_dir)
    elif args.download:
        download_and_preprocess(args.output_dir, args.sample_every)
    elif args.mcap_path:
        preprocess_mcap(
            args.mcap_path,
            args.output_dir,
            args.sample_every,
            args.max_frames,
            args.rgb_topic,
            args.depth_topic,
            args.imu_topic
        )
    else:
        print("Usage:")
        print("  python preprocess.py --demo                    # Create demo cache")
        print("  python preprocess.py --download                # Download from HuggingFace and process")
        print("  python preprocess.py --mcap-path /path/to.mcap # Process existing file")
        print("\nOptions:")
        print("  --output-dir DIR      Output directory (default: data)")
        print("  --sample-every N      Sample every Nth frame (default: 10)")
        print("  --max-frames N        Limit frames processed")
        print("  --rgb-topic NAME      Specify RGB topic")
        print("  --depth-topic NAME    Specify depth topic")
        print("  --imu-topic NAME      Specify IMU topic")
