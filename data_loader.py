"""
Data Loader Module
Handles extraction of RGB frames, depth frames, and IMU data from MCAP files.
"""

import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import cv2
from io import BytesIO
from PIL import Image
import struct

# Try to import ROS2 support for proper message decoding
try:
    from mcap_ros2.decoder import DecoderFactory
    HAS_ROS2_SUPPORT = True
except ImportError:
    HAS_ROS2_SUPPORT = False
    print("Warning: mcap-ros2-support not available, falling back to basic decoding")


@dataclass
class RGBFrame:
    """RGB frame with metadata."""
    timestamp: int  # nanoseconds
    data: np.ndarray  # HxWx3 uint8
    sequence: int = 0


@dataclass
class DepthFrame:
    """Depth frame with metadata."""
    timestamp: int  # nanoseconds
    data: np.ndarray  # HxW uint16 or float32 (depth in mm or m)
    sequence: int = 0


@dataclass
class IMUReading:
    """IMU reading with metadata."""
    timestamp: int  # nanoseconds
    accel_x: float
    accel_y: float
    accel_z: float
    gyro_x: float
    gyro_y: float
    gyro_z: float


@dataclass
class PairedFrame:
    """RGB and Depth frames paired together."""
    rgb: RGBFrame
    depth: DepthFrame
    sync_delta_ms: float  # milliseconds between RGB and Depth timestamps


def decode_image_message(data: bytes, encoding: str = 'compressed') -> Optional[np.ndarray]:
    """
    Decode an image message from various formats.

    Args:
        data: Raw message bytes
        encoding: Expected encoding ('compressed', 'raw', 'png', 'jpeg', etc.)

    Returns:
        Decoded image as numpy array, or None if decoding fails
    """
    try:
        # Try decoding as compressed image (JPEG/PNG)
        image = Image.open(BytesIO(data))
        return np.array(image)
    except Exception:
        pass

    try:
        # Try OpenCV decode
        nparr = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
        if img is not None:
            if len(img.shape) == 3 and img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return img
    except Exception:
        pass

    return None


def decode_depth_message(data: bytes, width: int = 640, height: int = 480) -> Optional[np.ndarray]:
    """
    Decode a depth image message.

    Args:
        data: Raw message bytes
        width: Expected image width
        height: Expected image height

    Returns:
        Decoded depth image as numpy array, or None if decoding fails
    """
    # Try decoding as compressed image first
    decoded = decode_image_message(data)
    if decoded is not None:
        if len(decoded.shape) == 2:
            return decoded
        elif len(decoded.shape) == 3:
            # If RGB, try to extract single channel or convert
            return decoded[:, :, 0].astype(np.uint16)

    # Try decoding as raw 16-bit depth
    try:
        expected_size = width * height * 2  # 16-bit
        if len(data) == expected_size:
            return np.frombuffer(data, dtype=np.uint16).reshape((height, width))
    except Exception:
        pass

    # Try decoding as raw 32-bit float depth
    try:
        expected_size = width * height * 4  # 32-bit float
        if len(data) == expected_size:
            return np.frombuffer(data, dtype=np.float32).reshape((height, width))
    except Exception:
        pass

    return None


def decode_ros2_compressed_image(msg) -> Optional[np.ndarray]:
    """Decode a ROS2 CompressedImage message."""
    try:
        # Get the image data from the message
        if hasattr(msg, 'data'):
            img_data = bytes(msg.data)
            # Try to decode with OpenCV
            nparr = np.frombuffer(img_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
            if img is not None:
                if len(img.shape) == 3 and img.shape[2] == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                return img
    except Exception as e:
        pass
    return None


def decode_ros2_compressed_depth(msg) -> Optional[np.ndarray]:
    """Decode a ROS2 CompressedDepth message."""
    try:
        if hasattr(msg, 'data'):
            img_data = bytes(msg.data)

            # ROS compressedDepth format: first bytes may be a header
            # Try to find PNG signature and decode from there
            png_signature = b'\x89PNG'
            png_start = img_data.find(png_signature)

            if png_start >= 0:
                img_data = img_data[png_start:]

            # Decode the PNG
            nparr = np.frombuffer(img_data, np.uint8)
            depth = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)

            if depth is not None:
                return depth
    except Exception as e:
        pass
    return None


def extract_frames_from_mcap(
    mcap_path: str,
    rgb_topic: Optional[str] = None,
    depth_topic: Optional[str] = None,
    max_frames: Optional[int] = None,
    progress_callback: Optional[callable] = None
) -> Tuple[List[RGBFrame], List[DepthFrame]]:
    """
    Extract RGB and Depth frames from an MCAP file.

    Args:
        mcap_path: Path to the MCAP file
        rgb_topic: Topic name for RGB images (auto-detected if None)
        depth_topic: Topic name for depth images (auto-detected if None)
        max_frames: Maximum number of frames to extract (None for all)
        progress_callback: Optional callback(current, total) for progress updates

    Returns:
        Tuple of (rgb_frames, depth_frames) lists
    """
    from mcap.reader import make_reader

    rgb_frames = []
    depth_frames = []

    # Common topic name patterns
    rgb_patterns = ['rgb', 'color', 'image_raw', 'camera/image', 'image']
    depth_patterns = ['depth', 'depth_raw', 'depth/image', 'pointcloud']

    with open(mcap_path, "rb") as f:
        reader = make_reader(f)

        # Auto-detect topics if not specified
        summary = reader.get_summary()
        if summary and (rgb_topic is None or depth_topic is None):
            for channel_id, channel in summary.channels.items():
                topic_lower = channel.topic.lower()
                if rgb_topic is None:
                    for pattern in rgb_patterns:
                        if pattern in topic_lower and 'depth' not in topic_lower:
                            rgb_topic = channel.topic
                            print(f"Auto-detected RGB topic: {rgb_topic}")
                            break
                if depth_topic is None:
                    for pattern in depth_patterns:
                        if pattern in topic_lower:
                            depth_topic = channel.topic
                            print(f"Auto-detected depth topic: {depth_topic}")
                            break

        f.seek(0)

        # Use ROS2 decoder if available
        if HAS_ROS2_SUPPORT:
            decoder = DecoderFactory()
            reader = make_reader(f, decoder_factories=[decoder])
        else:
            reader = make_reader(f)

        total_messages = summary.statistics.message_count if summary and summary.statistics else 0
        current_message = 0

        for schema, channel, message, decoded_msg in reader.iter_decoded_messages():
            current_message += 1
            if progress_callback and total_messages > 0:
                progress_callback(current_message, total_messages)

            topic = channel.topic

            # Extract RGB frames
            if rgb_topic and topic == rgb_topic:
                img = decode_ros2_compressed_image(decoded_msg)
                if img is not None:
                    rgb_frames.append(RGBFrame(
                        timestamp=message.log_time,
                        data=img,
                        sequence=message.sequence
                    ))
                    if max_frames and len(rgb_frames) >= max_frames:
                        if len(depth_frames) >= max_frames:
                            break

            # Extract depth frames
            elif depth_topic and topic == depth_topic:
                depth = decode_ros2_compressed_depth(decoded_msg)
                if depth is not None:
                    depth_frames.append(DepthFrame(
                        timestamp=message.log_time,
                        data=depth,
                        sequence=message.sequence
                    ))
                    if max_frames and len(depth_frames) >= max_frames:
                        if len(rgb_frames) >= max_frames:
                            break

    return rgb_frames, depth_frames


def pair_rgb_depth(
    rgb_frames: List[RGBFrame],
    depth_frames: List[DepthFrame],
    tolerance_ms: float = 10.0
) -> Tuple[List[PairedFrame], List[RGBFrame]]:
    """
    Pair RGB frames with their nearest depth frames (bijective: each depth used at most once).

    Args:
        rgb_frames: List of RGB frames
        depth_frames: List of depth frames
        tolerance_ms: Maximum time difference in milliseconds for pairing

    Returns:
        Tuple of (paired_frames, unpaired_rgb_frames)
    """
    if not rgb_frames or not depth_frames:
        return [], list(rgb_frames)

    tolerance_ns = tolerance_ms * 1e6  # Convert to nanoseconds

    # Sort both lists by timestamp
    rgb_sorted = sorted(rgb_frames, key=lambda x: x.timestamp)
    depth_sorted = sorted(depth_frames, key=lambda x: x.timestamp)

    paired = []
    unpaired = []
    used_depth = set()  # Track indices of already-paired depth frames

    depth_search_start = 0
    for rgb in rgb_sorted:
        best_depth_idx = None
        best_delta = float('inf')

        # Search from depth_search_start forward
        for d_idx in range(depth_search_start, len(depth_sorted)):
            depth = depth_sorted[d_idx]

            # If depth is too far past RGB, stop searching
            if depth.timestamp > rgb.timestamp + tolerance_ns:
                break

            # Skip already-used depth frames
            if d_idx in used_depth:
                continue

            delta = abs(rgb.timestamp - depth.timestamp)
            if delta < best_delta:
                best_delta = delta
                best_depth_idx = d_idx

        # Also check a few frames before depth_search_start (in case of timing overlap)
        for d_idx in range(max(0, depth_search_start - 2), depth_search_start):
            if d_idx in used_depth:
                continue
            depth = depth_sorted[d_idx]
            delta = abs(rgb.timestamp - depth.timestamp)
            if delta < best_delta and delta <= tolerance_ns:
                best_delta = delta
                best_depth_idx = d_idx

        # Pair if within tolerance
        if best_depth_idx is not None and best_delta <= tolerance_ns:
            used_depth.add(best_depth_idx)
            paired.append(PairedFrame(
                rgb=rgb,
                depth=depth_sorted[best_depth_idx],
                sync_delta_ms=best_delta / 1e6
            ))
            # Advance search start past used frames
            while depth_search_start < len(depth_sorted) and depth_search_start in used_depth:
                depth_search_start += 1
        else:
            unpaired.append(rgb)

    return paired, unpaired


def extract_imu_from_mcap(
    mcap_path: str,
    imu_topic: Optional[str] = None,
    max_readings: Optional[int] = None
) -> List[IMUReading]:
    """
    Extract IMU readings from an MCAP file.

    Args:
        mcap_path: Path to the MCAP file
        imu_topic: Topic name for IMU data (auto-detected if None)
        max_readings: Maximum number of readings to extract

    Returns:
        List of IMU readings
    """
    from mcap.reader import make_reader

    readings = []
    # Prefer accel/sample or gyro/sample topics for actual IMU data
    imu_patterns = ['imu/accel/sample', 'imu/gyro/sample', 'imu', 'accelerometer', 'gyroscope', 'inertial']

    with open(mcap_path, "rb") as f:
        reader = make_reader(f)

        # Auto-detect IMU topic - prefer sample topics over info topics
        summary = reader.get_summary()
        if summary and imu_topic is None:
            for channel_id, channel in summary.channels.items():
                topic_lower = channel.topic.lower()
                # Skip info topics
                if 'info' in topic_lower:
                    continue
                for pattern in imu_patterns:
                    if pattern in topic_lower:
                        imu_topic = channel.topic
                        print(f"Auto-detected IMU topic: {imu_topic}")
                        break
                if imu_topic:
                    break

        if not imu_topic:
            print("Warning: No IMU topic found")
            return readings

        f.seek(0)

        # Use ROS2 decoder if available
        if HAS_ROS2_SUPPORT:
            decoder = DecoderFactory()
            reader = make_reader(f, decoder_factories=[decoder])

            for schema, channel, message, decoded_msg in reader.iter_decoded_messages():
                if channel.topic != imu_topic:
                    continue

                # Decode ROS2 IMU message
                imu = decode_ros2_imu_message(decoded_msg, message.log_time)
                if imu:
                    readings.append(imu)

                    if max_readings and len(readings) >= max_readings:
                        break
        else:
            reader = make_reader(f)
            for schema, channel, message in reader.iter_messages():
                if channel.topic != imu_topic:
                    continue

                # Try to decode IMU data (format depends on sensor)
                imu = decode_imu_message(message.data, channel.message_encoding)
                if imu:
                    imu.timestamp = message.log_time
                    readings.append(imu)

                    if max_readings and len(readings) >= max_readings:
                        break

    return readings


def decode_ros2_imu_message(msg, timestamp: int) -> Optional[IMUReading]:
    """Decode a ROS2 sensor_msgs/Imu message."""
    try:
        accel_x = accel_y = accel_z = 0.0
        gyro_x = gyro_y = gyro_z = 0.0

        if hasattr(msg, 'linear_acceleration'):
            accel_x = msg.linear_acceleration.x
            accel_y = msg.linear_acceleration.y
            accel_z = msg.linear_acceleration.z

        if hasattr(msg, 'angular_velocity'):
            gyro_x = msg.angular_velocity.x
            gyro_y = msg.angular_velocity.y
            gyro_z = msg.angular_velocity.z

        return IMUReading(
            timestamp=timestamp,
            accel_x=accel_x,
            accel_y=accel_y,
            accel_z=accel_z,
            gyro_x=gyro_x,
            gyro_y=gyro_y,
            gyro_z=gyro_z
        )
    except Exception:
        pass
    return None


def decode_imu_message(data: bytes, encoding: str) -> Optional[IMUReading]:
    """
    Decode an IMU message from various formats.

    Args:
        data: Raw message bytes
        encoding: Message encoding type

    Returns:
        IMUReading or None if decoding fails
    """
    # Try JSON decoding
    try:
        import json
        decoded = json.loads(data)
        return IMUReading(
            timestamp=0,
            accel_x=decoded.get('accel_x', decoded.get('linear_acceleration', {}).get('x', 0)),
            accel_y=decoded.get('accel_y', decoded.get('linear_acceleration', {}).get('y', 0)),
            accel_z=decoded.get('accel_z', decoded.get('linear_acceleration', {}).get('z', 0)),
            gyro_x=decoded.get('gyro_x', decoded.get('angular_velocity', {}).get('x', 0)),
            gyro_y=decoded.get('gyro_y', decoded.get('angular_velocity', {}).get('y', 0)),
            gyro_z=decoded.get('gyro_z', decoded.get('angular_velocity', {}).get('z', 0)),
        )
    except Exception:
        pass

    # For ROS2 CDR encoding, would need mcap-ros2-support
    # This is a placeholder for raw binary decoding
    try:
        if len(data) >= 48:  # 6 doubles
            values = struct.unpack('<6d', data[:48])
            return IMUReading(
                timestamp=0,
                accel_x=values[0],
                accel_y=values[1],
                accel_z=values[2],
                gyro_x=values[3],
                gyro_y=values[4],
                gyro_z=values[5],
            )
    except Exception:
        pass

    return None


def colorize_depth(depth: np.ndarray, min_val: float = 0, max_val: float = 10000) -> np.ndarray:
    """
    Apply colormap to depth image for visualization.

    Args:
        depth: Depth image (HxW)
        min_val: Minimum depth value
        max_val: Maximum depth value

    Returns:
        Colorized depth image (HxWx3)
    """
    # Normalize to 0-255
    depth_normalized = np.clip(depth.astype(np.float32), min_val, max_val)
    depth_normalized = ((depth_normalized - min_val) / (max_val - min_val) * 255).astype(np.uint8)

    # Apply colormap (TURBO is good for depth visualization)
    colorized = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_TURBO)

    # Convert BGR to RGB
    colorized = cv2.cvtColor(colorized, cv2.COLOR_BGR2RGB)

    return colorized


def get_mcap_summary(mcap_path: str) -> Dict[str, Any]:
    """
    Get a summary of the MCAP file contents.

    Args:
        mcap_path: Path to the MCAP file

    Returns:
        Dictionary with summary information
    """
    from mcap.reader import make_reader

    summary_info = {
        'file_path': str(mcap_path),
        'file_size_mb': Path(mcap_path).stat().st_size / (1024 * 1024),
        'channels': [],
        'total_messages': 0,
        'duration_seconds': 0,
    }

    with open(mcap_path, "rb") as f:
        reader = make_reader(f)
        summary = reader.get_summary()

        if summary:
            if summary.statistics:
                summary_info['total_messages'] = summary.statistics.message_count
                if summary.statistics.message_start_time and summary.statistics.message_end_time:
                    duration_ns = summary.statistics.message_end_time - summary.statistics.message_start_time
                    summary_info['duration_seconds'] = duration_ns / 1e9

            for channel_id, channel in summary.channels.items():
                schema = summary.schemas.get(channel.schema_id)
                summary_info['channels'].append({
                    'id': channel_id,
                    'topic': channel.topic,
                    'schema': schema.name if schema else 'Unknown',
                    'encoding': channel.message_encoding
                })

    return summary_info


if __name__ == "__main__":
    # Test the data loader
    import argparse

    parser = argparse.ArgumentParser(description="Test data loader")
    parser.add_argument("--mcap-path", type=str, required=True, help="Path to MCAP file")
    parser.add_argument("--max-frames", type=int, default=10, help="Max frames to extract")

    args = parser.parse_args()

    print("Getting MCAP summary...")
    summary = get_mcap_summary(args.mcap_path)
    print(f"File: {summary['file_path']}")
    print(f"Size: {summary['file_size_mb']:.2f} MB")
    print(f"Duration: {summary['duration_seconds']:.2f} seconds")
    print(f"Channels: {len(summary['channels'])}")
    for ch in summary['channels']:
        print(f"  - {ch['topic']} ({ch['schema']})")

    print(f"\nExtracting up to {args.max_frames} frames...")
    rgb, depth = extract_frames_from_mcap(args.mcap_path, max_frames=args.max_frames)
    print(f"Extracted {len(rgb)} RGB frames and {len(depth)} depth frames")

    if rgb and depth:
        print("\nPairing frames...")
        paired, unpaired = pair_rgb_depth(rgb, depth)
        print(f"Paired: {len(paired)}, Unpaired: {len(unpaired)}")

        if paired:
            sync_deltas = [p.sync_delta_ms for p in paired]
            print(f"Sync delta - Min: {min(sync_deltas):.2f}ms, Max: {max(sync_deltas):.2f}ms, Avg: {np.mean(sync_deltas):.2f}ms")
