"""
MCAP File Inspector
Examines the structure of MicroAGI MCAP files to understand topics, schemas, and data formats.
"""

import argparse
from pathlib import Path
from mcap.reader import make_reader
from collections import defaultdict
import json


def inspect_mcap(mcap_path: str, sample_count: int = 5):
    """
    Inspect an MCAP file and print detailed information about its contents.

    Args:
        mcap_path: Path to the MCAP file
        sample_count: Number of sample messages to show per topic
    """
    mcap_path = Path(mcap_path)
    if not mcap_path.exists():
        print(f"Error: File not found: {mcap_path}")
        return

    print(f"\n{'='*60}")
    print(f"MCAP File Inspector")
    print(f"{'='*60}")
    print(f"File: {mcap_path}")
    print(f"Size: {mcap_path.stat().st_size / (1024*1024):.2f} MB")
    print(f"{'='*60}\n")

    with open(mcap_path, "rb") as f:
        reader = make_reader(f)
        summary = reader.get_summary()

        if summary is None:
            print("Warning: No summary found in MCAP file. Reading sequentially...")
            f.seek(0)
            reader = make_reader(f)
            inspect_without_summary(reader, sample_count)
            return

        # Print statistics
        print("📊 SUMMARY STATISTICS")
        print("-" * 40)
        if summary.statistics:
            stats = summary.statistics
            print(f"  Message count: {stats.message_count:,}")
            print(f"  Schema count: {stats.schema_count}")
            print(f"  Channel count: {stats.channel_count}")
            if stats.message_start_time and stats.message_end_time:
                duration_ns = stats.message_end_time - stats.message_start_time
                duration_s = duration_ns / 1e9
                print(f"  Time range: {duration_s:.2f} seconds")
                print(f"  Start time: {stats.message_start_time}")
                print(f"  End time: {stats.message_end_time}")
        print()

        # Print schemas
        print("📋 SCHEMAS")
        print("-" * 40)
        for schema_id, schema in summary.schemas.items():
            print(f"\n  Schema ID: {schema_id}")
            print(f"    Name: {schema.name}")
            print(f"    Encoding: {schema.encoding}")
            if schema.data:
                try:
                    schema_str = schema.data.decode('utf-8')[:500]
                    print(f"    Data preview: {schema_str}...")
                except:
                    print(f"    Data: <binary, {len(schema.data)} bytes>")
        print()

        # Print channels
        print("📡 CHANNELS (Topics)")
        print("-" * 40)
        channel_info = {}
        for channel_id, channel in summary.channels.items():
            schema = summary.schemas.get(channel.schema_id)
            schema_name = schema.name if schema else "Unknown"
            channel_info[channel_id] = {
                'topic': channel.topic,
                'schema': schema_name,
                'message_encoding': channel.message_encoding
            }
            print(f"\n  Channel ID: {channel_id}")
            print(f"    Topic: {channel.topic}")
            print(f"    Schema: {schema_name}")
            print(f"    Message Encoding: {channel.message_encoding}")
            if channel.metadata:
                print(f"    Metadata: {dict(channel.metadata)}")
        print()

        # Collect sample messages per channel
        print("📨 SAMPLE MESSAGES")
        print("-" * 40)

        f.seek(0)
        reader = make_reader(f)

        message_samples = defaultdict(list)
        message_counts = defaultdict(int)

        for schema, channel, message in reader.iter_messages():
            channel_id = channel.id
            message_counts[channel_id] += 1

            if len(message_samples[channel_id]) < sample_count:
                sample = {
                    'timestamp': message.log_time,
                    'sequence': message.sequence,
                    'data_size': len(message.data),
                }
                # Try to decode the message
                if channel.message_encoding == 'json':
                    try:
                        sample['decoded'] = json.loads(message.data)
                    except:
                        sample['decoded'] = '<decode error>'
                elif channel.message_encoding in ['ros2', 'cdr']:
                    sample['decoded'] = '<ROS2 CDR message - requires mcap-ros2-support>'
                else:
                    sample['decoded'] = f'<{channel.message_encoding} encoding>'

                message_samples[channel_id].append(sample)

        for channel_id, samples in message_samples.items():
            info = channel_info.get(channel_id, {})
            print(f"\n  Topic: {info.get('topic', 'Unknown')}")
            print(f"  Total messages: {message_counts[channel_id]:,}")
            print(f"  Sample messages:")
            for i, sample in enumerate(samples[:3]):
                print(f"    [{i+1}] Time: {sample['timestamp']}, Size: {sample['data_size']} bytes")
                if 'decoded' in sample and not isinstance(sample['decoded'], str):
                    decoded_str = str(sample['decoded'])[:200]
                    print(f"        Data: {decoded_str}...")

    print(f"\n{'='*60}")
    print("Inspection complete!")
    print(f"{'='*60}\n")


def inspect_without_summary(reader, sample_count: int):
    """Inspect MCAP file without using summary (for files without index)."""
    channels = {}
    schemas = {}
    message_samples = defaultdict(list)
    message_counts = defaultdict(int)

    for schema, channel, message in reader.iter_messages():
        if channel.id not in channels:
            channels[channel.id] = channel
        if schema and schema.id not in schemas:
            schemas[schema.id] = schema

        message_counts[channel.id] += 1
        if len(message_samples[channel.id]) < sample_count:
            message_samples[channel.id].append({
                'timestamp': message.log_time,
                'data_size': len(message.data),
            })

    print("📡 CHANNELS (Topics)")
    print("-" * 40)
    for channel_id, channel in channels.items():
        schema = schemas.get(channel.schema_id)
        print(f"\n  Topic: {channel.topic}")
        print(f"  Schema: {schema.name if schema else 'Unknown'}")
        print(f"  Message count: {message_counts[channel_id]:,}")
        print(f"  Encoding: {channel.message_encoding}")


def download_from_huggingface(output_dir: str = "data"):
    """Download MCAP file from HuggingFace."""
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
    except ImportError:
        print("Error: huggingface_hub not installed. Run: pip install huggingface-hub")
        return None

    repo_id = "MicroAGI-Labs/MicroAGI00"
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    print(f"Checking HuggingFace repo: {repo_id}")

    try:
        # List available files
        files = list_repo_files(repo_id, repo_type="dataset")
        mcap_files = [f for f in files if f.endswith('.mcap')]

        if not mcap_files:
            print("No .mcap files found in the repository.")
            print(f"Available files: {files}")
            return None

        print(f"Found MCAP files: {mcap_files}")

        # Download the first MCAP file
        mcap_file = mcap_files[0]
        print(f"Downloading: {mcap_file}")

        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=mcap_file,
            repo_type="dataset",
            local_dir=output_dir
        )

        print(f"Downloaded to: {local_path}")
        return local_path

    except Exception as e:
        print(f"Error downloading from HuggingFace: {e}")
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect MCAP files from MicroAGI dataset")
    parser.add_argument("--mcap-path", type=str, help="Path to MCAP file")
    parser.add_argument("--download", action="store_true", help="Download from HuggingFace")
    parser.add_argument("--output-dir", type=str, default="data", help="Output directory for downloads")
    parser.add_argument("--samples", type=int, default=5, help="Number of sample messages per topic")

    args = parser.parse_args()

    if args.download:
        mcap_path = download_from_huggingface(args.output_dir)
        if mcap_path:
            inspect_mcap(mcap_path, args.samples)
    elif args.mcap_path:
        inspect_mcap(args.mcap_path, args.samples)
    else:
        print("Usage:")
        print("  python inspect_mcap.py --download              # Download from HuggingFace and inspect")
        print("  python inspect_mcap.py --mcap-path /path/to.mcap  # Inspect existing file")
