"""
MicroAGI00 Quality Validator
A web tool to verify MicroAGI's data quality claims.
"""

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import json
import time
import statistics
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="MicroAGI00 Quality Validator",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS with SF Pro (Mac system font) and MicroAGI-style background
st.markdown("""
<style>
    /* Intermingled black and red background */
    .stApp {
        background:
            radial-gradient(ellipse at 20% 80%, rgba(139, 0, 0, 0.4) 0%, transparent 50%),
            radial-gradient(ellipse at 80% 20%, rgba(180, 0, 0, 0.3) 0%, transparent 45%),
            radial-gradient(ellipse at 40% 40%, rgba(100, 0, 0, 0.25) 0%, transparent 40%),
            radial-gradient(ellipse at 70% 70%, rgba(150, 20, 20, 0.35) 0%, transparent 50%),
            radial-gradient(ellipse at 10% 30%, rgba(120, 0, 0, 0.2) 0%, transparent 35%),
            linear-gradient(180deg, #0a0a0a 0%, #111111 50%, #0a0a0a 100%);
        background-attachment: fixed;
    }

    /* Make main content area slightly transparent to show background */
    .main .block-container {
        background: rgba(10, 10, 10, 0.85);
        border-radius: 12px;
        padding: 2rem;
    }

    /* Apply SF Pro (Mac system font) globally */
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'SF Pro Text', 'Helvetica Neue', Helvetica, Arial, sans-serif !important;
        color: #ffffff;
    }

    h1, h2, h3, h4, h5, h6 {
        font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Helvetica Neue', Helvetica, Arial, sans-serif !important;
        font-weight: 600 !important;
        color: #ffffff !important;
    }

    .stMarkdown, .stText, p, span, div {
        font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Helvetica Neue', Helvetica, Arial, sans-serif !important;
    }

    .metric-card {
        background-color: rgba(38, 39, 48, 0.8);
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
    }
    .pass-badge {
        background-color: #4CAF50;
        color: white;
        padding: 5px 15px;
        border-radius: 20px;
        font-weight: 600;
        font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Text', sans-serif !important;
    }
    .fail-badge {
        background-color: #f44336;
        color: white;
        padding: 5px 15px;
        border-radius: 20px;
        font-weight: 600;
        font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Text', sans-serif !important;
    }
    .live-metric {
        background-color: rgba(38, 39, 48, 0.8);
        padding: 15px;
        border-radius: 10px;
    }
    .live-metric-label {
        font-size: 0.9rem;
        color: #cfcfcf;
        margin-bottom: 6px;
    }
    .live-metric-value {
        font-size: 1.6rem;
        font-weight: 600;
        line-height: 1.2;
    }
    .live-metric-status {
        font-size: 0.9rem;
        margin-top: 4px;
    }
    .stMetric {
        background-color: rgba(38, 39, 48, 0.8);
        padding: 15px;
        border-radius: 10px;
    }

    /* Metric labels and values */
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {
        font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Text', sans-serif !important;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a0a0a 0%, #1a0a0a 100%);
    }

    /* YouTube-style play/pause button */
    [data-testid="stButton"] button[kind="secondary"] {
        background-color: transparent !important;
        border: none !important;
        border-radius: 50% !important;
        width: 44px !important;
        height: 44px !important;
        padding: 0 !important;
        font-size: 20px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        transition: background-color 0.2s ease !important;
    }

    [data-testid="stButton"] button[kind="secondary"]:hover {
        background-color: rgba(255, 255, 255, 0.1) !important;
    }

    [data-testid="stButton"] button[kind="secondary"]:active {
        background-color: rgba(255, 255, 255, 0.2) !important;
    }
    .time-display {
        display: flex;
        align-items: center;
        height: 100%;
        font-weight: 600;
        font-size: 0.95rem;
        color: #e6e6e6;
    }
</style>
""", unsafe_allow_html=True)


# Quality claim: > 90% of frames must have acceptable sharpness
BLUR_PASS_PCT_MIN = 90.0


def load_cached_data():
    """Load preprocessed metrics and frame samples."""
    cache_path = Path("data/metrics_cache.pkl")
    if cache_path.exists():
        import pickle
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    return None


def create_pass_fail_badge(passed: bool) -> str:
    """Create HTML badge for pass/fail status."""
    if passed:
        return '<span class="pass-badge">PASS</span>'
    return '<span class="fail-badge">FAIL</span>'


def render_live_metric(label: str, value: str, status_text: str, status_color: str) -> None:
    """Render a live metric card with a colored status label."""
    st.markdown(
        f"""
        <div class="live-metric">
            <div class="live-metric-label">{label}</div>
            <div class="live-metric-value">{value}</div>
            <div class="live-metric-status" style="color: {status_color};">{status_text}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def compute_blur_pass_pct(blur_scores, threshold: float) -> float:
    """Compute % of frames meeting blur threshold."""
    if not blur_scores:
        return 0.0
    sharp_count = sum(1 for score in blur_scores if score >= threshold)
    return (sharp_count / len(blur_scores)) * 100


def estimate_frame_gap_metrics(frame_deltas_ms, gap_threshold_multiplier: float = 1.5):
    """Estimate frame gaps using median delta as expected FPS."""
    if not frame_deltas_ms:
        return None, None, None
    try:
        expected_delta_ms = statistics.median(frame_deltas_ms)
    except statistics.StatisticsError:
        return None, None, None
    if expected_delta_ms <= 0:
        return None, None, None
    gap_threshold_ms = expected_delta_ms * gap_threshold_multiplier
    num_gaps = sum(1 for delta in frame_deltas_ms if delta > gap_threshold_ms)
    estimated_fps = 1000 / expected_delta_ms if expected_delta_ms else None
    return num_gaps, expected_delta_ms, estimated_fps


def main():
    # Header
    st.title("MicroAGI00 Quality Validator")
    st.markdown("*Can you trust our data? Verify it yourself.*")
    st.markdown("---")

    # Load data
    data = load_cached_data()

    if data is None:
        st.warning("No preprocessed data found. Please run `python preprocess.py` first to process the MCAP file.")
        st.info("""
        **Getting Started:**
        1. Download the MCAP file from [HuggingFace](https://huggingface.co/datasets/MicroAGI-Labs/MicroAGI00)
        2. Run `python preprocess.py --mcap-path /path/to/your/file.mcap`
        3. Refresh this page
        """)

        # Show demo mode option
        if st.button("Load Demo Data"):
            st.session_state['demo_mode'] = True
            st.rerun()

        if st.session_state.get('demo_mode', False):
            data = generate_demo_data()
        else:
            return

    # Initialize session state for thresholds
    if 'thresholds' not in st.session_state:
        st.session_state.thresholds = {
            'sync_tolerance_ms': 5.0,
            'blur_threshold': 100.0,
            'depth_coverage_min': 85.0,
            'max_frame_gaps': 0,
            'imu_continuity_min': 95.0
        }

    # Section 1: Frame Explorer
    st.header("Explore the Data")

    # Initialize playback state
    if 'playing' not in st.session_state:
        st.session_state.playing = False
    if 'current_frame' not in st.session_state:
        st.session_state.current_frame = 0
    if 'frame_slider' not in st.session_state:
        st.session_state.frame_slider = 0
    if 'frame_input' not in st.session_state:
        st.session_state.frame_input = 1
    if 'frame_input_last' not in st.session_state:
        st.session_state.frame_input_last = 1

    if data and 'frames' in data and len(data['frames']) > 0:
        total_frames = len(data['frames'])
        st.session_state.current_frame = max(0, min(st.session_state.current_frame, total_frames - 1))

        if not st.session_state.playing:
            if st.session_state.frame_slider != st.session_state.current_frame:
                st.session_state.current_frame = st.session_state.frame_slider
                st.session_state.frame_input = st.session_state.current_frame + 1
                st.session_state.frame_input_last = st.session_state.frame_input
            elif st.session_state.frame_input != st.session_state.frame_input_last:
                try:
                    desired_frame = int(st.session_state.frame_input) - 1
                except (TypeError, ValueError):
                    desired_frame = st.session_state.current_frame
                st.session_state.current_frame = max(0, min(desired_frame, total_frames - 1))
                st.session_state.frame_slider = st.session_state.current_frame
                st.session_state.frame_input_last = st.session_state.frame_input

        if st.session_state.playing:
            if st.session_state.current_frame < total_frames - 1:
                st.session_state.current_frame += 1
            else:
                st.session_state.playing = False
            st.session_state.frame_slider = st.session_state.current_frame
            st.session_state.frame_input = st.session_state.current_frame + 1
            st.session_state.frame_input_last = st.session_state.frame_input

        frame_idx = st.session_state.current_frame
        frame_data = data['frames'][frame_idx]

        # Calculate elapsed time
        first_ts = data['frames'][0].get('timestamp')
        current_ts = frame_data.get('timestamp')
        elapsed_s = (current_ts - first_ts) / 1e9 if first_ts is not None and current_ts is not None else frame_idx / 30.0

        # Display frames side-by-side FIRST
        col1, col2 = st.columns(2)
        original_index = frame_data.get('index', frame_idx)
        frame_label = f"Sample {frame_idx + 1} (Frame {original_index}) @ {elapsed_s:.3f}s"
        with col1:
            st.subheader("RGB Frame")
            st.image(frame_data['rgb'], caption=frame_label, use_container_width=True)
        with col2:
            st.subheader("Depth Frame")
            st.image(frame_data['depth_colorized'], caption=frame_label, use_container_width=True)

        # Video player controls UNDER the frames
        col_play, col_slider, col_time = st.columns([1, 10, 2])

        with col_play:
            # YouTube-style play/pause button
            if st.session_state.playing:
                # Pause icon (two vertical bars)
                btn = st.button("⏸", key="play_btn", help="Pause")
            else:
                # Play icon (triangle)
                btn = st.button("▶", key="play_btn", help="Play")
            if btn:
                st.session_state.playing = not st.session_state.playing

        with col_slider:
            st.slider(
                "Frame",
                0,
                total_frames - 1,
                st.session_state.frame_slider,
                key="frame_slider",
                label_visibility="collapsed"
            )

        with col_time:
            time_cols = st.columns([1, 1], gap="small")
            with time_cols[0]:
                st.number_input(
                    "Frame #",
                    min_value=1,
                    max_value=total_frames,
                    value=st.session_state.frame_input,
                    step=1,
                    key="frame_input",
                    label_visibility="collapsed"
                )
            with time_cols[1]:
                last_ts = data['frames'][-1].get('timestamp')
                total_s = (last_ts - first_ts) / 1e9 if first_ts is not None and last_ts is not None else total_frames / 30.0
                st.markdown(
                    f"<div class=\"time-display\">{elapsed_s:.1f}s / {total_s:.1f}s</div>",
                    unsafe_allow_html=True
                )

        # Auto-advance when playing
        if st.session_state.playing:
            time.sleep(1/30)  # ~30 fps
            st.rerun()
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("RGB Frame")
            st.info("RGB frames will appear here")
        with col2:
            st.subheader("Depth Frame")
            st.info("Depth frames will appear here")

    # Live stats for current frame
    if data and 'frames' in data and len(data['frames']) > 0:
        frame_data = data['frames'][frame_idx]
        stat_cols = st.columns(3)
        with stat_cols[0]:
            blur_pass = frame_data.get('blur_score', 0) > st.session_state.thresholds['blur_threshold']
            blur_val = f"{frame_data.get('blur_score', 'N/A'):.1f}" if isinstance(frame_data.get('blur_score'), (int, float)) else "N/A"
            blur_label = "✓ Sharp" if blur_pass else "✗ Blurry"
            blur_color = "#4CAF50" if blur_pass else "#ff4444"
            render_live_metric("Blur Score", blur_val, blur_label, blur_color)
        with stat_cols[1]:
            depth_pass = frame_data.get('depth_coverage', 0) > st.session_state.thresholds['depth_coverage_min']
            depth_val = f"{frame_data.get('depth_coverage', 'N/A'):.1f}%" if isinstance(frame_data.get('depth_coverage'), (int, float)) else "N/A"
            depth_label = "✓ Good" if depth_pass else "✗ Low"
            depth_color = "#4CAF50" if depth_pass else "#ff4444"
            render_live_metric("Depth Coverage", depth_val, depth_label, depth_color)
        with stat_cols[2]:
            sync_pass = frame_data.get('sync_delta_ms', 999) < st.session_state.thresholds['sync_tolerance_ms']
            sync_val = f"{frame_data.get('sync_delta_ms', 'N/A'):.2f}ms" if isinstance(frame_data.get('sync_delta_ms'), (int, float)) else "N/A"
            sync_label = "✓ Synced" if sync_pass else "✗ Lag"
            sync_color = "#4CAF50" if sync_pass else "#ff4444"
            render_live_metric("Sync Delta", sync_val, sync_label, sync_color)

    st.markdown("---")

    # Section 2: QC Thresholds
    st.header("QC Thresholds")
    st.markdown("Adjust the quality thresholds to see how they affect pass/fail results.")

    thresh_cols = st.columns(5)
    with thresh_cols[0]:
        st.session_state.thresholds['sync_tolerance_ms'] = st.number_input(
            "Sync Tolerance (ms)",
            min_value=0.1,
            max_value=50.0,
            value=st.session_state.thresholds['sync_tolerance_ms'],
            step=0.5,
            help="Maximum acceptable RGB↔Depth sync delta"
        )
    with thresh_cols[1]:
        st.session_state.thresholds['blur_threshold'] = st.number_input(
            "Blur Threshold",
            min_value=10.0,
            max_value=500.0,
            value=st.session_state.thresholds['blur_threshold'],
            step=10.0,
            help="Minimum Laplacian variance (higher = sharper)"
        )
    with thresh_cols[2]:
        st.session_state.thresholds['depth_coverage_min'] = st.number_input(
            "Depth Coverage (%)",
            min_value=0.0,
            max_value=100.0,
            value=st.session_state.thresholds['depth_coverage_min'],
            step=5.0,
            help="Minimum valid depth pixel percentage"
        )
    with thresh_cols[3]:
        st.session_state.thresholds['max_frame_gaps'] = st.number_input(
            "Max Frame Gaps",
            min_value=0,
            max_value=100,
            value=st.session_state.thresholds['max_frame_gaps'],
            step=1,
            help="Maximum acceptable number of dropped frames"
        )
    with thresh_cols[4]:
        st.session_state.thresholds['imu_continuity_min'] = st.number_input(
            "IMU Continuity (%)",
            min_value=0.0,
            max_value=100.0,
            value=st.session_state.thresholds['imu_continuity_min'],
            step=1.0,
            help="Minimum continuous IMU reading percentage"
        )

    st.markdown("---")

    # Section 3: Validation Results
    st.header("Validation Results")

    if data and 'metrics' in data:
        metrics = data['metrics']
        blur_scores = metrics.get('blur_scores', [])
        blur_pass_pct = compute_blur_pass_pct(blur_scores, st.session_state.thresholds['blur_threshold']) if blur_scores else metrics.get('blur_pass_pct', 0)

        frame_deltas = metrics.get('frame_deltas', [])
        num_gaps_est, expected_delta_ms_est, estimated_fps = estimate_frame_gap_metrics(frame_deltas)
        if num_gaps_est is None:
            num_gaps_est = metrics.get('num_frame_gaps', 0)
            expected_delta_ms_est = metrics.get('expected_frame_delta_ms')

        result_cols = st.columns(5)

        # Card 1: Sync
        with result_cols[0]:
            sync_median = metrics.get('sync_median_ms', 0)
            sync_pass = sync_median < st.session_state.thresholds['sync_tolerance_ms']
            st.markdown(f"**RGB↔Depth Sync**")
            st.markdown(create_pass_fail_badge(sync_pass), unsafe_allow_html=True)
            st.metric("Median", f"{sync_median:.2f}ms")
            if 'sync_histogram' in metrics:
                fig = px.histogram(metrics['sync_histogram'], nbins=30, title="")
                fig.update_layout(height=150, margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

        # Card 2: Blur
        with result_cols[1]:
            blur_pct = blur_pass_pct
            blur_pass = blur_pct > BLUR_PASS_PCT_MIN
            st.markdown(f"**Motion Blur**")
            st.markdown(create_pass_fail_badge(blur_pass), unsafe_allow_html=True)
            st.metric("Clean Frames", f"{blur_pct:.1f}%")
            if 'blur_scores' in metrics:
                fig = px.histogram(metrics['blur_scores'], nbins=30, title="")
                fig.update_layout(height=150, margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

        # Card 3: Depth
        with result_cols[2]:
            depth_avg = metrics.get('depth_coverage_avg', 0)
            depth_pass = depth_avg > st.session_state.thresholds['depth_coverage_min']
            st.markdown(f"**Depth Coverage**")
            st.markdown(create_pass_fail_badge(depth_pass), unsafe_allow_html=True)
            st.metric("Average", f"{depth_avg:.1f}%")
            if 'depth_coverages' in metrics:
                fig = px.histogram(metrics['depth_coverages'], nbins=30, title="")
                fig.update_layout(height=150, margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

        # Card 4: Frame Gaps
        with result_cols[3]:
            num_gaps = num_gaps_est
            gaps_pass = num_gaps <= st.session_state.thresholds['max_frame_gaps']
            st.markdown(f"**Frame Gaps**")
            st.markdown(create_pass_fail_badge(gaps_pass), unsafe_allow_html=True)
            st.metric("Detected", f"{num_gaps}")
            if 'frame_deltas' in metrics:
                fig = px.line(y=metrics['frame_deltas'], title="")
                fig.update_layout(height=150, margin=dict(l=40, r=0, t=0, b=0), showlegend=False, yaxis_tickangle=0)
                st.plotly_chart(fig, use_container_width=True)

        # Card 5: IMU
        with result_cols[4]:
            imu_cont = metrics.get('imu_continuity_pct', 0)
            imu_pass = imu_cont > st.session_state.thresholds['imu_continuity_min']
            st.markdown(f"**IMU Continuity**")
            st.markdown(create_pass_fail_badge(imu_pass), unsafe_allow_html=True)
            st.metric("Continuity", f"{imu_cont:.1f}%")
            if 'imu_gaps' in metrics:
                fig = px.scatter(x=range(len(metrics['imu_gaps'])), y=metrics['imu_gaps'], title="")
                fig.update_layout(height=150, margin=dict(l=40, r=0, t=0, b=0), showlegend=False, yaxis_tickangle=0)
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Validation results will appear here after data is loaded.")

    st.markdown("---")

    # Section 4: Export
    st.header("Export Report")

    export_cols = st.columns(2)

    can_export = data and 'metrics' in data
    if can_export:
        report_metrics = dict(data['metrics'])
        report_metrics['blur_pass_pct'] = blur_pass_pct
        report_metrics['num_frame_gaps'] = num_gaps_est
        if expected_delta_ms_est is not None:
            report_metrics['expected_frame_delta_ms'] = expected_delta_ms_est

        report = {
            'generated_at': datetime.now().isoformat(),
            'thresholds': st.session_state.thresholds,
            'metrics': report_metrics,
            'validation_results': {
                'sync_pass': data['metrics'].get('sync_median_ms', 999) < st.session_state.thresholds['sync_tolerance_ms'],
                'blur_pass': blur_pass_pct > BLUR_PASS_PCT_MIN,
                'depth_pass': data['metrics'].get('depth_coverage_avg', 0) > st.session_state.thresholds['depth_coverage_min'],
                'gaps_pass': num_gaps_est <= st.session_state.thresholds['max_frame_gaps'],
                'imu_pass': data['metrics'].get('imu_continuity_pct', 0) > st.session_state.thresholds['imu_continuity_min'],
            }
        }
        report_json = json.dumps(report, indent=2, default=str)
        html_report = generate_html_report(data, st.session_state.thresholds, metrics_override=report_metrics)
    else:
        report_json = None
        html_report = None

    with export_cols[0]:
        st.download_button(
            "Download JSON Report",
            report_json or "",
            "microagi_validation_report.json",
            "application/json",
            use_container_width=True,
            disabled=not can_export
        )

    with export_cols[1]:
        st.download_button(
            "Download HTML Report",
            html_report or "",
            "microagi_validation_report.html",
            "text/html",
            use_container_width=True,
            disabled=not can_export
        )

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #888;'>
        <p>Data source: <a href="https://huggingface.co/datasets/MicroAGI-Labs/MicroAGI00">MicroAGI-Labs/MicroAGI00</a></p>
        <p>Built with Streamlit | MicroAGI00 Quality Validator</p>
    </div>
    """, unsafe_allow_html=True)


def generate_demo_data():
    """Generate demo data for testing the UI."""
    import numpy as np

    # Generate synthetic metrics
    np.random.seed(42)
    n_frames = 100

    metrics = {
        'sync_median_ms': 2.1,
        'sync_histogram': np.random.exponential(2, 1000).tolist(),
        'blur_pass_pct': 94.5,
        'blur_scores': np.random.normal(200, 50, 1000).tolist(),
        'depth_coverage_avg': 96.2,
        'depth_coverages': np.random.normal(96, 3, 1000).tolist(),
        'num_frame_gaps': 0,
        'frame_deltas': (np.ones(1000) * 33.3 + np.random.normal(0, 0.5, 1000)).tolist(),
        'imu_continuity_pct': 99.2,
        'imu_gaps': np.zeros(100).tolist()
    }

    # Generate placeholder frames (gray images as placeholders)
    frames = []
    for i in range(n_frames):
        frames.append({
            'rgb': np.random.randint(100, 200, (240, 320, 3), dtype=np.uint8),
            'depth_colorized': np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8),
            'blur_score': np.random.normal(200, 30),
            'depth_coverage': np.random.normal(96, 2),
            'sync_delta_ms': np.random.exponential(2)
        })

    return {
        'metrics': metrics,
        'frames': frames
    }


def generate_html_report(data, thresholds, metrics_override=None):
    """Generate an HTML report from the validation data."""
    from jinja2 import Template

    template_path = Path("templates/report.html")
    template_str = template_path.read_text()

    template = Template(template_str)
    metrics = metrics_override if metrics_override is not None else data['metrics']

    return template.render(
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        sync_pass=metrics.get('sync_median_ms', 999) < thresholds['sync_tolerance_ms'],
        sync_median=f"{metrics.get('sync_median_ms', 0):.2f}",
        blur_pass=metrics.get('blur_pass_pct', 0) > BLUR_PASS_PCT_MIN,
        blur_pct=f"{metrics.get('blur_pass_pct', 0):.1f}",
        depth_pass=metrics.get('depth_coverage_avg', 0) > thresholds['depth_coverage_min'],
        depth_avg=f"{metrics.get('depth_coverage_avg', 0):.1f}",
        gaps_pass=metrics.get('num_frame_gaps', 999) <= thresholds['max_frame_gaps'],
        num_gaps=metrics.get('num_frame_gaps', 0),
        imu_pass=metrics.get('imu_continuity_pct', 0) > thresholds['imu_continuity_min'],
        imu_pct=f"{metrics.get('imu_continuity_pct', 0):.1f}",
        thresholds=thresholds
    )


if __name__ == "__main__":
    main()
