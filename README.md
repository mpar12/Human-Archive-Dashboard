# MicroAGI00 Quality Validator

A Streamlit DOkashboard to poke around MicroAGI's data and see if their quality claims actually hold up
## Features

- **Frame Explorer**: Browse synchronized RGB and depth frames with a scrubber
- **Live Quality Stats**: See blur scores, depth coverage, and sync deltas for each frame
- **Adjustable Thresholds**: Customize QC thresholds to see how they affect pass/fail
- **Five Quality Metrics**:
  1. RGB↔Depth Sync (< 5ms median)
  2. Motion Blur Detection (> 90% acceptable)
  3. Depth Coverage (> 85% average)
  4. Frame Gaps (0 dropped frames)
  5. IMU Continuity (> 95%)
- **Export Reports**: Download JSON or HTML validation reports

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Data

**Option A: Use Demo Mode**
```bash
python preprocess.py --demo
```
This creates synthetic data to test the UI.

**Option B: Download from HuggingFace**
```bash
python preprocess.py --download
```
This downloads the MCAP file from [MicroAGI-Labs/MicroAGI00](https://huggingface.co/datasets/MicroAGI-Labs/MicroAGI00) and processes it.

**Option C: Use Your Own MCAP File**
```bash
python preprocess.py --mcap-path /path/to/your/file.mcap
```

### 3. Run the App

```bash
streamlit run app.py
```

## Project Structure

```
microagi-validator/
├── app.py                 # Main Streamlit app
├── data_loader.py         # MCAP extraction functions
├── metrics.py             # Quality metric computations
├── preprocess.py          # Preprocessing script
├── inspect_mcap.py        # MCAP file inspector
├── requirements.txt       # Python dependencies
├── .streamlit/
│   └── config.toml        # Streamlit theme config
├── templates/
│   └── report.html        # Jinja2 template for HTML export
├── data/
│   ├── metrics_cache.pkl  # Preprocessed metrics (generated)
│   └── frames/            # Sampled frames (generated)
└── README.md
```

## License

MIT

## Data Source

Data from [MicroAGI-Labs/MicroAGI00](https://huggingface.co/datasets/MicroAGI-Labs/MicroAGI00) on HuggingFace.
