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

## Data Processing Pipeline

1. **inspect_mcap.py**: Examines MCAP file structure (topics, schemas, message formats)
2. **data_loader.py**: Extracts RGB frames, depth frames, and IMU data
3. **metrics.py**: Computes quality metrics (blur, depth, sync, gaps, IMU continuity)
4. **preprocess.py**: Runs the full pipeline and creates cached data

## Deploying to Streamlit Cloud

1. Push your repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub account
4. Select your repository and `app.py`
5. Deploy!

**Note**: For Streamlit Cloud deployment, you must pre-generate the cache file (`data/metrics_cache.pkl`) locally, as the MCAP file is too large to process on the cloud. Use the `--demo` option for testing or generate real cache from your MCAP file.

## Command Reference

### Inspect MCAP File
```bash
python inspect_mcap.py --mcap-path /path/to/file.mcap
python inspect_mcap.py --download  # Download from HuggingFace
```

### Preprocess Data
```bash
python preprocess.py --demo                      # Create demo data
python preprocess.py --download                  # Download and process
python preprocess.py --mcap-path /path/to.mcap   # Process local file
python preprocess.py --mcap-path file.mcap --sample-every 5  # More frames
```

### Test Data Loader
```bash
python data_loader.py --mcap-path /path/to/file.mcap --max-frames 10
```

## Quality Claims Validated

| # | MicroAGI Claim | Metric | Pass Criteria |
|---|----------------|--------|---------------|
| 1 | Tight RGB↔Depth sync | Median sync delta | < 5ms |
| 2 | Motion blur detection | % acceptable sharpness | > 90% |
| 3 | Depth sanity | Average depth coverage | > 85% |
| 4 | Frame drop detection | Number of dropped frames | 0 |
| 5 | IMU continuity | % continuous readings | > 95% |

## License

MIT

## Data Source

Data from [MicroAGI-Labs/MicroAGI00](https://huggingface.co/datasets/MicroAGI-Labs/MicroAGI00) on HuggingFace.
