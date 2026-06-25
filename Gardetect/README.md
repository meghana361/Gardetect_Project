# 🏙️ GarDetect v2 — Urban Waste Intelligence Command Center

> AI-Enabled Early Warning & Decision Support System for Urban Garbage Black Spots
> Meghana G K · Chandrani Chakravorty — RVCE MCA

## Quick Start

```bash
# 1. Install
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Launch dashboard
streamlit run src/visualization/dashboard.py

# 3. (Optional) CLI pipeline
python main.py --source video --path input/videos/sample.mp4 --camera CAM_001
```

## What's New in v2

| Feature | Status |
|---|---|
| Video-driven analytics — all charts from real detections | ✅ |
| Risk score per detection (count × confidence × persistence) | ✅ |
| AI hotspot prediction (linear trend extrapolation) | ✅ |
| Location / GPS per camera — no more "Unknown" | ✅ |
| Accumulation trend chart (cumulative detections) | ✅ |
| Camera ranking from real detection frequency | ✅ |
| Confidence histogram from real inference scores | ✅ |
| Risk score timeline chart | ✅ |
| Black spot history table | ✅ |
| Camera registry UI (add cameras from dashboard) | ✅ |
| Demo mode (spreads video timestamps over 24h) | ✅ |
| Timezone-aware timestamps (no utcnow deprecation) | ✅ |
| Extended DB schema (risk_score, location_name, class_name) | ✅ |
| RTSP camera registration with metadata | ✅ |

## How to Use for MCA Demo

1. Open dashboard → Detection tab
2. Fill in Camera ID, Name, Location, Lat/Lon
3. Upload your garbage video (MP4/AVI)
4. Enable **Demo Mode** (spreads timestamps over 24h for richer charts)
5. Click **"Process Video"**
6. Switch to Analytics, Smart Insights, Intel Map tabs — all populated from real data

## Project Structure

```
GarDetect/
├── main.py                          # CLI pipeline
├── requirements.txt
├── config/camera_config.json        # Camera registry
├── models/best.pt                   # YOLOv8 model (place here)
├── src/
│   ├── storage/database.py          # Extended SQLite schema
│   ├── detection/yolo_inference.py  # YOLOv8 + demo fallback
│   ├── tracking/spatio_temporal.py  # Severity + risk scoring
│   ├── alerts/alert_system.py       # Tiered alert dispatch
│   ├── analytics/analytics_engine.py # All charts + prediction
│   ├── preprocessing/video_stream.py # RTSP/video/image reader
│   └── utils/
│       ├── helpers.py               # Config, severity utils
│       ├── video_processor.py       # Full video pipeline
│       └── evidence_capture.py      # Snapshot gallery
│   └── visualization/dashboard.py  # Streamlit dashboard
└── output/
    ├── snapshots/                   # Evidence images
    └── logs/                        # Run summaries
```
