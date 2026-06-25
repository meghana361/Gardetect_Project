"""
src/utils/helpers.py  — GarDetect v2
Timezone-aware helpers. Config-file cameras merged with DB cameras.
"""
import os, json
from datetime import datetime, timezone
from typing import Dict, List, Optional

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "../../../config/camera_config.json")

def load_config() -> Dict:
    p = os.path.abspath(CONFIG_PATH)
    if not os.path.exists(p):
        return {"cameras": [], "settings": {}}
    with open(p) as f:
        return json.load(f)

def get_settings() -> Dict:
    return load_config().get("settings", {})

def get_all_cameras() -> List[Dict]:
    """Merge config-file cameras with DB-registered cameras (DB takes precedence)."""
    cfg_cameras = {c["camera_id"]: c for c in load_config().get("cameras", [])}
    try:
        from src.storage.database import get_all_db_cameras
        for cam in get_all_db_cameras():
            cfg_cameras[cam["camera_id"]] = cam
    except Exception:
        pass
    return list(cfg_cameras.values())

def get_camera_info(camera_id: str) -> Optional[Dict]:
    for cam in get_all_cameras():
        if cam.get("camera_id") == camera_id:
            return cam
    return None

def ensure_output_dirs():
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../output"))
    for sub in ["snapshots", "logs"]:
        os.makedirs(os.path.join(base, sub), exist_ok=True)

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def format_timestamp(iso_str: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_str)
        return dt.strftime("%d %b %Y, %H:%M:%S")
    except Exception:
        return iso_str or "—"

def severity_color(label: str) -> str:
    return {
        "CRITICAL": "#ff1744",
        "HIGH":     "#ff6d00",
        "MEDIUM":   "#ffd600",
        "LOW":      "#00e676",
    }.get((label or "").upper(), "#90a4ae")

def severity_label(score: float) -> str:
    """
    Single source of truth for severity tiering across the ENTIRE project
    (dashboard, alerts, analytics, database). Updated boundaries per the
    municipal-grade early-warning specification:
        LOW       0–20    -> no alert
        MEDIUM   21–40    -> Early Warning Notification
        HIGH     41–60    -> Municipal Alert
        CRITICAL 61–100   -> Emergency Alert
    These replace the previous 25/55/80 boundaries. Lowering the bands
    (especially HIGH starting at 41 instead of 55) is intentional: this is
    an EARLY WARNING system, and waiting until 55+ to call something HIGH
    meant large, obviously severe garbage piles were sitting in MEDIUM
    with no escalation. Any code that reads this function's output as a
    string ("LOW"/"MEDIUM"/"HIGH"/"CRITICAL") is unaffected by the
    boundary change — only numeric score -> label mapping moved.
    """
    if score >= 61: return "CRITICAL"
    if score >= 41: return "HIGH"
    if score >= 21: return "MEDIUM"
    return "LOW"

# NOTE: compute_risk_score() was removed from this module.
#
# WHY: It computed risk from raw detection_count using a DIFFERENT
# normalisation (count/50) than SpatioTemporalTracker.compute_severity_score()
# used for severity (count/100), plus a different third term (confidence
# instead of coverage). Two independent formulas reading the same raw count
# but disagreeing on its meaning is exactly what produced contradictions like
# "26 detections -> Risk=42 but Severity=LOW and BlackSpot=TRUE".
#
# Risk and Severity are now the SAME number, computed once by
# SpatioTemporalTracker.compute_severity_score() using unique tracked
# objects + garbage coverage + persistence. get_summary() returns that
# single value under both "severity_score" and "risk_score" keys, so any
# code reading risk_score continues to work — it now simply reads a
# value that is guaranteed consistent with severity_label and
# is_black_spot, because all three are derived from the same tracker state.
#
# If you need a risk-style score in a context where no tracker is
# available, call SpatioTemporalTracker().compute_severity_score(camera_id)
# after replaying record_detection() calls — do not reintroduce a second
# formula here.
