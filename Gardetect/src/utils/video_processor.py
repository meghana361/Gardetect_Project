"""
src/utils/video_processor.py  — GarDetect v2
Processes uploaded video files frame-by-frame through YOLO,
stores real detections, computes severity + risk, fires alerts.
Returns progress so the dashboard can show a live progress bar.

CHANGED: previously this file called helpers.compute_risk_score() to derive
a "risk" value SEPARATELY from the tracker's severity score, using raw
per-frame detection count. That produced numbers that disagreed with the
tracker's own severity/black-spot determination. compute_risk_score() has
been removed; this file now reads risk_score directly from
tracker.get_summary(), which is the same number as severity_score by
construction. Frame width/height are now passed into record_detection()
so garbage coverage (replacing raw bbox area) is computed correctly.
"""

import cv2, os, tempfile, math
from datetime import datetime, timezone, timedelta
from typing import Generator, Dict, Optional, Callable
import numpy as np

from src.detection.yolo_inference  import run_inference, draw_detections, load_model
from src.tracking.spatio_temporal  import SpatioTemporalTracker
from src.alerts.alert_system       import AlertSystem
from src.utils.evidence_capture    import save_snapshot
from src.storage.database import (
    insert_detection, upsert_black_spot, clear_camera_data,
    get_detections_by_camera, upsert_camera, get_connection,
)

SNAPSHOT_DIR = os.path.join(os.path.dirname(__file__), "../../../output/snapshots")


def process_video(
    video_path: str,
    camera_meta: Dict,            # camera_id, name, lat, lon, location_name, zone
    conf_threshold: float = 0.45,
    bs_threshold:   int   = 5,
    frame_skip:     int   = 3,
    demo_mode:      bool  = False,  # spread timestamps across last 24h for demo
    clear_existing: bool  = True,
    progress_cb:    Optional[Callable] = None,
) -> Dict:
    """
    Process a video file and store every detection in the DB.
    Returns summary dict.
    """
    camera_id    = camera_meta["camera_id"]
    location     = camera_meta.get("location_name") or camera_meta.get("zone", camera_id)
    lat          = camera_meta.get("latitude")
    lon          = camera_meta.get("longitude")
    zone         = camera_meta.get("zone", location)

    os.makedirs(SNAPSHOT_DIR, exist_ok=True)

    # Register camera in DB
    upsert_camera({
        **camera_meta,
        "status": "active",
    })

    if clear_existing:
        clear_camera_data(camera_id)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"error": f"Cannot open video: {video_path}"}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    video_dur_s  = total_frames / fps  # seconds
    frame_w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  or 1280
    frame_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

    # bs_threshold from the UI overrides the tracker's config-file default
    # so the dashboard slider stays meaningful.
    tracker = SpatioTemporalTracker()
    tracker.black_spot_threshold = bs_threshold
    alerter = AlertSystem()

    frames_processed = 0
    total_detections = 0
    last_snap_frame  = -999
    snap_interval_frames = int(fps * 10)  # snapshot every 10s of video

    # For demo mode: spread video timestamps over last 24h
    now = datetime.now(timezone.utc)
    if demo_mode:
        start_ts = now - timedelta(hours=23)
    else:
        start_ts = now - timedelta(seconds=video_dur_s)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        if frame_idx % frame_skip != 0:
            continue

        frames_processed += 1

        # Compute synthetic timestamp for this frame
        frac = frame_idx / max(total_frames, 1)
        frame_ts = start_ts + timedelta(seconds=frac * video_dur_s * (24 if demo_mode else 1))
        ts_str = frame_ts.isoformat()

        # Inference
        detections = run_inference(frame, conf_threshold)
        if not detections:
            if progress_cb:
                progress_cb(frame_idx / total_frames, frames_processed, total_detections)
            continue

        total_detections += len(detections)
        tracker.record_detection(camera_id, detections, timestamp=frame_ts,
                                 frame_width=frame_w, frame_height=frame_h)

        # Single unified score — severity_score and risk_score are now
        # identical (see spatio_temporal.py). No separate risk formula.
        score, sev = tracker.compute_severity_score(camera_id)
        risk       = score
        det_count  = tracker.get_unique_object_count(camera_id)

        # Store each detection
        for det in detections:
            insert_detection({
                "timestamp":    ts_str,
                "camera_id":    camera_id,
                "location_name": location,
                "latitude":     lat,
                "longitude":    lon,
                "zone":         zone,
                "confidence":   det["confidence"],
                "class_name":   det.get("class_name", "garbage"),
                "severity":     sev,
                "risk_score":   risk,
                "bbox_x1":      det["x1"], "bbox_y1": det["y1"],
                "bbox_x2":      det["x2"], "bbox_y2": det["y2"],
                "area":         det["area"],
            })

        # Snapshot
        if frame_idx - last_snap_frame >= snap_interval_frames:
            avg_conf_frame = sum(d["confidence"] for d in detections) / len(detections)
            ann = draw_detections(frame, detections)
            snap_path = _save_snap(ann, camera_id, frame_ts, avg_conf_frame, det_count)
            if snap_path:
                # Update last detection's snapshot path
                conn = get_connection()
                conn.execute(
                    "UPDATE detections SET snapshot_path=? WHERE camera_id=? "
                    "AND id = (SELECT MAX(id) FROM detections WHERE camera_id=?)",
                    (snap_path, camera_id, camera_id)
                )
                conn.commit(); conn.close()
            last_snap_frame = frame_idx

        # Alerts
        alerter.evaluate_and_alert(
            camera_id       = camera_id,
            severity_label  = sev,
            severity_score  = score,
            detection_count = det_count,
            is_black_spot   = tracker.is_black_spot(camera_id),
            location_name   = location,
            latitude        = lat,
            longitude       = lon,
            risk_score      = risk,
        )

        # Black spot
        if tracker.is_black_spot(camera_id):
            summary = tracker.get_summary(camera_id)
            pers_hrs = tracker.get_persistence_seconds(camera_id) / 3600.0
            freq_hr = det_count / max(pers_hrs, 0.001)
            upsert_black_spot({
                **summary,
                "location_name":    location,
                "latitude":         lat,
                "longitude":        lon,
                "zone":             zone,
                "risk_score":       risk,
                "frequency_per_hr": round(freq_hr, 2),
            })

        if progress_cb:
            progress_cb(frame_idx / total_frames, frames_processed, total_detections)

    cap.release()

    final_summary = tracker.get_summary(camera_id)
    return {
        "camera_id":        camera_id,
        "location":         location,
        "latitude":         lat,
        "longitude":        lon,
        "frames_processed": frames_processed,
        "total_detections": total_detections,
        "unique_objects":   final_summary.get("unique_object_count", 0),
        "garbage_coverage_pct": final_summary.get("garbage_coverage_pct", 0.0),
        "severity":         final_summary.get("severity_label", "LOW"),
        "severity_score":   final_summary.get("severity_score", 0.0),
        "is_black_spot":    final_summary.get("is_black_spot", False),
    }


def _save_snap(frame: np.ndarray, camera_id: str,
               ts: datetime, conf: float, count: int) -> Optional[str]:
    try:
        os.makedirs(SNAPSHOT_DIR, exist_ok=True)
        ts_str = ts.strftime("%Y%m%d_%H%M%S_%f")
        fname  = f"{camera_id}_{ts_str}.jpg"
        fpath  = os.path.join(SNAPSHOT_DIR, fname)
        h, w   = frame.shape[:2]
        overlay = [
            f"Cam: {camera_id}",
            f"Conf: {conf:.0%}  Unique objects: {count}",
            ts.strftime("%Y-%m-%d %H:%M:%S UTC"),
        ]
        ann = frame.copy()
        y = h - len(overlay) * 22 - 8
        for line in overlay:
            cv2.putText(ann, line, (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 157), 1, cv2.LINE_AA)
            y += 22
        cv2.imwrite(fpath, ann, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return fpath
    except Exception as e:
        print(f"[Snap] {e}")
        return None
