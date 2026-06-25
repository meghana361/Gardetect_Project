"""utils/evidence_capture.py — GarDetect v2"""
import cv2, os, json
import numpy as np
from datetime import datetime, timezone
from typing import Optional, List, Dict

SNAPSHOT_DIR = os.path.join(os.path.dirname(__file__), "../../../output/snapshots")

def save_snapshot(frame: np.ndarray, camera_id: str, confidence: float,
                  detection_count: int, location_name: str = "",
                  risk_score: float = 0.0, severity: str = "LOW") -> Optional[str]:
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    ts  = datetime.now(timezone.utc)
    ts_str = ts.strftime("%Y%m%d_%H%M%S_%f")
    fname  = f"{camera_id}_{ts_str}.jpg"
    fpath  = os.path.join(SNAPSHOT_DIR, fname)
    ann = frame.copy()
    h, w = ann.shape[:2]
    lines = [f"Cam:{camera_id}", f"Loc:{location_name or camera_id}",
             f"Conf:{confidence:.0%}  Det:{detection_count}",
             f"Sev:{severity}  Risk:{risk_score:.1f}",
             ts.strftime("%Y-%m-%d %H:%M:%S UTC")]
    y = h - len(lines)*22 - 8
    for line in lines:
        cv2.putText(ann, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (0,255,157), 1, cv2.LINE_AA)
        y += 22
    ok = cv2.imwrite(fpath, ann, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if ok:
        meta = {"camera_id": camera_id, "timestamp": ts.isoformat(),
                "confidence": confidence, "detection_count": detection_count,
                "location_name": location_name, "risk_score": risk_score,
                "severity": severity, "snapshot_path": fpath}
        with open(fpath.replace(".jpg","_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        return fpath
    return None

def get_all_snapshots() -> List[Dict]:
    if not os.path.exists(SNAPSHOT_DIR):
        return []
    snaps = []
    for fname in os.listdir(SNAPSHOT_DIR):
        if fname.endswith("_meta.json"):
            try:
                with open(os.path.join(SNAPSHOT_DIR, fname)) as f:
                    m = json.load(f)
                if os.path.exists(m.get("snapshot_path","")):
                    snaps.append(m)
            except: pass
    snaps.sort(key=lambda x: x.get("timestamp",""), reverse=True)
    return snaps

def cleanup_old_snapshots(max_keep: int = 100):
    snaps = get_all_snapshots()
    for s in snaps[max_keep:]:
        for f in [s.get("snapshot_path",""), s.get("snapshot_path","").replace(".jpg","_meta.json")]:
            if f and os.path.exists(f):
                os.remove(f)
