"""
analytics/analytics_engine.py  — GarDetect v2
All analytics derived from real DB records.
Adds: risk scoring, hotspot prediction, frequency tracking.
"""

from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional
from collections import Counter, defaultdict
import math

from src.storage.database import (
    get_all_detections, get_all_alerts, get_all_black_spots,
    get_detections_by_camera, get_blackspot_history,
)
from src.utils.helpers import get_all_cameras, format_timestamp, severity_label


def _parse(ts: str) -> datetime:
    try:
        dt = datetime.fromisoformat(ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return datetime.min.replace(tzinfo=timezone.utc)


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ── TIME SERIES ─────────────────────────────────────────────────────────────

def get_detection_timeseries(bucket_minutes: int = 15) -> List[Dict]:
    detections = get_all_detections()
    if not detections:
        return []
    buckets: Counter = Counter()
    for det in detections:
        try:
            dt = _parse(det["timestamp"])
            floored = dt.replace(
                minute=(dt.minute // bucket_minutes) * bucket_minutes,
                second=0, microsecond=0
            )
            buckets[floored] += 1
        except Exception:
            continue
    return [
        {"time": t.strftime("%H:%M"), "count": c, "dt": t}
        for t, c in sorted(buckets.items())
    ]


# ── ZONE / CAMERA RANKING ────────────────────────────────────────────────────

def get_zone_ranking() -> List[Dict]:
    detections = get_all_detections()
    zone_counts: Counter = Counter()
    zone_cams: Dict[str, set] = {}
    for det in detections:
        loc = det.get("location_name") or det.get("zone") or det.get("camera_id", "Unknown")
        cam = det.get("camera_id", "")
        zone_counts[loc] += 1
        zone_cams.setdefault(loc, set()).add(cam)
    return [
        {"zone": z, "detection_count": c, "camera_count": len(zone_cams.get(z, set()))}
        for z, c in zone_counts.most_common()
    ]


def get_camera_ranking() -> List[Dict]:
    """Rank individual cameras by detection count."""
    detections = get_all_detections()
    cam_counts: Counter = Counter()
    cam_conf: Dict[str, list] = defaultdict(list)
    for det in detections:
        cid = det.get("camera_id", "Unknown")
        cam_counts[cid] += 1
        cam_conf[cid].append(det.get("confidence", 0.0))
    cameras_meta = {c.get("camera_id"): c for c in get_all_cameras()}
    return [
        {
            "camera_id":       cid,
            "name":            cameras_meta.get(cid, {}).get("name", cid),
            "location":        cameras_meta.get(cid, {}).get("location_name", cid),
            "detection_count": cnt,
            "avg_confidence":  round(sum(cam_conf[cid]) / len(cam_conf[cid]), 3) if cam_conf[cid] else 0.0,
        }
        for cid, cnt in cam_counts.most_common()
    ]


# ── HEATMAP ──────────────────────────────────────────────────────────────────

def get_heatmap_data() -> List[Dict]:
    detections = get_all_detections()
    loc_counts: Counter = Counter()
    for det in detections:
        lat, lon = det.get("latitude"), det.get("longitude")
        if lat is not None and lon is not None:
            loc_counts[(round(lat, 5), round(lon, 5))] += 1
    mx = max(loc_counts.values(), default=1)
    return [
        {"lat": lat, "lon": lon, "weight": c / mx, "count": c}
        for (lat, lon), c in loc_counts.items()
    ]


# ── SMART INSIGHTS ───────────────────────────────────────────────────────────

def get_smart_insights() -> Dict:
    detections  = get_all_detections()
    black_spots = get_all_black_spots()
    alerts      = get_all_alerts()

    base = {
        "most_polluted_area":   "No data yet",
        "peak_garbage_time":    "No data yet",
        "trend":                "Insufficient data",
        "black_spot_summary":   "No black spots identified",
        "total_detections":     0,
        "recent_24h":           0,
        "avg_confidence":       0.0,
        "highest_risk_camera":  "N/A",
        "fastest_growing":      "N/A",
        "predicted_blackspot":  None,
        "detection_growth_pct": 0.0,
        "weekly_comparison":    "N/A",
    }

    if not detections:
        return base

    now = _now()
    cut_24h = now - timedelta(hours=24)
    cut_48h = now - timedelta(hours=48)
    cut_7d  = now - timedelta(days=7)
    cut_14d = now - timedelta(days=14)

    recent  = [d for d in detections if _parse(d["timestamp"]) >= cut_24h]
    prev    = [d for d in detections if cut_48h <= _parse(d["timestamp"]) < cut_24h]
    week1   = [d for d in detections if _parse(d["timestamp"]) >= cut_7d]
    week2   = [d for d in detections if cut_14d <= _parse(d["timestamp"]) < cut_7d]

    # Most polluted
    loc_counts: Counter = Counter(
        d.get("location_name") or d.get("zone") or d.get("camera_id", "Unknown")
        for d in detections
    )
    most_polluted = loc_counts.most_common(1)[0][0] if loc_counts else "Unknown"

    # Peak hour
    hour_counts: Counter = Counter()
    for d in detections:
        try:
            hour_counts[_parse(d["timestamp"]).hour] += 1
        except Exception:
            pass
    peak_h = hour_counts.most_common(1)[0][0] if hour_counts else 0
    peak_time_str = f"{peak_h:02d}:00 – {(peak_h+1)%24:02d}:00"

    # Trend 24h
    rc, pc = len(recent), len(prev)
    if pc == 0:
        trend = "📈 Increasing (first observation period)"
    elif rc > pc * 1.1:
        trend = f"📈 Increasing (+{((rc/pc)-1)*100:.0f}% vs previous 24h)"
    elif rc < pc * 0.9:
        trend = f"📉 Decreasing ({((1-rc/pc)*100):.0f}% reduction)"
    else:
        trend = "➡️  Stable"

    # Growth pct
    growth = ((rc - pc) / pc * 100) if pc > 0 else 0.0

    # Weekly comparison
    w1c, w2c = len(week1), len(week2)
    if w2c > 0:
        wdiff = ((w1c - w2c) / w2c) * 100
        weekly = f"{'▲' if wdiff >= 0 else '▼'} {abs(wdiff):.0f}% vs prev week ({w1c} vs {w2c})"
    else:
        weekly = f"This week: {w1c} detections (no prior week data)"

    # Avg confidence
    confs = [d.get("confidence", 0.0) for d in detections]
    avg_conf = round(sum(confs) / len(confs), 3) if confs else 0.0

    # Highest-risk camera (shown by detected location, not raw camera ID)
    cam_counts: Counter = Counter(d.get("camera_id","") for d in detections)
    cams_meta = {c.get("camera_id"): c for c in get_all_cameras()}
    top_cam_id = cam_counts.most_common(1)[0][0] if cam_counts else "N/A"
    top_cam_meta = cams_meta.get(top_cam_id, {}) if top_cam_id != "N/A" else {}
    top_cam_name = (top_cam_meta.get("location_name") or top_cam_meta.get("name")
                    or top_cam_id) if top_cam_id != "N/A" else "N/A"

    # Fastest growing (camera with biggest recent increase)
    fastest = _fastest_growing_camera(detections)

    # Predicted black spot
    prediction = _predict_blackspot(detections)

    # Black spot summary
    bs_summary = (
        f"{len(black_spots)} active black spot(s) — highest risk: "
        f"{black_spots[0].get('location_name') or black_spots[0].get('camera_id','?')}"
        if black_spots else "No black spots identified"
    )

    return {
        "most_polluted_area":   most_polluted,
        "peak_garbage_time":    peak_time_str,
        "trend":                trend,
        "black_spot_summary":   bs_summary,
        "total_detections":     len(detections),
        "recent_24h":           rc,
        "avg_confidence":       avg_conf,
        "highest_risk_camera":  top_cam_name,
        "fastest_growing":      fastest,
        "predicted_blackspot":  prediction,
        "detection_growth_pct": round(growth, 1),
        "weekly_comparison":    weekly,
    }


def _fastest_growing_camera(detections: List[Dict]) -> str:
    """Camera whose detection rate grew most in the last 6h vs 6h before."""
    now = _now()
    cut6  = now - timedelta(hours=6)
    cut12 = now - timedelta(hours=12)
    recent_cam: Counter = Counter(
        d["camera_id"] for d in detections if _parse(d["timestamp"]) >= cut6
    )
    prev_cam: Counter = Counter(
        d["camera_id"] for d in detections
        if cut12 <= _parse(d["timestamp"]) < cut6
    )
    best, best_growth = None, -999
    cams_meta = {c.get("camera_id"): c for c in get_all_cameras()}
    for cid, rc in recent_cam.items():
        pc = prev_cam.get(cid, 0)
        growth = rc - pc
        if growth > best_growth:
            best_growth = growth
            meta = cams_meta.get(cid, {})
            best = meta.get("location_name") or meta.get("name") or cid
    return best or "N/A"


def _predict_blackspot(detections: List[Dict]) -> Optional[Dict]:
    """
    CHANGED: previously this binned raw detection ROWS per hour (one row
    per garbage object per frame it appeared in) and projected forward
    against thresh=5, where "5" meant "5 raw frame-hits" — a completely
    different quantity from the "5 unique objects" threshold the live
    tracker uses for is_black_spot(). A camera could be predicted as
    "black spot in 2 hours" by this function using a metric the actual
    system would never trigger on, producing forecasts inconsistent with
    reality.

    This now regresses on the camera's RISK SCORE trend (the same unified
    risk value the tracker computes and stores on every detection row) and
    projects forward to the point the camera's black-spot risk threshold
    (configurable, default 70 — see SpatioTemporalTracker.is_black_spot())
    would be crossed. This keeps the prediction's notion of "black spot"
    aligned with one of the live system's three black-spot triggers
    (risk threshold / coverage threshold / persistent high-risk duration);
    the latter two are not meaningfully forecastable from a simple linear
    trend on hourly risk averages.
    """
    if len(detections) < 5:
        return None

    now = _now()
    # hourly average risk_score per camera (not detection counts)
    cam_hourly_risk: Dict[str, List[List[float]]] = defaultdict(lambda: [[] for _ in range(24)])
    cut = now - timedelta(hours=24)

    for d in detections:
        dt = _parse(d["timestamp"])
        if dt >= cut:
            hrs_ago = int((now - dt).total_seconds() // 3600)
            if 0 <= hrs_ago < 24:
                cam_hourly_risk[d["camera_id"]][23 - hrs_ago].append(d.get("risk_score", 0.0) or 0.0)

    predictions = []
    # Mirrors SpatioTemporalTracker.is_black_spot()'s risk-threshold trigger
    # (black_spot_risk_threshold, default 70) rather than the CRITICAL
    # severity-label boundary — the prediction's job is to forecast when a
    # camera becomes a BLACK SPOT, and risk-threshold is one of three ways
    # that happens now (see spatio_temporal.py: risk / coverage / persistent
    # high-risk duration). Coverage- and duration-based triggers are not
    # forecastable from a simple linear trend the same way, so this
    # function predicts specifically the risk-score-crossing case.
    from src.utils.helpers import get_settings
    BLACK_SPOT_RISK_THRESHOLD = get_settings().get("black_spot_risk_threshold", 70.0)
    cams_meta = {c.get("camera_id"): c for c in get_all_cameras()}

    for cid, hourly_lists in cam_hourly_risk.items():
        hourly_avg = [(sum(v)/len(v) if v else 0.0) for v in hourly_lists]
        nonzero = [(i, v) for i, v in enumerate(hourly_avg) if v > 0]
        if len(nonzero) < 3:
            continue
        n = len(nonzero)
        xs = [x for x, _ in nonzero]
        ys = [y for _, y in nonzero]
        xm, ym = sum(xs)/n, sum(ys)/n
        denom = sum((x-xm)**2 for x in xs)
        if denom == 0:
            continue
        slope = sum((xs[i]-xm)*(ys[i]-ym) for i in range(n)) / denom

        if slope <= 0:
            continue

        bs_existing = any(bs["camera_id"] == cid for bs in get_all_black_spots())
        if bs_existing:
            continue

        current_risk = ys[-1]
        if current_risk >= BLACK_SPOT_RISK_THRESHOLD:
            continue
        needed = BLACK_SPOT_RISK_THRESHOLD - current_risk
        hours_needed = needed / slope
        hours_needed = max(1, min(hours_needed, 168))

        cam_name = cams_meta.get(cid, {}).get("name", cid)
        cam_loc  = cams_meta.get(cid, {}).get("location_name", cid)
        predictions.append({
            "camera_id":    cid,
            "name":         cam_name,
            "location":     cam_loc,
            "hours":        round(hours_needed, 1),
            "current_rate": round(slope, 2),  # risk-score points/hour, not detections/hour
            "confidence":   round(min(len(nonzero) / 24 * 100, 95), 0),
        })

    if not predictions:
        return None
    # Return soonest prediction
    return min(predictions, key=lambda x: x["hours"])


# ── ALERT DISTRIBUTION ────────────────────────────────────────────────────────

def get_alert_distribution() -> Dict[str, int]:
    alerts = get_all_alerts()
    dist = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
    for a in alerts:
        sev = a.get("severity", "LOW")
        if sev in dist:
            dist[sev] += 1
    return dist


# ── MAP MARKERS ───────────────────────────────────────────────────────────────

def get_map_markers() -> List[Dict]:
    """
    CHANGED: previously recomputed a "risk" value here from scratch using
    compute_risk_score(len(dets), avg_confidence, persistence_hours) — that
    formula has been removed (see helpers.py) because len(dets) counts raw
    detection ROWS (one per frame a garbage object was visible in), not
    unique garbage objects, and it disagreed with the severity/black-spot
    determination made by SpatioTemporalTracker during processing.

    The correct, consistent risk_score for each camera was already computed
    once by the tracker at processing time and stored on every detection
    row. This function now simply reads the MOST RECENT stored risk_score
    per camera (the tracker's running score as of the last processed frame)
    instead of recalculating a different number from raw counts.
    """
    cameras    = get_all_cameras()
    black_spots = {bs["camera_id"]: bs for bs in get_all_black_spots()}
    detections  = get_all_detections()

    cam_counts: Counter = Counter(d["camera_id"] for d in detections)
    cam_latest_risk: Dict[str, float] = {}
    for cid, dets in groupby_camera(detections).items():
        # detections are ordered by timestamp ASC (see get_all_detections),
        # so the last entry for this camera holds its most current,
        # tracker-computed risk_score.
        dets_sorted = sorted(dets, key=lambda d: d["timestamp"])
        cam_latest_risk[cid] = dets_sorted[-1].get("risk_score", 0.0) or 0.0

    markers = []
    for cam in cameras:
        cid   = cam.get("camera_id","")
        count = cam_counts.get(cid, 0)
        bs    = black_spots.get(cid)
        risk  = cam_latest_risk.get(cid, 0.0)
        loc   = cam.get("location_name") or cam.get("zone") or cam.get("name","Unknown")

        if bs or risk >= 61:
            color, status = "red",    "BLACK SPOT"
        elif risk >= 41:
            color, status = "orange", "HIGH RISK"
        elif risk >= 21 or count > 0:
            color, status = "yellow", "ACTIVITY DETECTED"
        else:
            color, status = "green",  "CLEAR"

        city    = cam.get("city","")
        state   = cam.get("state","")
        country = cam.get("country","")
        seen = set()
        addr_parts = [p for p in [loc, city, state, country] if p and not (p in seen or seen.add(p))]
        full_address = ", ".join(addr_parts) if addr_parts else "Unknown Location"

        markers.append({
            "camera_id":       cid,
            "name":            cam.get("name", cid),
            "location_name":   loc,
            "full_address":    full_address,
            "city":            city,
            "state":           state,
            "country":         country,
            "latitude":        cam.get("latitude"),
            "longitude":       cam.get("longitude"),
            "zone":            cam.get("zone", loc),
            "color":           color,
            "status":          status,
            "detection_count": count,
            "risk_score":      round(risk, 1),
            "severity_label":  bs["severity_label"] if bs else severity_label(risk),
        })
    return markers


def groupby_camera(detections: List[Dict]) -> Dict[str, List[Dict]]:
    result: Dict[str, List[Dict]] = defaultdict(list)
    for d in detections:
        result[d.get("camera_id", "")].append(d)
    return result


# NOTE: severity_from_risk() was removed from this module.
#
# WHY: It was a second, independent copy of the score -> label mapping
# (with its own hardcoded 80/55/25 boundaries) duplicating
# helpers.severity_label(). The project requirement is exactly one risk
# score and exactly one label-mapping function used everywhere. Any code
# that called severity_from_risk(risk) now calls severity_label(risk) —
# same signature, same return type, now reading the single canonical
# boundary set (0-20 LOW / 21-40 MEDIUM / 41-60 HIGH / 61-100 CRITICAL)
# defined once in helpers.py.


# ── GARBAGE ACCUMULATION TREND ────────────────────────────────────────────────

def get_accumulation_trend(camera_id: Optional[str] = None) -> List[Dict]:
    """Cumulative detection count over time — shows accumulation curve."""
    dets = get_detections_by_camera(camera_id) if camera_id else get_all_detections()
    if not dets:
        return []
    dets_sorted = sorted(dets, key=lambda d: d["timestamp"])
    result, cumulative = [], 0
    for d in dets_sorted:
        cumulative += 1
        result.append({
            "timestamp": d["timestamp"],
            "time":      _parse(d["timestamp"]).strftime("%H:%M:%S"),
            "cumulative": cumulative,
            "confidence": d.get("confidence", 0.0),
        })
    return result


# ── CONFIDENCE DISTRIBUTION ───────────────────────────────────────────────────

def get_confidence_distribution() -> List[Dict]:
    dets = get_all_detections()
    return [{"confidence": d.get("confidence", 0.0)} for d in dets]


# ── BLACKSPOT GROWTH ──────────────────────────────────────────────────────────

def get_blackspot_growth(camera_id: str) -> List[Dict]:
    history = get_blackspot_history(camera_id)
    return [
        {
            "time":             h["timestamp"],
            "detection_count":  h["detection_count"],
            "risk_score":       h["risk_score"],
            "severity_label":   h["severity_label"],
        }
        for h in history
    ]
