"""
src/visualization/dashboard.py — GarDetect v2
Same UI / theme / tabs.  All analytics driven by real DB data.
New: video processing, RTSP setup, camera registry, risk scores,
     hotspot prediction, accumulation trend, per-video analytics.
"""
import os, sys, time, io, threading
import cv2, numpy as np, pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import folium
from streamlit_folium import st_folium
from datetime import datetime, timezone, timedelta
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, ROOT)

from src.storage.database import (
    initialize_database, get_all_detections, get_all_alerts,
    get_all_black_spots, get_detection_count, get_black_spot_count,
    get_all_db_cameras, upsert_camera, clear_camera_data,
    get_detections_by_camera, get_db_camera,
)
from src.utils.helpers import (
    get_all_cameras, format_timestamp, severity_color,
)
from src.utils.geocoding import get_location_from_coordinates
from src.analytics.analytics_engine import (
    get_detection_timeseries, get_zone_ranking, get_heatmap_data,
    get_smart_insights, get_alert_distribution, get_map_markers,
    get_camera_ranking, get_accumulation_trend, get_confidence_distribution,
    get_blackspot_growth, get_blackspot_history,
)
from src.utils.evidence_capture import get_all_snapshots
from src.detection.yolo_inference import run_inference, draw_detections

def dashboard_geocode(lat, lon):
    """Reverse-geocode with a Streamlit-session cache so we don't hit
    Nominatim again every time the script reruns for an unrelated widget."""
    try:
        key = f"_geo_{round(float(lat),6)}_{round(float(lon),6)}"
    except (TypeError, ValueError):
        return get_location_from_coordinates(lat, lon)
    if key not in st.session_state:
        st.session_state[key] = get_location_from_coordinates(lat, lon)
    return st.session_state[key]

st.set_page_config(page_title="GarDetect | Smart City AI",
                   page_icon="🏙️", layout="wide",
                   initial_sidebar_state="expanded")
initialize_database()

# ── CSS (identical to v1) ────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Share+Tech+Mono&family=Inter:wght@300;400;500;600&display=swap');
:root{--neon:#00ff9d;--cyan:#00e5ff;--red:#ff1744;--amber:#ffab00;--navy:#050c1a;--card:#0a1628;--card2:#0d1e35;--border:#1a3555;--muted:#4a7090;}
html,body,[class*="css"],.stApp{background-color:var(--navy)!important;color:#c8dff0;font-family:'Inter',sans-serif;}
::-webkit-scrollbar{width:6px;height:6px;}::-webkit-scrollbar-track{background:var(--navy);}::-webkit-scrollbar-thumb{background:#1a3555;border-radius:3px;}
.top-banner{background:linear-gradient(135deg,#020b14 0%,#031525 40%,#041a2e 100%);border:1px solid #1a3555;border-bottom:2px solid #00ff9d44;border-radius:12px;padding:18px 28px;display:flex;align-items:center;justify-content:space-between;margin-bottom:22px;box-shadow:0 0 30px #00ff9d08;position:relative;overflow:hidden;}
.top-banner::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;background:linear-gradient(90deg,transparent,#00ff9d,#00e5ff,transparent);animation:scan 3s linear infinite;}
@keyframes scan{0%{transform:translateX(-100%)}100%{transform:translateX(100%)}}
.banner-title{font-family:'Orbitron',monospace;font-size:1.35rem;font-weight:700;color:#00ff9d;letter-spacing:2px;margin:0;text-shadow:0 0 20px #00ff9d55;}
.banner-sub{font-family:'Share Tech Mono',monospace;font-size:.72rem;color:var(--muted);margin-top:5px;letter-spacing:1px;}
.live-dot{display:inline-block;width:8px;height:8px;background:var(--red);border-radius:50%;margin-right:7px;animation:blink 1.2s ease-in-out infinite;box-shadow:0 0 8px var(--red);}
@keyframes blink{0%,100%{opacity:1;}50%{opacity:.3;}}
.live-badge{display:inline-flex;align-items:center;background:#1a0505;border:1px solid #ff174466;border-radius:20px;padding:5px 14px;font-family:'Share Tech Mono',monospace;font-size:.72rem;color:var(--red);letter-spacing:2px;}
.online-pill{background:#001a0d;border:1px solid #00ff9d44;border-radius:20px;padding:4px 12px;font-family:'Share Tech Mono',monospace;font-size:.68rem;color:var(--neon);margin-top:6px;display:inline-block;}
.metric-card{background:linear-gradient(145deg,var(--card),var(--card2));border:1px solid var(--border);border-radius:12px;padding:20px 16px;text-align:center;transition:border-color .3s,box-shadow .3s;position:relative;overflow:hidden;}
.metric-card:hover{border-color:#00ff9d66;box-shadow:0 0 18px #00ff9d18;}
.metric-card::after{content:'';position:absolute;bottom:0;left:0;right:0;height:2px;background:linear-gradient(90deg,transparent,var(--accent,#00ff9d),transparent);}
.metric-icon{font-size:1.6rem;margin-bottom:6px;}
.metric-val{font-family:'Orbitron',monospace;font-size:2.2rem;font-weight:700;line-height:1;margin-bottom:4px;}
.metric-lbl{font-size:.68rem;color:var(--muted);letter-spacing:1.5px;text-transform:uppercase;}
.sec-hdr{font-family:'Share Tech Mono',monospace;font-size:.78rem;color:var(--neon);letter-spacing:3px;text-transform:uppercase;border-bottom:1px solid var(--border);padding-bottom:8px;margin-bottom:14px;display:flex;align-items:center;gap:8px;}
.alert-card{border-left:3px solid;padding:10px 14px;margin-bottom:7px;border-radius:0 8px 8px 0;background:var(--card);font-size:.82rem;transition:transform .2s;}
.alert-card:hover{transform:translateX(3px);}
.alert-CRITICAL{border-color:#ff1744;animation:pulse-red 2s infinite;box-shadow:0 0 12px #ff174422;}
.alert-HIGH{border-color:#ff6d00;}.alert-MEDIUM{border-color:#ffd600;}.alert-LOW{border-color:#00e676;}
@keyframes pulse-red{0%,100%{box-shadow:0 0 8px #ff174422;}50%{box-shadow:0 0 18px #ff174455;}}
.insight-card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px 16px;margin-bottom:10px;transition:border-color .3s;}
.insight-card:hover{border-color:#00ff9d55;}
.insight-tag{font-family:'Share Tech Mono',monospace;font-size:.65rem;color:var(--neon);letter-spacing:2px;margin-bottom:4px;}
.insight-val{font-size:.95rem;font-weight:500;color:#ddf0ff;}
.tl-row{display:flex;align-items:flex-start;gap:12px;margin-bottom:12px;padding-bottom:12px;border-bottom:1px solid #0d1e35;}
.tl-dot{width:10px;height:10px;border-radius:50%;margin-top:4px;flex-shrink:0;box-shadow:0 0 6px;}
.tl-meta{font-size:.75rem;color:var(--muted);margin-top:2px;}
.ev-card{background:var(--card);border:1px solid var(--border);border-radius:10px;overflow:hidden;transition:transform .2s,box-shadow .2s;cursor:pointer;}
.ev-card:hover{transform:scale(1.02);box-shadow:0 4px 20px #00ff9d22;}
.ev-badge{display:inline-block;padding:2px 8px;border-radius:10px;font-size:.62rem;font-weight:600;letter-spacing:1px;}
.cam-card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:12px 14px;margin-bottom:8px;display:flex;align-items:center;justify-content:space-between;font-size:.82rem;}
.status-pill{padding:2px 10px;border-radius:10px;font-size:.65rem;font-weight:600;}
.pill-on{background:#001a0d;border:1px solid #00ff9d44;color:var(--neon);}
.pill-off{background:#1a1a1a;border:1px solid #333;color:#555;}
.health-row{display:flex;align-items:center;justify-content:space-between;padding:8px 0;border-bottom:1px solid #0d1e35;font-size:.82rem;}
.health-bar-bg{width:100px;height:6px;background:var(--border);border-radius:3px;overflow:hidden;display:inline-block;}
.health-bar-fill{height:100%;border-radius:3px;transition:width .5s;}
[data-testid="stSidebar"]{background-color:#040b17!important;border-right:1px solid var(--border);}
.stButton>button{background:#001020;color:var(--neon);border:1px solid #00ff9d44;border-radius:8px;font-family:'Inter',sans-serif;font-size:.82rem;font-weight:500;transition:all .2s;}
.stButton>button:hover{background:#00ff9d18;border-color:var(--neon);box-shadow:0 0 12px #00ff9d33;}
.stTabs [data-baseweb="tab-list"]{background:var(--card);border-radius:10px;gap:4px;padding:4px;border:1px solid var(--border);}
.stTabs [data-baseweb="tab"]{color:var(--muted);border-radius:8px;font-size:.8rem;font-family:'Inter',sans-serif;}
.stTabs [aria-selected="true"]{background:#001a2e!important;color:var(--neon)!important;}
.footer{text-align:center;color:var(--muted);font-size:.72rem;padding:16px;border-top:1px solid var(--border);margin-top:30px;font-family:'Share Tech Mono',monospace;letter-spacing:1px;}
</style>""", unsafe_allow_html=True)

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""<div style="text-align:center;padding:10px 0 16px">
      <div style="font-family:'Orbitron',monospace;font-size:1rem;color:#00ff9d;letter-spacing:2px;text-shadow:0 0 12px #00ff9d55;">⬡ GARDETECT</div>
      <div style="font-size:.65rem;color:#4a7090;letter-spacing:1px;margin-top:3px">AI WASTE INTELLIGENCE v2.0</div>
    </div>""", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown('<div style="font-size:.72rem;color:#00ff9d;letter-spacing:2px;margin-bottom:10px">⚙ DETECTION CONTROLS</div>', unsafe_allow_html=True)
    conf_threshold = st.slider("🎯 Confidence Threshold", 0.10, 1.0, 0.65, 0.05)
    bs_threshold   = st.slider("🔴 Black Spot Threshold", 2, 20, 5, 1)
    demo_mode      = st.checkbox("🎬 Demo Mode (spread timestamps)", value=True,
                                  help="Spreads video timestamps over 24h for richer analytics")
    st.markdown("---")
    st.markdown('<div style="font-size:.72rem;color:#00ff9d;letter-spacing:2px;margin-bottom:10px">📡 INPUT SOURCE</div>', unsafe_allow_html=True)
    input_mode = st.radio("Mode", ["📷 Image Upload","🎬 Video File","📡 RTSP Stream"],
                          label_visibility="collapsed")
    st.markdown("---")
    st.markdown('<div style="font-size:.72rem;color:#00ff9d;letter-spacing:2px;margin-bottom:10px">🔄 SYSTEM</div>', unsafe_allow_html=True)
    auto_refresh = st.checkbox("⚡ Auto-refresh (15s)", value=False)
    if st.button("🔄 Refresh Dashboard", use_container_width=True):
        st.rerun()
    st.markdown("---")
    st.markdown('<div style="font-size:.72rem;color:#00ff9d;letter-spacing:2px;margin-bottom:10px">💻 SYSTEM STATUS</div>', unsafe_allow_html=True)
    try:
        import psutil
        cpu = psutil.cpu_percent(interval=0.1)
        ram = psutil.virtual_memory().percent
    except Exception:
        import random as _r; cpu=_r.randint(18,45); ram=_r.randint(40,65)

    def mini_bar(label, pct):
        c = "#00ff9d" if pct<60 else ("#ffd600" if pct<80 else "#ff1744")
        st.markdown(f"""<div class="health-row"><span>{label}</span>
          <span><div class="health-bar-bg"><div class="health-bar-fill" style="width:{pct}%;background:{c}"></div></div>
          &nbsp;<span style="font-size:.7rem;color:{c}">{pct:.0f}%</span></span></div>""", unsafe_allow_html=True)

    mini_bar("CPU", cpu); mini_bar("RAM", ram)
    db_ok = get_detection_count() >= 0
    st.markdown(f"""<div class="health-row"><span>Database</span>
      <span style="color:{'#00ff9d' if db_ok else '#ff1744'};font-size:.72rem;font-family:'Share Tech Mono',monospace">
      {'● ONLINE' if db_ok else '● ERROR'}</span></div>""", unsafe_allow_html=True)
    cameras_all = get_all_db_cameras()
    active_cams = sum(1 for c in cameras_all if c.get("active", c.get("status","active"))=="active" or c.get("active",True))
    st.markdown(f"""<div class="health-row"><span>Active Cameras</span>
      <span style="color:#00e5ff;font-size:.82rem;font-weight:600">{active_cams}/{len(cameras_all)}</span></div>""", unsafe_allow_html=True)
    st.markdown("---")
    all_alerts_e = get_all_alerts()
    if all_alerts_e:
        df_e = pd.DataFrame(all_alerts_e)
        buf = io.StringIO(); df_e.to_csv(buf, index=False)
        st.download_button("📋 Export Alerts CSV", buf.getvalue(),
                           file_name="gardetect_alerts.csv", mime="text/csv", use_container_width=True)
    all_dets_e = get_all_detections()
    if all_dets_e:
        df_de = pd.DataFrame(all_dets_e)
        buf2 = io.StringIO(); df_de.to_csv(buf2, index=False)
        st.download_button("📊 Export Detections CSV", buf2.getvalue(),
                           file_name="gardetect_detections.csv", mime="text/csv", use_container_width=True)

# ── BANNER ────────────────────────────────────────────────────────────────────
now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d  %H:%M:%S UTC")
st.markdown(f"""<div class="top-banner">
  <div>
    <div class="banner-title">🏙 URBAN WASTE INTELLIGENCE COMMAND CENTER</div>
    <div class="banner-sub">🕐 {now_str} &nbsp;|&nbsp; 🛰 GarDetect v2 — Data-Driven AI Early Warning</div>
    <div class="online-pill">● SYSTEM ONLINE &nbsp;|&nbsp; AI ENGINE ACTIVE &nbsp;|&nbsp; YOLOv8 READY</div>
  </div>
  <div style="text-align:right">
    <div class="live-badge"><span class="live-dot"></span>LIVE SYSTEM</div>
    <div style="font-size:.65rem;color:#4a7090;margin-top:8px;font-family:'Share Tech Mono',monospace">GARDETECT v2.0 &nbsp;·&nbsp; RVCE MCA</div>
  </div>
</div>""", unsafe_allow_html=True)

# ── METRICS ───────────────────────────────────────────────────────────────────
total_det  = get_detection_count()
total_bs   = get_black_spot_count()
all_alerts = get_all_alerts()
high_al    = sum(1 for a in all_alerts if a.get("severity") in ("HIGH","CRITICAL"))
med_al     = sum(1 for a in all_alerts if a.get("severity")=="MEDIUM")

c1,c2,c3,c4,c5 = st.columns(5)
for col, icon, val, color, label in [
    (c1,"📡",total_det, "#00ff9d","Total Detections"),
    (c2,"🔴",total_bs,  "#ff1744","Black Spots"),
    (c3,"🚨",high_al,   "#ff6d00","High / Critical"),
    (c4,"⚠️",med_al,    "#ffd600","Medium Alerts"),
    (c5,"🎥",active_cams,"#00e5ff","Active Cameras"),
]:
    with col:
        st.markdown(f"""<div class="metric-card">
          <div class="metric-icon">{icon}</div>
          <div class="metric-val" style="color:{color}">{val}</div>
          <div class="metric-lbl">{label}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── TABS ──────────────────────────────────────────────────────────────────────
tab_detect, tab_map, tab_analytics, tab_insights, tab_gallery, tab_cameras = st.tabs([
    "🎥 Live Detection","🗺️ Intel Map","📊 Analytics",
    "🧠 Smart Insights","🖼️ Evidence Gallery","📡 Camera Network",
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — LIVE DETECTION
# ═══════════════════════════════════════════════════════════════════════════════
with tab_detect:
    col_feed, col_alerts_panel = st.columns([1.3, 1])

    with col_feed:
        st.markdown('<div class="sec-hdr">🎥 Detection Feed</div>', unsafe_allow_html=True)

        # ── Camera metadata form ──────────────────────────────────────────────
        with st.expander("📍 Camera / Location Setup", expanded=True):
            mc1, mc2 = st.columns([3, 1])
            cam_id_input = mc1.text_input("Camera ID", value=st.session_state.get("cam_id_default","CAM_001"),
                                           help="Unique ID for this camera/feed", key="cam_id_input")
            load_saved = mc2.button("🔄 Load Saved", use_container_width=True,
                                     help="Reuse this camera's saved GPS / location if it was registered before")

            saved_cam = get_db_camera(cam_id_input) if cam_id_input else None
            has_saved_location = bool(saved_cam and saved_cam.get("latitude") is not None
                                       and saved_cam.get("longitude") is not None)

            if load_saved:
                if has_saved_location:
                    st.session_state["cam_name_input"] = saved_cam.get("name", cam_id_input)
                    st.session_state["zone_input"]     = saved_cam.get("zone","") or ""
                    st.session_state["lat_input"]       = float(saved_cam["latitude"])
                    st.session_state["lon_input"]       = float(saved_cam["longitude"])
                    st.success(f"Loaded saved location for '{cam_id_input}'.")
                    st.rerun()
                else:
                    st.warning(f"No saved location found for '{cam_id_input}' yet — enter GPS coordinates below.")
            elif has_saved_location:
                st.caption(f"ℹ️ Camera already registered at **{saved_cam.get('location_name') or 'Unknown Location'}**. "
                           "Click 'Load Saved' to reuse it, or enter new coordinates below to update it.")

            mc3, mc4 = st.columns(2)
            cam_name_input = mc3.text_input("Camera Name", value=st.session_state.get("cam_name_input","My Camera"),
                                             help="Human-readable name", key="cam_name_input")
            zone_inp = mc4.text_input("Zone", value=st.session_state.get("zone_input","Zone A"), key="zone_input")
            mc5, mc6 = st.columns(2)
            lat_inp = mc5.number_input("Latitude",  value=st.session_state.get("lat_input",12.9716),
                                        format="%.6f", key="lat_input")
            lon_inp = mc6.number_input("Longitude", value=st.session_state.get("lon_input",77.5946),
                                        format="%.6f", key="lon_input")

            with st.spinner("🌍 Detecting address from coordinates…"):
                geo = dashboard_geocode(lat_inp, lon_inp)
            loc_name = geo["location_name"]

            if loc_name == "Unknown Location":
                st.warning("📍 Could not determine an address for these coordinates "
                           "(network issue or unrecognised location). GPS will still be saved.")
            else:
                st.markdown(f"""<div style="background:var(--card);border:1px solid #00ff9d44;border-radius:10px;padding:12px 14px;margin-top:6px">
                  <div style="font-size:.65rem;color:var(--neon);letter-spacing:2px;margin-bottom:6px">📍 DETECTED ADDRESS</div>
                  <div style="font-size:.85rem;color:#ddf0ff">{geo.get('road') or geo.get('area') or loc_name}</div>
                  <div style="font-size:.78rem;color:var(--muted)">{geo.get('city','')}</div>
                  <div style="font-size:.78rem;color:var(--muted)">{geo.get('state','')}</div>
                  <div style="font-size:.78rem;color:var(--muted)">{geo.get('country','')}</div>
                </div>""", unsafe_allow_html=True)

        cam_meta = {
            "camera_id":     cam_id_input,
            "name":          cam_name_input,
            "location_name": loc_name,
            "city":          geo.get("city",""),
            "state":         geo.get("state",""),
            "country":       geo.get("country",""),
            "zone":          zone_inp,
            "latitude":      lat_inp,
            "longitude":     lon_inp,
        }
        if st.button("💾 Save Camera Metadata"):
            upsert_camera({**cam_meta, "status": "active"})
            st.success(f"Camera metadata saved! Detected location: {loc_name}")
            st.rerun()

        # ── Image mode ────────────────────────────────────────────────────────
        if "Image Upload" in input_mode:
            uploaded = st.file_uploader("Drop a CCTV frame", type=["jpg","jpeg","png"],
                                         label_visibility="collapsed")
            if uploaded:
                file_bytes = np.frombuffer(uploaded.read(), np.uint8)
                frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                with st.spinner("🔍 Running AI inference…"):
                    from src.tracking.spatio_temporal import SpatioTemporalTracker
                    from src.alerts.alert_system import AlertSystem
                    tracker   = SpatioTemporalTracker()
                    alerter   = AlertSystem()
                    detections = run_inference(frame, conf_threshold)

                if detections:
                    ann = draw_detections(frame, detections)
                    ts_now = datetime.now(timezone.utc)
                    frame_h, frame_w = frame.shape[:2]
                    # single_frame_mode=True: a single uploaded image only
                    # ever produces one record_detection() call, so the
                    # multi-frame consecutive confirmation gate (correct for
                    # video) would never confirm anything here. See
                    # spatio_temporal.py's record_detection() docstring.
                    tracker.record_detection(cam_id_input, detections, ts_now,
                                             frame_width=frame_w, frame_height=frame_h,
                                             single_frame_mode=True)
                    upsert_camera({**cam_meta, "status":"active"})
                    # Single unified score — identical to severity, no
                    # separate risk formula (see spatio_temporal.py).
                    score, sev = tracker.compute_severity_score(cam_id_input)
                    risk       = score
                    det_count  = tracker.get_unique_object_count(cam_id_input)
                    for det in detections:
                        from src.storage.database import insert_detection
                        insert_detection({
                            "timestamp": ts_now.isoformat(), "camera_id": cam_id_input,
                            "location_name": loc_name, "latitude": lat_inp,
                            "longitude": lon_inp, "zone": zone_inp,
                            "confidence": det["confidence"], "class_name": det.get("class_name","garbage"),
                            "severity": sev, "risk_score": risk,
                            "bbox_x1":det["x1"],"bbox_y1":det["y1"],
                            "bbox_x2":det["x2"],"bbox_y2":det["y2"],"area":det["area"],
                        })
                    alerter.evaluate_and_alert(cam_id_input, sev, score, det_count,
                                               tracker.is_black_spot(cam_id_input),
                                               loc_name, lat_inp, lon_inp, risk)

                    ci1, ci2 = st.columns([2,1])
                    with ci1:
                        st.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), use_container_width=True)
                    with ci2:
                        sc = {"CRITICAL":"#ff1744","HIGH":"#ff6d00","MEDIUM":"#ffd600","LOW":"#00ff9d"}.get(sev,"#00ff9d")
                        st.markdown(f"""
                        <div style="background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px;margin-bottom:8px">
                          <div style="font-size:.65rem;color:var(--muted);letter-spacing:2px">DETECTIONS</div>
                          <div style="font-size:2rem;font-family:'Orbitron',monospace;color:#00ff9d;font-weight:700">{len(detections)}</div>
                        </div>
                        <div style="background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px;margin-bottom:8px">
                          <div style="font-size:.65rem;color:var(--muted);letter-spacing:2px">SEVERITY</div>
                          <div style="font-size:1.4rem;font-family:'Orbitron',monospace;color:{sc};font-weight:700">{sev}</div>
                          <div style="font-size:.8rem;color:var(--muted)">Score: {score:.1f} | Risk: {risk:.1f}</div>
                        </div>
                        <div style="background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px">
                          <div style="font-size:.65rem;color:var(--muted);letter-spacing:2px">MAX CONF</div>
                          <div style="font-size:1.4rem;font-family:'Orbitron',monospace;color:#00e5ff;font-weight:700">
                            {max(d['confidence'] for d in detections):.0%}
                          </div>
                        </div>""", unsafe_allow_html=True)
                else:
                    st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
                    st.info("✅ No garbage detected above threshold.")
            else:
                st.markdown("""<div style="background:var(--card);border:2px dashed var(--border);border-radius:12px;padding:60px;text-align:center;color:var(--muted)">
                  <div style="font-size:2.5rem;margin-bottom:10px">📸</div>
                  <div>Upload a CCTV frame to run garbage detection</div>
                </div>""", unsafe_allow_html=True)

        # ── Video mode ────────────────────────────────────────────────────────
        elif "Video File" in input_mode:
            video_file = st.file_uploader("Upload a video file", type=["mp4","avi","mov","mkv"],
                                           label_visibility="collapsed")
            if video_file:
                # Save to temp
                import tempfile
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                    tmp.write(video_file.read()); tmp_path = tmp.name

                st.markdown(f"""<div style="background:var(--card);border:1px solid var(--border);border-radius:10px;padding:12px;margin-bottom:12px">
                  <div style="font-size:.65rem;color:var(--neon);letter-spacing:2px">VIDEO READY</div>
                  <div style="font-size:.85rem;margin-top:4px">📹 {video_file.name} &nbsp;·&nbsp;
                  Cam: {cam_id_input} &nbsp;·&nbsp; Location: {loc_name}</div>
                </div>""", unsafe_allow_html=True)

                cl1, cl2 = st.columns(2)
                clear_prev = cl1.checkbox("Clear previous data for this camera", value=True)
                fs = cl2.slider("Frame skip", 1, 10, 3)

                if st.button("▶ Process Video — Run Full Detection Pipeline", use_container_width=True):
                    prog_bar = st.progress(0, text="Initialising…")
                    stat_box = st.empty()

                    def _cb(frac, fp, td):
                        prog_bar.progress(min(frac, 1.0),
                                          text=f"Frames: {fp} | Detections: {td} | {frac*100:.0f}%")
                        stat_box.markdown(f"""<div style="font-size:.78rem;color:var(--muted)">
                          Processed frames: <b style="color:#00ff9d">{fp}</b> &nbsp;|&nbsp;
                          Total detections: <b style="color:#ffd600">{td}</b></div>""",
                                          unsafe_allow_html=True)

                    from src.utils.video_processor import process_video
                    with st.spinner("Running YOLOv8 inference across all frames…"):
                        result = process_video(
                            video_path    = tmp_path,
                            camera_meta   = {**cam_meta, "rtsp_url":""},
                            conf_threshold= conf_threshold,
                            bs_threshold  = bs_threshold,
                            frame_skip    = fs,
                            demo_mode     = demo_mode,
                            clear_existing= clear_prev,
                            progress_cb   = _cb,
                        )
                    os.unlink(tmp_path)
                    prog_bar.progress(1.0, text="Complete!")

                    if "error" in result:
                        st.error(result["error"])
                    else:
                        sev_c = {"CRITICAL":"#ff1744","HIGH":"#ff6d00","MEDIUM":"#ffd600","LOW":"#00ff9d"}.get(
                            result.get("severity","LOW"),"#00ff9d")
                        st.markdown(f"""<div style="background:#001a0d;border:1px solid #00ff9d44;border-radius:10px;padding:16px;margin-top:12px">
                          <div style="font-family:'Orbitron',monospace;color:#00ff9d;font-size:.9rem;margin-bottom:10px">✅ PIPELINE COMPLETE</div>
                          <div style="display:flex;gap:24px;flex-wrap:wrap;font-size:.85rem">
                            <span>📊 Frames: <b style="color:#00e5ff">{result['frames_processed']}</b></span>
                            <span>🗑 Raw Detections: <b style="color:#ffd600">{result['total_detections']}</b></span>
                            <span>♻ Unique Objects: <b style="color:#00ff9d">{result.get('unique_objects', 0)}</b></span>
                            <span>📐 Coverage: <b style="color:#00e5ff">{result.get('garbage_coverage_pct', 0):.1f}%</b></span>
                            <span>⚠ Severity: <b style="color:{sev_c}">{result['severity']}</b></span>
                            <span>📍 Location: <b style="color:#00ff9d">{result['location']}</b></span>
                            <span>🔴 Black Spot: <b style="color:#ff1744">{'YES' if result['is_black_spot'] else 'No'}</b></span>
                          </div>
                          <div style="font-size:.72rem;color:var(--muted);margin-top:8px">
                            Unique Objects counts distinct garbage piles confirmed across consecutive frames
                            — not raw per-frame detections — so severity reflects actual accumulation.
                          </div>
                        </div>""", unsafe_allow_html=True)
                        st.info("✅ All analytics tabs are now populated with data from this video. Switch to Analytics, Smart Insights, or Intel Map tabs.")
                        time.sleep(0.5); st.rerun()
            else:
                st.markdown("""<div style="background:var(--card);border:2px dashed var(--border);border-radius:12px;padding:60px;text-align:center;color:var(--muted)">
                  <div style="font-size:2.5rem;margin-bottom:10px">🎬</div>
                  <div>Upload a video file to run the full detection pipeline</div>
                  <div style="font-size:.75rem;margin-top:6px;color:#2a4560">Supports MP4 · AVI · MOV · MKV</div>
                </div>""", unsafe_allow_html=True)

        # ── RTSP mode ─────────────────────────────────────────────────────────
        else:
            rtsp_url = st.text_input("RTSP URL",
                                      placeholder="rtsp://admin:pass@192.168.1.101:554/stream")
            if rtsp_url:
                upsert_camera({**cam_meta, "rtsp_url": rtsp_url, "status":"active"})
                st.markdown(f"""<div style="background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px">
                  <div style="font-size:.65rem;color:var(--neon);letter-spacing:2px;margin-bottom:8px">RUN COMMAND</div>
                  <code style="color:#00ff9d;font-size:.8rem">
                    python main.py --source rtsp --path "{rtsp_url}" --camera {cam_id_input}
                  </code>
                </div>""", unsafe_allow_html=True)
                st.json({"camera_id": cam_id_input, "location": loc_name,
                         "zone": zone_inp, "lat": lat_inp, "lon": lon_inp,
                         "rtsp_url": rtsp_url, "status": "REGISTERED"})
            else:
                st.info("Enter an RTSP URL and configure the camera location above, then run `main.py` from terminal.")

    with col_alerts_panel:
        st.markdown('<div class="sec-hdr">🔔 Live Alert Feed</div>', unsafe_allow_html=True)
        recent_alerts = get_all_alerts()[:15]
        if recent_alerts:
            for alert in recent_alerts:
                sev  = alert.get("severity","LOW")
                ts   = format_timestamp(alert.get("timestamp",""))
                msg  = alert.get("message","")
                loc  = alert.get("location_name") or alert.get("zone","Unknown")
                col  = severity_color(sev)
                risk = alert.get("risk_score", 0.0)
                st.markdown(f"""<div class="alert-card alert-{sev}">
                  <div style="display:flex;justify-content:space-between;align-items:center">
                    <span style="color:{col};font-weight:600;font-size:.78rem;letter-spacing:1px">{sev}</span>
                    <span style="font-size:.65rem;color:var(--muted)">{ts}</span>
                  </div>
                  <div style="margin:3px 0;font-size:.82rem">
                    📍 {loc} &nbsp;·&nbsp; 📷 {alert.get('camera_id','')}
                    &nbsp;·&nbsp; 🎯 Risk: {risk:.1f}
                  </div>
                  <div style="font-size:.78rem;color:#8aabcc">{msg[:100]}</div>
                </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""<div style="background:var(--card);border:1px dashed var(--border);border-radius:10px;padding:30px;text-align:center;color:var(--muted);font-size:.82rem">
              🔕 No alerts yet. Process a video or image to generate events.
            </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — INTEL MAP
# ═══════════════════════════════════════════════════════════════════════════════
with tab_map:
    col_map, col_map_info = st.columns([1.6,1])
    with col_map:
        st.markdown('<div class="sec-hdr">🗺️ Live Intelligence Map</div>', unsafe_allow_html=True)
        markers = get_map_markers()
        valid_m = [m for m in markers if m.get("latitude") and m.get("longitude")]
        if valid_m:
            clat = np.mean([m["latitude"]  for m in valid_m])
            clon = np.mean([m["longitude"] for m in valid_m])
        else:
            clat, clon = 12.97, 77.59

        m = folium.Map(location=[clat,clon], zoom_start=14, tiles="CartoDB dark_matter")
        COLOR_HEX = {"red":"#ff1744","orange":"#ff6d00","yellow":"#ffd600","green":"#00e676"}

        for mk in valid_m:
            hc  = COLOR_HEX.get(mk["color"],"#90a4ae")
            rad = 18 if mk["color"]=="red" else 12
            popup_html = f"""<div style="font-family:sans-serif;min-width:220px;background:#0a1628;padding:10px;border-radius:8px;border:1px solid #1a3555">
              <div style="color:#00ff9d;font-weight:700;margin-bottom:6px">{mk['name']}</div>
              <div>📷 {mk['camera_id']}</div>
              <div>📍 {mk.get('full_address', mk['location_name'])}</div>
              <div>🌐 {mk['latitude']:.6f}, {mk['longitude']:.6f}</div>
              <div>Status: <b style="color:{hc}">{mk['status']}</b></div>
              <div>Detections: <b>{mk['detection_count']}</b></div>
              <div>Risk Score: <b style="color:{hc}">{mk['risk_score']}</b></div>
              <div>Severity: <b style="color:{hc}">{mk['severity_label']}</b></div>
            </div>"""
            folium.CircleMarker(
                location=[mk["latitude"],mk["longitude"]], radius=rad,
                color=hc, fill=True, fill_color=hc, fill_opacity=0.75,
                popup=folium.Popup(popup_html, max_width=260),
                tooltip=f"📷 {mk['name']} — {mk['status']}",
            ).add_to(m)
            if mk["color"]=="red":
                folium.CircleMarker(location=[mk["latitude"],mk["longitude"]],
                    radius=26, color=hc, fill=False, weight=1, opacity=0.35).add_to(m)

        if not valid_m:
            st.info("ℹ️ No cameras with GPS coordinates yet. Set Latitude/Longitude in the Detection tab.")
        st_folium(m, width=None, height=450)

    with col_map_info:
        st.markdown('<div class="sec-hdr">📍 Black Spot Registry</div>', unsafe_allow_html=True)
        bspots = get_all_black_spots()
        if bspots:
            for bs in bspots[:8]:
                sev = bs.get("severity_label","HIGH")
                col = severity_color(sev)
                loc = bs.get("location_name") or bs.get("camera_id","")
                st.markdown(f"""<div style="background:var(--card);border:1px solid var(--border);border-left:3px solid {col};border-radius:0 10px 10px 0;padding:12px 14px;margin-bottom:8px">
                  <div style="display:flex;justify-content:space-between">
                    <span style="font-weight:600;font-size:.85rem">{bs['camera_id']}</span>
                    <span style="color:{col};font-size:.72rem;letter-spacing:1px">{sev}</span>
                  </div>
                  <div style="font-size:.75rem;color:var(--muted);margin-top:3px">📍 {loc}</div>
                  <div style="font-size:.75rem;color:var(--muted)">
                    🔢 {bs.get('detection_count',0)} detections &nbsp; 🎯 Risk: {bs.get('risk_score',0):.1f}
                    &nbsp; 📡 {bs.get('frequency_per_hr',0):.1f}/hr
                  </div>
                </div>""", unsafe_allow_html=True)
        else:
            st.info("No black spots identified yet.")

        st.markdown('<div class="sec-hdr" style="margin-top:18px">🌡️ Zone Activity</div>', unsafe_allow_html=True)
        zone_data = get_zone_ranking()
        if zone_data:
            df_z = pd.DataFrame(zone_data[:6])
            fig_z = px.bar(df_z, x="detection_count", y="zone", orientation="h",
                           color="detection_count",
                           color_continuous_scale=["#00ff9d","#ffd600","#ff6d00","#ff1744"])
            fig_z.update_layout(plot_bgcolor="#0a1628",paper_bgcolor="#0a1628",
                font_color="#c8dff0",height=220,margin=dict(l=0,r=10,t=10,b=20),
                coloraxis_showscale=False,
                yaxis=dict(categoryorder="total ascending",gridcolor="#0d1e35"),
                xaxis=dict(gridcolor="#0d1e35"))
            st.plotly_chart(fig_z, use_container_width=True)
        else:
            st.info("No detection data yet.")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_analytics:
    st.markdown('<div class="sec-hdr">📊 Advanced Analytics Suite</div>', unsafe_allow_html=True)

    all_dets = get_all_detections()

    if not all_dets:
        st.markdown("""<div style="background:var(--card);border:2px dashed var(--border);border-radius:12px;padding:60px;text-align:center;color:var(--muted)">
          <div style="font-size:2.5rem;margin-bottom:12px">📊</div>
          <div>No detection data yet.</div>
          <div style="font-size:.78rem;margin-top:6px;color:#2a4560">Upload a video in the Detection tab and click "Process Video" to populate all analytics.</div>
        </div>""", unsafe_allow_html=True)
    else:
        col_ts, col_pie = st.columns([1.4,1])

        with col_ts:
            st.markdown("**Detection Trend (15-min buckets)**")
            ts_data = get_detection_timeseries(15)
            if ts_data:
                df_ts = pd.DataFrame(ts_data).sort_values("dt")
                fig_ts = go.Figure()
                fig_ts.add_trace(go.Scatter(x=df_ts["time"],y=df_ts["count"],
                    fill="tozeroy",line=dict(color="#00ff9d",width=2),
                    fillcolor="rgba(0,255,157,0.08)",mode="lines+markers",
                    marker=dict(color="#00ff9d",size=5)))
                fig_ts.update_layout(plot_bgcolor="#0a1628",paper_bgcolor="#0a1628",
                    font_color="#c8dff0",height=260,
                    margin=dict(l=20,r=10,t=10,b=30),
                    xaxis=dict(gridcolor="#0d1e35",title="Time"),
                    yaxis=dict(gridcolor="#0d1e35",title="Count"))
                st.plotly_chart(fig_ts, use_container_width=True)

        with col_pie:
            st.markdown("**Alert Severity Distribution**")
            dist = get_alert_distribution()
            if sum(dist.values()) > 0:
                fig_pie = px.pie(names=list(dist.keys()),values=list(dist.values()),
                    color=list(dist.keys()),hole=0.55,
                    color_discrete_map={"CRITICAL":"#ff1744","HIGH":"#ff6d00",
                                        "MEDIUM":"#ffd600","LOW":"#00e676"})
                fig_pie.update_traces(textfont_color="#c8dff0",
                    marker=dict(line=dict(color="#050c1a",width=2)))
                fig_pie.update_layout(plot_bgcolor="#0a1628",paper_bgcolor="#0a1628",
                    font_color="#c8dff0",height=260,
                    margin=dict(l=10,r=10,t=10,b=10),legend=dict(bgcolor="#0a1628"))
                st.plotly_chart(fig_pie, use_container_width=True)
            else:
                st.info("No alert data yet.")

        st.markdown("<br>", unsafe_allow_html=True)

        # Accumulation trend + camera ranking
        col_acc, col_rank = st.columns(2)

        with col_acc:
            st.markdown("**Garbage Accumulation Trend (Cumulative)**")
            acc = get_accumulation_trend()
            if acc:
                df_acc = pd.DataFrame(acc)
                fig_acc = go.Figure()
                fig_acc.add_trace(go.Scatter(x=df_acc["time"],y=df_acc["cumulative"],
                    fill="tozeroy",line=dict(color="#ff6d00",width=2),
                    fillcolor="rgba(255,109,0,0.08)",mode="lines",name="Cumulative"))
                fig_acc.update_layout(plot_bgcolor="#0a1628",paper_bgcolor="#0a1628",
                    font_color="#c8dff0",height=260,
                    margin=dict(l=20,r=10,t=10,b=30),
                    xaxis=dict(gridcolor="#0d1e35",title="Time"),
                    yaxis=dict(gridcolor="#0d1e35",title="Cumulative Detections"))
                st.plotly_chart(fig_acc, use_container_width=True)

        with col_rank:
            st.markdown("**Camera Detection Ranking**")
            ranking = get_camera_ranking()
            if ranking:
                df_rank = pd.DataFrame(ranking)
                fig_rank = px.bar(df_rank,x="detection_count",y="name",orientation="h",
                    color="detection_count",
                    color_continuous_scale=["#001a0d","#00ff9d","#ffd600","#ff1744"])
                fig_rank.update_layout(plot_bgcolor="#0a1628",paper_bgcolor="#0a1628",
                    font_color="#c8dff0",height=260,
                    margin=dict(l=10,r=10,t=10,b=20),coloraxis_showscale=False,
                    xaxis=dict(gridcolor="#0d1e35"),yaxis=dict(gridcolor="#0d1e35"))
                st.plotly_chart(fig_rank, use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)
        col_hm, col_conf = st.columns(2)

        with col_hm:
            st.markdown("**Hourly Activity Heatmap**")
            df_h = pd.DataFrame(all_dets)
            try:
                df_h["hour"] = pd.to_datetime(df_h["timestamp"],utc=True).dt.hour
                df_h["day"]  = pd.to_datetime(df_h["timestamp"],utc=True).dt.day_name()
                pivot = df_h.groupby(["day","hour"]).size().reset_index(name="count")
                day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
                pivot["day"] = pd.Categorical(pivot["day"],categories=day_order,ordered=True)
                pivot = pivot.sort_values("day")
                fig_hm = px.density_heatmap(pivot,x="hour",y="day",z="count",
                    color_continuous_scale=["#050c1a","#003322","#00ff9d"])
                fig_hm.update_layout(plot_bgcolor="#0a1628",paper_bgcolor="#0a1628",
                    font_color="#c8dff0",height=280,margin=dict(l=10,r=10,t=10,b=20))
                st.plotly_chart(fig_hm, use_container_width=True)
            except Exception as e:
                st.info(f"Heatmap needs more temporal data. ({e})")

        with col_conf:
            st.markdown("**Detection Confidence Distribution**")
            conf_data = get_confidence_distribution()
            if conf_data:
                df_conf = pd.DataFrame(conf_data)
                fig_conf = px.histogram(df_conf,x="confidence",nbins=20,
                    color_discrete_sequence=["#00e5ff"])
                fig_conf.update_layout(plot_bgcolor="#0a1628",paper_bgcolor="#0a1628",
                    font_color="#c8dff0",height=280,
                    margin=dict(l=10,r=10,t=10,b=20),
                    xaxis=dict(gridcolor="#0d1e35",title="Confidence Score"),
                    yaxis=dict(gridcolor="#0d1e35",title="Count"),bargap=0.05)
                fig_conf.update_traces(marker_line_color="#050c1a",marker_line_width=1)
                st.plotly_chart(fig_conf, use_container_width=True)

        # Risk score over time
        st.markdown("**Risk Score Timeline**")
        df_risk = pd.DataFrame(all_dets)
        if "risk_score" in df_risk.columns:
            df_risk["time"] = pd.to_datetime(df_risk["timestamp"],utc=True)
            df_risk = df_risk.sort_values("time")
            fig_risk = go.Figure()
            for cid in df_risk["camera_id"].unique():
                sub = df_risk[df_risk["camera_id"]==cid]
                fig_risk.add_trace(go.Scatter(x=sub["time"],y=sub["risk_score"],
                    mode="lines",name=cid,line=dict(width=2)))
            fig_risk.add_hline(y=25,line_dash="dot",line_color="#ffd600",annotation_text="MEDIUM")
            fig_risk.add_hline(y=55,line_dash="dot",line_color="#ff6d00",annotation_text="HIGH")
            fig_risk.add_hline(y=80,line_dash="dot",line_color="#ff1744",annotation_text="CRITICAL")
            fig_risk.update_layout(plot_bgcolor="#0a1628",paper_bgcolor="#0a1628",
                font_color="#c8dff0",height=250,
                margin=dict(l=20,r=10,t=10,b=30),legend=dict(bgcolor="#0a1628"),
                xaxis=dict(gridcolor="#0d1e35"),yaxis=dict(gridcolor="#0d1e35",title="Risk Score"))
            st.plotly_chart(fig_risk, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — SMART INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_insights:
    col_ins, col_tl = st.columns([1,1])

    with col_ins:
        st.markdown('<div class="sec-hdr">🧠 AI Smart Insights Engine</div>', unsafe_allow_html=True)
        insights = get_smart_insights()

        def insight_card(icon, tag, value, color="#00ff9d"):
            st.markdown(f"""<div class="insight-card">
              <div class="insight-tag">{icon} {tag}</div>
              <div class="insight-val" style="color:{color}">{value}</div>
            </div>""", unsafe_allow_html=True)

        insight_card("📍","MOST POLLUTED AREA",       insights["most_polluted_area"],"#ff6d00")
        insight_card("🕐","PEAK GARBAGE TIME",         insights["peak_garbage_time"], "#ffd600")
        insight_card("📉","DETECTION TREND",           insights["trend"],             "#00e5ff")
        insight_card("🔴","BLACK SPOT SUMMARY",        insights["black_spot_summary"],"#ff1744")
        insight_card("📊","TOTAL DETECTIONS",          str(insights["total_detections"]))
        insight_card("📅","LAST 24H",                  str(insights["recent_24h"]),   "#00ff9d")
        insight_card("🎯","AVG CONFIDENCE",            f"{insights['avg_confidence']:.1%}","#00e5ff")
        insight_card("📈","DETECTION GROWTH (24H)",    f"{insights['detection_growth_pct']:+.1f}%",
                     "#ff6d00" if insights["detection_growth_pct"]>10 else "#00ff9d")
        insight_card("📆","WEEKLY COMPARISON",         insights["weekly_comparison"],  "#ffd600")
        insight_card("🏆","HIGHEST RISK AREA",        insights["highest_risk_camera"],"#ff6d00")
        insight_card("⚡","FASTEST GROWING HOTSPOT",   insights["fastest_growing"],    "#ff1744")

        # Prediction card
        pred = insights.get("predicted_blackspot")
        if pred:
            st.markdown(f"""<div style="background:#1a0505;border:1px solid #ff174466;border-radius:10px;
              padding:16px;margin-top:8px;animation:pulse-red 2.5s infinite">
              <div style="font-family:'Share Tech Mono',monospace;font-size:.65rem;color:#ff1744;
                letter-spacing:2px;margin-bottom:6px">⚠ AI EARLY WARNING — PREDICTED BLACK SPOT</div>
              <div style="font-size:.92rem;font-weight:600;color:#ffd600">
                {pred['name']} ({pred['location']})
              </div>
              <div style="font-size:.82rem;color:#ffab80;margin-top:4px">
                Estimated black spot in <b>{pred['hours']:.1f} hours</b>
                — risk rising at <b>{pred['current_rate']:.1f} pts/hr</b>.
              </div>
              <div style="font-size:.75rem;color:#8a4040;margin-top:4px">
                Prediction confidence: {pred['confidence']:.0f}%
              </div>
            </div>""", unsafe_allow_html=True)
        elif insights["total_detections"] > 0:
            st.markdown("""<div style="background:var(--card);border:1px solid #00ff9d44;border-radius:10px;padding:14px;margin-top:8px">
              <div style="font-size:.65rem;color:var(--neon);letter-spacing:2px;margin-bottom:4px">🟢 EARLY WARNING STATUS</div>
              <div style="font-size:.88rem;color:#c8dff0">No black spots predicted in the near term based on current detection trends.</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.info("Process a video to generate AI predictions.")

    with col_tl:
        st.markdown('<div class="sec-hdr">📋 Activity Timeline</div>', unsafe_allow_html=True)
        tl_events = get_all_alerts()[:20]
        if tl_events:
            for evt in tl_events:
                sev  = evt.get("severity","LOW")
                col  = severity_color(sev)
                ts   = format_timestamp(evt.get("timestamp",""))
                loc  = evt.get("location_name") or evt.get("zone","Unknown")
                risk = evt.get("risk_score",0.0)
                st.markdown(f"""<div class="tl-row">
                  <div class="tl-dot" style="background:{col};box-shadow:0 0 6px {col}88"></div>
                  <div>
                    <div>
                      <span style="color:{col};font-weight:600;font-size:.82rem">{sev}</span>
                      &nbsp;·&nbsp;
                      <span style="font-size:.82rem">{evt.get('camera_id','')} — {loc}</span>
                    </div>
                    <div class="tl-meta">{ts} &nbsp;·&nbsp; Risk: {risk:.1f}</div>
                    <div style="font-size:.78rem;color:#8aabcc;margin-top:2px">
                      {evt.get('message','')[:90]}
                    </div>
                  </div>
                </div>""", unsafe_allow_html=True)
        else:
            tl_dets = get_all_detections()[:15]
            if tl_dets:
                for d in tl_dets:
                    ts  = format_timestamp(d.get("timestamp",""))
                    sev = d.get("severity","LOW")
                    col = severity_color(sev)
                    loc = d.get("location_name") or d.get("zone","Unknown")
                    st.markdown(f"""<div class="tl-row">
                      <div class="tl-dot" style="background:{col};box-shadow:0 0 6px {col}88"></div>
                      <div>
                        <div><span style="color:{col};font-weight:600;font-size:.82rem">DETECTION</span>
                             &nbsp;·&nbsp;<span style="font-size:.82rem">{d.get('camera_id','')} — {loc}</span></div>
                        <div class="tl-meta">{ts}</div>
                        <div style="font-size:.78rem;color:#8aabcc">Conf: {d.get('confidence',0):.0%}  Risk: {d.get('risk_score',0):.1f}</div>
                      </div>
                    </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""<div style="background:var(--card);border:1px dashed var(--border);border-radius:10px;padding:30px;text-align:center;color:var(--muted);font-size:.82rem">
                  📋 Timeline empty. Process a video to generate events.
                </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — EVIDENCE GALLERY
# ═══════════════════════════════════════════════════════════════════════════════
with tab_gallery:
    st.markdown('<div class="sec-hdr">🖼️ Evidence Gallery</div>', unsafe_allow_html=True)
    cf1,cf2 = st.columns(2)
    sev_filter = cf1.selectbox("Severity Filter",["All","CRITICAL","HIGH","MEDIUM","LOW"])
    cam_filter = cf2.selectbox("Camera Filter",["All"]+list({c.get("camera_id","") for c in get_all_cameras()}))

    snapshots = get_all_snapshots()
    if sev_filter != "All":
        thresh = {"CRITICAL":.8,"HIGH":.6,"MEDIUM":.4,"LOW":0}.get(sev_filter,0)
        snapshots = [s for s in snapshots if s.get("confidence",0) >= thresh]
    if cam_filter != "All":
        snapshots = [s for s in snapshots if s.get("camera_id")==cam_filter]

    if snapshots:
        cols = st.columns(3)
        for i, snap in enumerate(snapshots[:12]):
            path = snap.get("snapshot_path","")
            if os.path.exists(path):
                with cols[i%3]:
                    img = Image.open(path)
                    conf = snap.get("confidence",0)
                    cam_id = snap.get("camera_id","")
                    ts   = format_timestamp(snap.get("timestamp",""))
                    loc  = snap.get("location_name","")
                    risk = snap.get("risk_score",0.0)
                    sev  = snap.get("severity","LOW")
                    sc   = severity_color(sev)
                    st.image(img, use_container_width=True)
                    st.markdown(f"""<div style="background:var(--card);border:1px solid var(--border);border-radius:0 0 10px 10px;padding:8px 10px;margin-top:-6px;margin-bottom:14px">
                      <div style="display:flex;justify-content:space-between;align-items:center">
                        <span style="font-size:.75rem;font-weight:600">📷 {cam_id}</span>
                        <span class="ev-badge" style="background:{sc}22;color:{sc};border:1px solid {sc}44">{sev}</span>
                      </div>
                      <div style="font-size:.7rem;color:var(--muted);margin-top:2px">📍 {loc or cam_id}</div>
                      <div style="font-size:.7rem;color:var(--muted)">{ts}</div>
                      <div style="font-size:.72rem;color:#00e5ff">Conf:{conf:.0%} Risk:{risk:.1f}</div>
                    </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""<div style="background:var(--card);border:2px dashed var(--border);border-radius:12px;padding:60px;text-align:center;color:var(--muted)">
          <div style="font-size:2.5rem;margin-bottom:12px">📷</div>
          <div>Evidence gallery is empty.</div>
          <div style="font-size:.78rem;margin-top:6px;color:#2a4560">Process a video to populate the gallery with annotated evidence snapshots.</div>
        </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 6 — CAMERA NETWORK
# ═══════════════════════════════════════════════════════════════════════════════
with tab_cameras:
    st.markdown('<div class="sec-hdr">📡 Camera Network</div>', unsafe_allow_html=True)

    # Add/register new camera
    with st.expander("➕ Register New Camera"):
        nc1,nc2,nc3 = st.columns(3)
        n_id   = nc1.text_input("Camera ID",   key="nc_id",   value="CAM_NEW")
        n_name = nc2.text_input("Name",        key="nc_name", value="New Camera")
        n_rtsp = nc3.text_input("RTSP URL",    key="nc_rtsp", placeholder="rtsp://...")
        nc4,nc5,nc6 = st.columns(3)
        n_lat  = nc4.number_input("Latitude",  key="nc_lat",  value=12.9716, format="%.6f")
        n_lon  = nc5.number_input("Longitude", key="nc_lon",  value=77.5946, format="%.6f")
        n_zone = nc6.text_input("Zone",        key="nc_zone", value="Zone A")

        with st.spinner("🌍 Detecting address from coordinates…"):
            n_geo = dashboard_geocode(n_lat, n_lon)
        st.caption(f"📍 Detected Address: **{n_geo['location_name']}**"
                   + (f" — {n_geo['city']}, {n_geo['state']}, {n_geo['country']}" if n_geo.get('city') else ""))

        if st.button("💾 Save Camera", use_container_width=True):
            upsert_camera({"camera_id":n_id,"name":n_name,"rtsp_url":n_rtsp,
                           "latitude":n_lat,"longitude":n_lon,
                           "location_name":n_geo["location_name"],
                           "city":n_geo.get("city",""),"state":n_geo.get("state",""),
                           "country":n_geo.get("country",""),
                           "zone":n_zone,"status":"active"})
            st.success(f"Camera {n_id} registered at {n_geo['location_name']}!"); st.rerun()

cameras_all = get_all_cameras()

all_dets_cam = get_all_detections()

from collections import Counter

cam_det_counts = Counter(
    d.get("camera_id")
    for d in all_dets_cam
    if d.get("camera_id")
)

with tab_cameras:
    colg = st.columns(2)

    for i, cam in enumerate(cameras_all):
        with colg[i % 2]:

            cid = cam.get("camera_id", "")

            online = (
                cam.get("active", cam.get("status", "active"))
                not in (False, "inactive", "offline")
            )

            status = "ONLINE" if online else "OFFLINE"
            pill_class = "pill-on" if online else "pill-off"

            det_cnt = cam_det_counts.get(cid, 0)

            bs_cam = next(
                (b for b in get_all_black_spots() if b.get("camera_id") == cid),
                None,
            )
            bs_badge = (
                '<span style="color:#ff1744;font-size:.68rem;margin-left:6px">⚠ BLACK SPOT</span>'
                if bs_cam else ""
            )

            cam_name = cam.get("name") or cid
            loc  = cam.get("location_name") or "Address not yet detected"
            city = cam.get("city","")
            zone = cam.get("zone","")

            lat = cam.get("latitude")
            lon = cam.get("longitude")
            if lat is None or lon is None:
                gps_display = "GPS Not Set"
            else:
                try:
                    gps_display = f"{float(lat):.6f}, {float(lon):.6f}"
                except (TypeError, ValueError):
                    gps_display = "Invalid Coordinates"

            st.markdown(f"""
            <div class="cam-card" style="display:block">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
                <div>
                  <span style="font-weight:700;color:#00ff9d;font-family:'Orbitron',monospace;font-size:.85rem">📷 {cid}</span>
                  <span style="color:var(--muted);font-size:.78rem;margin-left:8px">{cam_name}</span>
                  {bs_badge}
            
              <div style="font-size:.78rem;color:var(--muted);letter-spacing:1px;margin-bottom:2px">LOCATION</div>
              <div style="font-size:.85rem;color:#ddf0ff;margin-bottom:1px">📍 {loc}</div>
              <div style="font-size:.76rem;color:var(--muted);margin-bottom:8px">{city}{(' · ' + zone) if zone else ''}</div>
              <div style="display:flex;justify-content:space-between;align-items:center">
                <div>
                  <span style="font-size:.7rem;color:var(--muted)">GPS</span><br>
                  <span style="font-size:.78rem;color:#00e5ff;font-family:'Share Tech Mono',monospace">{gps_display}</span>
                </div>
                <div style="text-align:right">
                  <span style="font-size:.7rem;color:var(--muted)">DETECTIONS</span><br>
                  <span style="font-size:1.1rem;color:#ffd600;font-family:'Orbitron',monospace;font-weight:700">{det_cnt}</span>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

st.markdown(f"""<div class="footer">
  🏙 GARDETECT URBAN WASTE INTELLIGENCE SYSTEM &nbsp;·&nbsp;
  YOLOv8 + STREAMLIT + SQLITE &nbsp;·&nbsp;
  <span style="color:#00ff9d">SYSTEM ONLINE</span> &nbsp;·&nbsp;
   &nbsp;·&nbsp;
  {datetime.now(timezone.utc).year}
</div>""", unsafe_allow_html=True)

if auto_refresh:
    time.sleep(15); st.rerun()
