"""main.py — GarDetect v2 CLI entry point"""
import os,sys,cv2,json,argparse
from datetime import datetime,timezone

sys.path.insert(0,os.path.dirname(__file__))

from src.storage.database import initialize_database,insert_detection,upsert_black_spot,upsert_camera
from src.utils.helpers import load_config,get_camera_info,ensure_output_dirs,now_iso
from src.utils.camera_registration import register_camera_cli
from src.preprocessing.video_stream import VideoStream
from src.detection.yolo_inference import run_inference,draw_detections
from src.tracking.spatio_temporal import SpatioTemporalTracker
from src.alerts.alert_system import AlertSystem
from src.utils.evidence_capture import save_snapshot,cleanup_old_snapshots

def run_pipeline(source_type,source_path,camera_id,confidence_threshold=0.45,
                 max_frames=None,show_window=False,bs_threshold=5):
    ensure_output_dirs(); initialize_database()
    cam_info  = get_camera_info(camera_id) or {}
    cfg       = load_config()
    settings  = cfg.get("settings",{})
    snap_int  = settings.get("snapshot_interval_seconds",10)
    frame_skip= settings.get("frame_skip",3)
    bs_thresh = settings.get("black_spot_threshold",5)
    loc_name  = cam_info.get("location_name",cam_info.get("name",camera_id))
    lat       = cam_info.get("latitude")
    lon       = cam_info.get("longitude")
    zone      = cam_info.get("zone",loc_name)
    city      = cam_info.get("city","")
    state     = cam_info.get("state","")
    country   = cam_info.get("country","")

    upsert_camera({"camera_id":camera_id,"name":cam_info.get("name",camera_id),
                   "rtsp_url":source_path if source_type=="rtsp" else "",
                   "latitude":lat,"longitude":lon,
                   "location_name":loc_name,"city":city,"state":state,"country":country,
                   "zone":zone,"status":"active"})

    tracker = SpatioTemporalTracker()
    tracker.black_spot_threshold = bs_threshold
    alerter = AlertSystem()
    last_snap_ts = None; frames_processed = 0; total_detections = 0
    stream = VideoStream(source_type,source_path,frame_skip=frame_skip)
    if not stream.open():
        print("[Pipeline] ERROR: Could not open source."); return

    try:
        for frame,frame_idx in stream.frames():
            if max_frames and frames_processed >= max_frames:
                break
            frames_processed += 1
            now = datetime.now(timezone.utc)
            detections = run_inference(frame,confidence_threshold)
            if not detections:
                continue
            total_detections += len(detections)
            annotated = draw_detections(frame,detections)
            frame_h, frame_w = frame.shape[:2]
            tracker.record_detection(camera_id,detections,timestamp=now,
                                     frame_width=frame_w,frame_height=frame_h)
            # Single unified score — identical to severity, no separate
            # risk formula (see spatio_temporal.py for why).
            score,label = tracker.compute_severity_score(camera_id)
            risk        = score
            det_count   = tracker.get_unique_object_count(camera_id)
            pers_hrs    = tracker.get_persistence_seconds(camera_id)/3600.0

            for det in detections:
                insert_detection({
                    "timestamp":now.isoformat(),"camera_id":camera_id,
                    "location_name":loc_name,"latitude":lat,"longitude":lon,"zone":zone,
                    "confidence":det["confidence"],"class_name":det.get("class_name","garbage"),
                    "severity":label,"risk_score":risk,
                    "bbox_x1":det["x1"],"bbox_y1":det["y1"],
                    "bbox_x2":det["x2"],"bbox_y2":det["y2"],"area":det["area"],
                })
            alerter.evaluate_and_alert(camera_id,label,score,det_count,
                tracker.is_black_spot(camera_id),loc_name,lat,lon,risk)
            if tracker.is_black_spot(camera_id):
                s = tracker.get_summary(camera_id)
                freq = det_count/max(pers_hrs,0.001)
                upsert_black_spot({**s,"location_name":loc_name,"latitude":lat,
                    "longitude":lon,"zone":zone,"risk_score":risk,"frequency_per_hr":round(freq,2)})
            if last_snap_ts is None or (now-last_snap_ts).total_seconds()>=snap_int:
                save_snapshot(annotated,camera_id,max(d["confidence"] for d in detections),
                              det_count,loc_name,risk,label)
                last_snap_ts = now
            if show_window:
                cv2.imshow("GarDetect",annotated)
                if cv2.waitKey(1)&0xFF==ord('q'):
                    break
    finally:
        stream.release()
        if show_window: cv2.destroyAllWindows()
        cleanup_old_snapshots(100)

    s = tracker.get_summary(camera_id)
    print(f"\n[DONE] Frames:{frames_processed} Detections:{total_detections} "
          f"Severity:{s['severity_label']} Risk:{s['risk_score']} BlackSpot:{s['is_black_spot']}")

if __name__=="__main__":
    p = argparse.ArgumentParser(description="GarDetect v2 Pipeline")
    p.add_argument(
    "--source",
    choices=["rtsp", "video", "image", "mobile"],
    default="video",
    help="Input source: video, image, RTSP camera, or Android phone"
         )
    p.add_argument(
    "--path",
    type=str,
    default=None,
    help="Video/Image path, RTSP URL or Android camera URL"
         )
    p.add_argument("--camera",type=str,default=None,
                   help="Camera ID. If omitted, you will be asked for one interactively.")
    p.add_argument("--conf",type=float,default=0.45)
    p.add_argument("--bs-threshold",type=int,default=5,
                   help="Unique garbage objects required before a location is flagged a black spot")
    p.add_argument("--max-frames",type=int,default=None)
    p.add_argument("--show",action="store_true")
    p.add_argument("--no-register",action="store_true",
                   help="Skip the interactive CCTV registration prompt and use the "
                        "camera/config defaults directly (for automated/CI runs).")
    a = p.parse_args()

    initialize_database()

    # Camera Registration
    if a.no_register:
        camera_id = a.camera or "CAM_001"
        existing = get_camera_info(camera_id) or {}

        if existing.get("latitude") is not None:
            upsert_camera({
                **existing,
                "camera_id": camera_id,
                "status": "active"
            })
    else:
        registered = register_camera_cli(a.camera)
        camera_id = registered["camera_id"]

    # -----------------------------
    # Android Phone Support
    # -----------------------------
    source_path = a.path

    if a.source == "mobile":

        print("\n==============================")
        print(" Android Phone Camera Setup")
        print("==============================")

        phone_ip = input(
            "Enter Android Phone IP (Example: 192.168.31.150): "
        ).strip()

        source_path = f"http://{phone_ip}:8080/video"

        print("\nConnecting to Android Camera...")
        print(source_path)

    # Validate source
    if source_path is None:
        print("ERROR: Please provide --path or choose mobile.")
        sys.exit(1)

    # Run Detection
    run_pipeline(
        a.source,
        source_path,
        camera_id,
        a.conf,
        a.max_frames,
        a.show,
        bs_threshold=a.bs_threshold
    )
  
