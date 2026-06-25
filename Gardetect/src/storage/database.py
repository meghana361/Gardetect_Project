"""
storage/database.py  — GarDetect v2
Extended schema: detections, alerts, black_spots, blackspot_history, cameras.
Timezone-aware timestamps.  No deprecated utcnow().
"""

import sqlite3, os
from datetime import datetime, timezone
from typing import List, Dict, Optional

DB_PATH = os.path.join(os.path.dirname(__file__), "../../output/garbage_system.db")

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()

def get_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn

def initialize_database():
    conn = get_connection()
    c = conn.cursor()

    c.execute("""CREATE TABLE IF NOT EXISTS detections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        camera_id TEXT NOT NULL,
        location_name TEXT,
        latitude REAL, longitude REAL, zone TEXT,
        confidence REAL, class_name TEXT DEFAULT 'garbage',
        severity TEXT DEFAULT 'LOW', risk_score REAL DEFAULT 0.0,
        bbox_x1 INTEGER, bbox_y1 INTEGER, bbox_x2 INTEGER, bbox_y2 INTEGER,
        area REAL, snapshot_path TEXT
    )""")
    for col,td in [("location_name","TEXT"),("class_name","TEXT DEFAULT 'garbage'"),
                   ("severity","TEXT DEFAULT 'LOW'"),("risk_score","REAL DEFAULT 0.0")]:
        try: c.execute(f"ALTER TABLE detections ADD COLUMN {col} {td}")
        except: pass

    c.execute("""CREATE TABLE IF NOT EXISTS alerts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        camera_id TEXT NOT NULL,
        location_name TEXT,
        latitude REAL, longitude REAL, zone TEXT,
        severity TEXT, detection_count INTEGER,
        risk_score REAL DEFAULT 0.0, message TEXT
    )""")
    for col,td in [("location_name","TEXT"),("risk_score","REAL DEFAULT 0.0")]:
        try: c.execute(f"ALTER TABLE alerts ADD COLUMN {col} {td}")
        except: pass

    c.execute("""CREATE TABLE IF NOT EXISTS black_spots (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        camera_id TEXT NOT NULL UNIQUE,
        location_name TEXT,
        latitude REAL, longitude REAL, zone TEXT,
        detection_count INTEGER DEFAULT 0,
        severity_score REAL DEFAULT 0.0,
        severity_label TEXT DEFAULT 'LOW',
        risk_score REAL DEFAULT 0.0,
        frequency_per_hr REAL DEFAULT 0.0,
        first_detected TEXT, last_detected TEXT,
        is_active INTEGER DEFAULT 1
    )""")
    for col,td in [("location_name","TEXT"),("risk_score","REAL DEFAULT 0.0"),
                   ("frequency_per_hr","REAL DEFAULT 0.0")]:
        try: c.execute(f"ALTER TABLE black_spots ADD COLUMN {col} {td}")
        except: pass

    c.execute("""CREATE TABLE IF NOT EXISTS blackspot_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        camera_id TEXT NOT NULL, timestamp TEXT NOT NULL,
        detection_count INTEGER, severity_label TEXT, risk_score REAL
    )""")

    c.execute("""CREATE TABLE IF NOT EXISTS cameras (
        camera_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        rtsp_url TEXT,
        latitude REAL, longitude REAL,
        location_name TEXT, zone TEXT,
        city TEXT, state TEXT, country TEXT,
        status TEXT DEFAULT 'active',
        last_seen TEXT, added_at TEXT
    )""")
    for col,td in [("location_name","TEXT"),("last_seen","TEXT"),("added_at","TEXT"),
                   ("city","TEXT"),("state","TEXT"),("country","TEXT")]:
        try: c.execute(f"ALTER TABLE cameras ADD COLUMN {col} {td}")
        except: pass

    conn.commit(); conn.close()
    print("[DB] Initialized.")

# ── DETECTIONS ──────────────────────────────────────────────────────────────

def insert_detection(data: Dict) -> int:
    conn = get_connection(); c = conn.cursor()
    c.execute("""INSERT INTO detections
        (timestamp,camera_id,location_name,latitude,longitude,zone,
         confidence,class_name,severity,risk_score,
         bbox_x1,bbox_y1,bbox_x2,bbox_y2,area,snapshot_path)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
        data.get("timestamp", _now()), data["camera_id"],
        data.get("location_name") or data.get("zone",""),
        data.get("latitude"), data.get("longitude"),
        data.get("zone", data.get("location_name","")),
        data.get("confidence",0.0), data.get("class_name","garbage"),
        data.get("severity","LOW"), data.get("risk_score",0.0),
        data.get("bbox_x1",0), data.get("bbox_y1",0),
        data.get("bbox_x2",0), data.get("bbox_y2",0),
        data.get("area",0.0), data.get("snapshot_path",""),
    ))
    rid = c.lastrowid; conn.commit(); conn.close(); return rid

def get_all_detections() -> List[Dict]:
    conn = get_connection(); c = conn.cursor()
    c.execute("SELECT * FROM detections ORDER BY timestamp ASC")
    rows = [dict(r) for r in c.fetchall()]; conn.close(); return rows

def get_detections_by_camera(camera_id: str) -> List[Dict]:
    conn = get_connection(); c = conn.cursor()
    c.execute("SELECT * FROM detections WHERE camera_id=? ORDER BY timestamp ASC",(camera_id,))
    rows = [dict(r) for r in c.fetchall()]; conn.close(); return rows

def get_detection_count() -> int:
    conn = get_connection(); c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM detections"); n = c.fetchone()[0]
    conn.close(); return n

def clear_camera_data(camera_id: str):
    conn = get_connection()
    conn.execute("DELETE FROM detections WHERE camera_id=?", (camera_id,))
    conn.execute("DELETE FROM alerts    WHERE camera_id=?", (camera_id,))
    conn.execute("DELETE FROM black_spots WHERE camera_id=?", (camera_id,))
    conn.execute("DELETE FROM blackspot_history WHERE camera_id=?", (camera_id,))
    conn.commit(); conn.close()

# ── ALERTS ──────────────────────────────────────────────────────────────────

def insert_alert(data: Dict) -> int:
    conn = get_connection(); c = conn.cursor()
    c.execute("""INSERT INTO alerts
        (timestamp,camera_id,location_name,latitude,longitude,zone,
         severity,detection_count,risk_score,message)
        VALUES(?,?,?,?,?,?,?,?,?,?)""", (
        data.get("timestamp", _now()), data["camera_id"],
        data.get("location_name") or data.get("zone",""),
        data.get("latitude"), data.get("longitude"),
        data.get("zone", data.get("location_name","")),
        data.get("severity","LOW"), data.get("detection_count",0),
        data.get("risk_score",0.0), data.get("message",""),
    ))
    rid = c.lastrowid; conn.commit(); conn.close(); return rid

def get_all_alerts() -> List[Dict]:
    conn = get_connection(); c = conn.cursor()
    c.execute("SELECT * FROM alerts ORDER BY timestamp DESC")
    rows = [dict(r) for r in c.fetchall()]; conn.close(); return rows

def get_alerts_by_severity(severity: str) -> List[Dict]:
    conn = get_connection(); c = conn.cursor()
    c.execute("SELECT * FROM alerts WHERE severity=? ORDER BY timestamp DESC",(severity,))
    rows = [dict(r) for r in c.fetchall()]; conn.close(); return rows

# ── BLACK SPOTS ──────────────────────────────────────────────────────────────

def upsert_black_spot(data: Dict):
    conn = get_connection(); c = conn.cursor()
    c.execute("SELECT id FROM black_spots WHERE camera_id=?",(data["camera_id"],))
    ex = c.fetchone()
    if ex:
        c.execute("""UPDATE black_spots SET
            detection_count=?,severity_score=?,severity_label=?,
            risk_score=?,frequency_per_hr=?,last_detected=?,
            location_name=?,is_active=1 WHERE camera_id=?""", (
            data.get("detection_count",0), data.get("severity_score",0.0),
            data.get("severity_label","LOW"), data.get("risk_score",0.0),
            data.get("frequency_per_hr",0.0), data.get("last_detected",_now()),
            data.get("location_name") or data.get("zone",""), data["camera_id"],
        ))
    else:
        c.execute("""INSERT INTO black_spots
            (camera_id,location_name,latitude,longitude,zone,
             detection_count,severity_score,severity_label,
             risk_score,frequency_per_hr,first_detected,last_detected)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""", (
            data["camera_id"],
            data.get("location_name") or data.get("zone",""),
            data.get("latitude"), data.get("longitude"),
            data.get("zone", data.get("location_name","")),
            data.get("detection_count",0), data.get("severity_score",0.0),
            data.get("severity_label","LOW"), data.get("risk_score",0.0),
            data.get("frequency_per_hr",0.0),
            data.get("first_detected",_now()), data.get("last_detected",_now()),
        ))
    c.execute("""INSERT INTO blackspot_history
        (camera_id,timestamp,detection_count,severity_label,risk_score)
        VALUES(?,?,?,?,?)""", (
        data["camera_id"], _now(),
        data.get("detection_count",0), data.get("severity_label","LOW"),
        data.get("risk_score",0.0),
    ))
    conn.commit(); conn.close()

def get_all_black_spots() -> List[Dict]:
    conn = get_connection(); c = conn.cursor()
    c.execute("SELECT * FROM black_spots WHERE is_active=1 ORDER BY risk_score DESC")
    rows = [dict(r) for r in c.fetchall()]; conn.close(); return rows

def get_black_spot_count() -> int:
    conn = get_connection(); c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM black_spots WHERE is_active=1")
    n = c.fetchone()[0]; conn.close(); return n

def get_blackspot_history(camera_id: str) -> List[Dict]:
    conn = get_connection(); c = conn.cursor()
    c.execute("SELECT * FROM blackspot_history WHERE camera_id=? ORDER BY timestamp ASC",(camera_id,))
    rows = [dict(r) for r in c.fetchall()]; conn.close(); return rows

# ── CAMERAS ─────────────────────────────────────────────────────────────────

def upsert_camera(data: Dict):
    conn = get_connection(); c = conn.cursor()
    c.execute("SELECT camera_id FROM cameras WHERE camera_id=?",(data["camera_id"],))
    if c.fetchone():
        c.execute("""UPDATE cameras SET name=?,rtsp_url=?,latitude=?,longitude=?,
            location_name=?,city=?,state=?,country=?,zone=?,status=?,last_seen=? WHERE camera_id=?""", (
            data.get("name",data["camera_id"]), data.get("rtsp_url",""),
            data.get("latitude"), data.get("longitude"),
            data.get("location_name",""), data.get("city",""),
            data.get("state",""), data.get("country",""),
            data.get("zone",""), data.get("status","active"), _now(), data["camera_id"],
        ))
    else:
        c.execute("""INSERT INTO cameras
            (camera_id,name,rtsp_url,latitude,longitude,
             location_name,city,state,country,zone,status,last_seen,added_at)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
            data["camera_id"], data.get("name",data["camera_id"]),
            data.get("rtsp_url",""), data.get("latitude"), data.get("longitude"),
            data.get("location_name",""), data.get("city",""),
            data.get("state",""), data.get("country",""),
            data.get("zone",""), data.get("status","active"), _now(), _now(),
        ))
    conn.commit(); conn.close()

def get_all_db_cameras() -> List[Dict]:
    conn = get_connection(); c = conn.cursor()
    c.execute("SELECT * FROM cameras ORDER BY name")
    rows = [dict(r) for r in c.fetchall()]; conn.close(); return rows

def get_db_camera(camera_id: str) -> Optional[Dict]:
    conn = get_connection(); c = conn.cursor()
    c.execute("SELECT * FROM cameras WHERE camera_id=?",(camera_id,))
    row = c.fetchone(); conn.close()
    return dict(row) if row else None
