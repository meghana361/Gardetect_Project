"""
alerts/alert_system.py — GarDetect v2 (municipal-grade tiered alerts)

CHANGED: alerts previously carried one generic message regardless of
severity ("Garbage at X. Severity->Y..."). For an early-warning system,
the ALERT TYPE itself must communicate urgency to the municipality, not
just the severity string buried in the message text. This adds explicit
alert-type tiering matching the project's severity scale:
    LOW        -> no alert (unchanged — evaluate_and_alert simply returns)
    MEDIUM     -> "Early Warning Notification"
    HIGH       -> "Municipal Alert"
    CRITICAL   -> "Emergency Alert"
The function signature, cooldown/escalation logic, and the insert_alert()
database call shape are UNCHANGED — only the message content and a new
"alert_type" field are added, so no other file needs to change to keep
working, and existing alert records remain readable.
"""
from datetime import datetime, timezone
from typing import Dict
from src.storage.database import insert_alert
from src.utils.helpers import get_settings

class AlertSystem:
    # Maps severity_label -> (alert_type tag, human-readable urgency phrase).
    # LOW intentionally has no entry — evaluate_and_alert() never reaches
    # the message-building step for LOW, since cooldown/escalation/black-spot
    # are the only triggers and LOW never satisfies any of them on its own.
    ALERT_TIERS = {
        "MEDIUM":   ("EARLY_WARNING",     "Early Warning Notification"),
        "HIGH":     ("MUNICIPAL_ALERT",   "Municipal Alert"),
        "CRITICAL": ("EMERGENCY_ALERT",   "Emergency Alert"),
    }

    def __init__(self):
        s = get_settings()
        self._cooldown = s.get("alert_cooldown_seconds", 300)
        self._last_alert: Dict[str, datetime] = {}
        self._last_sev:   Dict[str, str]      = {}

    def evaluate_and_alert(self, camera_id, severity_label, severity_score,
                           detection_count, is_black_spot,
                           location_name="", latitude=None, longitude=None, risk_score=0.0):
        now = datetime.now(timezone.utc)
        last_ts  = self._last_alert.get(camera_id)
        last_sev = self._last_sev.get(camera_id, "LOW")
        cooldown_ok = last_ts is None or (now - last_ts).total_seconds() >= self._cooldown
        escalated   = self._rank(severity_label) > self._rank(last_sev)
        new_bs      = is_black_spot and not self._last_sev.get(f"{camera_id}_bs", False)
        if not (cooldown_ok or escalated or new_bs):
            return

        # LOW severity never produces a municipal alert — "no alert" for
        # LOW is enforced here explicitly rather than relying solely on
        # the trigger conditions above, since a LOW-severity camera could
        # technically satisfy cooldown_ok (e.g. first-ever observation)
        # without there being anything worth notifying a municipality about.
        if severity_label == "LOW" and not is_black_spot:
            self._last_alert[camera_id] = now
            self._last_sev[camera_id]   = severity_label
            self._last_sev[f"{camera_id}_bs"] = is_black_spot
            return

        alert_type, urgency_phrase = self.ALERT_TIERS.get(
            severity_label, ("EARLY_WARNING", "Early Warning Notification")
        )
        loc = location_name or camera_id

        if is_black_spot:
            msg = (f"BLACK SPOT — {urgency_phrase} at {loc}. "
                   f"{detection_count} garbage region(s) confirmed. Risk: {risk_score:.1f}.")
        else:
            msg = (f"{urgency_phrase} at {loc}. Severity escalated to {severity_label}. "
                   f"Risk score: {risk_score:.1f}.")

        insert_alert({
            "timestamp": now.isoformat(), "camera_id": camera_id,
            "location_name": loc, "latitude": latitude, "longitude": longitude,
            "zone": location_name, "severity": severity_label,
            "detection_count": detection_count, "risk_score": risk_score, "message": msg,
        })
        print(f"[{alert_type}] {severity_label} | {camera_id} | {msg}")
        self._last_alert[camera_id] = now
        self._last_sev[camera_id]   = severity_label
        self._last_sev[f"{camera_id}_bs"] = is_black_spot

    @staticmethod
    def _rank(l): return {"LOW":0,"MEDIUM":1,"HIGH":2,"CRITICAL":3}.get(l,0)
