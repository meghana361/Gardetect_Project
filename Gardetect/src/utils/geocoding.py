"""
src/utils/geocoding.py — GarDetect v2
Reverse geocoding helper: turns GPS coordinates into a real-world address
using the OpenStreetMap Nominatim API. Used by every module (CLI camera
registration, Streamlit dashboard, video pipeline) instead of manual
location-name entry.

Never raises — always returns a dict, falling back to "Unknown Location"
on any network / API failure so the rest of the application keeps working.
"""
import time
from typing import Dict, Optional

try:
    import requests
    _HAS_REQUESTS = True
except Exception:
    _HAS_REQUESTS = False

NOMINATIM_URL = "https://nominatim.openstreetmap.org/reverse"
# Nominatim's usage policy requires a descriptive User-Agent identifying the app.
USER_AGENT = "GarDetect-SmartCity-MCA-Project/1.0 (educational/demo use)"

# In-memory cache so the same coordinates are never re-geocoded twice in one
# process run (keeps us well under Nominatim's 1 request/second policy and
# makes the Streamlit dashboard snappy on reruns).
_cache: Dict[tuple, Dict] = {}
_last_request_ts: float = 0.0
_MIN_INTERVAL = 1.0  # seconds, polite rate-limit for Nominatim


def _fallback(reason: str = "") -> Dict:
    return {
        "location_name": "Unknown Location",
        "road": "", "area": "", "city": "", "state": "", "country": "",
        "display_name": "Unknown Location",
        "error": reason or None,
    }


def get_location_from_coordinates(latitude: Optional[float],
                                   longitude: Optional[float],
                                   timeout: float = 6.0) -> Dict:
    """
    Reverse geocode (lat, lon) into a human-readable address.

    Returns:
        {
            "location_name": "...",   # short, display-friendly (Road, Area, City)
            "road": "...",
            "area": "...",
            "city": "...",
            "state": "...",
            "country": "...",
            "display_name": "...",    # full Nominatim address string
        }

    Falls back to "Unknown Location" (lat/lon are still usable/storable)
    on any error — this function is guaranteed not to raise or crash
    the calling application.
    """
    if latitude is None or longitude is None:
        return _fallback("missing coordinates")

    try:
        lat_f, lon_f = float(latitude), float(longitude)
    except (TypeError, ValueError):
        return _fallback("invalid coordinates")

    key = (round(lat_f, 6), round(lon_f, 6))
    if key in _cache:
        return _cache[key]

    if not _HAS_REQUESTS:
        return _fallback("'requests' library not installed")

    global _last_request_ts
    elapsed = time.time() - _last_request_ts
    if elapsed < _MIN_INTERVAL:
        time.sleep(_MIN_INTERVAL - elapsed)

    try:
        resp = requests.get(
            NOMINATIM_URL,
            params={
                "format": "json",
                "lat": lat_f,
                "lon": lon_f,
                "zoom": 18,
                "addressdetails": 1,
            },
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        _last_request_ts = time.time()

        if resp.status_code != 200:
            return _fallback(f"HTTP {resp.status_code}")

        data = resp.json()
        if not data or "address" not in data:
            return _fallback("no address in response")

        addr = data.get("address", {}) or {}
        road = addr.get("road") or addr.get("pedestrian") or addr.get("footway") or ""
        area = (addr.get("suburb") or addr.get("neighbourhood") or
                addr.get("residential") or addr.get("village") or addr.get("quarter") or "")
        city = (addr.get("city") or addr.get("town") or addr.get("municipality") or
                addr.get("county") or "")
        state = addr.get("state") or ""
        country = addr.get("country") or ""

        parts = [p for p in [road, area, city] if p]
        location_name = ", ".join(parts) if parts else (data.get("display_name") or "Unknown Location")

        result = {
            "location_name": location_name,
            "road": road,
            "area": area,
            "city": city,
            "state": state,
            "country": country,
            "display_name": data.get("display_name", location_name),
        }
        _cache[key] = result
        return result

    except Exception as e:
        return _fallback(str(e))
