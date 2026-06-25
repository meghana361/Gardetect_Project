"""
src/utils/camera_registration.py — GarDetect v2
Interactive terminal CCTV-registration workflow.

Makes a recorded video "behave like a newly installed CCTV camera":
asks for Camera ID / Name / GPS coordinates / Zone, automatically
reverse-geocodes the coordinates into a real address, lets the user
confirm it, and stores everything in the database. If the Camera ID
already exists, offers to reuse the saved location instead of asking
again.
"""
from typing import Dict, Optional

from src.storage.database import get_db_camera, upsert_camera
from src.utils.geocoding import get_location_from_coordinates


def _ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        val = input(f"{prompt}{suffix}: ").strip()
    except EOFError:
        val = ""
    return val or default


def _ask_yes_no(prompt: str, default_yes: bool = True) -> bool:
    suffix = "Y/n" if default_yes else "y/N"
    try:
        val = input(f"{prompt} ({suffix}): ").strip().lower()
    except EOFError:
        val = ""
    if not val:
        return default_yes
    return val in ("y", "yes")


def _ask_float(prompt: str) -> float:
    while True:
        try:
            raw = input(f"{prompt}: ").strip()
        except EOFError:
            raw = ""
        try:
            return float(raw)
        except ValueError:
            print("  ⚠  Please enter a valid number (e.g. 12.9716)")


def _print_detected_location(geo: Dict) -> None:
    print("\nLocation Detected\n")
    print(f"  Road      : {geo.get('road') or '—'}")
    print(f"  Area      : {geo.get('area') or '—'}")
    print(f"  City      : {geo.get('city') or '—'}")
    print(f"  State     : {geo.get('state') or '—'}")
    print(f"  Country   : {geo.get('country') or '—'}\n")


def register_camera_cli(default_camera_id: Optional[str] = None) -> Dict:
    """
    Run the interactive registration flow and return a camera dict
    (already saved to the DB) ready to feed into the detection pipeline:
        camera_id, name, latitude, longitude, location_name,
        city, state, country, zone, status
    """
    print("=" * 38)
    print("GarDetect Camera Registration")
    print("=" * 38 + "\n")

    camera_id = _ask("Enter Camera ID", default_camera_id or "CAM_001")
    existing = get_db_camera(camera_id)

    if existing and existing.get("latitude") is not None and existing.get("longitude") is not None:
        print("\nCamera already registered.\n")
        if _ask_yes_no("Reuse saved location?", default_yes=True):
            print(f"\n✔ Using saved location: {existing.get('location_name') or 'Unknown Location'}\n")
            upsert_camera({**existing, "status": "active"})
            return existing
        print()  # user wants to re-enter coordinates below

    cam_name = _ask("Enter Camera Name", (existing or {}).get("name") or camera_id)

    geo: Dict = {}
    lat = lon = None
    while True:
        lat = _ask_float("Enter Latitude")
        lon = _ask_float("Enter Longitude")
        print("\n🌍 Detecting address from coordinates…")
        geo = get_location_from_coordinates(lat, lon)
        if geo.get("location_name") == "Unknown Location":
            print("\n⚠  Could not determine address for these coordinates "
                  "(network issue or unrecognised location).")
            print("   The camera will still be registered using the raw GPS coordinates.\n")
            break
        _print_detected_location(geo)
        if _ask_yes_no("Use this location?", default_yes=True):
            break
        print("Let's try different coordinates.\n")

    zone = _ask("Zone (optional)", (existing or {}).get("zone") or "")
    if not zone:
        zone = geo.get("city") or geo.get("location_name") or "Unassigned"

    camera_data = {
        "camera_id":     camera_id,
        "name":          cam_name,
        "latitude":      lat,
        "longitude":     lon,
        "location_name": geo.get("location_name", "Unknown Location"),
        "city":          geo.get("city", ""),
        "state":         geo.get("state", ""),
        "country":       geo.get("country", ""),
        "zone":          zone,
        "status":        "active",
    }
    upsert_camera(camera_data)
    print(f"✔ Camera '{camera_id}' registered at: {camera_data['location_name']}\n")
    return camera_data
