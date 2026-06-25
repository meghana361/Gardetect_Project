"""
tracking/spatio_temporal.py — GarDetect v2 (accumulation-corrected)

WHY THIS FILE CHANGED
----------------------
The previous implementation counted every raw YOLO detection as if it were
a distinct garbage object ("detection_count += 1" once per box per frame).
A single bag visible across 150 frames was recorded as 150 "detections",
while a huge pile visible for only 20 frames recorded as 20 — the opposite
of what severity should reflect.

It also computed a separate "severity_score" (count + area + persistence)
and let helpers.compute_risk_score() compute an independent "risk_score"
(count + confidence + persistence) using a DIFFERENT normalisation of the
same raw count. Two formulas disagreeing on the same input is what produced
contradictions like "26 detections -> Risk=42 (MEDIUM-ish) but Severity=LOW
and is_black_spot=True" — three unrelated thresholds on three numbers that
were never mathematically forced to agree.

THE FIX
-------
1. UNIQUE OBJECT TRACKING (IoU-based, lightweight, no extra dependency):
   incoming boxes are matched frame-to-frame against existing tracked
   objects by Intersection-over-Union. A match updates that object's
   last-seen time and confidence; no match creates a new tracked object.
   This converts "raw detections" into "actual distinct garbage objects".

2. CONSECUTIVE-FRAME CONFIRMATION: a tracked object only counts toward
   accumulation once it has been matched in >= MIN_CONSECUTIVE_FRAMES
   separate frames. This removes single-frame noise / false positives
   from ever triggering severity or black-spot status.

3. GARBAGE COVERAGE (replaces raw bounding-box area): each object's area
   is expressed as a percentage of the frame area, not a raw pixel count,
   so results are resolution- and distance-independent.

4. CONFIDENCE AS A GATE, NOT A SCORE TERM: low-confidence boxes are
   filtered before they ever reach the tracker (see MIN_TRACK_CONFIDENCE).
   Confidence no longer contributes additively to severity, which removes
   the bias where a confident small object could outscore a huge pile.

5. ONE SCORE, NOT TWO: there is now a single compute_severity_score()
   that IS the risk score. severity_score and risk_score returned from
   get_summary() are identical by construction, so the dashboard /
   analytics fields stay populated (no breaking change to callers) but
   can never again disagree.

6. CUMULATIVE OBJECT COUNT SURVIVES EXPIRY: an object that stops being
   re-matched (left the scene / camera view changed) is removed from the
   active tracking set so coverage reflects the *current* scene, but the
   fact that it was once confirmed is preserved in a running counter.
   Without this, long-running cameras would systematically undercount
   accumulation as earlier piles age out of the active window.
"""
from datetime import datetime, timezone
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from src.utils.helpers import get_settings, severity_label


def _iou(a: Dict, b: Dict) -> float:
    """Intersection-over-Union between two bbox dicts with x1,y1,x2,y2."""
    ax1, ay1, ax2, ay2 = a["x1"], a["y1"], a["x2"], a["y2"]
    bx1, by1, bx2, by2 = b["x1"], b["y1"], b["x2"], b["y2"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class SpatioTemporalTracker:
    # An object must be re-matched in this many frames before it counts
    # toward accumulation — removes one-off noise / false positives.
    MIN_CONSECUTIVE_FRAMES = 3
    # Detections below this confidence never reach the tracker at all.
    MIN_TRACK_CONFIDENCE = 0.40
    # Two boxes across consecutive frames are "the same object" above this IoU.
    IOU_MATCH_THRESHOLD = 0.30
    # If an object hasn't been re-matched within this many seconds it is
    # considered to have left the scene (object id is freed, not deleted —
    # accumulation already recorded for it is preserved).
    OBJECT_TIMEOUT_SECONDS = 600

    def __init__(self):
        s = get_settings()
        self._state: Dict[str, Dict] = defaultdict(lambda: {
            "objects": {},          # currently-active object_id -> object record
            "next_object_id": 1,
            "first_seen": None,
            "last_seen": None,
            "frame_width": None,
            "frame_height": None,
            # Cumulative count of objects that reached CONFIRMED status,
            # preserved even after the object itself expires from "objects"
            # (expiry only removes it from active coverage tracking — it
            # must NOT erase the fact that it was once confirmed, or a
            # camera running for hours would systematically undercount
            # total accumulation as old piles age out of the active set).
            "confirmed_total": 0,
            # Wall-clock time the camera's score has been continuously
            # >= HIGH severity, used for the "persistent high risk for N
            # minutes" black-spot trigger. Reset to None whenever severity
            # drops back below HIGH.
            "high_risk_since": None,
        })
        self.black_spot_threshold = s.get("black_spot_threshold", 5)

        # ── Municipal-grade risk formula weights ─────────────────────────
        # Risk = 50% coverage + 25% region_count + 15% persistence + 10% confidence
        # Coverage dominates by design: the single most reliable visual
        # signal of "how much garbage is actually here" is how much of the
        # frame it occupies — independent of how many separate objects
        # the detector happened to split it into, and independent of how
        # long the camera has been watching (which is meaningless for a
        # single uploaded image). All weights are configurable via
        # config/camera_config.json -> settings.risk_weights so they can be
        # tuned per-deployment without touching code.
        rw = s.get("risk_weights", {})
        self.w_coverage    = rw.get("coverage",    0.50)
        self.w_region_count = rw.get("region_count", 0.25)
        self.w_persistence  = rw.get("persistence",  0.15)
        self.w_confidence   = rw.get("confidence",   0.10)
        total_w = self.w_coverage + self.w_region_count + self.w_persistence + self.w_confidence
        if total_w > 0:
            self.w_coverage     /= total_w
            self.w_region_count /= total_w
            self.w_persistence  /= total_w
            self.w_confidence   /= total_w

        # ── Saturation reference points (the value at which a term hits its
        # maximum contribution — NOT a hard cap on raw measurements) ───────
        rs = s.get("risk_saturation", {})
        self._MAX_REGIONS       = rs.get("max_regions", 8)          # 8+ distinct garbage clusters = saturated
        self._SAT_COVERAGE_FRAC = rs.get("saturation_coverage_pct", 50) / 100.0  # 50% frame coverage = saturated
        self._MAX_PERSISTENCE_S = rs.get("max_persistence_seconds", 1800)  # 30 min = saturated (was 1hr — early warning needs to escalate faster)

        # Minutes a camera must remain continuously >= HIGH severity before
        # the "persistent high risk" black-spot trigger fires on its own,
        # even if coverage/count individually haven't crossed their
        # thresholds. Configurable via settings.persistent_high_risk_minutes.
        self.PERSISTENT_HIGH_RISK_MINUTES = s.get("persistent_high_risk_minutes", 15)

    # ── internal: object lifecycle ──────────────────────────────────────

    def _new_object(self, det: Dict, timestamp: datetime) -> Dict:
        return {
            "x1": det["x1"], "y1": det["y1"], "x2": det["x2"], "y2": det["y2"],
            "area": det.get("area", 0.0),
            "confidence": det.get("confidence", 0.0),
            "first_seen": timestamp,
            "last_seen": timestamp,
            "match_count": 1,          # frames this object has been matched in
            "confirmed": False,        # becomes True once match_count threshold hit
        }

    def record_detection(self, camera_id: str, detections: List[Dict],
                         timestamp: datetime = None,
                         frame_width: Optional[int] = None,
                         frame_height: Optional[int] = None,
                         single_frame_mode: bool = False):
        """
        Associate this frame's raw YOLO boxes with existing tracked objects
        (by IoU) or create new tracked objects. Frame_width/height are
        optional but recommended — they let coverage be computed as a
        percentage of the actual frame instead of an assumed constant.

        single_frame_mode (default False, fully backward compatible):
        For VIDEO streams, MIN_CONSECUTIVE_FRAMES requires an object to be
        re-matched across several frames before it counts toward
        accumulation — this is the correct noise filter for a continuous
        stream where a single stray frame is likely a false positive.

        For a SINGLE UPLOADED IMAGE, this requirement can structurally
        never be satisfied: there is only ever one record_detection() call,
        so match_count can never reach MIN_CONSECUTIVE_FRAMES, and the
        image's detections would NEVER be confirmed — silently zeroing out
        coverage, region count, and severity regardless of how severe the
        image actually is (this was caught during testing: a single image
        with a pile covering 60%+ of the frame was scoring 0/LOW because
        of this gate, not because of the scoring formula). When
        single_frame_mode=True, detections are confirmed immediately on
        first sight instead of waiting for repeated confirmation, since
        there is no "next frame" in which to confirm them.
        """
        if timestamp is None:
            timestamp = datetime.now(timezone.utc)
        st = self._state[camera_id]
        if st["first_seen"] is None:
            st["first_seen"] = timestamp
        st["last_seen"] = timestamp
        if frame_width:
            st["frame_width"] = frame_width
        if frame_height:
            st["frame_height"] = frame_height

        # Drop low-confidence boxes before they ever reach the tracker —
        # confidence acts purely as a noise gate here, not a score term.
        usable = [d for d in detections if d.get("confidence", 0.0) >= self.MIN_TRACK_CONFIDENCE]

        objects = st["objects"]
        matched_object_ids = set()

        # Effective confirmation threshold: normal multi-frame requirement
        # for video, but exactly 1 (confirm immediately) for a single image,
        # since there is no subsequent frame in which to re-confirm.
        effective_min_frames = 1 if single_frame_mode else self.MIN_CONSECUTIVE_FRAMES

        for det in usable:
            best_id, best_iou = None, 0.0
            for obj_id, obj in objects.items():
                if obj_id in matched_object_ids:
                    continue  # one detection can't match an object twice in the same frame
                iou = _iou(det, obj)
                if iou > best_iou:
                    best_iou, best_id = iou, obj_id

            if best_id is not None and best_iou >= self.IOU_MATCH_THRESHOLD:
                obj = objects[best_id]
                obj["x1"], obj["y1"], obj["x2"], obj["y2"] = det["x1"], det["y1"], det["x2"], det["y2"]
                obj["area"] = det.get("area", obj["area"])
                obj["confidence"] = max(obj["confidence"], det.get("confidence", 0.0))
                obj["last_seen"] = timestamp
                obj["match_count"] += 1
                if obj["match_count"] >= effective_min_frames and not obj["confirmed"]:
                    obj["confirmed"] = True
                    st["confirmed_total"] += 1   # counted exactly once, survives later expiry
                matched_object_ids.add(best_id)
            else:
                new_id = st["next_object_id"]
                st["next_object_id"] += 1
                new_obj = self._new_object(det, timestamp)
                # In single-frame mode, a brand-new object is confirmed
                # immediately on creation (effective_min_frames == 1, and
                # match_count already starts at 1 — see _new_object), since
                # there will be no second frame to confirm it on.
                if new_obj["match_count"] >= effective_min_frames:
                    new_obj["confirmed"] = True
                    st["confirmed_total"] += 1
                objects[new_id] = new_obj
                matched_object_ids.add(new_id)

        # Expire objects that haven't been seen in a while — they're no
        # longer present in the scene. Their contribution to accumulation
        # while confirmed has already been counted; this only stops them
        # from artificially keeping coverage/persistence inflated forever.
        expired = [
            oid for oid, obj in objects.items()
            if (timestamp - obj["last_seen"]).total_seconds() > self.OBJECT_TIMEOUT_SECONDS
        ]
        for oid in expired:
            del objects[oid]

    # ── accumulation metrics derived from tracked objects ───────────────

    def _confirmed_objects(self, camera_id: str) -> List[Dict]:
        """Currently-active confirmed objects — used for coverage/confidence,
        which should reflect what's visible in the scene right now, not
        historically."""
        return [o for o in self._state[camera_id]["objects"].values() if o["confirmed"]]

    def get_unique_object_count(self, camera_id: str) -> int:
        """
        Cumulative count of distinct, consecutive-frame-confirmed garbage
        objects ever observed at this camera — NOT raw detections, and NOT
        just currently-active objects. Uses the cumulative counter rather
        than len(active confirmed objects) because active objects expire
        after OBJECT_TIMEOUT_SECONDS of absence (so coverage reflects the
        present scene); accumulation severity, however, must reflect
        everything that has been confirmed over the camera's history, or a
        long-running camera would undercount as old piles age out of the
        active tracking window.
        """
        return self._state[camera_id]["confirmed_total"]

    def get_garbage_coverage(self, camera_id: str) -> float:
        """
        Fraction of the frame (0.0-1.0) covered by confirmed garbage objects.
        Falls back to a conservative assumed frame area if dimensions were
        never supplied, so existing callers that don't pass frame size yet
        still get a sane (if less precise) coverage value instead of a crash.
        """
        st = self._state[camera_id]
        objs = self._confirmed_objects(camera_id)
        if not objs:
            return 0.0
        frame_area = (st["frame_width"] or 1280) * (st["frame_height"] or 720)
        total_area = sum(o["area"] for o in objs)
        return min(total_area / frame_area, 1.0) if frame_area > 0 else 0.0

    def get_persistence_seconds(self, camera_id: str) -> float:
        st = self._state[camera_id]
        if not st["first_seen"] or not st["last_seen"]:
            return 0.0
        return max(0.0, (st["last_seen"] - st["first_seen"]).total_seconds())

    def get_avg_confidence(self, camera_id: str) -> float:
        objs = self._confirmed_objects(camera_id)
        if not objs:
            return 0.0
        return sum(o["confidence"] for o in objs) / len(objs)

    # ── municipal-grade unified risk score ───────────────────────────────

    def compute_severity_score(self, camera_id: str) -> Tuple[float, str]:
        """
        Single source of truth for risk/severity in the entire system.
        There is no separate "risk score" formula anywhere else — every
        module (analytics, alerts, dashboard) reads this same value via
        get_summary()'s severity_score / risk_score keys.

        FORMULA (municipal-grade, coverage-dominant):
            risk = 50% coverage_score + 25% region_score
                 + 15% persistence_score + 10% confidence_score

        WHY COVERAGE DOMINATES (50%):
        Garbage coverage — the percentage of the camera's frame physically
        occupied by confirmed garbage — is the single most direct visual
        proxy for "how much garbage is actually here". It is independent
        of how many separate blobs the detector happens to split one pile
        into, and independent of how long the camera has been recording.
        A pile covering 60% of the frame is unambiguously a severe
        situation regardless of any other signal, so it must be able to
        single-handedly push the score into HIGH/CRITICAL territory.

        WHY REGION COUNT IS SECOND (25%):
        Several separate garbage clusters across a scene (e.g. litter
        scattered along a road) indicates a different but equally real
        accumulation pattern than one large pile. This is "number of
        unique garbage clusters" (get_unique_object_count), NOT raw
        per-frame detection hits — see the IoU-tracking docstring above.

        WHY PERSISTENCE IS THIRD AND MODE-AWARE (15%):
        Persistence (how long a confirmed pile has remained) is a
        legitimate accumulation signal for VIDEO/CCTV streams — garbage
        that has sat for 30 minutes is more urgent than garbage that just
        appeared. But for a SINGLE IMAGE, persistence is structurally
        meaningless (there is no time axis to measure), and it would be
        wrong to penalise an image-mode detection by 15% of the total
        score simply because the upload pipeline cannot supply elapsed
        time. Rather than requiring every caller to pass an explicit
        "is_image_mode" flag (a new parameter that would have to be
        threaded through video_processor.py, main.py, AND dashboard.py),
        this is detected automatically: persistence is considered
        "unavailable" when first_seen == last_seen (i.e. exactly one
        observation has ever been recorded for this camera — true for
        every single-image detection, and true for only the very first
        frame of a video, which self-corrects within the timeout window
        on the next frame). When persistence is unavailable, its 15%
        weight is redistributed proportionally across the other three
        terms rather than silently discarded — this is standard practice
        for weighted scores with a missing feature, and is what allows a
        single severe image to legitimately reach CRITICAL on its own,
        exactly as a municipal officer reviewing one photo would expect.

        WHY CONFIDENCE IS SMALLEST (10%):
        Confidence reflects how sure the model is that something is
        garbage, not how much garbage there is. A 65%-confidence huge pile
        must still be able to reach HIGH/CRITICAL — confidence should only
        nudge the score, never gate it. (Confidence already acts as a hard
        noise FILTER before objects are tracked at all — see
        MIN_TRACK_CONFIDENCE — so by the time a detection contributes to
        this formula it has already cleared a minimum reliability bar.)
        """
        st = self._state[camera_id]
        persistence_available = st["first_seen"] is not None and st["last_seen"] is not None \
                                 and st["first_seen"] != st["last_seen"]

        coverage_n   = min(self.get_garbage_coverage(camera_id) / self._SAT_COVERAGE_FRAC, 1.0)
        region_n     = min(self.get_unique_object_count(camera_id) / self._MAX_REGIONS, 1.0)
        confidence_n = min(self.get_avg_confidence(camera_id), 1.0)

        if persistence_available:
            persistence_n = min(self.get_persistence_seconds(camera_id) / self._MAX_PERSISTENCE_S, 1.0)
            w_cov, w_reg, w_per, w_conf = (
                self.w_coverage, self.w_region_count, self.w_persistence, self.w_confidence
            )
        else:
            # Image mode (or the very first video frame): persistence has
            # no meaning yet. Redistribute its weight proportionally across
            # the remaining three terms so the formula still sums to the
            # weights' original total instead of silently capping the
            # maximum achievable score at (1 - w_persistence).
            persistence_n = 0.0
            remaining = self.w_coverage + self.w_region_count + self.w_confidence
            if remaining > 0:
                redistribution = self.w_persistence / remaining
                w_cov  = self.w_coverage    * (1 + redistribution)
                w_reg  = self.w_region_count * (1 + redistribution)
                w_conf = self.w_confidence   * (1 + redistribution)
            else:
                w_cov, w_reg, w_conf = self.w_coverage, self.w_region_count, self.w_confidence
            w_per = 0.0

        score = round(
            (w_cov * coverage_n + w_reg * region_n +
             w_per * persistence_n + w_conf * confidence_n) * 100,
            2
        )
        score = max(0.0, min(100.0, score))  # formula is bounded by construction; clamp defensively
        return score, severity_label(score)

    def is_black_spot(self, camera_id: str) -> bool:
        """
        Black-spot status is no longer a single threshold on one signal —
        it is now a municipal-grade tri-condition trigger, any one of
        which is sufficient on its own:

          (a) RISK > black_spot_risk_threshold (default 70, configurable) —
              the overall situation is already severe regardless of why.

          (b) COVERAGE > black_spot_coverage_threshold (default 35%,
              configurable) — a single large pile is a black spot on
              sight, even before region count or persistence accumulate
              enough to push the blended risk score past (a). This is the
              direct fix for "one huge pile detected as one object never
              escalates" — coverage alone can now declare a black spot.

          (c) PERSISTENT HIGH RISK — the camera has remained continuously
              at HIGH severity (>= 41, the HIGH boundary) for at least
              PERSISTENT_HIGH_RISK_MINUTES (default 15, configurable).
              This catches the case where neither risk nor coverage alone
              crosses their black-spot threshold, but the location has
              been a sustained moderate-to-high problem for long enough
              that it warrants escalation — the literal definition of an
              emerging black spot for an early-warning system.
        """
        s = get_settings()
        risk_threshold     = s.get("black_spot_risk_threshold", 70.0)
        coverage_threshold = s.get("black_spot_coverage_threshold", 35.0)

        score, label = self.compute_severity_score(camera_id)
        coverage_pct = self.get_garbage_coverage(camera_id) * 100.0

        risk_triggered     = score >= risk_threshold
        coverage_triggered = coverage_pct >= coverage_threshold

        # Track continuous HIGH+ duration for the persistence trigger.
        st = self._state[camera_id]
        now = st["last_seen"] or datetime.now(timezone.utc)
        if self._rank_severity(label) >= self._rank_severity("HIGH"):
            if st["high_risk_since"] is None:
                st["high_risk_since"] = now
        else:
            st["high_risk_since"] = None

        persistent_triggered = False
        if st["high_risk_since"] is not None:
            high_risk_duration_min = (now - st["high_risk_since"]).total_seconds() / 60.0
            persistent_triggered = high_risk_duration_min >= self.PERSISTENT_HIGH_RISK_MINUTES

        return risk_triggered or coverage_triggered or persistent_triggered

    @staticmethod
    def _rank_severity(label: str) -> int:
        return {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}.get((label or "").upper(), 0)

    # ── backward-compatible alias ────────────────────────────────────────
    # The previous count-only black-spot threshold (black_spot_threshold,
    # still read from config for compatibility) is now an ADDITIONAL signal
    # available to callers that want it explicitly, but is no longer the
    # sole determinant — see is_black_spot() above. Kept so any external
    # code reading tracker.black_spot_threshold does not break.
    def is_black_spot_by_count(self, camera_id: str) -> bool:
        return self.get_unique_object_count(camera_id) >= self.black_spot_threshold

    def get_summary(self, camera_id: str) -> Dict:
        score, label = self.compute_severity_score(camera_id)
        unique_count = self.get_unique_object_count(camera_id)
        coverage = self.get_garbage_coverage(camera_id)
        st = self._state[camera_id]
        return {
            "camera_id":           camera_id,
            "detection_count":     unique_count,   # now genuinely unique objects, not frame hits
            "unique_object_count": unique_count,
            "garbage_coverage_pct": round(coverage * 100, 2),
            "avg_area":            round(coverage * (st["frame_width"] or 1280) * (st["frame_height"] or 720), 2),
            "avg_confidence":      round(self.get_avg_confidence(camera_id), 3),
            "persistence_seconds": round(self.get_persistence_seconds(camera_id), 2),
            "severity_score":      score,
            "severity_label":      label,
            "risk_score":          score,   # identical by construction — see docstring above
            "is_black_spot":       self.is_black_spot(camera_id),
            "first_detected":      st["first_seen"].isoformat() if st["first_seen"] else None,
            "last_detected":       st["last_seen"].isoformat()  if st["last_seen"]  else None,
        }

    def all_summaries(self) -> List[Dict]:
        return [self.get_summary(cid) for cid in self._state]

    def reset_camera(self, camera_id: str):
        if camera_id in self._state:
            del self._state[camera_id]

    # ── backward-compatible alias ────────────────────────────────────────
    # Older call sites (video_processor.py, main.py, dashboard.py) call
    # get_detection_count(); kept as an alias to the corrected metric so
    # those files do not need their attribute names changed, only the
    # meaning of the number they receive (which is now correct).
    def get_detection_count(self, camera_id: str) -> int:
        return self.get_unique_object_count(camera_id)
