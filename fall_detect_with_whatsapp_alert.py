import argparse, time, sys, math, threading, queue, json, os
from collections import deque, defaultdict
from typing import Dict, Deque, Tuple, List, Optional

import cv2
import numpy as np
from ultralytics import YOLO  # supports pose + tracking internally

# Try loading .env if present (optional)
try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except Exception:
    pass

# -----------------------------
# Twilio WhatsApp sender (now supports media_url)
# -----------------------------
class WhatsAppAlertSender:
    def __init__(
        self,
        sid: str,
        token: str,
        to_whatsapp: str,
        from_whatsapp: Optional[str] = None,
        messaging_service_sid: Optional[str] = None,
        enabled: bool = True,
    ):
        self.enabled = enabled and bool(sid and token and to_whatsapp and (from_whatsapp or messaging_service_sid))
        self.sid = sid
        self.token = token
        self.from_whatsapp = from_whatsapp
        self.messaging_service_sid = messaging_service_sid
        self.to_whatsapp = to_whatsapp

        self.q: "queue.Queue[Tuple[str, Optional[str]]]" = queue.Queue(maxsize=256)  # (body, media_url)
        self._stop = threading.Event()
        self._thr: Optional[threading.Thread] = None
        self._client = None
        self._Client = None

        if self.enabled:
            try:
                from twilio.rest import Client  # lazy import
                self._Client = Client
            except Exception as e:
                print(f"[WARN] Twilio not available ({e}). WhatsApp alerts disabled.", flush=True)
                self.enabled = False

        if self.enabled:
            self._thr = threading.Thread(target=self._worker, daemon=True)
            self._thr.start()

    def _worker(self):
        client = self._Client(self.sid, self.token)
        self._client = client
        while not self._stop.is_set():
            try:
                body, media_url = self.q.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                kwargs = {"body": body, "to": self.to_whatsapp}
                if self.messaging_service_sid:
                    kwargs["messaging_service_sid"] = self.messaging_service_sid
                else:
                    kwargs["from_"] = self.from_whatsapp

                if media_url:
                    # Twilio expects a list for media_url
                    kwargs["media_url"] = [media_url]

                client.messages.create(**kwargs)
                print("[WHATSAPP] message sent", flush=True)
            except Exception as e:
                err = str(e)
                print(f"[WHATSAPP][ERROR] {err}", flush=True)
                if "63007" in err or "Channel" in err:
                    print(
                        "[HINT] 63007 means the 'From' is not a WhatsApp sender.\n"
                        " - Sandbox: --tw-from whatsapp:+14155238886 and recipient must join sandbox.\n"
                        " - Production: use a WhatsApp-enabled sender or a Messaging Service SID.",
                        flush=True
                    )

    def send(self, text: str, media_url: Optional[str] = None):
        if not self.enabled:
            return
        # keep newest alerts if queue fills
        try:
            self.q.put_nowait((text, media_url))
        except queue.Full:
            try:
                _ = self.q.get_nowait()
            except queue.Empty:
                pass
            try:
                self.q.put_nowait((text, media_url))
            except queue.Full:
                pass

    def close(self):
        if not self.enabled:
            return
        self._stop.set()
        if self._thr:
            self._thr.join(timeout=2.0)

# -----------------------------
# Helper math
# -----------------------------
def angle_from_vertical(p_shoulder_mid, p_hip_mid) -> float:
    """Returns torso tilt angle (deg) from vertical. 0=vertical, 90=horizontal."""
    dx = p_shoulder_mid[0] - p_hip_mid[0]
    dy = p_shoulder_mid[1] - p_hip_mid[1]
    vec = np.array([dx, dy], dtype=np.float32)
    if np.linalg.norm(vec) < 1e-6:
        return 0.0
    v = np.array([0.0, -1.0], dtype=np.float32)
    cosang = np.clip(np.dot(vec/np.linalg.norm(vec), v), -1.0, 1.0)
    ang = math.degrees(math.acos(cosang))
    return float(ang)

def moving_variance(xs: List[float]) -> float:
    if not xs:
        return 0.0
    arr = np.array(xs, dtype=np.float32)
    return float(np.var(arr))

# -----------------------------
# Keypoint utilities (COCO 17)
# -----------------------------
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12

def kp_midpoint(kps: np.ndarray, i: int, j: int) -> Optional[Tuple[float,float]]:
    if kps is None or len(kps) < max(i,j)+1:
        return None
    xi, yi, ci = kps[i]
    xj, yj, cj = kps[j]
    if ci < 0.1 or cj < 0.1:
        return None
    return ((xi + xj) / 2.0, (yi + yj) / 2.0)

# -----------------------------
# Per-track temporal buffer
# -----------------------------
class TrackBuffer:
    def __init__(self, win: int = 24):
        self.win = win
        self.t = deque(maxlen=win)
        self.ang = deque(maxlen=win)
        self.hip_y = deque(maxlen=win)
        self.hw = deque(maxlen=win)

    def push(self, ts, angle_deg, hip_y, hw_ratio):
        self.t.append(ts)
        self.ang.append(angle_deg)
        self.hip_y.append(hip_y)
        self.hw.append(hw_ratio)

    def features(self):
        if len(self.t) < 3:
            return {"angle": 0.0, "vel": 0.0, "hw_min": 999.0, "hw_drop": 0.0, "stillness": 999.0}
        dy = np.diff(np.array(self.hip_y, dtype=np.float32))
        dt = np.diff(np.array(self.t, dtype=np.float32))
        vel_y = 0.0
        if np.all(dt > 1e-6):
            vy = dy / dt
            vel_y = float(np.percentile(vy, 80))
        hw_arr = np.array(self.hw, dtype=np.float32)
        hw_min = float(np.min(hw_arr))
        hw_drop = float((hw_arr[0] - hw_min) / max(hw_arr[0], 1e-6))
        stillness = moving_variance(list(self.hip_y)[-6:])
        angle_now = float(self.ang[-1])
        return {"angle": angle_now, "vel": vel_y, "hw_min": hw_min, "hw_drop": hw_drop, "stillness": stillness}

# -----------------------------
# Fall decision (heuristic)
# -----------------------------
class FallDecider:
    def __init__(self,
                 angle_th: float = 50.0,
                 vel_th: float = 0.06,
                 hw_drop_th: float = 0.10,
                 stillness_th: float = 5.0,
                 min_confirm_frames: int = 6,
                 frame_height: int = 1080):
        self.angle_th = angle_th
        self.vel_th = vel_th
        self.hw_drop_th = hw_drop_th
        self.stillness_th = stillness_th
        self.min_confirm_frames = min_confirm_frames
        self.frame_height = frame_height
        self._confirm: Dict[int, int] = defaultdict(int)

    def decide(self, tid: int, feats: Dict) -> bool:
        vel_norm = feats["vel"] / max(self.frame_height, 1)
        angle_ok = feats["angle"] >= self.angle_th
        vel_ok   = vel_norm >= self.vel_th
        hw_ok    = feats["hw_drop"] >= self.hw_drop_th
        still_ok = feats["stillness"] <= self.stillness_th
        vote = (angle_ok and vel_ok and hw_ok) or (angle_ok and hw_ok and still_ok)
        if vote:
            self._confirm[tid] += 1
        else:
            self._confirm[tid] = 0
        return self._confirm[tid] >= self.min_confirm_frames

# -----------------------------
# Snapshot helper
# -----------------------------
def save_fall_snapshot(frame_bgr: np.ndarray,
                       box_xyxy,
                       text: str,
                       out_dir: str,
                       tid: int,
                       ts: float) -> Tuple[str, str]:
    """
    Saves an annotated JPG into out_dir and returns (filepath, filename).
    """
    os.makedirs(out_dir, exist_ok=True)
    x1, y1, x2, y2 = [int(v) for v in box_xyxy]
    img = frame_bgr.copy()
    # draw red box + label
    cv2.rectangle(img, (x1, y1), (x2, y2), (0,0,255), 2)
    cv2.putText(img, text, (max(0, x1), max(0, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2, cv2.LINE_AA)

    fname = f"fall_tid{tid}_{int(ts)}.jpg"
    fpath = os.path.join(out_dir, fname)
    cv2.imwrite(fpath, img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return fpath, fname

# -----------------------------
# Main runner
# -----------------------------
def run(args):
    # WhatsApp sender (env overrides if set)
    sid = args.tw_sid or os.getenv("TWILIO_ACCOUNT_SID", "")
    tok = args.tw_token or os.getenv("TWILIO_AUTH_TOKEN", "")
    from_wa = args.tw_from or os.getenv("TWILIO_WHATSAPP_FROM", "")
    to_wa   = args.tw_to or os.getenv("TWILIO_WHATSAPP_TO", "")
    msid    = args.tw_msid or os.getenv("TWILIO_MESSAGING_SERVICE_SID", "")

    wa_sender = WhatsAppAlertSender(
        sid=sid,
        token=tok,
        from_whatsapp=from_wa if from_wa else None,
        messaging_service_sid=msid if msid else None,
        to_whatsapp=to_wa,
        enabled=args.whatsapp
    )

    # Pose model
    model = YOLO(args.pose_model)

    # Video
    cap = cv2.VideoCapture(args.source)
    if args.source.startswith("rtsp://"):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    if not cap.isOpened():
        print(f"ERROR: cannot open source: {args.source}", file=sys.stderr)
        sys.exit(1)

    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    decider = FallDecider(angle_th=args.angle_th,
                          vel_th=args.vel_th,
                          hw_drop_th=args.hw_drop,
                          stillness_th=args.stillness,
                          min_confirm_frames=args.confirm_frames,
                          frame_height=h)

    buffers: Dict[int, TrackBuffer] = defaultdict(lambda: TrackBuffer(win=args.window))
    tracker_cfg = "bytetrack.yaml"
    last_alert_ts: Dict[int, float] = defaultdict(lambda: 0.0)

    out_writer = None
    if args.save_video:
        os.makedirs(os.path.dirname(args.save_video) or ".", exist_ok=True)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
        fps_in = cap.get(cv2.CAP_PROP_FPS)
        if not fps_in or fps_in <= 1.0 or np.isnan(fps_in):
            fps_in = 25.0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_writer = cv2.VideoWriter(args.save_video, fourcc, float(fps_in), (w, h))
        if not out_writer.isOpened():
            print(f"ERROR: could not open VideoWriter for '{args.save_video}'", file=sys.stderr)
            sys.exit(2)

    print("Starting… Press Q to quit.")
    fps_tick = time.time()
    frame_count = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ts = time.time()
        frame_count += 1

        results = model.track(
            source=frame,
            stream=True,
            tracker=tracker_cfg,
            persist=True,
            verbose=False,
            conf=args.det_conf,
            iou=args.det_iou,
            max_det=50,
            device=args.device
        )

        try:
            res = next(results)
        except StopIteration:
            continue

        if res.boxes is not None and res.keypoints is not None:
            boxes = res.boxes.xyxy.cpu().numpy() if res.boxes.xyxy is not None else []
            ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else []
            kps = res.keypoints.data.cpu().numpy() if res.keypoints.data is not None else []

            for i in range(len(ids)):
                tid = int(ids[i])
                if tid < 0 or i >= len(kps):
                    continue
                box = boxes[i]
                kpi = kps[i]

                shoulder = kp_midpoint(kpi, L_SHOULDER, R_SHOULDER)
                hip = kp_midpoint(kpi, L_HIP, R_HIP)
                if shoulder is None or hip is None:
                    continue

                angle = angle_from_vertical(shoulder, hip)

                x1, y1, x2, y2 = box
                bw = max(x2 - x1, 1.0)
                bh = max(y2 - y1, 1.0)
                hw_ratio = bh / bw

                buffers[tid].push(ts, angle, hip_y=hip[1], hw_ratio=hw_ratio)
                feats = buffers[tid].features()
                fall_now = decider.decide(tid, feats)

                if fall_now and (ts - last_alert_ts[tid] > args.cooldown):
                    last_alert_ts[tid] = ts
                    alert = {
                        "track_id": tid,
                        "ts": ts,
                        "angle_deg": round(feats["angle"], 2),
                        "vel_norm_h": round(feats["vel"]/max(h,1), 4) if h else 0.0,
                        "hw_drop": round(feats["hw_drop"], 3),
                        "still_var": round(feats["stillness"], 2),
                        "source": args.source
                    }
                    msg = json.dumps(alert)
                    print("[FALL]", msg, flush=True)

                    # --- Save snapshot & send media URL (if media_base provided) ---
                    media_url = None
                    if args.media_base:
                        # Label only shows ID (no angles etc.)
                        label = f"ID:{tid}"
                        fpath, fname = save_fall_snapshot(
                            frame_bgr=frame, box_xyxy=box, text=label,
                            out_dir=args.media_dir, tid=tid, ts=ts
                        )
                        # Public URL: <media_base>/<filename>
                        media_url = f"{args.media_base.rstrip('/')}/{fname}"

                    if args.whatsapp:
                        # Send ONLY person id and time in the text body
                        human = (
                            "⚠️ *FALL DETECTED*\n"
                            f"ID: {alert['track_id']}\n"
                            f"Time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(alert['ts']))}"
                        )
                        wa_sender.send(human, media_url=media_url)

                # Draw overlay for UI
                color = (0, 255, 0)
                if ts - last_alert_ts[tid] < 2.0:
                    color = (0, 0, 255)
                x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"ID {tid} ang:{angle:.1f}", (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
                cv2.line(frame, (int(hip[0]), int(hip[1])),
                         (int(shoulder[0]), int(shoulder[1])), color, 2)

        if args.show:
            cv2.imshow("Fall Detection", frame)
            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                break
        if out_writer:
            out_writer.write(frame)

        if frame_count % 60 == 0:
            now = time.time()
            fps = 60.0 / (now - fps_tick + 1e-6)
            fps_tick = now
            print(f"[INFO] ~{fps:.1f} FPS", flush=True)

    cap.release()
    if out_writer:
        out_writer.release()
    if args.show:
        cv2.destroyAllWindows()
    wa_sender.close()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video file path or RTSP URL")
    ap.add_argument("--pose-model", default="yolov8s-pose.pt",
                    help="Ultralytics pose model: yolov8n/s/m/l/x-pose.pt")
    ap.add_argument("--device", default="cpu", help="CUDA device id or 'cpu'")
    ap.add_argument("--window", type=int, default=24, help="temporal window (frames)")
    ap.add_argument("--angle-th", type=float, default=55, help="min torso angle from vertical (deg)")
    ap.add_argument("--vel-th", type=float, default=0.03, help="min downward vel (frameHeight/s)")
    ap.add_argument("--hw-drop", type=float, default=0.15, help="min fractional drop in H/W")
    ap.add_argument("--stillness", type=float, default=15.0, help="max hip-y variance to consider 'still'")
    ap.add_argument("--confirm-frames", type=int, default=3, help="N frames to confirm a fall")
    ap.add_argument("--cooldown", type=float, default=30.0, help="seconds to suppress repeated alerts per ID")
    ap.add_argument("--det-conf", type=float, default=0.35, help="detector confidence")
    ap.add_argument("--det-iou", type=float, default=0.5, help="NMS IoU")
    ap.add_argument("--show", action="store_true", help="display window")
    ap.add_argument("--save-video", default="./annotated/out.mp4", help="path to write annotated mp4")

    # ---- Twilio WhatsApp config (defaults empty; read from env/.env) ----
    ap.add_argument("--whatsapp", action="store_true", default=False, help="enable WhatsApp alerts")
    ap.add_argument("--tw-sid", default="", help="Twilio Account SID (leave blank to read from env)")
    ap.add_argument("--tw-token", default="", help="Twilio Auth Token (leave blank to read from env)")
    ap.add_argument("--tw-from", default="",
                    help="From (Sandbox 'whatsapp:+14155238886' or your WA-enabled sender). Blank = env")
    ap.add_argument("--tw-to",   default="",
                    help="To (recipient, must include 'whatsapp:'). Blank = env")
    ap.add_argument("--tw-msid", default="",
                    help="Messaging Service SID with a WhatsApp sender attached (overrides --tw-from). Blank = env")

    # ---- Media hosting (serve with http.server + ngrok) ----
    ap.add_argument("--media-dir", default="snapshots", help="folder to write snapshot JPGs")
    ap.add_argument("--media-base", default="", help="public HTTPS base URL (e.g. https://xxx.ngrok-free.app)")

    args = ap.parse_args()
    run(args)
