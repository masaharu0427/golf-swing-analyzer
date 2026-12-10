"""ゴルフスイング分析の解析・描画処理（画面に依存しない部分）。"""
from __future__ import annotations
import copy
import hashlib
import io
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unicodedata
import urllib.request
import uuid
import zipfile

from cpu_limits import configure_threads

# Match thread pools to the CPUs the container may use (see cpu_limits.py).
CPU_THREADS = configure_threads()  # Must run before cv2 / numpy are imported.
FFMPEG_THREADS = str(CPU_THREADS)

import cv2  # noqa: E402
import imageio_ffmpeg  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont, ImageOps  # noqa: E402

cv2.setNumThreads(CPU_THREADS)


P_CODES = [f"P{i}" for i in range(1, 11)]
PHASE_NOTE_MAX_CHARS = 100
DEFAULT_PHASE_NOTE_POSITION = (.5, .95)
PHASE_NOTE_SIZES = list(range(70, 151, 10))
DEFAULT_PHASE_NOTE_SIZE = 100
DEFAULT_PHASE_NOTE_COLOR = "#FFFFFF"
P_NAMES = dict(zip(P_CODES, ["アドレス", "テイクバック", "ハーフウェイバック", "トップ", "リード腕が水平（ダウンスイング）", "デリバリー", "インパクト", "フォロー", "ハイフォロー", "フィニッシュ"]))
LINE_NAMES = {"head":"頭の円（追従＋P1基準）", "spine":"胸と腰の中心線（前傾角）", "tilt":"胸と腰の傾き（正面）", "shoulders":"両肩のライン", "shaft":"シャフトプレーン", "hip":"ヒップライン", "ankles":"両足首の垂線", "vertical":"腰中心の垂直基準線", "back_vertical":"垂直基準線（身長程度）", "hip_right_knee":"腰の中心〜右ひざの中心"}
COLORS = {"head":"#43D9E6", "spine":"#FFFF00", "tilt":"#FFA500", "shoulders":"#0FDE32", "shaft":"#FFFFFF", "hip":"#FFCC55", "ankles":"#FFFF00", "vertical":"#43D9E6", "back_vertical":"#FFFFFF", "hip_right_knee":"#FFFF00"}
LINE_NAMES["right_leg_outer"] = "右脚の外側（P1基準線）"
COLORS["right_leg_outer"] = "#1BC4D4"
REAR_ONLY_LINES = ("back_vertical", "hip_right_knee")
LINE_NAMES["pelvis_circle"] = "骨盤中心の動き"
COLORS["pelvis_circle"] = "#FF9500"
LINE_NAMES["right_knee_circle"] = "右ひざの左右・上下の動き（円）"
COLORS["right_knee_circle"] = "#FFFFFF"
LINE_NAMES["left_knee_circle"] = "左ひざの左右・上下の動き（円）"
COLORS["left_knee_circle"] = "#FFFFFF"
KNEE_LANDMARKS = {"right_knee": ("rk", 26), "left_knee": ("lk", 25)}
SWAY_CIRCLE_POINTS = {"pelvis_circle": ("pelvis", "hip", .045),
                      **{f"{guide}_circle": (guide, key, .035)
                         for guide, (key, _) in KNEE_LANDMARKS.items()}}
THIN_DEFAULT_LINES = {"head", "ankles", "hip", "vertical", "shaft", *SWAY_CIRCLE_POINTS}
DEFAULT_TARGET_SIDE = "右"
FRONT_ONLY_LINES = ("right_leg_outer", "right_knee_circle", "left_knee_circle")
DEFAULT_LINES = ["head", "spine", "shoulders", "shaft", "hip", *REAR_ONLY_LINES, "pelvis_circle"]
FRONT_DEFAULT_LINES = ["tilt", "shoulders", "ankles", "pelvis_circle"]
SHOULDER_POSITIONS = {"front": ["P1", "P7"], "back": ["P4", "P8", "P9"]}
PELVIS_RANGES = {
    "male": {
        "P2": (-3.3, 0.3), "P3": (-4.3, 0.3), "P4": (-2.5, 2.5),
        "P5": (3.3, 8.4), "P6": (7.6, 12.7), "P7": (9.4, 15.0),
        "P8": (10.9, 16.5),
    },
    "female": {
        "P2": (-3.0, 0.5), "P3": (-3.8, 0.8), "P4": (-2.3, 1.3),
        "P5": (2.0, 6.6), "P6": (5.8, 10.4), "P7": (6.9, 11.9),
        "P8": (7.6, 12.7),
    },
    "male_driver": {
        "P2": (-5.6, -1.5), "P3": (-6.3, -1.8), "P4": (-4.3, 1.3),
        "P5": (1.5, 8.1), "P6": (5.3, 13.5), "P7": (7.1, 15.7),
        "P8": (8.6, 18.3),
    },
    "female_driver": {
        "P2": (-5.1, -1.5), "P3": (-5.8, -1.8), "P4": (-4.6, -0.5),
        "P5": (1.0, 5.1), "P6": (4.6, 9.7), "P7": (5.6, 11.7),
        "P8": (6.4, 14.0),
    },
}
PELVIS_PROFILE_LABELS = {
    "male": "男性アイアン", "female": "女性アイアン",
    "male_driver": "男性ドライバー", "female_driver": "女性ドライバー",
}
RIGHT_LEG_POINTS = ("right_ankle_outer", "right_thigh_outer")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"


def run_ffmpeg(args: list[str], timeout: int = 240) -> None:
    result = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *map(str, args)], capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError("動画の変換に失敗しました。\n" + result.stderr.decode("utf-8", errors="replace")[-1800:])


def video_info(path: str | Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("動画を開けませんでした。端末内に保存したMP4動画を選び直してください。")
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, _ = cap.read()
        if not ok or w <= 0 or h <= 0 or not math.isfinite(fps) or fps <= 0 or n < 2:
            raise ValueError("動画の映像や長さを取得できませんでした。別のMP4動画をお試しください。")
        return {"width": w, "height": h, "fps": fps, "frames": n, "seconds": n/fps}
    finally:
        cap.release()


VIDEO_FPS_FILTER = "fps='min(source_fps,60)':start_time=0"


def normalize_video(src: Path, dest: Path, max_side: int | None = 960) -> dict:
    filters = VIDEO_FPS_FILTER
    pixel_format = "yuv444p"
    if max_side is not None:
        scale = f"scale=w='min({max_side},iw)':h='min({max_side},ih)':force_original_aspect_ratio=decrease:force_divisible_by=2"
        filters = scale + "," + filters
        pixel_format = "yuv420p"
    run_ffmpeg(["-i", src, "-map", "0:v:0", "-vf", filters, "-an", "-c:v", "libx264",
                "-preset", "veryfast", "-crf", "20", "-pix_fmt", pixel_format, "-movflags",
                "+faststart", "-threads", FFMPEG_THREADS, dest])
    return video_info(dest)


def prepare_original_export(job: dict, uploaded=None) -> tuple[Path, dict]:
    folder = Path(job["folder"])
    normalized = folder / "original_for_export.mp4"
    if normalized.is_file():
        return normalized, video_info(normalized)

    temporary_source = None
    try:
        source = next(folder.glob("source.*"), None) if not job.get("original_sha256") else None
        if source is None and uploaded is None:
            raise ValueError("解析に使った動画と同じ元動画を選んでください。")
        if source is None:
            buffer = uploaded.getbuffer()
            if hashlib.sha256(buffer).hexdigest() != job.get("original_sha256"):
                raise ValueError("解析に使った元動画と一致しません。縮小して送信したときと同じファイルを選んでください。")
            temporary_source = source = folder / "original_upload"
            source.write_bytes(buffer)
        info = normalize_video(source, normalized, None)
        analysis = job["info"]
        if (not math.isclose(info["fps"], analysis["fps"], abs_tol=.01)
                or info["frames"] != analysis["frames"]):
            raise ValueError("元動画と解析用動画のコマが一致しないため、縮小版で保存してください。")
        return normalized, info
    except Exception:
        normalized.unlink(missing_ok=True)
        raise
    finally:
        if temporary_source is not None:
            temporary_source.unlink(missing_ok=True)


def ensure_model() -> Path:
    folder = Path(os.environ.get("GOLF_MODEL_DIR", str(Path.home()/".cache"/"golf_pose_simple")))
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "pose_landmarker_heavy.task"
    if target.exists() and target.stat().st_size > 1_000_000:
        return target
    tmp = folder / (uuid.uuid4().hex + ".part")
    try:
        request = urllib.request.Request(MODEL_URL, headers={"User-Agent":"GolfSwingSimple/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
        if tmp.stat().st_size < 1_000_000:
            raise ValueError("AIモデルのダウンロードが完了しませんでした。")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def pose_to_dict(lm, width: int, height: int) -> dict:
    point = lambda i: [float(lm[i].x), float(lm[i].y)]
    mid = lambda i,j: [(lm[i].x+lm[j].x)/2, (lm[i].y+lm[j].y)/2]
    # 鼻だけでなく両耳も使い、正面・後方で頭の中心が極端にずれないようにする。
    head = [(lm[0].x+lm[7].x+lm[8].x)/3, (lm[0].y+lm[7].y+lm[8].y)/3]
    ear_width = math.hypot(lm[7].x-lm[8].x, (lm[7].y-lm[8].y)*height/width)
    left_hip, right_hip = point(23), point(24)
    left_ankle, right_ankle = point(27), point(28)
    pose = {"head":head, "radius":max(.018, min(.10, ear_width*.75)), "ls":point(11), "rs":point(12), "sh":mid(11,12), "hip":mid(23,24), "wr":mid(15,16), "la":left_ankle, "ra":right_ankle}
    wrist_visibilities = [float(lm[i].visibility) for i in (15, 16)]
    pose.update(lw=point(15), rw=point(16), wrist_visibility=max(wrist_visibilities),
                larm_visibility=min(float(lm[i].visibility) for i in (11, 15)),
                rarm_visibility=min(float(lm[i].visibility) for i in (12, 16)))
    if max(wrist_visibilities) >= .35:
        # Give the more visible wrist extra weight when the other hand is occluded.
        left_weight, right_weight = (max(.20, v) for v in wrist_visibilities)
        pose["tracked_wr"] = [
            (left * left_weight + right * right_weight) / (left_weight + right_weight)
            for left, right in zip(pose["lw"], pose["rw"])
        ]
    if all(valid_point(p) for p in (left_hip, right_hip, right_ankle)):
        # Pose landmarks are joint centers. Offset the endpoints toward the
        # outer edge in screen space to give the user an adjustable estimate.
        hip_delta = right_hip[0] - left_hip[0]
        leg_scale = abs(right_ankle[1] - right_hip[1]) * height / width
        side = hip_delta if abs(hip_delta) >= .04 * leg_scale else right_ankle[0] - left_ankle[0]
        outward = 1 if side > 0 else -1
        span = max(abs(hip_delta), .35 * leg_scale)
        for key, point_xy, factor in zip(RIGHT_LEG_POINTS, (right_ankle, right_hip), (.08, .22)):
            x, y = point_xy
            pose[key] = [min(1., max(0., x + outward * span * factor)), y]
    # The midpoint is reliable only when both hip landmarks can be seen.
    pose["pelvis_confidence"] = min(float(lm[i].visibility) for i in (23, 24))
    pose["pelvis_visible"] = pose["pelvis_confidence"] >= .55 and all(
        valid_point(hip) for hip in (left_hip, right_hip)
    )
    for guide, (key, landmark) in KNEE_LANDMARKS.items():
        coordinates = point(landmark)
        pose[key] = coordinates
        pose[f"{guide}_visible"] = float(lm[landmark].visibility) >= .55 and valid_point(coordinates)
    return pose


def analyze_skeleton(path: Path, info: dict, progress=None) -> list:
    # Python側のCPU解析。スマホのWebGL対応には依存しない。
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    options = vision.PoseLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(ensure_model())), running_mode=vision.RunningMode.VIDEO, num_poses=1, min_pose_detection_confidence=.45, min_tracking_confidence=.45)
    cap = cv2.VideoCapture(str(path))
    poses = []
    try:
        with vision.PoseLandmarker.create_from_options(options) as detector:
            i = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), round(i*1000/info["fps"]))
                poses.append(pose_to_dict(result.pose_landmarks[0], info["width"], info["height"]) if result.pose_landmarks else None)
                i += 1
                if progress and (i % 5 == 0 or i == info["frames"]):
                    progress(min(1., i/max(1,info["frames"])), f"骨格解析 {i} / {info['frames']} コマ")
        if not poses:
            raise ValueError("解析対象の映像を読み取れませんでした。")
        return poses
    finally:
        cap.release()


def swing_pose_track(poses: list, fps: float, n: int, aspect: float, left_handed: bool):
    """Build a smoothed, torso-scaled track. Bridge only short tracking gaps."""
    lead, trail = ("r", "l") if left_handed else ("l", "r")
    points = np.full((n, 5, 2), np.nan)
    for i, pose in enumerate(poses[:n]):
        if not pose or pose.get("wrist_visibility", 1.) < .35:
            continue
        values = [
            pose.get("tracked_wr", pose.get("wr")), pose.get("hip"), pose.get("sh"),
            pose.get(lead + "s"), pose.get(trail + "s"),
        ]
        if not all(valid_point(point) for point in values[:3]):
            continue
        points[i, :3] = values[:3]
        for column, side in ((3, lead), (4, trail)):
            shoulder, wrist = values[column], pose.get(side + "w")
            if not valid_point(shoulder):
                continue
            if side + "w" not in pose:
                wrist = values[0]  # Workspace data saved before separate wrists were tracked.
            if valid_point(wrist) and pose.get(side + "arm_visibility", 1.) >= .40:
                points[i, column] = np.subtract(wrist, shoulder)
    points[:, :, 0] *= aspect
    torso = np.linalg.norm(points[:, 1] - points[:, 2], axis=1)
    usable = torso[np.isfinite(torso) & (torso > .03)]
    if not len(usable):
        return None
    scale = float(np.median(usable))
    observed = np.isfinite(points[:, :, 0])
    smooth_radius = max(1, round(fps * .025))
    max_gap = max(1, round(fps * .10))
    weights = np.arange(1, smooth_radius + 2)
    kernel = np.r_[weights, weights[-2::-1]]
    kernel = kernel / kernel.sum()
    for column in range(points.shape[1]):
        valid = np.flatnonzero(observed[:, column])
        for block in np.split(valid, np.flatnonzero(np.diff(valid) > max_gap + 1) + 1):
            if not len(block):
                continue
            span = np.arange(block[0], block[-1] + 1)
            for axis in range(2):
                filled = np.interp(span, block, points[block, column, axis])
                padded = np.pad(filled, smooth_radius, mode="edge")
                points[span, column, axis] = np.convolve(padded, kernel, mode="valid")
    return points / scale, observed[:, 0]


def find_swing_anchors(wrist, height, speed, fps):
    """Look for a rise, a downswing and a follow-through in one tracked segment."""
    n = len(height)
    candidates = np.flatnonzero(
        (height[1:-1] >= height[:-2]) & (height[1:-1] > height[2:]) & (height[1:-1] > .35)
    ) + 1
    best = None
    for top in candidates:
        if top < 3 or n - top < 7:
            continue
        before = np.arange(max(0, top - round(6 * fps)), top - 2)
        low = before[height[before] < .20]
        if not len(low):
            continue
        # Use the last low-hand segment leading to this top, excluding earlier waggles.
        low = np.split(low, np.flatnonzero(np.diff(low) > 1) + 1)[-1]
        baseline = float(np.percentile(height[low], 30))
        settled = low[(height[low] <= baseline + .13) & (speed[low] <= .85)]
        setup = int(settled[-1] if len(settled) else low[0])
        rise = height[top] - height[setup]
        if rise < .58 or top - setup < max(3, round(.12 * fps)):
            continue
        downswing_limit = min(round(3 * fps), max(round(.65 * fps), top - setup))
        after = np.arange(top + 3, min(n - 3, top + downswing_limit))
        if not len(after):
            continue
        # A bottom near address height followed by a clear rise is consistent with impact.
        bottoms = after[
            (height[after] < height[after - 1])
            & (height[after] <= height[after + 1])
            & (height[after] < .25)
            & (height[top] - height[after] >= .55)
        ]
        for strike in bottoms:
            follow_span = min(n, strike + max(5, min(round(2.5 * fps), (strike - top) * 3)))
            follow_rise = np.max(height[strike + 1:follow_span]) - height[strike]
            if follow_rise < .45:
                continue
            attack = float(np.percentile(speed[top:strike + 1], 80))
            release = float(np.percentile(speed[strike:follow_span], 80))
            # The same segment should show a fast return and release near setup.
            delta = np.linalg.norm(wrist[strike] - wrist[setup])
            score = (
                min(rise, 2.5) + min(follow_rise, 2.5)
                + .40 * math.log1p(attack) + .30 * math.log1p(release)
                - .8 * delta - .30 * (strike - top) / fps
            )
            if best is None or score > best[0]:
                best = (score, setup, int(top), int(strike))
    return best


def auto_positions(poses: list, info: dict, left_handed: bool = False) -> tuple[dict, str]:
    n, fps = info["frames"], info["fps"]
    fallback = dict(zip(P_CODES, [round((n - 1) * i / 9) for i in range(10)]))
    track = swing_pose_track(poses, fps, n, info["width"] / info["height"], left_handed)
    if track is None:
        return fallback, "manual"
    points, observed = track
    visible = np.flatnonzero(np.isfinite(points[:, 0, 0]))
    swing = None
    for segment in np.split(visible, np.flatnonzero(np.diff(visible) > 1) + 1):
        if len(segment) < 10:
            continue
        first, last = int(segment[0]), int(segment[-1]) + 1
        wrist, hip = points[first:last, :2].transpose(1, 0, 2)
        height = hip[:, 1] - wrist[:, 1]
        speed = np.linalg.norm(np.gradient(wrist - hip, axis=0), axis=1) * fps
        anchors = find_swing_anchors(wrist, height, speed, fps)
        if anchors and (swing is None or anchors[0] > swing[0][0]):
            swing = anchors, first, height, speed
    if swing is None:
        return fallback, "manual"

    (_, p1, p4, p7), first, height, speed = swing
    arms = points[first:first + len(height), 3:, :]
    # The vertical component comes from the shoulder-to-wrist line in the image.
    arm_level = arms[:, :, 1] / np.maximum(.25, np.linalg.norm(arms, axis=2))
    follow_limit = min(round(5 * fps), max(round(1.1 * fps), 7 * (p7 - p4)))
    post_end = min(len(height), p7 + max(8, follow_limit))
    follow = np.arange(p7 + 1, post_end)
    crest = int(follow[np.argmax(height[follow])])
    if crest < p7 + 3:
        return fallback, "manual"

    # Finish is the first sustained low-motion segment after the hands rise.
    hold = max(2, round(.15 * fps))
    finish = None
    for index in range(max(p7 + 3, crest - hold + 1), post_end - hold + 1):
        window = slice(index, index + hold)
        if np.max(speed[window]) < .8 and np.min(height[window]) >= height[crest] - .30:
            finish = index
            break
    needs_review = finish is None
    p10 = finish if finish is not None else max(p7 + 3, crest)

    def pick(lo, hi, error, expected, max_error=None):
        nonlocal needs_review
        frames = np.arange(lo, hi + 1)
        valid = np.isfinite(error[frames])
        if not np.any(valid):
            needs_review = True
            return int(frames[np.argmin(abs(frames - expected))])
        frames = frames[valid]
        # In a flat/missing signal, favor the frame closest to the expected crossing.
        cost = abs(error[frames]) + .12 * abs(frames - expected) / max(1, hi - lo)
        cost += .10 * ~observed[frames + first]
        chosen = int(frames[np.argmin(cost)])
        if max_error is not None and abs(error[chosen]) > max_error:
            needs_review = True
        return chosen

    p3 = pick(p1 + 2, p4 - 1, arm_level[:, 0], p1 + .70 * (p4 - p1), .22)
    p5 = pick(p4 + 1, p7 - 2, arm_level[:, 0], p4 + .35 * (p7 - p4), .22)
    # Shaft-horizontal positions use hand height around the pelvis as a proxy.
    p2 = pick(p1 + 1, p3 - 1, height, (p1 + p3) / 2)
    p6 = pick(p5 + 1, p7 - 1, height, (p5 + p7) / 2)
    p9 = pick(p7 + 2, min(p10 - 1, max(p7 + 2, crest)), arm_level[:, 1], p7 + .62 * (p10 - p7), .22)
    p8 = pick(p7 + 1, p9 - 1, height, (p7 + p9) / 2)
    frames = (p1, p2, p3, p4, p5, p6, p7, p8, p9, p10)
    needs_review |= not all(observed[first + frame] for frame in frames)
    return dict(zip(P_CODES, (first + frame for frame in frames))), "review" if needs_review else "estimated"


def read_frame(path: str | Path, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0,int(index)))
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"{index}コマ目を読み取れませんでした。")
        return frame
    finally:
        cap.release()


def get_pose(job: dict, frame: int, phase: str | None = None) -> dict | None:
    if phase and phase in job["body_overrides"] and frame == job["p_frames"][phase]:
        return job["body_overrides"][phase]
    for code, body in job["body_overrides"].items():
        if frame == job["p_frames"][code]:
            return body
    return job["poses"][frame] if 0 <= frame < len(job["poses"]) else None


def initial_guides(ref: dict | None, info: dict) -> dict:
    # 検出できない場合もシャフト・ヒップの手動調整用の2本は操作可能にする。
    g = {"shaft":[[.70,.85],[.52,.52]], "hip":.35, "ankles":[.38,.62], "vertical":.5, "back_vertical":rear_reference_x(ref), "head":None, "radius":.04, "top":0., "bottom":1.}
    if not ref:
        return g
    front = 1 if ref["wr"][0] >= ref["hip"][0] else -1
    ground = min(.99,max(ref["la"][1],ref["ra"][1])+.025)
    ankle_mid = (ref["la"][0]+ref["ra"][0])/2
    g.update(shaft=[[float(np.clip(ankle_mid+front*.16,.01,.99)),ground],ref["wr"][:]], hip=float(np.clip(ref["hip"][0]-front*.06,.01,.99)), ankles=[float(np.clip(min(ref["la"][0],ref["ra"][0])-.015,.01,.99)),float(np.clip(max(ref["la"][0],ref["ra"][0])+.015,.01,.99))], vertical=ref["hip"][0], head=ref["head"][:],radius=ref["radius"],top=max(0.,ref["head"][1]-ref["radius"]*info["width"]/info["height"]*1.3),bottom=ground)
    return g


def rear_reference_x(ref: dict | None) -> float:
    return min(.99, max(.01, ref["ra"][0])) if ref else .65


def build_job(path: Path, info: dict, poses: list, folder: Path, name: str, left_handed: bool = False) -> dict:
    p_frames, position_status = auto_positions(poses, info, left_handed)
    ref = poses[p_frames["P1"]] if p_frames["P1"] < len(poses) else None
    ref = ref or next((p for p in poses if p),None)
    return {"token":uuid.uuid4().hex,"path":str(path),"folder":str(folder),"name":name,"info":info,"poses":poses,"p_frames":p_frames,"position_status":position_status,"guides":initial_guides(ref,info),"body_overrides":{},"guides_manual":False,"shapes":[],"last_event":None,"output_video":None,"output_images":None}


def in_positions(frame: int, selected: list, p_frames: dict) -> bool:
    return not selected or any(p_frames.get(code) == frame for code in selected)


def right_leg_reference(job: dict) -> tuple[list, list] | None:
    index = job["p_frames"]["P1"]
    ref = job["body_overrides"].get("P1")
    if not ref and 0 <= index < len(job["poses"]):
        ref = job["poses"][index]
    if ref and all(valid_point(ref.get(key)) for key in RIGHT_LEG_POINTS):
        ankle, thigh = RIGHT_LEG_POINTS
        return ref[ankle], ref[thigh]
    return None


def sway_point(poses: list, frame: int, guide: str, point: str) -> list | None:
    pose = poses[frame] if 0 <= frame < len(poses) else None
    if not pose or not pose.get(f"{guide}_visible", guide == "right_knee"):
        return None
    coordinates = pose.get(point)
    return coordinates if valid_point(coordinates) else None


def knee_fallback(poses: list, frame: int, fps: float, guide: str, key: str) -> list | None:
    if not 0 <= frame < len(poses):
        return None

    reach = max(1, round(fps * .25))
    previous = None
    following = None
    for distance in range(1, reach + 1):
        if previous is None:
            point = sway_point(poses, frame - distance, guide, key)
            if point is not None:
                previous = distance, point
        if following is None:
            point = sway_point(poses, frame + distance, guide, key)
            if point is not None:
                following = distance, point
        if previous and following:
            before, start = previous
            after, end = following
            fraction = before / (before + after)
            return [a + (b - a) * fraction for a, b in zip(start, end)]

    nearest = previous or following
    if nearest:
        return nearest[1]

    # Keep a usable landmark when the detector reports a coordinate but low visibility.
    point = (poses[frame] or {}).get(key)
    return point if valid_point(point) else None


def tracked_sway_point(poses: list, frame: int, fps: float, guide: str, point: str) -> list | None:
    current = sway_point(poses, frame, guide, point)
    if current is None:
        return knee_fallback(poses, frame, fps, guide, point) if guide in KNEE_LANDMARKS else None
    if fps < 24:
        return current

    previous = sway_point(poses, frame - 1, guide, point)
    following = sway_point(poses, frame + 1, guide, point)
    if previous is None or following is None:
        return current

    # Correct only a pronounced one-frame excursion when the neighbors agree.
    position = current[:]
    for axis, value in enumerate(current):
        low, high = sorted((previous[axis], following[axis]))
        jump = max(low - value, value - high, 0)
        if jump >= .01 and jump >= 2 * (high - low):
            position[axis] = (low + high) / 2
    return position


def build_pelvis_track(poses: list, info: dict) -> list:
    """Track the projected hip midpoint using reliable samples on both sides of a frame."""
    centers = np.full((len(poses), 2), np.nan)
    confidence = np.zeros(len(poses))
    for index, pose in enumerate(poses):
        if pose and pose.get("pelvis_visible") and valid_point(pose.get("hip")):
            centers[index] = pose["hip"]
            confidence[index] = pose.get("pelvis_confidence", .75)

    fps = info["fps"]
    if fps >= 24 and len(poses) >= 3:
        # Reject isolated jumps per axis, measuring the threshold in equal pixel units.
        scale = np.array([info["width"] / info["height"], 1.])
        before, after = centers[:-2], centers[2:]
        midpoint = (before + after) / 2
        jump = np.abs(centers[1:-1] - midpoint) * scale
        motion = np.abs(after - before) * scale
        corrected = centers.copy()
        corrected[1:-1] = np.where(jump > np.maximum(.006, .75 * motion), midpoint, centers[1:-1])

        # A symmetric filter avoids lag and gives high-confidence detections more weight.
        midpoint = (corrected[:-2] + corrected[2:]) / 2
        neighbors = np.isfinite(midpoint).all(axis=1) & np.isfinite(corrected[1:-1]).all(axis=1)
        weight = (.20 + .35 * (1 - confidence[1:-1]))[neighbors, None]
        centers = corrected.copy()
        interior = centers[1:-1]
        measured = interior[neighbors]
        interior[neighbors] = measured + weight * (midpoint[neighbors] - measured)

    # Recover short occlusions only when tracked points bracket the missing section.
    observed = np.flatnonzero(np.isfinite(centers[:, 0]))
    max_missing = max(1, round(.13 * fps))
    for start, end in zip(observed[:-1], observed[1:]):
        if 1 < end - start <= max_missing + 1:
            centers[start + 1:end] = np.linspace(centers[start], centers[end], end - start + 1)[1:-1]

    return [center.tolist() if np.isfinite(center).all() else None for center in centers]


def pelvis_track(job: dict) -> list:
    track = job.get("pelvis_track")
    if track is None:
        track = job["pelvis_track"] = build_pelvis_track(job["poses"], job["info"])
    return track


def rod_length_px(points: list, width: int, height: int) -> float:
    start, end = points
    return math.hypot((end[0] - start[0]) * width, (end[1] - start[1]) * height)


def pelvis_displacement_labels(job: dict, code: str, cm_per_px: float) -> tuple[str, str]:
    track = pelvis_track(job)
    frames = job["p_frames"]
    reference, current = track[frames["P1"]], track[frames[code]]
    if reference is None or current is None:
        return "—", "—"
    info = job["info"]
    horizontal = (current[0] - reference[0]) * info["width"] * cm_per_px
    vertical = (reference[1] - current[1]) * info["height"] * cm_per_px
    horizontal_label, vertical_label = (
        f"{value:+.1f}" if round(value, 1) else "0.0" for value in (horizontal, vertical)
    )
    return horizontal_label, vertical_label


def pelvis_value_color(job: dict, code: str, horizontal: str) -> str:
    profile = job.get("pelvis_iron_profile", job.get("sportsbox_iron_profile", "male"))
    bounds = PELVIS_RANGES.get(profile, PELVIS_RANGES["male"]).get(code)
    return range_value_color(float(horizontal), bounds) if bounds and horizontal != "—" else "white"


def pelvis_overlay(job: dict, code: str) -> list[tuple[str, str]] | None:
    if not job.get("show_pelvis_overlay"):
        return None
    calibration = job.get("pelvis_calibration", {})
    points = calibration.get("points", [])
    if len(points) != 2:
        return None
    info = job["info"]
    length_px = rod_length_px(points, info["width"], info["height"])
    if length_px < 30:
        return None
    horizontal, _ = pelvis_displacement_labels(job, code, calibration["length_cm"] / length_px)
    return [("腰 左右 ", "white"), (horizontal, pelvis_value_color(job, code, horizontal)), (" cm", "white")]


def sway_circles(job: dict, frame: int, style: dict, code: str) -> list:
    guide, point, default_radius = SWAY_CIRCLE_POINTS[code]
    poses = job["poses"]
    reference_frame = job["p_frames"]["P1"]
    fps = job["info"]["fps"]
    if guide == "pelvis":
        track = pelvis_track(job)
        reference = origin = track[reference_frame] if 0 <= reference_frame < len(track) else None
        current = track[frame] if 0 <= frame < len(track) else None
    else:
        reference = tracked_sway_point(poses, reference_frame, fps, guide, point)
        origin = sway_point(poses, reference_frame, guide, point) or reference
        current = tracked_sway_point(poses, frame, fps, guide, point)
    guides = job["guides"]
    anchor = guides.get(f"{guide}_center") or origin
    if anchor is None:
        return []
    base = {**style, "type": "circle", "radius": guides.get(f"{guide}_radius", default_radius),
            "anchor": anchor, "sway_guide": guide}
    circles = [{**base, "id": f"{guide}_reference", "center": anchor,
                "dash": "dashed", "offset": [0, 0]}]
    if reference is not None and current is not None:
        offset = [value - baseline for value, baseline in zip(current, reference)]
        center = [start + delta for start, delta in zip(anchor, offset)]
        circles.append({**base, "id": code, "dash": "solid", "center": center, "offset": offset})
    return circles


def primitives_for(job: dict, frame: int, cfg: dict, phase: str | None = None, custom_positions: list | None = None) -> list:
    body, g = get_pose(job,frame,phase),job["guides"]
    out = []
    if job.get("show_p1_spine"):
        ref=get_pose(job,job["p_frames"]["P1"],"P1")
        if ref:
            out.append({"type":"line","id":"p1_spine_reference","a":ref["hip"][:],"b":ref["sh"][:],"angle":False,"color":"#FFFFFF","width":2,"dash":"dashed"})
    def add_line(code,a,b,angle=False,vertical=False):
        out.append({"type":"line","id":code,"a":a,"b":b,"angle":angle,"vertical":vertical,**cfg[code]})
    front = job.get("camera_mode") == "front"
    hidden_lines = REAR_ONLY_LINES if front else FRONT_ONLY_LINES
    for code,s in cfg.items():
        if not s["enabled"] or code in hidden_lines:
            continue
        if code == "shoulders":
            positions = SHOULDER_POSITIONS["front" if front else "back"]
            if phase is None:
                if not in_positions(frame, positions, job["p_frames"]):
                    continue
            elif phase not in positions or job["p_frames"].get(phase) != frame:
                continue
        elif code not in ("right_leg_outer", "hip_right_knee") and not in_positions(frame, s["positions"], job["p_frames"]):
            continue
        if code == "head" and g.get("head"):
            out.append({**s,"type":"circle","id":"head_reference","center":g["head"][:],"radius":g["radius"],"dash":"dashed"})
            if body and body.get("head"):
                ref=get_pose(job,job["p_frames"]["P1"],"P1")
                origin=ref["head"] if ref and ref.get("head") else g["head"]
                delta=[body["head"][i]-origin[i] for i in range(2)]
                center=[g["head"][i]+delta[i] for i in range(2)]
                out.append({**s,"type":"circle","id":code,"center":center,"radius":g["radius"],"head_delta":delta})
        elif code in SWAY_CIRCLE_POINTS:
            out.extend(sway_circles(job, frame, s, code))
        elif code in ("spine","tilt") and body:
            if code=="tilt":
                out.append({"type":"line","id":"tilt_zero","a":body["hip"][:],"b":[body["hip"][0],body["sh"][1]],"angle":False,"color":"#FFFFFF","width":2,"dash":"dashed"})
            add_line(code,body["hip"],body["sh"],True,code=="tilt")
            if code=="tilt":out[-1]["target_dir"]=job.get("target_dir",1)
        elif code == "shoulders" and body:
            add_line(code,body["ls"],body["rs"],True)
            right=max((body["ls"],body["rs"]),key=lambda p:p[0])
            out[-1]["label_pos"]=[right[0]+.025,right[1]-.01]
        elif code == "shaft":
            a,b = g["shaft"]
            add_line(code,a,[a[0]+(b[0]-a[0])*2.2,a[1]+(b[1]-a[1])*2.2],True)
            out[-1]["label_pos"]=[a[0]+(b[0]-a[0])*.45+.014,a[1]+(b[1]-a[1])*.45+.015]
        elif code == "hip":
            add_line(code,[g["hip"],g["top"]],[g["hip"],g["bottom"]])
        elif code == "ankles":
            for k,x in enumerate(g["ankles"]):
                add_line(code,[x,g["top"]],[x,g["bottom"]])
                out[-1]["part"] = k
        elif code == "vertical":
            add_line(code,[g["vertical"],g["top"]],[g["vertical"],g["bottom"]])
        elif code == "back_vertical":
            x = g.get("back_vertical", .65)
            top, bottom = (g["top"], g["bottom"]) if g.get("head") else (.12, .90)
            add_line(code, [x, top], [x, bottom])
        elif code == "hip_right_knee":
            if frame == job["p_frames"]["P1"] and phase in (None, "P1"):
                knee_pose = job["body_overrides"].get("P1") or job["poses"][frame]
                if knee_pose and all(valid_point(knee_pose.get(k)) for k in ("hip", "rk")):
                    add_line(code, knee_pose["hip"], knee_pose["rk"], angle=True)
        elif code == "right_leg_outer":
            frames = job["p_frames"]
            if frames["P1"] <= frame <= frames["P4"] and (phase is None or phase in P_CODES[:4]):
                reference = right_leg_reference(job)
                if reference:
                    add_line(code, *reference, angle=True)
    for shape in job["shapes"]:
        target = shape.get("target_p")
        if (target and job["p_frames"].get(target) == frame) or (not target and in_positions(frame,custom_positions or [],job["p_frames"])):
            out.append(copy.deepcopy(shape))
    return out


def pil_font(size: int):
    for path in ["C:/Windows/Fonts/YuGothB.ttc","C:/Windows/Fonts/meiryo.ttc","/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc","/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if Path(path).exists():
            return ImageFont.truetype(path,size)
    return ImageFont.load_default(size=size)


def range_value_color(value: float, bounds: tuple[float, float]) -> str:
    low, high = bounds
    return "#11E30D" if low <= value <= high else "#F41A1A"


def sportsbox_overlay(job: dict, phase: str) -> list[list[list[tuple[str, str]]]]:
    panels = []
    profile = job.get("sportsbox_iron_profile", "male")
    ranges = SPORTSBOX_IRON_RANGES.get(profile, SPORTSBOX_IRON_RANGES["male"])
    angles = job.get("sportsbox_angles", {}).get(phase, {})
    if job.get("sportsbox_show_turn", True) and all(angles.get(metric) is not None for metric in SPORTSBOX_METRICS):
        turn_ranges = ranges["turn"].get(phase)
        turn_line = [("回転角度", "white")]
        for metric, name in SPORTSBOX_METRICS.items():
            value = angles[metric]
            color = range_value_color(value, turn_ranges[metric]) if turn_ranges else "white"
            turn_line.extend([(f"   {name} ", "white"), (f"{value}°", color)])
        panels.append([turn_line])
    if not job.get("sportsbox_show_sway", True):
        return panels
    sway = job.get("sportsbox_sway", {})
    sway_rows = {
        "P4": (("P4", "Sway"), ("BS_MAX", "Max"), ("SLIDE", "スライド")),
        "P7": (("P7", "Sway"),),
    }
    lines = []
    for code, label in sway_rows.get(phase, ()):
        value = sway.get(code, {}).get("pelvis")
        if value is not None:
            number = f"{value:.2f}".rstrip("0").rstrip(".") + "″"
            lines.append([(f"{label}   骨盤 ", "white"), (number, range_value_color(value, ranges["sway"][code]))])
    if lines:
        panels.append(lines)
    return panels


def phase_note_overlay(note: str, frame_size: tuple[int, int],
                       style: dict | None = None) -> Image.Image | None:
    width, height = frame_size
    style = style or {}
    scale = style.get("size", DEFAULT_PHASE_NOTE_SIZE) / 100
    color = style.get("color", DEFAULT_PHASE_NOTE_COLOR)
    size = max(1, round(min(width * .037, height * .033) * scale))
    font = pil_font(size)
    margin = max(1, round(width * .045))
    pad = max(1, size // 5)
    stroke = max(1, round(size * .10))
    max_width = max(1, width - 2 * (margin + pad + stroke))
    draw = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    lines = []
    for paragraph in note.splitlines():
        line = ""
        for char in paragraph:
            if line and draw.textlength(line + char, font=font) > max_width:
                lines.append(line.rstrip())
                line = ""
            if line or not char.isspace():
                line += char
        lines.append(line.rstrip())
    if not any(lines):
        return None
    caption = "\n".join(lines)
    gap = max(1, size // 5)
    bounds = draw.multiline_textbbox(
        (0, 0), caption, font=font, spacing=gap, align="center", stroke_width=stroke,
    )
    left, top, right, bottom = bounds
    # Centered multiline text can have fractional bounds. Round outward to keep the outline.
    left, top = math.floor(left), math.floor(top)
    right, bottom = math.ceil(right), math.ceil(bottom)
    text_width, text_height = right - left, bottom - top
    overlay = Image.new("RGBA", (text_width + 2 * pad, text_height + 2 * pad))
    draw = ImageDraw.Draw(overlay)
    draw.multiline_text(
        (pad - left, pad - top), caption, font=font, fill=color, spacing=gap,
        align="center", stroke_width=stroke, stroke_fill="black",
    )
    overlay.thumbnail(frame_size, Image.Resampling.LANCZOS)
    return overlay


def pelvis_text_overlay(pelvis_text: list[tuple[str, str]], frame_size: tuple[int, int]) -> Image.Image:
    w, h = frame_size
    size = max(8, min(max(15, round(h * .028)), w // 17))
    font = pil_font(size)
    stroke = max(1, round(size * .08))
    pad = max(3, round(size * .25))
    draw = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    text = "".join(part for part, _ in pelvis_text)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font, stroke_width=stroke)
    left, top = math.floor(left), math.floor(top)
    right, bottom = math.ceil(right), math.ceil(bottom)
    overlay = Image.new("RGBA", (right - left + 2 * pad, bottom - top + 2 * pad), (0, 0, 0, 166))
    draw = ImageDraw.Draw(overlay)
    x = pad - left
    for part, color in pelvis_text:
        draw.text((x, pad - top), part, fill=color, font=font, stroke_width=stroke, stroke_fill="black")
        x += draw.textlength(part, font=font)
    overlay.thumbnail(frame_size, Image.Resampling.LANCZOS)
    return overlay


def default_pelvis_position(frame_size: tuple[int, int], overlay_size: tuple[int, int]) -> list[float]:
    # 従来どおり左上（ポジション名の下）に置く位置を、移動範囲に対する割合で返す。
    w, h = frame_size
    size = max(8, min(max(15, round(h * .028)), w // 17))
    margin = max(6, round(size * .65))
    x = margin - max(3, round(size * .25))
    y = 12 + round(max(22, round(36 * h / 1080)) * 1.25)
    travel_x, travel_y = max(0, w - overlay_size[0]), max(0, h - overlay_size[1])
    return [min(1., x / travel_x) if travel_x else 0., min(1., y / travel_y) if travel_y else 0.]


def draw_annotations(frame: np.ndarray, shapes: list, label: str | None = None,
                     sportsbox: list[list[list[tuple[str, str]]]] | None = None,
                     phase_note: str = "",
                     note_position: tuple[float, float] | list[float] = DEFAULT_PHASE_NOTE_POSITION,
                     note_style: dict | None = None,
                     pelvis_text: list[tuple[str, str]] | None = None,
                     pelvis_position: tuple[float, float] | list[float] | None = None) -> np.ndarray:
    im = Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(im)
    w,h = im.size
    font = pil_font(max(14,round(26*h/1080)))
    def xy(p): return (round(p[0]*w),round(p[1]*h))
    def styled_line(a,b,color,width,dashed):
        a,b = xy(a),xy(b)
        if not dashed:
            draw.line([a,b],fill=color,width=width)
            return
        length = math.dist(a,b)
        dash = max(2,round(4*h/1080))
        for start in range(0,max(1,math.ceil(length)),dash*2):
            if not length: break
            t0,t1 = start/length,min(1.,(start+dash)/length)
            draw.line([(a[0]+(b[0]-a[0])*t0,a[1]+(b[1]-a[1])*t0),(a[0]+(b[0]-a[0])*t1,a[1]+(b[1]-a[1])*t1)],fill=color,width=width)
    for s in shapes:
        color = s.get("color","#FFFF00")
        width = max(1,round(s.get("width",3)*h/1080))
        dashed = s.get("dash") == "dashed"
        if s["type"] in ("line", "arrow"):
            styled_line(s["a"],s["b"],color,width,dashed)
            if s["type"] == "arrow":
                a, b = xy(s["a"]), xy(s["b"])
                direction = math.atan2(b[1]-a[1], b[0]-a[0])
                size = min(math.dist(a, b)*.45, max(9, 4*s["width"])*max(.6, h/1080))
                wings = [(b[0]-size*math.cos(direction+offset),
                          b[1]-size*math.sin(direction+offset)) for offset in (-.5, .5)]
                draw.line([wings[0], b, wings[1]], fill=color, width=width)
            if s.get("angle"):
                a,b = xy(s["a"]),xy(s["b"])
                angle = round(math.degrees(math.atan2(abs(b[1]-a[1]),abs(b[0]-a[0]))))
                if s.get("vertical"):
                    angle=round(math.degrees(math.atan2(abs(b[0]-a[0]),abs(b[1]-a[1]))))
                    if (b[0]-a[0])*s.get("target_dir",1)<0:angle=-angle
                label_xy=xy(s["label_pos"]) if s.get("label_pos") else ((a[0]+b[0])/2+8,(a[1]+b[1])/2-12)
                pos=(max(2,min(w-65,label_xy[0])),max(2,min(h-30,label_xy[1])))
                draw.text(pos,f"{angle}°",font=font,fill=color,stroke_width=2,stroke_fill="#111111")
        elif s["type"] == "angle":
            a, vertex, b = s["a"], s["vertex"], s["b"]
            styled_line(vertex, a, color, width, dashed)
            styled_line(vertex, b, color, width, dashed)
            ux, uy = (a[0]-vertex[0])*w, (a[1]-vertex[1])*h
            vx, vy = (b[0]-vertex[0])*w, (b[1]-vertex[1])*h
            if (ux or uy) and (vx or vy):
                degrees = math.degrees(math.atan2(abs(ux*vy-uy*vx), ux*vx+uy*vy))
                x, y = xy(vertex)
                pos = (max(2, min(w-65, x+10)), max(2, min(h-30, y-25)))
                draw.text(pos, f"{math.floor(degrees+.5)}°", font=font, fill=color,
                          stroke_width=2, stroke_fill="#111111")
        elif s["type"] == "circle":
            cx,cy=xy(s["center"]);r=s["radius"]*w
            box=[cx-r,cy-r,cx+r,cy+r]
            if dashed:
                dash=max(2,round(4*h/1080))
                count=max(12,math.ceil(2*math.pi*r/(dash*2)))
                step=360/count
                for i in range(count):draw.arc(box,i*step,(i+.5)*step,fill=color,width=width)
            else: draw.ellipse(box,outline=color,width=width)
        elif s["type"] == "free":
            pts=s.get("points",[])
            for a,b in zip(pts,pts[1:]): styled_line(a,b,color,width,dashed)
    if label:
        draw.text((15,12),label,font=pil_font(max(22,round(36*h/1080))),fill="#FFE26B",stroke_width=2,stroke_fill="black")
    if sportsbox:
        size = max(8, min(max(15, round(h * .028)), w // 17))
        font = pil_font(size)
        stroke = max(1, round(size * .1))
        margin = max(6, round(size * .65))
        pad = max(4, round(size * .35))
        top = margin
        for lines in sportsbox:
            boxes = [draw.textbbox((0, 0), "".join(text for text, _ in line),
                                   font=font, anchor="rs", stroke_width=stroke) for line in lines]
            x = w - margin - pad - max(box[2] for box in boxes)
            line_height = max(box[3] - box[1] for box in boxes)
            step = line_height + stroke + 2
            bottom = top + 2 * pad + line_height + (len(lines) - 1) * step
            ImageDraw.Draw(im, "RGBA").rectangle(
                (x + min(box[0] for box in boxes) - pad, top, w - margin, bottom),
                fill=(0, 0, 0, 166),
            )
            for i, (line, box) in enumerate(zip(lines, boxes)):
                y = top + pad + i * step - box[1]
                right = x
                for text, color in reversed(line):
                    draw.text((right, y), text, font=font, fill=color,
                              anchor="rs", stroke_width=stroke, stroke_fill="black")
                    right -= draw.textlength(text, font=font)
            top = bottom + pad + 1
    if phase_note and (overlay := phase_note_overlay(phase_note, im.size, note_style)):
        x = math.floor(max(0, w - overlay.width) * note_position[0] + .5)
        y = math.floor(max(0, h - overlay.height) * note_position[1] + .5)
        im.paste(overlay, (x, y), overlay)
    if pelvis_text:
        overlay = pelvis_text_overlay(pelvis_text, im.size)
        position = pelvis_position if valid_point(pelvis_position) else default_pelvis_position(im.size, overlay.size)
        x = math.floor(max(0, w - overlay.width) * position[0] + .5)
        y = math.floor(max(0, h - overlay.height) * position[1] + .5)
        im.paste(overlay, (x, y), overlay)
    return cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR)


def pause_plan(job: dict, durations: dict[str, float]) -> dict[int, list[tuple[str, int]]]:
    plan={}
    for code, seconds in durations.items():
        if code not in P_CODES:
            raise ValueError(f"不明な停止ポジションです：{code}")
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"{code}の停止時間は0秒より大きくしてください。")
        frame=job["p_frames"].get(code)
        if not isinstance(frame,int) or not 0<=frame<job["info"]["frames"]:
            raise ValueError(f"{code}のコマ番号が動画の範囲外です。コマを調整してください。")
        hold_frames = max(1, round(job["info"]["fps"] * seconds))
        plan.setdefault(frame,[]).append((code, hold_frames))
    return plan


def export_video(job: dict, cfg: dict, durations: dict[str, float], custom_positions: list,
                 progress=None, original: tuple[Path, dict] | None = None) -> Path:
    plan = pause_plan(job, durations)
    notes = job.get("phase_notes", {})
    note_positions = job.get("phase_note_positions", {})
    note_styles = job.get("phase_note_styles", {})
    folder = Path(job["folder"]) / "output"
    folder.mkdir(exist_ok=True)
    final = folder / (uuid.uuid4().hex + "_analyzed.mp4")
    path, info = original or (job["path"], job["info"])
    width, height = info["width"], info["height"]
    pixel_format = "yuv444p" if width % 2 or height % 2 else "yuv420p"
    # Keep frame indices and normalized annotation coordinates from the analysis job.
    cap = cv2.VideoCapture(str(path))
    args = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-video_size", f"{width}x{height}",
            "-framerate", str(info["fps"]), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "20", "-pix_fmt", pixel_format, "-movflags",
            "+faststart", "-threads", FFMPEG_THREADS, str(final)]
    try:
        with tempfile.TemporaryFile() as errors, subprocess.Popen(
            args, stdin=subprocess.PIPE, stderr=errors,
        ) as encoder:
            try:
                for i in range(info["frames"]):
                    ok, frame = cap.read()
                    if not ok or frame.shape[:2] != (height, width):
                        raise ValueError("書き出し用の動画を読み取れませんでした。")
                    image = draw_annotations(frame, primitives_for(job, i, cfg, None, custom_positions))
                    encoder.stdin.write(image.tobytes())
                    for code, hold_frames in plan.get(i, []):
                        paused = draw_annotations(
                            frame, primitives_for(job, i, cfg, code, custom_positions),
                            code, sportsbox_overlay(job, code), phase_note=notes.get(code, ""),
                            note_position=note_positions.get(code, DEFAULT_PHASE_NOTE_POSITION),
                            note_style=note_styles.get(code), pelvis_text=pelvis_overlay(job, code),
                            pelvis_position=job.get("pelvis_text_position"),
                        ).tobytes()
                        for _ in range(hold_frames):
                            encoder.stdin.write(paused)
                    if progress and i % 10 == 0:
                        progress((i + 1) / info["frames"], f"動画を書き出し中 {i + 1}/{info['frames']}")
                encoder.stdin.close()
                if encoder.wait(timeout=240):
                    raise BrokenPipeError
            except BrokenPipeError:
                errors.seek(0)
                detail = errors.read().decode("utf-8", errors="replace")[-1800:]
                raise RuntimeError("動画を書き出せませんでした。 " + detail) from None
            finally:
                if encoder.poll() is None:
                    encoder.kill()
        video_info(final)
        return final
    except Exception:
        final.unlink(missing_ok=True)
        raise
    finally:
        cap.release()


def white_frame_margins(frame: np.ndarray) -> tuple[int, int, int, int]:
    # Only trim a thin, nearly solid white border present on all four sides.
    # A bright wall or sky along one edge is part of the shot.
    white = np.all(frame >= 240, axis=2)
    rows = white.mean(axis=1) >= .995
    cols = white.mean(axis=0) >= .995
    top, bottom, left, right = (
        int(np.argmax(~edge)) for edge in (rows, rows[::-1], cols, cols[::-1])
    )
    if (0 < min(top, bottom, left, right)
            and max(top, bottom) <= frame.shape[0] * .08
            and max(left, right) <= frame.shape[1] * .08):
        return top, bottom, left, right
    return 0, 0, 0, 0


def export_images(job: dict,cfg: dict,codes: list,custom_positions: list) -> dict:
    if not codes: raise ValueError("切り出すポジションを1つ以上選んでください。")
    notes = job.get("phase_notes", {})
    note_positions = job.get("phase_note_positions", {})
    note_styles = job.get("phase_note_styles", {})
    annotated_frames = []
    margins = []
    for code in codes:
        index = job["p_frames"][code]
        frame = read_frame(job["path"], index)
        margins.append(white_frame_margins(frame))
        annotated_frames.append(draw_annotations(
            frame, primitives_for(job, index, cfg, code, custom_positions),
            code, sportsbox_overlay(job, code),
        ))

    # Use the same crop on every frame so the reference lines still align.
    top, bottom, left, right = (min(edge) for edge in zip(*margins))
    h, w = annotated_frames[0].shape[:2]
    scale = min(1., 480 / max(h - top - bottom, w - left - right))
    cw = max(1, round((w - left - right) * scale))
    ch = max(1, round((h - top - bottom) * scale))
    cols = min(5, len(codes))
    rows = math.ceil(len(codes) / cols)
    sheet = np.zeros((rows * ch, cols * cw, 4), dtype=np.uint8)
    images = []
    zip_data = io.BytesIO()
    with zipfile.ZipFile(zip_data, "w", zipfile.ZIP_DEFLATED) as zf:
        for k, (code, annotated) in enumerate(zip(codes, annotated_frames)):
            cropped = annotated[top:h - bottom, left:w - right]
            note = notes.get(code, "")
            pelvis_text = pelvis_overlay(job, code)
            if note or pelvis_text:
                cropped = draw_annotations(
                    cropped, [], phase_note=note,
                    note_position=note_positions.get(code, DEFAULT_PHASE_NOTE_POSITION),
                    note_style=note_styles.get(code), pelvis_text=pelvis_text,
                    pelvis_position=job.get("pelvis_text_position"),
                )
            ok, png = cv2.imencode(".png", cropped)
            if not ok:
                raise RuntimeError("静止画を作成できませんでした。")
            data = png.tobytes()
            images.append((code, data))
            zf.writestr(code + ".png", data)
            x = k % cols * cw
            y = k // cols * ch
            sheet[y:y + ch, x:x + cw, :3] = cv2.resize(cropped, (cw, ch))
            sheet[y:y + ch, x:x + cw, 3] = 255
        ok, png = cv2.imencode(".png", sheet)
        if not ok:
            raise RuntimeError("連続写真を作成できませんでした。")
        sheet_data = png.tobytes()
        zf.writestr("sequence.png", sheet_data)
    return {"zip": zip_data.getvalue(), "sheet": sheet_data, "images": images}


def valid_point(value):
    return isinstance(value,list) and len(value)==2 and all(isinstance(v,(int,float)) and math.isfinite(v) and 0<=v<=1 for v in value)


def accept_editor_event(job: dict,event: dict | None,phase: str,frame: int) -> bool:
    if not event or event.get("scene")!=f"{job['token']}:{phase}:{frame}" or not event.get("event_id") or event["event_id"]==job["last_event"]:
        return False
    # 編集データをiframeの正式な戻り値で受け取り、URLは操作しない。
    changed=False
    g=event.get("guides")
    if isinstance(g,dict):
        job["guides_manual"]=True
        for name in ["hip","vertical","back_vertical","top","bottom","radius"]:
            value=g.get(name)
            if isinstance(value,(float,int)) and math.isfinite(value) and 0<=value<=1:job["guides"][name]=value;changed=True
        if job.get("camera_mode") == "front":
            for guide, _, _ in SWAY_CIRCLE_POINTS.values():
                center_key = f"{guide}_center"
                radius_key = f"{guide}_radius"
                if valid_point(g.get(center_key)):
                    job["guides"][center_key] = g[center_key]
                    changed = True
                radius = g.get(radius_key)
                if isinstance(radius, (int, float)) and .01 <= radius <= .25:
                    job["guides"][radius_key] = radius
                    changed = True
        if valid_point(g.get("head")):job["guides"]["head"]=g["head"];changed=True
        if isinstance(g.get("shaft"),list) and len(g["shaft"])==2 and all(valid_point(p) for p in g["shaft"]):job["guides"]["shaft"]=g["shaft"];changed=True
        if isinstance(g.get("ankles"),list) and len(g["ankles"])==2 and all(isinstance(v,(float,int)) and math.isfinite(v) and 0<=v<=1 for v in g["ankles"]):job["guides"]["ankles"]=g["ankles"];changed=True
    body=event.get("body")
    if isinstance(body,dict) and all(valid_point(body.get(k)) for k in ["ls","rs","sh","hip"]):
        baseline=get_pose(job,frame,phase) or {}
        updated = {k: body[k] for k in ("ls", "rs", "sh", "hip")}
        points = ("rk", *RIGHT_LEG_POINTS) if phase == "P1" else ("rk",)
        for key in points:
            if valid_point(body.get(key)):
                updated[key] = body[key]
        job["body_overrides"][phase] = {**baseline, **updated}
        changed = True
    shapes=event.get("shapes")
    if isinstance(shapes,list) and len(shapes)<=250:
        good=[]
        for shape in shapes:
            if not isinstance(shape,dict) or shape.get("type") not in ("line","arrow","angle","circle","free"):continue
            if not re.fullmatch(r"#[0-9a-fA-F]{6}",str(shape.get("color",""))):continue
            if not isinstance(shape.get("width"),(int,float)) or not 1<=shape["width"]<=10:continue
            if shape.get("target_p") not in [None,*P_CODES]:continue
            kind = shape["type"]
            if kind in ("line", "arrow", "angle") and not all(valid_point(shape.get(key)) for key in ("a", "b")):continue
            if kind == "arrow" and shape["a"] == shape["b"]:continue
            if kind == "angle" and (not valid_point(shape.get("vertex")) or shape["vertex"] in (shape["a"], shape["b"])):continue
            if shape["type"]=="circle" and not(valid_point(shape.get("center")) and isinstance(shape.get("radius"),(float,int)) and math.isfinite(shape["radius"]) and 0<shape["radius"]<=2):continue
            if shape["type"]=="free" and not(isinstance(shape.get("points"),list) and 2<=len(shape["points"])<=5000 and all(valid_point(p) for p in shape["points"])):continue
            good.append(shape)
        job["shapes"]=good;changed=True
    note_position = event.get("note_position")
    if valid_point(note_position) and job.get("phase_notes", {}).get(phase):
        job.setdefault("phase_note_positions", {})[phase] = note_position
        changed = True
    pelvis_position = event.get("pelvis_position")
    if valid_point(pelvis_position) and job.get("show_pelvis_overlay"):
        job["pelvis_text_position"] = pelvis_position
        changed = True
    job["last_event"]=event["event_id"]
    if changed:
        job["output_video"]=None;job["output_images"]=None
    return changed


def editor_phase_change(job: dict,event,phase: str,frame: int) -> str | None:
    if not isinstance(event,dict) or event.get("action")!="select_phase":return None
    target=event.get("phase")
    if target not in P_CODES or event.get("scene")!=f"{job['token']}:{phase}:{frame}":return None
    if not event.get("event_id") or event["event_id"]==job["last_event"]:return None
    accept_editor_event(job,event,phase,frame)
    return target



LINE_WIDTHS = [1, 2, 3, 4, 5, 6, 8]


# Sportsbox Turn screenshot recognition.
SPORTSBOX_POSITIONS = {"P1": "Address", "P4": "TOP", "P7": "IMPACT"}
SPORTSBOX_SWAY_POSITIONS = {
    "BS_MAX": "Max",
    "P4": "P4 · TOP",
    "SLIDE": "スライド",
    "P7": "P7 · IMPACT",
}
SPORTSBOX_METRICS = {"chest": "胸", "pelvis": "骨盤"}
SPORTSBOX_SWAY_METRICS = {"pelvis": SPORTSBOX_METRICS["pelvis"]}
SPORTSBOX_IRON_LABELS = {"male": "男性アイアン", "female": "女性アイアン"}
SPORTSBOX_IRON_RANGES = {
    "male": {
        "turn": {
            "P4": {"pelvis": (-41, -30), "chest": (-98, -88)},
            "P7": {"pelvis": (28, 40), "chest": (22, 28)},
        },
        "sway": {"P4": (-1.0, 1.07), "P7": (3.7, 5.9), "BS_MAX": (-1.4, 1.4), "SLIDE": (.6, 1.84)},
    },
    "female": {
        "turn": {
            "P4": {"pelvis": (-45, -28), "chest": (-102, -90)},
            "P7": {"pelvis": (32, 42), "chest": (23, 31)},
        },
        "sway": {"P4": (-.9, .5), "P7": (2.7, 4.7), "BS_MAX": (-.7, .7), "SLIDE": (.5, 1.5)},
    },
}
SPORTSBOX_REFERENCE_SIZE = (2048, 946)
# Address, Top, and the first card immediately after DAH (Impact).
# Coordinates are for the reference Turn screen, excluding the LIVE column.
SPORTSBOX_ROWS = {
    "chest": (355, [(639, 929), (1260, 1550), (1881, 2171)], 274),
    "pelvis": (722, [(630, 920), (1252, 1542), (1873, 2163)], 641),
}
SPORTSBOX_BADGES = {
    "chest": [(802, 280, 914, 310), (1475, 280, 1536, 310), (1786, 280, 1846, 310)],
    "pelvis": [(794, 647, 906, 677), (1467, 647, 1528, 677), (1778, 647, 1838, 677)],
}
SPORTSBOX_RESAMPLE = Image.Resampling.LANCZOS


# Packed reference masks for digits, metric titles, and position badges.
SPORTSBOX_GLYPH_TEMPLATES = {'digits': {'0': ['03c01ff83ffc7ffe7c3e781ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff81f7c3e7ffe3ffc1ff807e0'],
            '1': ['01ff1ffffffffffffffffcffe0ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff'],
            '2': ['03c01ff83ffc7ffe7e3ef81ff80ff00f000f001f003f007e00fc01f803f007e00fc01f803f00ff00ffffffffffffffff',
                  '03c01ff83ffc7ffe7e7ef81ef80ff00f000f001f003e007e00fc01f803f007e00fc01f807f00ff00ffffffffffffffff',
                  '01800ff83ffc7ffe7e7e781ff80ff00f000f001f001f003e007e01fc03f807e00fc01f803f007e00ffffffffffffffff'],
            '3': ['7ffe7ffe7ffe7ffe003e007c00f801f007e00ff00ffc07fe03fe003f001f001f001f181ff81ffc3e7ffe3ffc1ff807e0',
                  '7ffe7ffe7ffe7ffe003e007c01f803f007e00ff007f807fc02fe003f001f001f001f301ff83efc7e7ffc3ffc1ff00380',
                  '7ffe7ffe7ffe7ffe003e007c01f803f007e00ff00ff807fc00fe003e001e001f001f301ef83efc7e7ffc3ffc1ff00380',
                  '7ffe7ffe7ffe7ffe003e007c01f803f007e00ff007f807fc02fe003f001f001f001f301ff83efc7e7ffc3ffc1ff00380',
                  '7ffe7ffe7ffe7ffe003e007c00f803f007e00ff007fc07fe02fe001f001f001f001f101ff83ffc7e7ffe3ffc1ff803c0'],
            '4': ['01f003e003e007c007c007800f800f801f001f003e3c3e3c7c3c7c3cf83cf83cffffffffffffffff003c003c003c003c',
                  '01e003e003e007c007c00f800f800f001f001e003e3c3e3c7c3c7c3cf83cf83cffffffffffffffff003c003c003c003c'],
            '5': ['3ffc3ffc3ffc7ffc780078007800780078007ff07ffc7ffe7ffe083f001f001f001f101ff81ffc3e7ffe3ffc1ff807e0',
                  '7ffc7ffc7ffc7ffc780078007800780078807ff07ff87ffc7cfe003e001e001f001f301ff83efc7e7ffc3ffc1ff007c0'],
            '6': ['01800ff83ffc3ff87c30f800f000f000f000f3f0fff8fffcfffef83ef81ef01ff00ff01ef81e7c3e7ffc3ffc1ff003c0'],
            '7': ['ffffffffffffffff001f003e003e007c007c00f800f800f801f001f003e003e007e007c007c00f800f801f001f001f00'],
            '8': ['07e01ff83ffc7ffe7e7e7c1f7c1ef81e7c3e7ffe3ffc3ffc7ffe7e7efc1ff81ff80ff80ff81f7c3f7ffe3ffc1ff80ff0'],
            '9': ['01800ff03ffc3ffc7e3e781ef81ff00ff00ff81f781f7fff3fff3fff0fcf000f000f001f001f0c3e1ffc3ffc1ff007c0']},
 'chest': '3c40000003f800007e40000183f800007e40000183f80000c340000180400000c37c3873e04625aec07e7cfbe04627bf807e7cf9c046273ec06644c180462633c0667ee1804626338066fe7180462631c066e03980462633c366c01980462631c36644c98046663166666cd9804366317e667cf8e043e6313c663870e043e631',
 'chest_Address': ['00000000000431f1e3e7cf1e31f1f3e7cf1f31913236199379991236199379891a361810498912378e1c49891bf7cf1ec9891be6878f498913e6038779891be60181f99912661991fd9132661993c5f1f237cf9f85f1e227cf1e000000000604',
                   '00000000040431f1e3e7cf1e31f1e3e7cf1e31913236199379991236199179891a361810498912378c1c49891bf7cf1ec9891be6878f498913e6038779891be60181f99912641991cd9132661993c5f1f237cf9f85f1e227cf1e000000000604',
                   '00000000060c31e1e3c7cf1e31f1e3e7cf1e31913336099379991236189179991a361810498913378e1c498913f7cf1ec98913e7878f498913e6838779991be60181f99913661991dd9132661993cdf1f237cf9f85f1e227cf1e00c1c003860c',
                   '00c1c183840830e3e3c7ce1c31f3f3e79f3e31b373641b33799b32641930599b12241830499b12279e3c498b13e79e1cc98b13e78f0e599b13e60387799b13e40183f99b326411a3fd9372661932cdf3e627df3e84f3e227cf1e00400001860c',
                   '00000000000431f1e3e7cf1e31f1e3e7cf1e31913236199379991236199379891a361810498912378e1c49891bf7cf1ec9891be6878f498913e6038779991be60181f999126619b1fd9132661993c5f1f237cf9f85f1e227cf1e840002020604'],
 'chest_TOP': ['000007800000fffc1ff83ff8fffc3ffc3ffe0780703e3c0f0780f00f3c0f0781e00f3c0f0781e0073c0f0781e0073ffe0781e0073ffe0781e0073ffc0781e00f3ff00780f00f3c000780703e3c0007803ffc3c0007801ff83c00000007e00000',
               '000007800000fffc1ff83ff8fffc3ffc3ffe0780703e3c0f0780f00f3c0f0781e00f3c0f0781e0073c0f0781e0073ffe0781e0073ffe0781e0073ffc0781e00f3ff00780f00f3c0007807c3e3c0007803ffc3c0007801ff83c00030007800000',
               '303807e000c0fffc1ff83ff8fffc3ffc3ffe07807c3c3c1f0780f00e3c0f0781e00f3c0f0781e0073c0f0781e0073ffe0781e0073ffe0781e0073ffc0781e00f3ff00780f00f3c0007807c3e3c0007803ffc3c0007801ff83c00000007e00000',
               '787807e007e0fffc1ff83ff87ffc3ffc3ffe07c07c3c3e1f0780f00e3c0f0781e00f3c0f0781e0073c1f0781e0073ffe0781e0073ffc0781e0073ff80781e00f3ff00780f00e3c0007807c3c3c0007803ffc3c0007801ff83c00000007e00000',
               '000007e00000fffc1ff83ff8fffc3ffc3ffe0780703e3c0f0780f00f3c0f0781e00f3c0f0781e0073c0f0781e0073ffe0781e0073ffe0781e0073ffc0781e00f3ff00780f00f3c000780703e3c0007803ffc3c0007801ff83c00030007e01800'],
 'chest_DAH': ['ffc00fe0780ffff00fe0780ff0f80fc0780ff0780fe0780ff03c0ef0780ff03c1ef0780ff03c1c707ffff01c18787ffff01c18787ffff03c3c787ffff03c3ff8780ff03c3ffc780ff0787ffc780ff0f8fffc780ffff0f01e780fffe0e00f780f',
               'ffc00fe0780fffe00fe0780ff0700fc0780ff0380ee0780ff03c0ef0780ff03c1e70780ff01c18707ffff01c18787ffff01c38787ffff03c3ff8780ff03c3ffc780ff0787f7c780ff0f8ff3c780ffff0f01c780fffe0600c780f000000040000',
               'ffc007e0780fffe00fe0780ff0700fc0780ff0381ee0780ff03c1ef0780ff03c1cf0780ff01c18707ffff01c18787ffff01c38787ffff03c3ff8780ff03c3ffc780ff0787f7c780ff0f8ff3c780ffff0f01c780fffc0600c780f1f0000000000',
               '1f0001000000ffc003c0780fffe00fe0780ff1f00fc0780ff03c1ff0780ff03c1cf0780ff03c18787ffff01c18787ffff01c38787ffff01c3c787ffff03c3ff8780ff03c3ff8780ff1f0fffe780fffe0f01e780fffe0e00c380f040000000000',
               'ffc00fe0780ffff80fe0780ff0780fc0780ff0381ee0780ff03c1ef0780ff03c1e70780ff03c18707ffff01c18787ffff01c38787ffff03c3ff8780ff03c3ffc780ff07877fc780ff0f8f39c780ffff0f01e780fffe0600e780f180000002000'],
 'pelvis': 'f001802003f00000fc01802003f80000fc01802003f800008c01800000c00000c471a12380c4253ec6f1b127c0c467bec4d99326c0c4673fcc89932600c46633fc8d922600c46623f9fd9a2380c46423f1f99a23c0c4642381819e20c0c66423c0998e2040c66423c0f98c27c0c7e423c0f98c23c0c3e4238031042380432423',
 'pelvis_Address': ['39f1e3e7ce0e39f1f3e7cf1e39b9f3760d9339993b36199329899a36189129899b16181069899b37ce1869899b37cf1e6d899be7c70f6d899be601837d899b6601917c891b6618b1fc99b32619b344f9f327dd9bc4f1f337cf1ec7e1e337c70e',
                    '31e1e3c7ce0e31f1e3e7cf1e31b13366091371993234199379991a341811599912341810598912378c18498913278f1e498913e7870f798913e6018379991a440181fd9912661191fd99326619938df1f266599b85f1e237cf1e85e1c227c60e',
                    '31e1e3c7ce0e31f1e3e7cf1e31f1f366491379993276199379991236181159991a361810498912378c18498913678f1e498913e7870e799913e60183799b1b440181fd9912641191fdb9b26619938df1f267cd9b8df1e237cf1e85e1c227c70e',
                    '00000000040830e3c3c7ce1c31f3e3e7df1e31f3f3e69b3671bb33661132799b12241830599b12271c30599b12679c3cc98b13678e1e499b13e7870e799b13c40183f99b124411a3f99b326611b2cdf3f6679f368cf3e627df1e85e1c227ce1c',
                    '31e1e3c7cf0e31f1e3e7cf1e31b13266891379993236199379991236181159991a361810599912378c18498912278f1e498913e7870f699913e60183f9991a460191fd99126611b1fd99326619b38df17267dd9b85f1e237cf1f87e1c227c70e'],
 'pelvis_TOP': ['fffc1ff03ff8fffc3ff83ffe0f807c7c3e7e0780f83e3c0f0780f01f3c0f0781e00f3c0f0781e00f3c0f0781e0073c1f0781e0073ffe0781e00f3ffc0781e00f3c000780f01f3c000780f83e3c0007807e7c3c0007803ff83c0007800ff03c00',
                'fffc1ff03ff8fffc3ff83ffe0f807c7c3e1e0780f83e3c0f0780f01f3c0f0781e00f3c0f0781e00f3c0f0781e0073c1e0781e0073ffe0781e00f3ff00781e00f3c000780f01f3c000780f83e3c0007807c7c3c0007803ff83c0007800ff03c00',
                'fffc1ff03ff0fffc3ff83ffe6fd87c7c3e7e0780f83e3c0f0780f01f3c0f0781e00f3c0f0781e00f3c0f0781e0073e1f0781e0073ffe0781e00f3ffc0781e00f3c000780f01f3c000780f83e3c0007807e7c3c0007803ff83c0007800ff03c00',
                '000001000000fffc1ff01ff0fffc3ff83ffe7ff87e7c3f3e0780f03e3c0f0781e00f3c0f0781e00f3c0f0781e00f3e1e0781e0073f3e0781e0073ffc0781e00f3ff80781e00f3e000780f03e3c000780fefc3c0007803ff83c0003800ff03800',
                'fffc1ff03ff0fffc3ff83ffe07807c7c3c7e0780f81e3c0f0780f00f3c0f0781e00f3c0f0781e00f3c0f0781e0073c1e0781e00f3ffe0781e00f3ffc0781e00f3c000780f00f3c000780f81e3c0007807e7c3c0007803ff83c0007800ff03c00'],
 'pelvis_DAH': ['ffc00fe0780fffe00fe0780ff3f00fc0780ff0f80ee0780ff07c0ef0780ff03c1ef0780ff03c1e70780ff03c18787ffff03c38787ffff03c3ef8780ff03c3ff8780ff07c7ffc780ff0f8fffc780ffff0f01c780fffe0e00c780fff81e00e780f',
                'ffc00780780effe00fc0780ff1f00fe0780ff0f80fe0780ff07c0ff0780ff03c1cf0780ff03c1870780ff03c18787ffff03c38787ffff03c3ef8780ff03c3ff8780ff0787ffc780ff0f8fffc780ffbf0f01c780fffe0e00c780fff80e00c780e',
                'ffc00780780effe00fc0780ffbf00fe0780ff0f80fe0780ff07c0ff0780ff03c1cf0780ff03c1870780ff03c18787ffff03c38787ffff03c3ef8780ff03c3ff8780ff0787ffc780ff0f8fffc780ffbf0f01c780fffe0f00c780fff80e00c780e',
                'ff800780380effe00fc0780ffbf00fe0780ff0f81fe0780ff07c1ff0780ff03c1cf0780ff03c18707c1ff01c18787ffff01c38787ffff03c3ef87c1ff03c3ff8780ff0787ff8780ff0f8fff8780ffff0f01c780fffe0e01c780f7f80e00c380e',
                'ffc00fe0780fffe00fe0780ff1f00fe0780ff0f80ec0780ff07c0ee0780ff03c1ef0780ff03c1ef0780ff01c18787ffff03c38787ffff03c3978780ff03c3ff8780ff0787ffc780ff0f8fffc780ffff0f01c780fffe0e00c780fff81e00c780f']}


# Metric titles sampled from the original Sportsbox screenshot.
SPORTSBOX_SWAY_TITLES = {
    "chest": "18000000030000003c40000607800000664000060cc00000c25870cf0c511311c07cf9e70c1937b1c06c89260789a4d3c044898603cba193c044f8e600cee7dac24480660c4eecce664489260cc6ecce7e44f9e307c445cc3c4470e3078447c4000000000000000c000000000000000c00000000000000080000000000000008",
    "pelvis": "f002008007000000f80200000f8000008c0200000cc0000084e2448e0810272184f2649f0c132fb38d9a64900f1b20b2fd9a2498039b6192f9fa2c8e00cbc792c1823883084ccd9e8182388308ccc89c81f2189f0fcccf8c80f2188f078ccf8c004000040200000c000000000000000800000000000000080000000000000018",
}


# Card layouts sampled from the Sway screen. The badge is right-aligned.
# Each offset locates the center of the card relative to the badge text.
SPORTSBOX_SWAY_CARDS = {
    "P4": ((1033, 276, 1098, 311), -96.5, "000001e00000fffe1ff81ffe7ffe3ffc1fff03c03c0e1e0f03c0700f1c0703c0f0079c0303c0f0079c0303c0e0079fff03c0e0079fff03c0f0079ffc03c0f0079ff803c070071e0003c03c0e1c0003c03ffc1c0003c01ff81c00000007e00000"),
    "P7": ((1312, 276, 1405, 311), -82.5, "000000001000cc19f8707cffcc19f870feffce198c71c618ce198cd98618ce398cd98018ce398cd98018cf39fc998018cf79fd998018cb79f9d98018c9d9f1f98018c9d981f98618c9d981fdc618c899818cfe18c89981047c18000000003800"),
    "BS_MAX": ((1595, 276, 1720, 311), -67.5, "00800400000cf1e44e66589ef3e4df66599ed334996658b39b35992659b39a05982edca0f2079c2edca0f6070e2a94a3fe07072a97a79a07833b9323ca05813b93a18b34919993b3db34d91991b3f9e4df19919ef1e44f19919e00c00600000c"),
    "SLIDE": ((1886, 276, 2018, 311), -59.0, "000000800180f38cc9cbd399ffccc9cbd3d924cccb499259244cca499649245ceb09946d24deeb99947d27d6e9c9947d2792e9c9947f2796b849947b279ed869947b249eda69965b249edb69925b24b2d9c993db24d2c9c993d9000000800180"),
}
SPORTSBOX_SLIDE_TITLES = {
    "chest": "0ff07000000000001ff87000000000183efc700000000038381e700000000078700c77e03f03f0ff70087fe07f03fcfff0007ff0ff87fc7ff0007871c1c70c18f0007831ddc7e018f0007031ffc3f81870007031e000fc18700c7031c0001e18381e7031e1860e183e7c7030f3c71c1c1ff870307f83fc1f07e070303f01f81f",
    "pelvis": "ff00006000380000ff80006000180000ffc0006000000000c0e0006000000000e0e1f06302107e00c0e3f86387387f00c0e71c618738e380e0e70c608638e000ffcf0c60c638f000ff8ffc60ce387f00fc0ffc60ec381f80c00e0060fc380381e0071c6078386380c007fc607838ff80e003f86078387f800000e00000001c00",
}
SPORTSBOX_SLIDE_WORD = "3f038c00e0003f838c00e0007fc38000e000e0e38000e000e0e38c0fe0f8f0038c3fe1fe78038c3fe1fe7f038c78e3860fc38c70e3ff03e38c6067ff00e38c6067fec0f38c60e780e0e38c70e304f9e38c38e3ce7fc38c3fe1fe3f838c1fe0fc"


def _sportsbox_color_mask(crop):
    rgb = np.asarray(crop)
    return (rgb.max(axis=2) > 140) & (np.ptp(rgb, axis=2) > 65)


def _sportsbox_glyphs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask.any(axis=0), False]))
    for left, right in edges.reshape(-1, 2):
        fragment = mask[:, left:right]
        ys = np.flatnonzero(fragment.any(axis=1))
        yield left, right, int(ys[0]), fragment[ys[0]:ys[-1] + 1]


def _sportsbox_fingerprint(mask, size):
    ys, xs = np.where(mask)
    if not xs.size:
        raise ValueError("文字を検出できませんでした。")
    boxed = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    sample = Image.fromarray(boxed.astype(np.uint8) * 255).resize(size, SPORTSBOX_RESAMPLE)
    return np.asarray(sample).flatten() >= 128


def _sportsbox_white_mask(crop):
    return np.asarray(crop).min(axis=2) >= 165


def _sportsbox_distance(sample, encoded):
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(encoded), dtype=np.uint8))
    return np.mean(sample != bits)


def _sportsbox_read_number(image, y, bounds, digit_templates):
    left, right = bounds
    cut_off = right > image.width
    scan_left = left + 6
    scan_right = min(right - 6, image.width)
    groups = list(_sportsbox_glyphs(_sportsbox_color_mask(image.crop((scan_left, y, scan_right, y + 62)))))
    if not groups:
        return None
    last_x = groups[-1][1] + scan_left
    has_degree = 12 <= groups[-1][3].shape[0] <= 25 and groups[-1][2] < 20
    if has_degree:
        degree_start = groups[-1][0] + scan_left
        groups.pop()
    if not groups:
        return None
    first_x = groups[0][0] + scan_left
    digit_end = groups[-1][1] + scan_left
    if not has_degree and not cut_off:
        return None
    if cut_off:
        # The reference crop can hide the degree symbol. Infer its expected
        # position from the text alignment, while rejecting clipped digits.
        if has_degree and not 4 <= degree_start - digit_end <= 13:
            return None
        if not has_degree and digit_end + 7 < image.width:
            return None
        if last_x == image.width and not has_degree:
            return None
        if abs((first_x + digit_end + 29) / 2 - (left + right) / 2) > 8:
            return None

    signed = groups[0][3].shape[0] <= 9
    if signed:
        dash = groups.pop(0)[3]
        if not 12 <= dash.shape[1] <= 23 or dash.shape[0] < 4:
            return None
    if not 1 <= len(groups) <= 3:
        return None
    digits = []
    for _, _, _, shape in groups:
        h, w = shape.shape
        if not 35 <= h <= 47 or not 13 <= w <= 36:
            return None
        sample = _sportsbox_fingerprint(shape, (16, 24))
        scores = sorted((min(_sportsbox_distance(sample, ref) for ref in refs), digit) for digit, refs in digit_templates.items())
        if scores[0][0] > .14 or scores[1][0] - scores[0][0] < .035:
            return None
        digits.append(scores[0][1])
    value = int("".join(digits)) * (-1 if signed else 1)
    return value if -180 <= value <= 180 else None


def _sportsbox_word_matches(white, box, templates, search):
    """Locate a label from its shape without assuming the original crop starts at (0, 0)."""
    x0, y0, x1, y1 = box
    dx, dy = search
    left, right = max(0, x0 - dx), min(white.shape[1], x1 + dx)
    top, bottom = max(0, y0 - dy), min(white.shape[0], y1 + dy)
    region = white[top:bottom, left:right]
    expected_x, expected_y = (x0 + x1) / 2, (y0 + y1) / 2
    size = (len(templates[0]) // 4, 16)
    word_gap = 16 if size[0] == 64 else 8
    seen = set()
    best = []
    for strip_height in (24, 34, 46):
        for y in range(0, len(region) - strip_height + 1, 6):
            strip = region[y:y + strip_height]
            occupied = np.flatnonzero(strip.any(axis=0))
            if not len(occupied):
                continue
            splits = np.flatnonzero(np.diff(occupied) > word_gap) + 1
            for columns in np.split(occupied, splits):
                a, b = columns[0], columns[-1] + 1
                width = b - a
                if not .40 * (x1 - x0) <= width <= 1.30 * (x1 - x0):
                    continue
                word = strip[:, a:b]
                ys = np.flatnonzero(word.any(axis=1))
                if ys[0] == 0 or ys[-1] == strip_height - 1 or not 11 <= ys[-1] - ys[0] + 1 <= 34:
                    continue
                bounds = (a + left, y + top + ys[0], b + left, y + top + ys[-1] + 1)
                if bounds in seen:
                    continue
                seen.add(bounds)
                sample = _sportsbox_fingerprint(word, size)
                error = min(_sportsbox_distance(sample, ref) for ref in templates)
                if error <= .19:
                    cx, cy = (bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2
                    cost = error + .035 * abs(cx - expected_x) / max(1, dx) + .035 * abs(cy - expected_y) / max(1, dy)
                    best.append((cost, cx, cy))
    return sorted(best)


def _sportsbox_read_shifted_number(image, x, y, card_width, sway=False):
    left = max(0, round(x - card_width * .46))
    right = min(image.width, round(x + card_width * .46))
    top = max(0, round(y - 13))
    bottom = min(image.height, round(y + 73))
    if right - left < 20 or bottom - top < 15:
        return None
    rgb = np.asarray(image.crop((left, top, right, bottom)))
    bright, chroma = rgb.max(axis=2), np.ptp(rgb, axis=2)
    templates = SPORTSBOX_GLYPH_TEMPLATES["digits"]

    def read_mask(mask):
        groups = list(_sportsbox_glyphs(mask))
        decoded = []
        for a, b, gy, glyph in groups:
            gh, gw = glyph.shape
            if not 26 <= gh <= 58 or not 8 <= gw <= .95 * gh:
                decoded.append(None)
                continue
            fp = _sportsbox_fingerprint(glyph, (16, 24))
            scores = sorted((min(_sportsbox_distance(fp, ref) for ref in refs), digit)
                            for digit, refs in templates.items())
            score, digit = scores[0]
            decoded.append(digit if score <= .17 and scores[1][0] - score >= .03 else None)

        hits = []
        for k, (unit_left, unit_right, gy, glyph) in enumerate(groups):
            gh, gw = glyph.shape
            if not 8 <= gh <= 29 or not k:
                continue
            if sway:
                # Two strokes are often separate in the original PNG and joined after resizing.
                if k + 1 < len(groups) and .28 <= gw / gh <= 1.1:
                    next_left, next_right, next_y, next_glyph = groups[k + 1]
                    nh, nw = next_glyph.shape
                    if (0 <= next_left - unit_right <= 6 and abs(next_y - gy) <= 4
                            and .70 <= nh / gh <= 1.30 and .28 <= nw / nh <= 1.1):
                        unit_right = next_right
                    else:
                        continue
                elif not 1.25 <= gw / gh <= 2.5:
                    continue
            elif not .55 <= gw / gh <= 1.55:
                continue

            j = k
            decimal = None
            while j and groups[j][0] - groups[j - 1][1] <= 17:
                if decoded[j - 1] is not None:
                    j -= 1
                    continue
                _, _, dot_y, dot = groups[j - 1]
                dh, dw = dot.shape
                _, _, digit_y, digit = groups[k - 1]
                if (sway and decimal is None and j < k and j >= 2 and decoded[j - 2] is not None
                        and 3 <= dh <= 15 and .50 <= dw / dh <= 1.8
                        and dot_y >= digit_y + .68 * digit.shape[0]):
                    decimal = j - 1
                    j -= 1
                    continue
                break
            if not 1 <= k - j <= (5 if sway else 3):
                continue
            if decimal is not None and not 1 <= k - decimal - 1 <= 2:
                continue
            first_digit = groups[j]
            digit_y, digit_h = first_digit[2], first_digit[3].shape[0]
            if abs(gy - digit_y) > .32 * digit_h or not .23 <= gh / digit_h <= .65:
                continue
            if any(abs(groups[i][2] - digit_y) > .17 * digit_h
                   or abs(groups[i][3].shape[0] - digit_h) > .20 * digit_h
                   for i in range(j, k) if i != decimal):
                continue
            signed = False
            start = first_digit[0]
            if j and start - groups[j - 1][1] <= 17:
                sign_left, _, sy, sign = groups[j - 1]
                sh, sw = sign.shape
                sign_center = sy + sh / 2
                if not (.35 * digit_h <= sign_center - digit_y <= .80 * digit_h
                        and .20 * digit_h <= sw <= .78 * digit_h):
                    continue
                if sh <= .25 * digit_h and sw >= 1.7 * sh:
                    signed = True
                elif not (.70 <= sw / sh <= 1.4 and sh <= .75 * digit_h
                          and sign[sh // 2].mean() >= .65 and sign[:, sw // 2].mean() >= .65):
                    continue
                start = sign_left
            center_error = abs(left + (start + unit_right) / 2 - x)
            if start == 0 or unit_right == mask.shape[1] or center_error > card_width * .18:
                continue
            number = "".join("." if i == decimal else decoded[i] for i in range(j, k))
            if sway and len(number) > 1 and number[0] == "0" and number[1].isdigit():
                continue
            value = (float(number) if sway else int(number)) * (-1 if signed else 1)
            limit = 100 if sway else 180
            if -limit <= value <= limit:
                hits.append((center_error, value))
        hits.sort()
        if len(hits) > 1 and hits[0][1] != hits[1][1] and hits[1][0] - hits[0][0] < card_width * .08:
            return []
        return [value for _, value in hits[:1]]

    # Multiple masks retain pale digits and antialiased JPEG strokes.
    colored = [v for threshold, saturation in ((125, 42), (155, 65), (100, 30))
               for v in read_mask((bright >= threshold) & (chroma >= saturation))]
    if colored and not sway:
        return colored[0] if len(set(colored)) == 1 else None
    luminance = np.asarray(Image.fromarray(rgb).convert("L"))
    background, foreground = np.percentile(luminance, (50, 99.5))
    contrast = []
    if foreground - background >= 26:
        contrast = [v for fraction in (.43, .55, .68)
                    for v in read_mask(luminance >= background + fraction * (foreground - background))]
    votes = colored + contrast
    return votes[0] if len(votes) >= 2 and len(set(votes)) == 1 else None


def _read_shifted_sportsbox_layout(image, values, sway=False):
    image = image.resize(SPORTSBOX_REFERENCE_SIZE, SPORTSBOX_RESAMPLE)
    white = _sportsbox_white_mask(image)
    glyphs = SPORTSBOX_GLYPH_TEMPLATES
    titles = SPORTSBOX_SWAY_TITLES if sway else glyphs
    for row, (number_top, cards, title_y) in SPORTSBOX_ROWS.items():
        metrics = SPORTSBOX_METRICS if sway else (row,)
        if all(all(metric in phase for metric in metrics) for phase in values.values()):
            break
        boxes = SPORTSBOX_BADGES[row]
        anchors = {}
        for code, badge, box in zip(SPORTSBOX_POSITIONS, ("Address", "TOP", "DAH"), boxes):
            search = (1300, 180) if sway else (185, 125)
            matches = _sportsbox_word_matches(white, box, glyphs[row + "_" + badge], search)
            if matches:
                _, x, y = matches[0]
                anchors[code] = (x, y, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

        # Estimate card spacing from label pairs where the order and spacing agree.
        ordered = list(anchors.values())
        scales = [(bx - ax) / (br - ar)
                  for i, (ax, ay, ar, _) in enumerate(ordered)
                  for bx, by, br, _ in ordered[i + 1:] if abs(ay - by) < 32]
        scale_x = float(np.median([s for s in scales if .72 <= s <= 1.32] or [1.]))
        for code, (left, right) in zip(SPORTSBOX_POSITIONS, cards):
            if code not in anchors or all(metric in values[code] for metric in metrics):
                continue
            x, y, ref_x, ref_y = anchors[code]
            tx = x + (left + 6 - ref_x) * scale_x
            ty = y + title_y - ref_y
            title_box = (round(tx), round(ty), round(tx + 139 * scale_x), round(ty + 29))
            candidates = []
            for metric in metrics:
                matches = _sportsbox_word_matches(white, title_box, [titles[metric]], (55, 43))
                if matches:
                    candidates.append((*matches[0], metric))
            candidates.sort()
            if not candidates or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < .025):
                continue
            _, title_x, title_center, metric = candidates[0]
            if metric in values[code]:
                continue
            # The title confirms Chest/Pelvis, while the badge anchors the horizontal card.
            number_x = x + ((left + right) / 2 - ref_x) * scale_x
            number_y = title_center + number_top - title_y - 14.5
            if abs(title_x - (tx + 69.5 * scale_x)) > 58:
                continue
            value = _sportsbox_read_shifted_number(image, number_x, number_y, (right - left) * scale_x, sway)
            if value is not None:
                values[code][metric] = value
    return values


def _read_sway_cards(image):
    image = image.resize(SPORTSBOX_REFERENCE_SIZE, SPORTSBOX_RESAMPLE)
    white = _sportsbox_white_mask(image)
    readings = {}
    for code, (box, number_offset, badge) in SPORTSBOX_SWAY_CARDS.items():
        cards = {}
        titles = SPORTSBOX_SLIDE_TITLES if code == "SLIDE" else SPORTSBOX_SWAY_TITLES
        title_width = 90 if code == "SLIDE" else 144
        badge_matches = _sportsbox_word_matches(white, box, [badge], (1750, 640))
        centers = []
        for _, badge_x, badge_y in badge_matches:
            if any(abs(badge_x - x) < 8 and abs(badge_y - y) < 8 for x, y in centers):
                continue
            centers.append((badge_x, badge_y))
            number_x = badge_x + number_offset
            tx, ty = round(number_x - 146), round(badge_y - 26)
            title_box = (tx, ty, tx + title_width, ty + 31)
            candidates = []
            for metric, title in titles.items():
                title_matches = _sportsbox_word_matches(white, title_box, [title], (46, 14))
                if title_matches:
                    candidates.append((title_matches[0][0], metric))
            candidates.sort()
            if not candidates or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < .025):
                continue
            if code == "SLIDE":
                slide_box = (tx, ty + 26, tx + 85, ty + 57)
                if not _sportsbox_word_matches(white, slide_box, [SPORTSBOX_SLIDE_WORD], (115, 25)):
                    continue
            metric = candidates[0][1]
            value = _sportsbox_read_shifted_number(image, number_x, badge_y + 55, 290, sway=True)
            if value is not None:
                cards.setdefault(metric, set()).add(value)
        readings[code] = {metric: next(iter(numbers)) for metric, numbers in cards.items()
                          if len(numbers) == 1}
    return readings


def read_sportsbox_angles(data, sway=False):
    """Return detected values, leaving unconfirmed cells empty."""
    with Image.open(io.BytesIO(data)) as source:
        if source.width * source.height > 20_000_000:
            raise ValueError("画像が大きすぎます。横長のSportsbox画面のスクリーンショットを選び直してください。")
        image = ImageOps.exif_transpose(source).convert("RGB")

    if min(image.size) < 240:
        raise ValueError("画像が小さすぎます。縮小する前のスクリーンショットを選び直してください。")
    candidates = [image] if image.width >= image.height else [
        image.transpose(turn) for turn in (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_270)
    ]
    results = []
    for candidate in candidates:
        values = {code: {} for code in SPORTSBOX_POSITIONS}
        if not sway and abs(candidate.width / candidate.height - SPORTSBOX_REFERENCE_SIZE[0] / SPORTSBOX_REFERENCE_SIZE[1]) <= .06:
            values = _read_sportsbox_layout(candidate)
        _read_shifted_sportsbox_layout(candidate, values, sway)
        if sway:
            for code, metrics in _read_sway_cards(candidate).items():
                if metrics:
                    values.setdefault(code, {}).update(metrics)
        results.append(values)
    return max(results, key=lambda values: sum(map(len, values.values())))


def _read_sportsbox_layout(image):
    image = image.resize(SPORTSBOX_REFERENCE_SIZE, SPORTSBOX_RESAMPLE)

    templates = SPORTSBOX_GLYPH_TEMPLATES
    values = {code: {} for code in SPORTSBOX_POSITIONS}
    for metric, (y, cards, title_y) in SPORTSBOX_ROWS.items():
        for (left, right), code, badge_box, badge in zip(cards, SPORTSBOX_POSITIONS, SPORTSBOX_BADGES[metric], ("Address", "TOP", "DAH")):
            title_box = (left + 6, title_y, left + 145, title_y + 29)
            try:
                title = _sportsbox_fingerprint(_sportsbox_white_mask(image.crop(title_box)), (64, 16))
                position = _sportsbox_fingerprint(_sportsbox_white_mask(image.crop(badge_box)), (48, 16))
            except ValueError:
                continue
            if _sportsbox_distance(title, templates[metric]) > .15:
                continue
            if min(_sportsbox_distance(position, ref) for ref in templates[metric + "_" + badge]) > .14:
                continue
            value = _sportsbox_read_number(image, y, (left, right), templates["digits"])
            if value is not None:
                values[code][metric] = value
    return values


def merge_sportsbox_readings(readings: list[dict], positions=SPORTSBOX_POSITIONS,
                             metrics=SPORTSBOX_METRICS) -> tuple[dict, list]:
    values = {code: {} for code in positions}
    conflicts = []
    for code in values:
        for metric in metrics:
            candidates = {result.get(code, {}).get(metric) for result in readings} - {None}
            if len(candidates) == 1:
                values[code][metric] = candidates.pop()
            elif candidates:
                conflicts.append((code, metric))
    return values, conflicts




def parse_sportsbox_input(raw: str, sway: bool) -> int | float | None:
    number = unicodedata.normalize("NFKC", raw).strip().replace("−", "-")
    if not number:
        return None
    if sway:
        number = re.sub(r"""\s*(?:"|′′|'')$""", "", number)
        pattern = r"[+-]?(?:[0-9]+(?:\.[0-9]{1,2})?|\.[0-9]{1,2})"
        limit = 100
    else:
        number = re.sub(r"\s*°$", "", number)
        pattern = r"[+-]?[0-9]+"
        limit = 180
    if len(number) > 12 or not re.fullmatch(pattern, number):
        raise ValueError("数値の書式を確認してください。")
    value = float(number) if sway else int(number)
    if abs(value) > limit:
        raise ValueError(f"−{limit}〜{limit}の範囲で入力してください。")
    return value


def calculate_sway_slide(values: dict, metric: str) -> float | None:
    top = values.get("P4", {}).get(metric)
    maximum = values.get("BS_MAX", {}).get(metric)
    if top is None or maximum is None:
        return None
    return round(top - maximum, 2)

