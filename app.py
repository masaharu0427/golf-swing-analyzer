"""ゴルフスイング分析 — NiceGUI 版（Hugging Face Spaces 用）。
起動: python app.py  →  http://localhost:7860
"""
from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import traceback
import uuid

import cpu_limits  # noqa: F401  Sets thread counts before cv2 / numpy load (see core.py).
import cv2  # noqa: E402
from fastapi.responses import HTMLResponse
from nicegui import Client, app, background_tasks, run, ui
from PIL import Image

from core import (
    CPU_THREADS, COLORS, DEFAULT_LINES, DEFAULT_PHASE_NOTE_COLOR, DEFAULT_PHASE_NOTE_POSITION,
    DEFAULT_PHASE_NOTE_SIZE, DEFAULT_TARGET_SIDE, FRONT_DEFAULT_LINES, FRONT_ONLY_LINES,
    KNEE_LANDMARKS, LINE_NAMES, LINE_WIDTHS, P_CODES, PELVIS_PROFILE_LABELS, PHASE_NOTE_MAX_CHARS,
    PHASE_NOTE_SIZES, REAR_ONLY_LINES, RIGHT_LEG_POINTS, SPORTSBOX_IRON_LABELS, SPORTSBOX_METRICS,
    SPORTSBOX_POSITIONS, SPORTSBOX_SWAY_METRICS, SPORTSBOX_SWAY_POSITIONS, SWAY_CIRCLE_POINTS,
    THIN_DEFAULT_LINES, accept_editor_event, analyze_skeleton, build_job, calculate_sway_slide,
    default_pelvis_position, draw_annotations, editor_phase_change, export_images, export_video,
    get_pose, in_positions, initial_guides, merge_sportsbox_readings, normalize_video,
    parse_sportsbox_input, pause_plan, pelvis_displacement_labels, pelvis_overlay, pelvis_text_overlay,
    pelvis_track, pelvis_value_color, phase_note_overlay, prepare_original_export, primitives_for,
    read_frame, read_sportsbox_angles, rear_reference_x, right_leg_reference, rod_length_px,
    sportsbox_overlay, tracked_sway_point, valid_point, video_info,
)
from web_components import (
    BRIDGE_JS, CALIBRATION_HTML, EDITOR_HTML, WORKSPACE_ID_JS, upload_html,
)

print(f"[Golf] compute threads: {CPU_THREADS} (host CPUs: {os.cpu_count()})", flush=True)

JOBS_ROOT = Path(tempfile.gettempdir()) / "golf-swing-jobs"
JOBS_ROOT.mkdir(parents=True, exist_ok=True)
MEDIA_URL = "/golf-media"
app.add_media_files(MEDIA_URL, JOBS_ROOT)
JOB_TTL_SECONDS = 24 * 60 * 60
CSS = Path(__file__).with_name("web_ui.css").read_text(encoding="utf-8")

# Pages that run inside iframes. They exchange render/value messages with the page
# through StBridge (see web_components.BRIDGE_JS).
COMPONENT_PAGES = {
    "editor": EDITOR_HTML,
    "upload-video": upload_html("video"),
    "upload-video-compressed": upload_html("video", compress=True),
    "upload-video-original": upload_html("video", after_send="。下の「分析動画を作成」を押してください。"),
    "upload-image": upload_html("image"),
    "calibration": CALIBRATION_HTML,
}
COMPONENT_VERSIONS = {name: hashlib.sha256(html.encode()).hexdigest()[:12] for name, html in COMPONENT_PAGES.items()}


@app.get("/st-component/{name}")
def component_page(name: str):
    html = COMPONENT_PAGES.get(name)
    if html is None:
        return HTMLResponse("Not found", status_code=404)
    return HTMLResponse(html, headers={"Cache-Control": "public, max-age=3600"})


WORKSPACE_SETTINGS = {
    "active_p", "active_line", "camera_mode", "enabled_lines", "styles",
    "line_visibility_recovered",
    "show_p1_reference", "target_side", "custom_positions", "show_phase_list",
    "pause_positions", "pause_seconds", "individual_pause_times", "pause_seconds_by_position",
    "snapshot_positions", "upload_method",
    "back_vertical_dash_initialized", "swing_handedness",
}
UPLOAD_METHODS = ["縮小して送信", "通常（PCなど）", "Android向け（分割送信）"]


def workspace_file(workspace_id: str) -> Path:
    return Path(tempfile.gettempdir()) / "golf_swing_workspace" / f"{workspace_id}.json"


def remove_old_jobs() -> None:
    limit = time.time() - JOB_TTL_SECONDS
    for folder in JOBS_ROOT.iterdir():
        try:
            if folder.stat().st_mtime < limit:
                shutil.rmtree(folder, ignore_errors=True)
        except OSError:
            pass


# --------------------------------------------------------------------------------------
# Uploads
# --------------------------------------------------------------------------------------
def accept_mobile_upload(state: dict, event, size_limit_mb: int) -> bool:
    if not isinstance(event, dict):
        return False
    transfer_id = event.get("id")
    if not isinstance(transfer_id, str) or not re.fullmatch(r"[A-Za-z0-9-]{1,80}", transfer_id):
        return False
    kind = event.get("kind")
    if kind == "begin":
        if state.get("id") == transfer_id:
            return False
        size = event.get("size")
        name = event.get("name")
        if not isinstance(size, int) or isinstance(size, bool) or not 0 < size <= size_limit_mb * 1024 * 1024:
            return False
        if not isinstance(name, str) or not 0 < len(name) <= 512:
            return False
        original_hash = event.get("original_sha256")
        if original_hash is not None and (
            not isinstance(original_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", original_hash)
        ):
            return False
        state.clear()
        state.update(id=transfer_id, name=name, size=size, data=bytearray(), next_seq=0, complete=False,
                     error=None, original_sha256=original_hash)
        return True
    if kind != "chunk" or state.get("id") != transfer_id or state.get("error"):
        return False
    seq = event.get("seq")
    if not isinstance(seq, int) or isinstance(seq, bool) or seq != state.get("next_seq"):
        return False
    encoded = event.get("data")
    try:
        if not isinstance(encoded, str) or len(encoded) > 349528:
            raise ValueError("送信データのサイズが不正です。")
        chunk = base64.b64decode(encoded, validate=True)
        expected = min(262144, state["size"] - len(state["data"]))
        if not expected or len(chunk) != expected:
            raise ValueError("ファイルの一部を受信できませんでした。もう一度ファイルを選んで送信してください。")
        state["data"].extend(chunk)
        state["next_seq"] += 1
        state["complete"] = len(state["data"]) == state["size"]
    except (ValueError, TypeError) as exc:
        state["error"] = str(exc)
    return True


class MobileUpload:
    def __init__(self, state: dict):
        self.name = state["name"]
        self.size = state["size"]
        self.file_id = state["id"]
        self.data = state["data"]
        self.original_sha256 = state.get("original_sha256")

    def getbuffer(self):
        return memoryview(self.data)


class FileUpload:
    """A file received with the regular upload button."""

    def __init__(self, name: str, data: bytes):
        self.name = name
        self.size = len(data)
        self.file_id = uuid.uuid4().hex
        self.data = data
        self.original_sha256 = None

    def getbuffer(self):
        return memoryview(self.data)


def mobile_result(state: dict) -> MobileUpload | None:
    return MobileUpload(state) if state.get("complete") and not state.get("error") else None


def upload_args(state: dict, max_side: int | None = None) -> dict:
    return dict(transfer_id=state.get("id"), next_seq=state.get("next_seq", -1),
                complete=state.get("complete", False), error=state.get("error"),
                name=state.get("name", ""), max_side=max_side)


def iframe(page: str, key: str, *, height: int = 0) -> ui.element:
    src = f"/st-component/{page}?v={COMPONENT_VERSIONS[page]}"
    return ui.element("iframe").props(f'src="{src}" data-st-key="{key}" frameborder="0"') \
        .classes("golf-frame").style(f"height:{height}px")


def analysis_time_text(job: dict) -> str:
    times = job.get("analysis_seconds") or {}
    convert, pose = times.get("convert"), times.get("pose")
    if convert is None:
        return ""
    if pose is None:
        return f"解析時間 {convert:.1f}秒（変換のみ・骨格解析なし）"
    return f"解析時間 {convert + pose:.1f}秒（変換 {convert:.1f}秒・骨格解析 {pose:.1f}秒）"


def caption(text: str) -> ui.label:
    return ui.label(text).classes("golf-caption")


def message(kind: str, text: str) -> ui.label:
    return ui.label(text).classes(f"golf-box {kind}")


def subheader(text: str) -> ui.label:
    return ui.label(text).classes("golf-subheader")


def png_data_url(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


class Progress:
    def __init__(self):
        self.value = 0.
        self.text = ""

    def __call__(self, value: float, text: str) -> None:
        self.value, self.text = float(value), text


# --------------------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------------------
class GolfPage:
    def __init__(self, client: Client):
        self.client = client
        self.s: dict = {}  # Per-tab state (settings, uploads and the current job).
        self.open: dict[str, bool] = {}
        self.msg: dict[str, list[tuple[str, str]]] = {}
        self.busy: str | None = None
        self.progress = Progress()
        self.uploads: dict[str, dict] = {}  # iframe key -> upload slot
        self.calibration_sent = None
        self.frame_cache: dict = {}
        self.adjust_chosen = False  # Whether a line was picked in 「ラインの調整」 on this screen.
        user_agent = client.request.headers.get("user-agent", "") if client.request else ""
        self.default_mobile = bool(re.search(r"Android|iPhone|iPad|iPod|Mobile", user_agent, re.I))

    # ------------------------------------------------------------------ helpers
    # A handler runs in the slot of the element that fired it. When a redraw replaces that
    # element, ui.notify / ui.run_javascript / ui.download would fail with "The parent element
    # this slot belongs to has been deleted", so they always go through the client instead.
    def js(self, code: str) -> None:
        if self.alive():
            self.client.run_javascript(code)

    def notify(self, *args, **kwargs) -> None:
        if self.alive():
            with self.client:
                ui.notify(*args, **kwargs)

    def download(self, *args, **kwargs) -> None:
        if self.alive():
            with self.client:
                ui.download(*args, **kwargs)

    def alive(self) -> bool:
        return self.client.id in Client.instances

    @property
    def job(self) -> dict | None:
        return self.s.get("job")

    def expander(self, key: str, title: str, default: bool = False) -> ui.expansion:
        if key not in self.open:
            self.open[key] = default
        return ui.expansion(title, value=self.open[key],
                            on_value_change=lambda e: self.open.__setitem__(key, e.value)).classes("golf-panel w-full")

    def show_messages(self, section: str) -> None:
        for kind, text in self.msg.get(section, []):
            message(kind, text)

    def clear_outputs(self) -> None:
        job = self.job
        if job:
            job["output_video"] = None
            job["output_images"] = None

    # ------------------------------------------------------------------ prelude (top of render_app)
    def prepare(self) -> dict:
        state = self.s
        state.setdefault("camera_mode", "back")
        styles = state.setdefault("styles", {})
        rear_mode = state["camera_mode"] == "back"
        default_lines = DEFAULT_LINES if rear_mode else FRONT_DEFAULT_LINES
        state.setdefault("enabled_lines", default_lines[:])
        if styles and "back_vertical" not in styles and rear_mode:
            state["enabled_lines"] = list(dict.fromkeys([*state["enabled_lines"], *REAR_ONLY_LINES]))
        for key, color in COLORS.items():
            styles.setdefault(key, {"color": color, "width": 2 if key in THIN_DEFAULT_LINES else 3,
                                    "dash": "dashed" if key in ("hip", "back_vertical") else "solid", "positions": []})
        if not state.get("back_vertical_dash_initialized"):
            vertical_style = styles["back_vertical"]
            if vertical_style["color"].upper() == COLORS["back_vertical"] and vertical_style["dash"] == "solid":
                vertical_style["dash"] = "dashed"
            state["back_vertical_dash_initialized"] = True
        if styles["shoulders"]["color"].upper() == "#69F0AE":
            styles["shoulders"]["color"] = COLORS["shoulders"]
        unavailable = FRONT_ONLY_LINES if rear_mode else REAR_ONLY_LINES
        available = [line for line in LINE_NAMES if line not in unavailable]
        enabled = [line for line in state["enabled_lines"] if line in available]
        if not state.get("line_visibility_recovered"):
            if not enabled:
                enabled = default_lines[:]
                self.clear_outputs()
            state["line_visibility_recovered"] = True
        state["enabled_lines"] = enabled
        state.setdefault("show_p1_reference", True)
        state.setdefault("target_side", DEFAULT_TARGET_SIDE)
        state.setdefault("custom_positions", [])
        state.setdefault("pause_positions", ["P1", "P4", "P7"])
        state.setdefault("snapshot_positions", ["P1", "P4", "P7"])
        state.setdefault("pause_seconds", 2.)
        state.setdefault("upload_method", UPLOAD_METHODS[0])
        state.setdefault("swing_handedness", "右打ち")
        state.setdefault("do_ai", True)
        state.setdefault("max_side", 960)
        options = enabled or ["shaft"]
        if state.get("active_line") not in options:
            state["active_line"] = "shaft" if "shaft" in enabled else options[0]
        code = state.get("active_p", "P1")
        if code not in P_CODES:
            code = state["active_p"] = "P1"

        job = self.job
        if job:
            if not job.get("colored_pelvis_output"):
                if job.get("show_pelvis_overlay"):
                    self.clear_outputs()
                job["colored_pelvis_output"] = True
            if job.pop("show_shoulder_turn", False) and job.get("camera_mode") == "front":
                self.clear_outputs()
            if not job.get("fixed_shoulder_positions"):
                self.clear_outputs()
                job["fixed_shoulder_positions"] = True
            job["camera_mode"] = state["camera_mode"]
            if not job.get("pelvis_vertical_tracking"):
                if "pelvis_circle" in enabled:
                    self.clear_outputs()
                job["pelvis_vertical_tracking"] = True
            if not job.get("knee_vertical_tracking"):
                if not rear_mode and any(f"{guide}_circle" in enabled for guide in KNEE_LANDMARKS):
                    self.clear_outputs()
                job["knee_vertical_tracking"] = True
            if "back_vertical" not in job["guides"]:
                reference = get_pose(job, job["p_frames"]["P1"], "P1")
                job["guides"]["back_vertical"] = rear_reference_x(reference)
            job["show_p1_spine"] = rear_mode and state.get("show_p1_reference", True)
            job["target_dir"] = -1 if state.get("target_side", DEFAULT_TARGET_SIDE) == "左" else 1
        cfg = {key: {**copy.deepcopy(value), "enabled": key in enabled} for key, value in styles.items()}
        return dict(rear_mode=rear_mode, default_lines=default_lines, available=available, enabled=enabled,
                    code=code, line=state["active_line"], cfg=cfg, custom_positions=state["custom_positions"])

    # ------------------------------------------------------------------ layout
    def build(self) -> None:
        ui.add_head_html(f"<style>{CSS}</style>")
        ui.add_body_html(BRIDGE_JS)
        ui.on("st_component", self.on_component)
        self.ctx = self.prepare()
        with ui.column().classes("golf-main"):
            ui.label("ゴルフスイング分析").classes("golf-title")
            self.upload_section()
            with ui.element("div").classes("golf-workspace"):
                with ui.column().classes("golf-preview-col"):
                    self.line_button = ui.button("ライン設定", on_click=self.open_line_settings) \
                        .props("no-caps unelevated").classes("golf-panel-button w-full")
                    self.adjust_panel()
                    self.preview_header()
                    self.editor_holder = ui.column().classes("w-full gap-0")
                    with self.editor_holder:
                        iframe("editor", "editor", height=640)
                    self.preview_footer()
                    background_tasks.create(self.phase_list(), name="phase list")
                with ui.column().classes("golf-controls-col"):
                    self.sportsbox_panel()
                    self.text_panel()
                    self.pelvis_expansion = self.expander("pelvis", "基準棒・腰の移動量", False)
                    with self.pelvis_expansion:
                        self.pelvis_top()
                        self.calibration_holder = ui.column().classes("w-full gap-0")
                        with self.calibration_holder:
                            iframe("calibration", "calibration", height=420)
                        self.pelvis_results()
                    with ui.column().classes("golf-export w-full"):
                        self.export_settings()
                        self.export_original()
                        self.export_outputs()
        with ui.card().classes("golf-progress") as self.progress_card:
            self.progress_label = ui.label("")
            self.progress_bar = ui.linear_progress(value=0, show_value=False).props("color=primary")
        self.progress_card.set_visibility(False)
        ui.timer(.3, self.poll_progress)
        self.sync_visibility()

    def sync_visibility(self) -> None:
        job = self.job
        self.line_button.set_visibility(True)
        self.editor_holder.set_visibility(job is not None)
        self.pelvis_expansion.set_visibility(job is not None)
        show_picker = bool(job and job.get("pelvis_calibration", {}).get("visible") and self.calibration_sent)
        self.calibration_holder.set_visibility(show_picker)

    def update(self, *, skip: tuple = (), sportsbox: bool = False, upload: bool = False,
               export_original: bool = False) -> None:
        """Redraw everything that depends on the current state."""
        if not self.alive():
            return
        with self.client:  # See js() above: the firing element may be gone after a redraw.
            started = time.monotonic()
            self.ctx = self.prepare()
            # The preview first, so a change shows up right away; the panels follow.
            self.render_editor()
            if upload:
                self.upload_section.refresh()
            else:
                self.upload_status.refresh()
            if sportsbox:
                self.sportsbox_panel.refresh()
            for name in ("adjust_panel", "text_panel", "pelvis_top", "pelvis_results",
                         "preview_header", "preview_footer", "phase_list", "export_settings", "export_plan",
                         "export_outputs"):
                if name not in skip:
                    try:
                        getattr(self, name).refresh()
                    except Exception:  # One broken panel must not stop the others (e.g. the video).
                        print(f"[Golf] 画面の更新エラー（{name}）\n{traceback.format_exc()}", flush=True)
            if export_original:
                self.export_original.refresh()
            self.sync_visibility()
            self.save_workspace()
            elapsed = time.monotonic() - started
            if elapsed > .5:
                print(f"[Golf] 画面の更新 {elapsed:.1f}s", flush=True)

    # ------------------------------------------------------------------ upload section
    @ui.refreshable_method
    def upload_section(self) -> None:
        state = self.s
        rear_mode = state["camera_mode"] == "back"
        with self.expander("upload", "動画の取り込み", not bool(self.job)):
            subheader("動画を選ぶ")
            ui.radio(["正面撮影", "後方撮影"], value="後方撮影" if rear_mode else "正面撮影",
                     on_change=lambda e: self.switch_mode(e.value == "正面撮影")).props("inline")
            ui.radio(["右打ち", "左打ち"], value=state["swing_handedness"],
                     on_change=lambda e: state.__setitem__("swing_handedness", e.value)).props("inline")
            ui.label("動画の取り込み方法").classes("text-sm")
            ui.radio(UPLOAD_METHODS, value=state["upload_method"], on_change=self.on_upload_method).props("inline")
            method = state["upload_method"]
            if method == "縮小して送信":
                caption("端末内で縮小版を作り、縮小版だけを送ります。")
                self.upload_slot("video_compressed", "upload-video-compressed",
                                 state.setdefault("compressed_upload_state", {}), 200, lambda: state["max_side"])
            elif method == "Android向け（分割送信）":
                self.upload_slot("video_android", "upload-video", state.setdefault("android_upload_state", {}), 200)
            else:
                ui.upload(label="動画を選択", auto_upload=True, max_files=1,
                          max_file_size=200 * 1024 * 1024, on_upload=self.on_normal_upload,
                          on_rejected=lambda: self.notify("200 MB以下の動画を選んでください。", type="warning")) \
                    .props("flat bordered").classes("w-full")
                caption("ファイル名が出ない場合は、上の「Android向け（分割送信）」を選んでください。")
            with self.expander("load_details", "読み込みの詳細設定"):
                ui.checkbox("AI骨格解析を行う", value=state["do_ai"],
                            on_change=lambda e: state.__setitem__("do_ai", e.value))
                ui.select({720: "720px", 960: "960px"}, value=state["max_side"], label="解析用動画の長辺",
                          on_change=lambda e: self.set_max_side(e.value)).classes("w-full")
                caption("解析用動画のフレームレートは最大60fpsです。")
            self.upload_status()

    def current_upload(self):
        state = self.s
        method = state["upload_method"]
        if method == "縮小して送信":
            return mobile_result(state.get("compressed_upload_state", {}))
        if method == "Android向け（分割送信）":
            return mobile_result(state.get("android_upload_state", {}))
        return state.get("normal_upload")

    @ui.refreshable_method
    def upload_status(self) -> None:
        method = self.s["upload_method"]
        transfer = {"縮小して送信": "compressed_upload_state",
                    "Android向け（分割送信）": "android_upload_state"}.get(method)
        if transfer and self.s.get(transfer, {}).get("error"):
            message("error", self.s[transfer]["error"])
        uploaded = self.current_upload()
        if uploaded is not None:
            caption(f"受信済み：{uploaded.name}　{uploaded.size / 1024 / 1024:.1f} MB")
        ui.button("動画を読み込んで解析", on_click=self.load_video).props("color=primary unelevated") \
            .set_enabled(uploaded is not None and self.busy is None)
        self.show_messages("upload")
        if not self.job:
            if self.s.get("workspace_unavailable"):
                message("info", "前回の編集データを復元できませんでした。動画を選び直してください。")
            message("info", "動画を選んで「動画を読み込んで解析」を押してください。")

    def upload_slot(self, key: str, page: str, state: dict, limit: int, max_side=None, *,
                    section: str = "upload", on_complete=None) -> None:
        """Embed a chunked upload picker and remember how to handle its messages."""
        self.uploads[key] = dict(state=state, limit=limit, max_side=max_side, section=section,
                                 on_complete=on_complete)
        iframe(page, key, height=230)
        self.send_upload_args(key)

    def send_upload_args(self, key: str) -> None:
        slot = self.uploads[key]
        max_side = slot["max_side"]() if callable(slot["max_side"]) else slot["max_side"]
        self.js(f"StBridge.render({json.dumps(key)}, {json.dumps(upload_args(slot['state'], max_side))})")

    def on_upload_event(self, key: str, value) -> None:
        slot = self.uploads.get(key)
        if slot is None:
            return
        state = slot["state"]
        was_complete, had_error = state.get("complete"), state.get("error")
        if not accept_mobile_upload(state, value, slot["limit"]):
            self.send_upload_args(key)
            return
        self.send_upload_args(key)
        began = isinstance(value, dict) and value.get("kind") == "begin"
        finished = (state.get("complete") and not was_complete) or (state.get("error") and not had_error)
        if slot["section"] == "upload":
            if began or finished:
                self.upload_status.refresh()
        elif finished and slot["on_complete"]:
            # Redrawing the section replaces the picker, so wait until the transfer has ended.
            slot["on_complete"]()

    def on_normal_upload(self, e) -> None:
        # Read right away: the uploaded file is closed when the upload request ends.
        data = e.content.read()
        if not data:
            self.notify("動画が空です。端末に保存した動画を選び直してください。", type="warning")
            return
        self.s["normal_upload"] = FileUpload(e.name or "swing.mp4", data)
        self.upload_status.refresh()

    def on_upload_method(self, e) -> None:
        self.s["upload_method"] = e.value
        self.upload_section.refresh()
        self.save_workspace()

    def switch_mode(self, front: bool = False) -> None:
        self.s["camera_mode"] = "front" if front else "back"
        self.s["enabled_lines"] = (FRONT_DEFAULT_LINES if front else DEFAULT_LINES)[:]
        self.clear_outputs()
        # Also redraw the 撮影方向 choice in 動画の取り込み so both places agree.
        self.update(upload=True)
        if self.job:
            self.notify(f"{'正面' if front else '後方'}撮影の表示ラインに切り替えました")

    async def load_video(self) -> None:
        uploaded = self.current_upload()
        if uploaded is None or self.busy:
            return
        state = self.s
        max_side, do_ai = state["max_side"], state["do_ai"]
        left_handed = state["swing_handedness"] == "左打ち"
        self.msg["upload"] = []
        self.start_busy("upload", "動画を受信しました。変換しています…")
        remove_old_jobs()
        folder = JOBS_ROOT / uuid.uuid4().hex
        folder.mkdir(parents=True)
        warnings: list[str] = []

        def work():
            started = time.monotonic()
            suffix = Path(uploaded.name).suffix.lower()
            if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
                suffix = ".mp4"
            source = folder / ("source" + suffix)
            with source.open("wb") as f:
                f.write(uploaded.getbuffer())
            path = folder / "working.mp4"
            original_hash = getattr(uploaded, "original_sha256", None)
            if original_hash:
                info = video_info(source)
                if max(info["width"], info["height"]) > 960 or info["fps"] > 60.01:
                    raise ValueError("縮小版の解像度またはフレームレートが設定範囲を超えています。")
                source.replace(path)
            else:
                info = normalize_video(source, path, max_side)
            if info["seconds"] > 60:
                raise ValueError("1回のスイングを60秒以内に切り出してから読み込んでください。")
            converted = time.monotonic()
            poses = [None] * info["frames"]
            if do_ai:
                try:
                    self.progress(0, "AIモデルを準備しています（初回はダウンロードが必要です）…")
                    poses = analyze_skeleton(path, info, self.progress)
                    poses = poses[:info["frames"]] + [None] * max(0, info["frames"] - len(poses))
                except Exception as exc:
                    warnings.append(f"骨格解析ができませんでした：{exc}\nシャフト・ヒップと手描き線は利用できます。")
            done = time.monotonic()
            print(f"[Golf] {info['width']}x{info['height']} {info['frames']}コマ: 変換 {converted - started:.1f}s / "
                  f"骨格解析 {done - converted:.1f}s ({(done - converted) / max(1, info['frames']) * 1000:.0f}ms/コマ)",
                  flush=True)
            job = build_job(path, info, poses, folder, uploaded.name, left_handed=left_handed)
            job["analysis_seconds"] = {"convert": round(converted - started, 1),
                                       "pose": round(done - converted, 1) if do_ai else None}
            if original_hash:
                job["original_sha256"] = original_hash
            return job, poses

        try:
            job, poses = await run.io_bound(work)
        except Exception as exc:
            shutil.rmtree(folder, ignore_errors=True)
            self.msg["upload"] = [("error", str(exc))]
            self.end_busy()
            self.upload_status.refresh()
            return
        self.end_busy()
        previous = self.job
        state["job"] = job
        state["active_p"] = "P1"
        self.adjust_chosen = False
        state.pop("restore_view", None)
        if previous:
            shutil.rmtree(previous["folder"], ignore_errors=True)
        self.msg["upload"] = [("warning", text) for text in warnings] + [
            ("success", f"読み込み完了　{sum(p is not None for p in poses)}/{len(poses)}コマで骨格を検出"
                        f"　{analysis_time_text(job)}")]
        self.open["upload"] = False
        self.calibration_sent = None
        self.frame_cache.clear()
        self.update(upload=True, sportsbox=True, export_original=True)

    # ------------------------------------------------------------------ line settings dialog
    def open_line_settings(self) -> None:
        state, ctx = self.s, self.ctx
        available = ctx["available"]
        enabled = state["enabled_lines"]
        styles = state["styles"]
        rows = {}
        colors = {line: styles[line]["color"] for line in available}
        rear_mode = state["camera_mode"] == "back"

        def pick(line: str, swatch: ui.button, color: str) -> None:
            if re.fullmatch(r"#[0-9a-fA-F]{6}", str(color or "")):
                colors[line] = color.upper()
                swatch.style(f"background-color:{colors[line]} !important")

        with self.client, ui.dialog() as dialog, ui.card().classes("golf-dialog"):
            with ui.row().classes("w-full items-center no-wrap"):
                ui.label("ライン設定").classes("golf-subheader flex-1")
                ui.button(icon="close", on_click=dialog.close).props('flat round aria-label="閉じる"')
            for line in available:
                with ui.row().classes("golf-line-row"):
                    visible = ui.checkbox(LINE_NAMES[line], value=line in enabled).classes("golf-line-name")
                    swatch = ui.button().props(f'unelevated aria-label="{LINE_NAMES[line]}の色"') \
                        .classes("golf-swatch").style(f"background-color:{colors[line]} !important")
                    with swatch:  # Tapping the colored square opens the color picker.
                        picker = ui.color_picker(on_pick=lambda e, line=line, swatch=swatch: pick(line, swatch, e.color))
                        picker.set_color(colors[line])
                    width = ui.select({w: f"{w} px" for w in LINE_WIDTHS}, value=styles[line]["width"]) \
                        .classes("golf-line-width").props("outlined dense")
                    rows[line] = (visible, width)
            ui.element("div").classes("golf-divider")
            p1_reference = target = None
            if rear_mode:
                p1_reference = ui.checkbox("P1の胸・腰の基準線（白点線・太さ2）", value=state["show_p1_reference"])
            else:
                target = ui.select(["左", "右"], value=state["target_side"], label="目標方向（画面上）") \
                    .classes("w-full").tooltip("胸と腰の傾き（正面）で、胸が腰より目標側なら正、反対側ならマイナスです。")
            custom = ui.select(P_CODES, value=state["custom_positions"], multiple=True,
                               label="共通の手描き図形を表示するP").props("use-chips").classes("w-full") \
                .tooltip("未選択なら全フレームに表示します。")
            caption("線はプレビュー上の丸、またはシャフト・ヒップの線をドラッグして動かせます。")

            def reset():
                dialog.close()
                self.switch_mode(not rear_mode)

            def apply():
                selected = [line for line in available if rows[line][0].value]
                changed = selected != enabled
                state["enabled_lines"] = selected
                for line in available:
                    for name, value in (("color", colors[line]), ("width", rows[line][1].value)):
                        if value != styles[line][name]:
                            styles[line][name] = value
                            changed = True
                for key, element in (("show_p1_reference", p1_reference), ("target_side", target)):
                    if element is not None and element.value != state[key]:
                        state[key] = element.value
                        changed = True
                positions = list(custom.value or [])
                if positions != state["custom_positions"]:
                    state["custom_positions"] = positions
                    changed = True
                if changed:
                    self.clear_outputs()
                dialog.close()
                self.update()

            with ui.row().classes("w-full no-wrap"):
                ui.button("標準の線に戻す", on_click=reset).props("flat").classes("flex-1")
                ui.button("キャンセル", on_click=dialog.close).classes("flex-1")
                ui.button("適用", on_click=apply).props("color=primary unelevated").classes("flex-1")
        dialog.on("hide", dialog.delete)
        dialog.open()

    def set_max_side(self, value) -> None:
        self.s["max_side"] = value
        for key, slot in self.uploads.items():
            if callable(slot["max_side"]):
                self.send_upload_args(key)

    def set_and_clear(self, key: str, value, panel: str | None = None) -> None:
        self.s[key] = value
        self.clear_outputs()
        self.update(skip=(panel,) if panel else ())

    # ------------------------------------------------------------------ Sportsbox
    @ui.refreshable_method
    def sportsbox_panel(self) -> None:
        job = self.job
        if not job:
            return
        with self.expander("sportsbox", "Sportsbox"):
            self.sportsbox_settings(job)

    def sportsbox_settings(self, job: dict) -> None:
        state = self.s
        token = job["token"]
        job["sportsbox_angles"] = {}
        job["sportsbox_sway"] = {}
        enabled_key = f"sportsbox_enabled_{token}"
        ui.checkbox("Sportsboxのデータを表示する（オプション）", value=bool(state.get(enabled_key)),
                    on_change=lambda e: self.sportsbox_change(enabled_key, e.value))
        if not state.get(enabled_key):
            return
        profile_widget = f"sportsbox_iron_profile_{token}"
        if profile_widget not in state:
            state[profile_widget] = job.get("sportsbox_iron_profile", "male")
        job["sportsbox_iron_profile"] = state[profile_widget]
        ui.label("色分けの基準").classes("text-sm")
        ui.radio(SPORTSBOX_IRON_LABELS, value=state[profile_widget],
                 on_change=lambda e: self.sportsbox_change(profile_widget, e.value)).props("inline")
        with ui.row().classes("w-full"):
            for setting, label in (("sportsbox_show_turn", "回転角を表示"), ("sportsbox_show_sway", "Swayを表示")):
                widget = f"{setting}_{token}"
                if widget not in state:
                    state[widget] = job.get(setting, True)
                job[setting] = state[widget]
                ui.checkbox(label, value=state[widget],
                            on_change=lambda e, w=widget: self.sportsbox_change(w, e.value))
        tab_key = f"sportsbox_tab_{token}"
        with ui.tabs(value=state.get(tab_key, "turn"),
                     on_change=lambda e: state.__setitem__(tab_key, e.value)).classes("w-full") as tabs:
            ui.tab("turn", "Turn（回転角）")
            ui.tab("sway", "Sway（左右移動量）")
        with ui.tab_panels(tabs, value=state.get(tab_key, "turn")).classes("w-full golf-tab-panels"):
            with ui.tab_panel("turn"):
                self.sportsbox_data_inputs(job, sway=False)
            with ui.tab_panel("sway"):
                self.sportsbox_data_inputs(job, sway=True)

    def sportsbox_change(self, key: str, value) -> None:
        self.s[key] = value
        self.clear_outputs()
        self.update(sportsbox=True)

    def clear_sportsbox_image(self, import_key: str) -> None:
        job = self.job
        if job:
            previous = job.pop(import_key, None)
            if import_key == "sportsbox_sway_import" and previous:
                manual = {code: {"pelvis": previous["values"].get(code, {}).get("pelvis")}
                          for code in ("BS_MAX", "SLIDE")}
                if any(value is not None for row in manual.values() for value in row.values()):
                    job[import_key] = {"id": "manual", "values": manual, "read_count": 0, "error": None}
        self.clear_outputs()

    def sportsbox_data_inputs(self, job: dict, sway: bool) -> None:
        state = self.s
        token = job["token"]
        prefix = "sportsbox_sway" if sway else "sportsbox"
        import_key = f"{prefix}_import"
        output_key = "sportsbox_sway" if sway else "sportsbox_angles"
        category = "Sway" if sway else "Turn"
        field = "Sway（″）" if sway else "回転角（°）"
        example = "-2.1" if sway else "-89"
        positions = SPORTSBOX_SWAY_POSITIONS if sway else SPORTSBOX_POSITIONS
        display_metrics = SPORTSBOX_SWAY_METRICS if sway else SPORTSBOX_METRICS
        methods = ("通常", "スマホ向け（分割送信）", "手入力")
        method_key = f"{prefix}_method_{token}"
        if method_key not in state:
            state[method_key] = methods[int(self.default_mobile)]
        method = state[method_key]
        ui.label(f"{category}の入力方法").classes("text-sm")
        ui.radio(list(methods), value=method,
                 on_change=lambda e: self.sportsbox_change(method_key, e.value)).props("inline")
        screenshots = []
        if method == "スマホ向け（分割送信）":
            def done():
                self.clear_outputs()
                self.update(sportsbox=True)
            transport = job.setdefault(f"{prefix}_upload", {})
            self.upload_slot(f"{prefix}_mobile_{token}", "upload-image", transport, 15,
                             section="sportsbox", on_complete=done)
            if transport.get("error"):
                message("error", transport["error"])
            first = mobile_result(transport)
            if first is not None:
                screenshots.append(first)
            if sway:
                with self.expander(f"sway_second_{token}", "2枚目のSway画像を追加"):
                    second_state = job.setdefault("sportsbox_sway_upload_2", {})
                    self.upload_slot(f"{prefix}_mobile_2_{token}", "upload-image", second_state, 15,
                                     section="sportsbox", on_complete=done)
                    if second_state.get("error"):
                        message("error", second_state["error"])
                    second = mobile_result(second_state)
                    if second is not None:
                        screenshots.append(second)
        elif method == "通常":
            files_key = f"{prefix}_files_{token}"
            files = state.setdefault(files_key, [])

            def received(e, files_key=files_key):
                # Read right away: the uploaded files are closed when the upload request ends.
                if sway:
                    added = [FileUpload(name or "image.png", content.read())
                             for content, name in zip(e.contents, e.names)]
                    state[files_key] = [*state.get(files_key, []), *added]
                else:
                    state[files_key] = [FileUpload(e.name or "image.png", e.content.read())]
                self.clear_sportsbox_image(import_key)
                self.update(sportsbox=True)

            handlers = {"on_multi_upload": received} if sway else {"on_upload": received}
            ui.upload(label=f"同じスイングの{category}画像を選択" + ("（複数可）" if sway else ""),
                      multiple=sway, auto_upload=True, max_file_size=15 * 1024 * 1024, **handlers) \
                .props('flat bordered accept=".png,.jpg,.jpeg,.webp"').classes("w-full") \
                .tooltip("Pelvis Sway・Pelvis Slideの数値カードを、TOP・IMPACT・BCKSWNG・TRANSITIONなどのラベルごと入れてください。"
                         if sway else "胸・骨盤のTurnカードとポジションのラベルを入れてください。")
            if files:
                def clear_files(files_key=files_key):
                    state[files_key] = []
                    self.clear_sportsbox_image(import_key)
                    self.update(sportsbox=True)
                ui.button("選んだ画像を外す", on_click=clear_files).props("flat dense")
            screenshots = list(files)

        import_state = job.get(import_key)
        source_files = sorted({image.file_id for image in screenshots})
        names = "、".join(image.name for image in screenshots)
        if method == "手入力":
            source_id = import_state["id"] if import_state else "manual"
        elif screenshots:
            if sway:
                digest = hashlib.sha256(json.dumps(source_files).encode()).hexdigest()[:24]
                source_id = f"{digest}:sway-v3"
            else:
                source_id = f"{source_files[0]}:turn-v2"
            caption(f"画像を受信しました　{names}")
        elif import_state:
            source_id = import_state["id"]
            if source_id != "manual":
                caption(f"保存された読み取り結果　{import_state.get('name', '')}")
        else:
            source_id = "manual"

        if import_state is None or import_state["id"] != source_id:
            self.clear_outputs()
            errors = []
            readings = []
            for image in screenshots:
                try:
                    readings.append(read_sportsbox_angles(image.getbuffer(), sway=sway))
                except ValueError as exc:
                    errors.append(f"{image.name} — {exc}")
                except (OSError, Image.DecompressionBombError):
                    errors.append(f"{image.name} — 画像を開けませんでした。")
            detected, conflicts = merge_sportsbox_readings(readings, positions, display_metrics)
            values = copy.deepcopy(detected)
            if import_state:
                previous_files = import_state.get("source_files") or [import_state["id"].split(":")[0]]
                same_images = bool(source_files) and set(previous_files).issubset(source_files)
                for code, metrics in import_state["values"].items():
                    if code not in positions or (not same_images and code not in ("BS_MAX", "SLIDE")):
                        continue
                    for metric, value in metrics.items():
                        old_auto = import_state.get("detected", {}).get(code, {}).get(metric)
                        if (metric in display_metrics and value is not None and value != old_auto
                                and (code, metric) not in conflicts):
                            values[code][metric] = value
            import_state = {
                "id": source_id, "method": method, "name": names, "source_files": source_files,
                "values": values, "error": "\n\n".join(errors), "read_count": sum(map(len, detected.values())),
                "detected": detected, "conflicts": conflicts,
            }
            job[import_key] = import_state

        if import_state["error"]:
            message("warning", import_state["error"])
        if method != "手入力" and source_id != "manual":
            count = import_state["read_count"]
            if sway:
                detected = import_state.get("detected", {})
                count = sum(detected.get(code, {}).get("pelvis") is not None for code in positions)
            if count:
                caption(f"画像から読み取った値　{count} / {len(positions) * len(display_metrics)}")
            elif not import_state["error"] and not import_state.get("conflicts") and (not sway or "detected" in import_state):
                target = "Pelvis Sway・Pelvis Slide" if sway else "Chest Turn・Pelvis Turn"
                message("warning", f"{category}を読み取れませんでした。{target}の数値とラベルが入る画像を選ぶか、下の欄に入力してください。")
            conflicts = [(code, metric) for code, metric in import_state.get("conflicts", [])
                         if code in positions and metric in display_metrics]
            if conflicts:
                labels = "、".join(f"{positions[code]} {SPORTSBOX_METRICS[metric]}" for code, metric in conflicts)
                message("warning", f"画像間で値が異なる項目があります。元画像を照合して入力してください。対象は {labels} です。")
        caption("空欄にも直接入力できます。入力後はEnterを押すか、欄の外をタップしてください。")
        if sway:
            caption("Maxとスライドも画像から読み取ります。スライドが空欄の場合は、TOP − Maxで計算します。")
        values = {}
        slide = {}
        with ui.element("div").classes("golf-grid").style(f"--cols:{len(positions)}"):
            for code, position in positions.items():
                with ui.column().classes("gap-1 min-w-0"):
                    ui.label(position if sway else f"{code} · {position}").classes("font-bold")
                    values[code] = {}
                    for metric, name in display_metrics.items():
                        value = import_state["values"].get(code, {}).get(metric)
                        key = f"{prefix}_text_{token}_{source_id}_{code}_{metric}"
                        if key not in state:
                            state[key] = "" if value is None else str(value)
                        box = ui.input(f"{name}の{field}", value=state[key], placeholder=f"例 {example}") \
                            .props("maxlength=16 dense").classes("w-full")

                        def commit(_=None, key=key, box=box):
                            if state.get(key) != (box.value or ""):
                                state[key] = box.value or ""
                                self.clear_outputs()
                                self.update(sportsbox=True)
                        box.on("blur", commit)
                        box.on("keydown.enter", commit)
                        try:
                            parsed = parse_sportsbox_input(state[key], sway)
                            values[code][metric] = parsed
                            if code == "SLIDE":
                                slide[metric] = parsed if parsed is not None else calculate_sway_slide(values, metric)
                                if parsed is None and slide[metric] is not None:
                                    caption(f"{name}の自動計算 {slide[metric]:g}″")
                        except ValueError as exc:
                            values[code][metric] = None
                            caption(f"{name}の入力を確認してください。{exc} 入力例 {example}")
        import_state["values"] = values
        job[output_key] = {**values, "SLIDE": slide} if sway else values
        if source_id != "manual" and any(value is None for row in job[output_key].values() for value in row.values()):
            message("info", "読み取れなかった値は空欄です。画像を見ながら入力できます。")

    # ------------------------------------------------------------------ ラインの調整
    @ui.refreshable_method
    def adjust_panel(self) -> None:
        job, state, ctx = self.job, self.s, self.ctx
        if not job:
            return
        enabled = ctx["enabled"]
        options = enabled or ["shaft"]
        line = state["active_line"]
        style = state["styles"][line]
        chosen = self.adjust_chosen  # Until a line is picked, the button just reads 「ラインの調整」.
        # The line to adjust is chosen from a pop-up list under the button.
        with ui.button().props("no-caps unelevated align=left").classes("golf-panel-button golf-adjust-button w-full"):
            ui.label("ラインの調整").classes("golf-adjust-title")
            if chosen:
                ui.element("span").classes("golf-dot").style(f"background-color:{style['color']}")
                ui.label(LINE_NAMES[line]).classes("golf-adjust-current")
            else:
                ui.element("span").classes("flex-1")
            ui.icon("expand_more")
            with ui.menu().props("fit").classes("golf-adjust-menu"):
                for option in options:
                    with ui.menu_item(on_click=lambda option=option: self.set_active_line(option)) \
                            .classes("golf-adjust-item" + (" active" if chosen and option == line else "")):
                        ui.element("span").classes("golf-dot").style(
                            f"background-color:{state['styles'][option]['color']}")
                        ui.label(LINE_NAMES[option]).classes("flex-1")
                        if chosen and option == line:
                            ui.icon("check")
        with ui.column().classes("golf-adjust-body w-full").style("" if chosen else "display:none"):
            if line == "head":
                caption("点線の円はP1の基準位置、もう1つの円は頭の動きに追従します。丸をドラッグすると基準位置・大きさを調整できます。")
            if line in ("spine", "tilt"):
                caption("「線を動かす」で、胸・腰の点をドラッグすると角度が変わります。中央の白い点をドラッグすると、角度を保ったまま移動できます。")
            if line == "tilt":
                caption("白い点線が垂直＝0°です。胸が腰より目標側なら正、反対側ならマイナスで表示します。目標方向は「ライン設定」で変更できます。")
            if line == "back_vertical":
                caption("P1の頭頂から足元までを目安にした垂直線です。丸をドラッグすると左右に移動します。")
            for line_code, points, part in (
                ("hip_right_knee", ("rk",), "右ひざ"),
                ("left_knee_circle", ("lk",), "左ひざ"),
                ("right_leg_outer", RIGHT_LEG_POINTS, "右脚の外側の位置"),
            ):
                if line_code not in enabled:
                    continue
                detected = (right_leg_reference(job) is not None if line_code == "right_leg_outer"
                            else any(pose and valid_point(pose.get(points[0])) for pose in job["poses"]))
                if not detected:
                    ui.button(f"編集中の動画で{part}を検出",
                              on_click=lambda lc=line_code, pts=points, pt=part: self.detect_points(lc, pts, pt)) \
                        .set_enabled(self.busy is None)
            self.show_messages("adjust")
            if line == "hip_right_knee":
                caption("後方撮影のP1だけに表示します。P1で腰側とひざ側の丸をドラッグして調整できます。")
            if line in ("right_knee_circle", "left_knee_circle"):
                guide, point, _ = SWAY_CIRCLE_POINTS[line]
                knee = "左ひざ" if guide == "left_knee" else "右ひざ"
                caption(f"点線はP1の基準です。実線は{knee}の左右・上下の動きに追従します。中央の点で位置、右端の点で大きさを調整できます。")
                if tracked_sway_point(job["poses"], job["p_frames"]["P1"], job["info"]["fps"], guide, point) is None:
                    caption(f"P1で{knee}を検出できません。{knee}が見えるコマにP1を調整してください。")
            if line == "pelvis_circle":
                caption("点線はP1の基準です。実線は画面上の骨盤中心の左右・上下の動きに追従します。中央の点で位置、右端の点で大きさを調整できます。")
                track = pelvis_track(job)
                if not any(point is not None for point in track):
                    caption("骨盤の位置を検出できませんでした。「AI骨格解析を行う」を有効にして動画を読み込み直してください。")
                elif track[job["p_frames"]["P1"]] is None:
                    caption("P1で骨盤の位置を確認できません。腰の位置を検出できるコマにP1を調整してください。")
            if line == "right_leg_outer":
                caption("P1の外くるぶしと太ももの付け根を結び、同じ位置・角度でP4まで表示します。P1で両端の丸をドラッグして調整できます。角度の基準は画面の水平線（0°）です。")
            with self.expander(f"line_style_{line}", "点線・表示するPを変更"):
                if line not in SWAY_CIRCLE_POINTS:
                    ui.select({"solid": "実線", "dashed": "点線"}, value=style["dash"], label="種類",
                              on_change=lambda e: self.set_style(line, "dash", e.value)).classes("w-full")
                if line not in ("shoulders", "right_leg_outer", "hip_right_knee"):
                    ui.select(P_CODES, value=style["positions"], multiple=True,
                              label="この線を表示するポジション（複数選択可）",
                              on_change=lambda e: self.set_style(line, "positions", list(e.value or []))) \
                        .props("use-chips").classes("w-full").tooltip("未選択なら全フレームに表示します。")

    def set_active_line(self, value) -> None:
        self.s["active_line"] = value
        self.adjust_chosen = True
        self.update()

    def set_style(self, line: str, name: str, value) -> None:
        self.s["styles"][line][name] = value
        self.clear_outputs()
        self.update(skip=("adjust_panel",))

    async def detect_points(self, line_code: str, points: tuple, part: str) -> None:
        job = self.job
        if not job or self.busy:
            return
        self.msg["adjust"] = []
        self.start_busy("adjust", f"{part}を検出しています…")

        def work():
            detected = analyze_skeleton(Path(job["path"]), job["info"], self.progress)
            visibility_keys = [f"{guide}_visible" for guide, (key, _) in KNEE_LANDMARKS.items() if key in points]
            updates = 0
            for index, new_pose in enumerate(detected[:len(job["poses"])]):
                if new_pose and all(valid_point(new_pose.get(key)) for key in points):
                    pose = job["poses"][index] or new_pose
                    job["poses"][index] = {**pose, **{key: new_pose[key] for key in points}}
                    for visibility_key in visibility_keys:
                        job["poses"][index][visibility_key] = new_pose[visibility_key]
                    updates += 1
            for code, body in job["body_overrides"].items():
                pose = job["poses"][job["p_frames"][code]]
                if pose:
                    for key in points:
                        if key in pose:
                            body.setdefault(key, pose[key])
            return updates

        try:
            found = await run.io_bound(work)
            if found:
                job.pop("pelvis_track", None)
                self.clear_outputs()
            if line_code == "right_leg_outer" and right_leg_reference(job) is None:
                self.msg["adjust"] = [("info", "P1で右脚の外側を検出できませんでした。P1のコマを前後に調整してください。")]
            elif found:
                self.msg["adjust"] = [("success", f"{found}コマで{part}を検出しました。")]
            else:
                self.msg["adjust"] = [("info", f"{part}を検出できませんでした。")]
        except Exception as exc:
            self.msg["adjust"] = [("error", f"{part}を検出できませんでした。{exc}")]
        finally:
            self.end_busy()
        self.update()

    # ------------------------------------------------------------------ テキスト
    @ui.refreshable_method
    def text_panel(self) -> None:
        job, ctx = self.job, self.ctx
        if not job:
            return
        code = ctx["code"]
        note = job.get("phase_notes", {}).get(code, "")
        note_style = job.get("phase_note_styles", {}).get(code, {})
        with self.expander("text", f"{code}のテキスト"):
            area = ui.textarea(f"{code}の表示テキスト", value=note, placeholder="例　切り返しで左足に乗る") \
                .props(f"maxlength={PHASE_NOTE_MAX_CHARS} counter autogrow").classes("w-full") \
                .tooltip("Enterで改行します。入力欄の外をクリックすると反映します。映像上のテキストを直接ドラッグして移動できます。")
            area.on("blur", lambda: self.store_phase_note(code, area.value or ""))
            with ui.row().classes("w-full no-wrap items-end"):
                size = ui.select({s: f"{s}％" for s in PHASE_NOTE_SIZES},
                                 value=note_style.get("size", DEFAULT_PHASE_NOTE_SIZE), label="文字の大きさ") \
                    .classes("flex-1")
                color = ui.color_input("文字の色", value=note_style.get("color", DEFAULT_PHASE_NOTE_COLOR)) \
                    .classes("flex-1")
                size.on_value_change(lambda: self.store_phase_note_style(code, size.value, color.value))
                color.on_value_change(lambda: self.store_phase_note_style(code, size.value, color.value))
            if note:
                caption("プレビュー上のテキストを直接ドラッグして移動できます。")

    def store_phase_note(self, code: str, text: str) -> None:
        job = self.job
        if not job:
            return
        note = text.strip()[:PHASE_NOTE_MAX_CHARS]
        notes = job.setdefault("phase_notes", {})
        if note == notes.get(code, ""):
            return
        if note:
            notes[code] = note
        else:
            notes.pop(code, None)
        self.clear_outputs()
        self.update()

    def store_phase_note_style(self, code: str, size, color) -> None:
        job = self.job
        if not job or not re.fullmatch(r"#[0-9a-fA-F]{6}", str(color or "")):
            return
        styles = job.setdefault("phase_note_styles", {})
        styles[code] = {"size": size, "color": color}
        self.clear_outputs()
        self.update(skip=("text_panel",))

    # ------------------------------------------------------------------ 基準棒・腰の移動量
    @ui.refreshable_method
    def pelvis_top(self) -> None:
        job = self.job
        self.pelvis_view = None
        if not job:
            return
        code = self.ctx["code"]
        calibration = job.get("pelvis_calibration", {})
        ui.checkbox("映像に腰の移動量を表示", value=job.get("show_pelvis_overlay", False),
                    on_change=lambda e: self.store_job_flag("show_pelvis_overlay", e.value, True)) \
            .tooltip("P1を基準に各ポジションの左右の移動量をcmで表示します。プレビュー上の数値をドラッグすると表示位置を変えられます（全ポジション共通）。")
        ui.checkbox("基準棒で腰の移動量を測る（cm）", value=calibration.get("visible", False),
                    on_change=lambda e: self.store_calibration_visibility(e.value))
        show_overlay = job.get("show_pelvis_overlay", False)
        measure = calibration.get("visible", False)
        if show_overlay or measure:
            profile = job.setdefault("pelvis_iron_profile", job.get("sportsbox_iron_profile", "male"))
            ui.label("腰の左右移動量の判定基準").classes("text-sm")
            ui.radio(PELVIS_PROFILE_LABELS, value=profile,
                     on_change=lambda e: self.store_job_flag("pelvis_iron_profile", e.value, True)).props("inline")
        if not measure:
            if show_overlay and pelvis_overlay(job, code) is None:
                caption("腰の移動量を表示するには、上の項目を開いて基準棒を設定してください。")
            self.calibration_sent = None
            return
        info = job["info"]
        p1_frame = job["p_frames"]["P1"]
        calibration = job.setdefault("pelvis_calibration", {})
        calibration.setdefault("length_cm", 100.0)
        caption("カメラを固定し、腰と同じ奥行きに基準棒を置いて撮影します。棒はカメラの奥行き方向へ傾けず、両端を映してください。")
        with ui.row().classes("w-full no-wrap"):
            length = ui.number("基準棒の実際の長さ（cm）", value=calibration["length_cm"], min=0.1, step=1.0,
                               format="%.1f").classes("flex-1")
            frame_input = ui.number("棒の両端が見えるコマ", value=calibration.get("frame", p1_frame), min=0,
                                    max=info["frames"] - 1, step=1, precision=0).classes("flex-1") \
                .tooltip("棒はスイング中に画面に映り続ける必要はありません。")
        for element, name in ((length, "length_cm"), (frame_input, "frame")):
            element.on("blur", lambda _=None, el=element, n=name: self.store_calibration_input(n, el.value))
            element.on("keydown.enter", lambda _=None, el=element, n=name: self.store_calibration_input(n, el.value))
        frame = calibration.get("frame", p1_frame)
        if frame != calibration.get("frame"):
            calibration.update(frame=frame, points=[], point_history=[])
        points = calibration.setdefault("points", [])
        prompts = ["映像上で棒の片端をクリックまたはタップしてください。",
                   "もう片方の端を指定してください。1点目はドラッグで動かせます。",
                   "黄色い点をドラッグして微調整できます。直前の操作は「元に戻す」で取り消せます。"]
        caption(prompts[len(points)] + " 2本指で拡大・縮小と表示位置の移動ができます。")
        try:
            image = read_frame(job["path"], frame)
        except ValueError as exc:
            message("warning", str(exc))
            self.calibration_sent = None
            return
        ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            message("warning", "基準棒を指定する映像を表示できませんでした。")
            self.calibration_sent = None
            return
        picker_key = f"rod_picker_{job['token']}_{frame}"
        data = {"scene": picker_key, "width": info["width"], "height": info["height"], "frame": frame,
                "points": points, "can_undo": bool(calibration.get("point_history")),
                "image": "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")}
        self.send_calibration(data)

    def send_calibration(self, data: dict, force: bool = False) -> None:
        signature = (data["scene"], json.dumps(data["points"]), data["can_undo"])
        if force or self.calibration_sent != signature:
            self.js(f"StBridge.render('calibration', {json.dumps({'data': data})})")
        self.calibration_sent = signature

    @ui.refreshable_method
    def pelvis_results(self) -> None:
        job = self.job
        if not job:
            return
        calibration = job.get("pelvis_calibration", {})
        points = calibration.get("points", [])
        if not calibration.get("visible") or len(points) < 2:
            return
        info = job["info"]
        code = self.ctx["code"]
        p1_frame = job["p_frames"]["P1"]
        length_px = rod_length_px(points, info["width"], info["height"])
        if length_px < 30:
            message("warning", "指定した両端が近すぎます。両端を指定し直すか、棒が大きく映る映像を使ってください。")
            return
        track = pelvis_track(job)
        if track[p1_frame] is None:
            message("warning", "P1で腰の中心を検出できません。AI骨格解析を有効にし、腰が見えるコマにP1を合わせてください。")
            return
        cm_per_px = calibration["length_cm"] / length_px
        ui.label("腰の中心の移動量（P1基準）").classes("font-bold")
        caption("映像上で右・上が＋、左・下が−です。カメラの奥行きや遠近の影響を受ける2Dの推定値です。")
        rows = []
        for phase in P_CODES:
            horizontal, vertical = pelvis_displacement_labels(job, phase, cm_per_px)
            rows.append((phase, job["p_frames"][phase], horizontal, vertical))
        colors = [pelvis_value_color(job, phase, horizontal) for phase, _, horizontal, _ in rows]
        selected = P_CODES.index(code)
        horizontal, color = rows[selected][2], colors[selected]
        if color == "white":
            ui.html(f"<b>{code}</b>　左右 {horizontal} cm")
        else:
            ui.html(f'<b>{code}</b>　左右 <span style="color:{color};background-color:#202820;'
                    f'padding:0.1rem 0.25rem;border-radius:0.2rem">{horizontal}</span> cm')
        body = "".join(
            f"<tr><td>{phase}</td><td>{frame}</td>"
            f"<td style=\"{'' if c == 'white' else f'color:{c};background-color:#202820'}\">{h}</td><td>{v}</td></tr>"
            for (phase, frame, h, v), c in zip(rows, colors))
        ui.html('<table class="golf-table"><thead><tr><th>P</th><th>コマ</th><th>左右（cm）</th>'
                f'<th>上下（cm）</th></tr></thead><tbody>{body}</tbody></table>').classes("w-full")
        if any(row[2] == "—" for row in rows):
            caption("「—」は腰の位置を検出できなかったコマです。")

    def store_job_flag(self, key: str, value, clear: bool) -> None:
        if self.job:
            self.job[key] = value
            if clear:
                self.clear_outputs()
            self.update()

    def store_calibration_visibility(self, value: bool) -> None:
        if self.job:
            self.job.setdefault("pelvis_calibration", {})["visible"] = value
            self.update()

    def store_calibration_input(self, name: str, value) -> None:
        job = self.job
        if not job or value is None:
            return
        calibration = job["pelvis_calibration"]
        if name == "frame":
            value = int(max(0, min(job["info"]["frames"] - 1, value)))
        else:
            value = float(max(.1, value))
        if calibration.get(name) == value:
            return
        calibration[name] = value
        if name == "frame":
            calibration["points"] = []
            calibration.pop("point_history", None)
        self.clear_outputs()
        self.update()

    def on_calibration(self, value) -> None:
        job = self.job
        if not job:
            return
        calibration = job.get("pelvis_calibration", {})
        event = value.get("selection") if isinstance(value, dict) else None
        frame = calibration.get("frame")
        if isinstance(event, dict) and event.get("frame") == frame:
            current = calibration["points"]
            history = calibration.setdefault("point_history", [])
            action = event.get("action")
            changed = False
            if action == "undo":
                if history:
                    calibration["points"] = history.pop()
                    changed = True
            elif action in ("set", "reset"):
                points = [] if action == "reset" else event.get("points")
                if (isinstance(points, list) and len(points) <= 2 and all(map(valid_point, points))
                        and points != current):
                    history.append(current)
                    del history[:-20]
                    calibration["points"] = points
                    changed = True
            if changed:
                self.clear_outputs()
        self.calibration_sent = None  # The picker waits for a fresh render after each action.
        self.update()

    # ------------------------------------------------------------------ preview
    @ui.refreshable_method
    def preview_header(self) -> None:
        if not self.job:
            return
        subheader("プレビュー")
        if self.job.get("analysis_seconds"):
            caption(analysis_time_text(self.job))
        rear_mode = self.s["camera_mode"] == "back"
        with ui.row().classes("items-center gap-2"):
            ui.label("撮影方向").classes("text-sm")
            ui.radio(["正面撮影", "後方撮影"], value="後方撮影" if rear_mode else "正面撮影",
                     on_change=lambda e: self.switch_mode(e.value == "正面撮影")).props("inline dense")
        caption("撮影方向を間違えた場合は、ここで切り替えられます。解析し直す必要はありません。"
                "表示ラインはその撮影方向の標準に戻ります。")
        if self.s.get("restore_view"):
            caption("前回の編集内容を復元しました。")
        if self.s.get("workspace_save_failed"):
            message("warning", "編集内容を一時保存できませんでした。ページを閉じずに作業してください。")

    def frame_jpeg(self, path: str, index: int) -> bytes:
        key = (path, index)
        if key not in self.frame_cache:
            if len(self.frame_cache) > 24:
                self.frame_cache.clear()
            ok, jpg = cv2.imencode(".jpg", read_frame(path, index), [cv2.IMWRITE_JPEG_QUALITY, 88])
            self.frame_cache[key] = jpg.tobytes()
        return self.frame_cache[key]

    def render_editor(self) -> None:
        job, ctx = self.job, self.ctx
        if not job or not self.alive():
            return
        info = job["info"]
        code = ctx["code"]
        enabled, cfg, custom_positions = ctx["enabled"], ctx["cfg"], ctx["custom_positions"]
        pelvis_text = pelvis_overlay(job, code)
        note_positions = job.get("phase_note_positions", {})
        note = job.get("phase_notes", {}).get(code, "")
        note_style = job.get("phase_note_styles", {}).get(code, {})
        frame_index = job["p_frames"][code]
        try:
            jpg = self.frame_jpeg(job["path"], frame_index)
        except ValueError as exc:
            self.notify(str(exc), type="warning")
            return
        note_image = None
        if note and (overlay := phase_note_overlay(note, (info["width"], info["height"]), note_style)):
            buffer = io.BytesIO()
            overlay.save(buffer, format="PNG")
            note_image = base64.b64encode(buffer.getvalue()).decode()
        pelvis_image = pelvis_position = None
        if pelvis_text:
            overlay = pelvis_text_overlay(pelvis_text, (info["width"], info["height"]))
            buffer = io.BytesIO()
            overlay.save(buffer, format="PNG")
            pelvis_image = base64.b64encode(buffer.getvalue()).decode()
            pelvis_position = job.get("pelvis_text_position")
            if not valid_point(pelvis_position):
                pelvis_position = default_pelvis_position((info["width"], info["height"]), overlay.size)
        body = get_pose(job, frame_index, code)
        if code == "P1" and (reference := right_leg_reference(job)):
            body = {**(body or {}), **dict(zip(RIGHT_LEG_POINTS, reference))}
        if "pelvis_circle" in enabled:
            pelvis_track(job)
        args = dict(
            image=base64.b64encode(jpg).decode(), width=info["width"], height=info["height"],
            scene=f"{job['token']}:{code}:{frame_index}", phase=code, frame=frame_index, frame_count=info["frames"],
            guides=job["guides"], body=body,
            primitives=primitives_for({**job, "shapes": []}, frame_index, cfg, code, custom_positions),
            shapes=job["shapes"], active_line=ctx["line"],
            custom_visible=in_positions(frame_index, custom_positions, job["p_frames"]),
            sportsbox=sportsbox_overlay(job, code), pelvis_image=pelvis_image, pelvis_position=pelvis_position,
            note_image=note_image, note_position=note_positions.get(code, DEFAULT_PHASE_NOTE_POSITION),
            restore_view=self.s.get("restore_view"), ack=job["last_event"],
        )
        self.js(f"StBridge.render('editor', {json.dumps(args)})")

    @ui.refreshable_method
    def preview_footer(self) -> None:
        job = self.job
        if not job:
            return
        code = self.ctx["code"]
        info = job["info"]
        frame_index = job["p_frames"][code]
        caption(f"{code}　｜　{frame_index / info['fps']:.2f}秒　｜　線の移動は自動反映")
        if not get_pose(job, frame_index, code):
            caption("このコマでは骨格を検出できませんでした。別のコマに調整するか、手描き直線を使ってください。")
        if job.get("position_status") == "manual":
            message("warning", "スイングの流れを判定できなかったため、コマは等間隔の仮置きです。映像を見ながら各Pを設定してください。")
        elif job.get("position_status") == "review":
            message("warning", "腕の水平やフィニッシュを判定しにくい箇所があります。P一覧で候補を確認してください。")
        caption("P2・P6・P8は手元の高さ、P7は手元が下がってから上がる動きで推定します。シャフトの水平とボールの接触は映像で確認してください。")
        ui.checkbox("P1〜P10を一覧表示", value=bool(self.s.get("show_phase_list")),
                    on_change=lambda e: self.set_phase_list(e.value))

    def set_phase_list(self, value: bool) -> None:
        self.s["show_phase_list"] = value
        self.phase_list.refresh()
        self.save_workspace()

    @ui.refreshable_method
    async def phase_list(self) -> None:
        """P1〜P10 thumbnails. They are drawn in a worker thread so the page stays responsive."""
        job, ctx = self.job, self.ctx
        if not job or not self.s.get("show_phase_list"):
            return
        self.phase_list_generation = generation = getattr(self, "phase_list_generation", 0) + 1
        cfg, custom_positions = ctx["cfg"], ctx["custom_positions"]
        notes = job.get("phase_notes", {})
        note_positions = job.get("phase_note_positions", {})
        note_styles = job.get("phase_note_styles", {})
        # Everything that reads the job is gathered here; only drawing runs in the thread.
        items = [(p, job["p_frames"][p], primitives_for(job, job["p_frames"][p], cfg, p, custom_positions),
                  sportsbox_overlay(job, p), notes.get(p, ""), note_positions.get(p, DEFAULT_PHASE_NOTE_POSITION),
                  note_styles.get(p), pelvis_overlay(job, p)) for p in P_CODES]
        path, pelvis_position = job["path"], job.get("pelvis_text_position")
        grid = ui.element("div").classes("golf-grid").style("--cols:5")
        with grid:
            caption("P1〜P10の一覧を作成しています…")

        def draw() -> list[str]:
            images = []
            for p, idx, primitives, sportsbox, note, note_position, note_style, pelvis_text in items:
                preview = draw_annotations(
                    read_frame(path, idx), primitives, p, sportsbox, phase_note=note,
                    note_position=note_position, note_style=note_style, pelvis_text=pelvis_text,
                    pelvis_position=pelvis_position,
                )
                height, width = preview.shape[:2]
                scale = min(1., 480 / max(height, width))
                small = cv2.resize(preview, (max(1, round(width * scale)), max(1, round(height * scale))))
                ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
                images.append("data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode())
            return images

        images = await run.io_bound(draw)
        if generation != self.phase_list_generation or grid.is_deleted:
            return  # A newer list was requested meanwhile.
        grid.clear()
        with grid:
            for (p, idx, *_), image in zip(items, images):
                with ui.column().classes("gap-0 min-w-0"):
                    ui.image(image).classes("w-full")
                    caption(f"{p} {idx}コマ")

    # ------------------------------------------------------------------ editor events
    def on_component(self, e) -> None:
        data = e.args if isinstance(e.args, dict) else {}
        key, value = data.get("key"), data.get("value")
        if key == "editor":
            self.on_editor(value)
        elif key == "calibration":
            self.on_calibration(value)
        elif key in self.uploads:
            self.on_upload_event(key, value)

    def frame_change(self, code: str, value: int) -> None:
        job = self.job
        job["p_frames"][code] = int(value)
        job["body_overrides"].pop(code, None)
        if code == "P1":
            for guide, _, _ in SWAY_CIRCLE_POINTS.values():
                job["guides"].pop(f"{guide}_center", None)
        if code == "P1" and not job.get("guides_manual"):
            ref = job["poses"][job["p_frames"][code]]
            if ref:
                job["guides"] = initial_guides(ref, job["info"])
        self.clear_outputs()

    def on_editor(self, event) -> None:
        job = self.job
        if not job:
            return
        code = self.ctx["code"]
        frame_index = job["p_frames"][code]
        if (isinstance(event, dict) and event.get("action") == "select_frame"
                and event.get("scene") == f"{job['token']}:{code}:{frame_index}" and event.get("event_id")
                and event["event_id"] != job["last_event"]):
            job["last_event"] = event["event_id"]
            target = event.get("frame")
            if type(target) is int and 0 <= target < job["info"]["frames"] and target != frame_index:
                self.frame_change(code, target)
        elif next_phase := editor_phase_change(job, event, code, frame_index):
            self.s["active_p"] = next_phase
        elif isinstance(event, dict):
            accept_editor_event(job, event, code, frame_index)
        self.update()

    # ------------------------------------------------------------------ export
    @ui.refreshable_method
    def export_settings(self) -> None:
        job, state = self.job, self.s
        if not job:
            return
        subheader("作成して保存")
        with ui.row().classes("w-full no-wrap"):
            ui.select(P_CODES, value=state["pause_positions"], multiple=True, label="動画で止めるP",
                      on_change=lambda e: self.set_and_clear("pause_positions", list(e.value or []), "export_settings")) \
                .props("use-chips").classes("flex-1 min-w-0")
            ui.select(P_CODES, value=state["snapshot_positions"], multiple=True, label="静止画にするP",
                      on_change=lambda e: self.set_and_clear("snapshot_positions", list(e.value or []), "export_settings")) \
                .props("use-chips").classes("flex-1 min-w-0")
        ui.label("共通の停止時間（秒）").classes("text-sm")
        slider = ui.slider(min=.5, max=5., step=.5, value=state["pause_seconds"]).props("label-always")
        slider.on("change", lambda e: self.set_and_clear("pause_seconds", float(e.args), "export_settings"))
        ui.checkbox("Pごとに停止時間を設定", value=bool(state.get("individual_pause_times")),
                    on_change=lambda e: self.set_and_clear("individual_pause_times", e.value, "export_settings"))
        self.export_plan()
        resolution_key = f"export_resolution_{job['token']}"
        ui.label("書き出す動画の解像度").classes("text-sm")
        ui.radio(["解析用の解像度", "元の解像度"], value=state.get(resolution_key, "解析用の解像度"),
                 on_change=lambda e: self.set_export_option(resolution_key, e.value)).props("inline")

    @ui.refreshable_method
    def export_plan(self) -> None:
        job, state = self.job, self.s
        if not job:
            return
        info = job["info"]
        durations = self.durations()
        if state.get("individual_pause_times") and state["pause_positions"]:
            with ui.element("div").classes("golf-grid").style("--cols:2"):
                for code in state["pause_positions"]:
                    box = ui.number(f"{code}の停止時間（秒）", value=durations[code], min=.5, max=5., step=.5,
                                    format="%.1f")
                    box.on("blur", lambda _=None, c=code, b=box: self.store_pause_duration(c, b.value))
                    box.on("keydown.enter", lambda _=None, c=code, b=box: self.store_pause_duration(c, b.value))
        caption("線を表示するPとは別に、上の「動画で止めるP」で停止対象を選びます。変更後は分析動画を作り直してください。")
        if state["pause_positions"]:
            try:
                plan = pause_plan(job, durations)
            except ValueError as exc:
                message("error", str(exc))
            else:
                caption("停止予定：" + " ／ ".join(
                    f"{p}：{duration:g}秒停止（元動画 {job['p_frames'][p] / info['fps']:.2f}秒）"
                    for p, duration in durations.items()))
                if any(len(codes) > 1 for codes in plan.values()):
                    message("info", "同じコマに設定されたPがあります。各Pの名前を表示して順番に停止します。別の瞬間で止める場合は、上のコマ調整で位置を分けてください。")
        else:
            message("info", "停止するPが未選択です。ポーズさせる場合は「動画で止めるP」を選んでください。")

    def durations(self) -> dict:
        state = self.s
        seconds = state["pause_seconds"]
        durations = dict.fromkeys(state["pause_positions"], seconds)
        if state.get("individual_pause_times"):
            saved = state.get("pause_seconds_by_position", {})
            for code in durations:
                durations[code] = float(saved.get(code, seconds))
        return durations

    def store_pause_duration(self, code: str, value) -> None:
        if value is None:
            return
        value = float(min(5., max(.5, round(value * 2) / 2)))
        saved = self.s.setdefault("pause_seconds_by_position", {})
        if saved.get(code) == value:
            return
        saved[code] = value
        self.clear_outputs()
        self.update()

    def set_export_option(self, key: str, value) -> None:
        self.s[key] = value
        self.clear_outputs()
        self.update(export_original=True)

    def original_needed(self) -> bool:
        job = self.job
        return bool(job and self.s.get(f"export_resolution_{job['token']}") == "元の解像度"
                    and job.get("original_sha256")
                    and not (Path(job["folder"]) / "original_for_export.mp4").is_file())

    def original_upload(self):
        job = self.job
        token = job["token"]
        if self.s.get(f"original_mobile_{token}"):
            return mobile_result(self.s.setdefault(f"original_upload_{token}", {}))
        return self.s.get(f"original_file_{token}")

    @ui.refreshable_method
    def export_original(self) -> None:
        job = self.job
        if not job or not self.original_needed():
            return
        token = job["token"]
        caption("縮小して送信したときと同じ元動画を選んでください。")
        mobile_key = f"original_mobile_{token}"
        ui.checkbox("Android向け分割送信を使用", value=bool(self.s.get(mobile_key)),
                    on_change=lambda e: self.set_export_option(mobile_key, e.value))
        if self.s.get(mobile_key):
            def done():
                self.export_outputs.refresh()
            self.upload_slot(f"original_chunks_{token}", "upload-video-original",
                             self.s.setdefault(f"original_upload_{token}", {}), 200,
                             section="export", on_complete=done)
        else:
            def received(e):
                data = e.content.read()  # The uploaded file is closed when the upload request ends.
                self.s[f"original_file_{token}"] = FileUpload(e.name or "original.mp4", data)
                self.export_outputs.refresh()
            ui.upload(label="元動画を選択", auto_upload=True, max_files=1, on_upload=received) \
                .props("flat bordered").classes("w-full")

    @ui.refreshable_method
    def export_outputs(self) -> None:
        job = self.job
        if not job:
            return
        original_ready = not self.original_needed() or self.original_upload() is not None
        with ui.row().classes("w-full no-wrap"):
            ui.button("分析動画を作成", on_click=self.make_video).props("color=primary unelevated") \
                .classes("flex-1").set_enabled(original_ready and self.busy is None)
            ui.button("静止画を作成", on_click=self.make_images).classes("flex-1").set_enabled(self.busy is None)
        self.show_messages("export")
        name = re.sub(r"[^\w\-]", "_", Path(job["name"]).stem)[:80] or "swing"
        output = job.get("output_video")
        if output and Path(output).is_file():
            relative = Path(output).relative_to(JOBS_ROOT).as_posix()
            url = f"{MEDIA_URL}/{relative}"
            ui.video(url).classes("w-full golf-output-video").style("max-height:80vh")
            if job.get("output_resolution"):
                width, height = job["output_resolution"]
                caption(f"書き出し解像度 {width} × {height}")
            ui.button("分析動画を保存（MP4）", on_click=lambda: self.download(url, name + "_analyzed.mp4")) \
                .classes("w-full")
            caption("分析動画は音声なしです。スマホで保存する場合はダウンロードしたファイルを確認してください。")
        images = job.get("output_images")
        if images:
            folder = Path(images["folder"])
            with ui.row().classes("w-full no-wrap"):
                ui.button("静止画一式を保存（ZIP）",
                          on_click=lambda: self.download(folder / "snapshots.zip", name + "_snapshots.zip")) \
                    .classes("flex-1")
                ui.button("連続写真を保存（PNG）",
                          on_click=lambda: self.download(folder / "sequence.png", name + "_sequence.png")) \
                    .classes("flex-1")
            ui.image(png_data_url((folder / "sequence.png").read_bytes())).classes("w-full")
            caption("連続写真")
            with self.expander("single_images", "個別の静止画を保存"):
                for p in images["codes"]:
                    ui.button(p + "を保存", on_click=lambda p=p: self.download(folder / f"{p}.png", f"{name}_{p}.png")) \
                        .props("flat")

    async def make_video(self) -> None:
        job, ctx = self.job, self.ctx
        if not job or self.busy:
            return
        state = self.s
        cfg, custom_positions = ctx["cfg"], ctx["custom_positions"]
        durations = self.durations()
        export_resolution = state.get(f"export_resolution_{job['token']}", "解析用の解像度")
        original_upload = self.original_upload() if self.original_needed() else None
        self.msg["export"] = []
        self.start_busy("export", "動画を作成しています…")

        def work():
            started = time.monotonic()
            original = None
            if export_resolution == "元の解像度":
                self.progress(0, "元の解像度で書き出す準備をしています…")
                original = prepare_original_export(job, original_upload)
            output_path = export_video(job, cfg, durations, custom_positions, self.progress, original=original)
            print(f"[Golf] 分析動画の作成 {time.monotonic() - started:.1f}s", flush=True)
            return output_path, original

        try:
            output_path, original = await run.io_bound(work)
            if export_resolution == "元の解像度":
                state.pop(f"original_upload_{job['token']}", None)
                state.pop(f"original_file_{job['token']}", None)
            previous = job.get("output_video")
            if previous and previous != str(output_path):
                Path(previous).unlink(missing_ok=True)
            job["output_video"] = str(output_path)
            exported = original[1] if original else job["info"]
            job["output_resolution"] = [exported["width"], exported["height"]]
            self.msg["export"] = [("success", "動画を作成しました。下のボタンで保存してください。")]
        except Exception as exc:
            print(f"[Golf] 分析動画の作成エラー\n{traceback.format_exc()}", flush=True)
            self.msg["export"] = [("error", str(exc))]
        finally:
            self.end_busy()
        self.update(export_original=True)
        if job.get("output_video") and self.alive():
            self.notify("分析動画を作成しました")
            # The video is at the bottom of the page; bring it into view.
            self.js("setTimeout(() => document.querySelector('.golf-output-video')"
                              "?.scrollIntoView({behavior: 'smooth', block: 'center'}), 300)")

    async def make_images(self) -> None:
        job, ctx = self.job, self.ctx
        if not job or self.busy:
            return
        cfg, custom_positions = ctx["cfg"], ctx["custom_positions"]
        snapshots = list(self.s["snapshot_positions"])
        self.msg["export"] = []
        self.start_busy("export", "静止画を作成しています…")

        def work():
            data = export_images(job, cfg, snapshots, custom_positions)
            folder = Path(job["folder"]) / "output" / ("images_" + uuid.uuid4().hex[:8])
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "snapshots.zip").write_bytes(data["zip"])
            (folder / "sequence.png").write_bytes(data["sheet"])
            for code, png in data["images"]:
                (folder / f"{code}.png").write_bytes(png)
            return {"folder": str(folder), "codes": [code for code, _ in data["images"]]}

        try:
            job["output_images"] = await run.io_bound(work)
        except Exception as exc:
            self.msg["export"] = [("error", str(exc))]
        finally:
            self.end_busy()
        self.update()

    # ------------------------------------------------------------------ progress
    def start_busy(self, section: str, text: str) -> None:
        self.busy = section
        self.progress = Progress()
        self.progress(0, text)
        self.progress_card.set_visibility(True)
        self.upload_status.refresh()
        self.export_outputs.refresh()

    def end_busy(self) -> None:
        self.busy = None
        if self.alive():
            self.progress_card.set_visibility(False)

    def poll_progress(self) -> None:
        if self.busy is None:
            return
        self.progress_label.set_text(self.progress.text)
        self.progress_bar.set_value(self.progress.value)

    # ------------------------------------------------------------------ workspace (survives a reload)
    async def restore_workspace(self) -> None:
        try:
            workspace_id = await self.client.run_javascript(WORKSPACE_ID_JS, timeout=10)
        except TimeoutError:
            workspace_id = None
        state = self.s
        if not isinstance(workspace_id, str) or not re.fullmatch(r"[0-9a-f]{32}", workspace_id):
            state["workspace_id"] = None
            return
        state["workspace_id"] = workspace_id
        try:
            record = json.loads(workspace_file(workspace_id).read_text(encoding="utf-8"))
            job = record["job"]
            settings = record["settings"]
            if not isinstance(settings, dict):
                raise ValueError("Invalid workspace settings")
            if not Path(job["path"]).is_file():
                state["workspace_unavailable"] = True
                return
        except FileNotFoundError:
            return
        except (OSError, ValueError, KeyError, TypeError):
            state["workspace_unavailable"] = True
            return
        job["output_images"] = None
        if job.get("output_video") and not Path(job["output_video"]).is_file():
            job["output_video"] = None
        state["job"] = job
        for key, value in settings.items():
            state[key] = value
        state["restore_view"] = uuid.uuid4().hex
        self.open["upload"] = False

    def save_workspace(self) -> None:
        state = self.s
        workspace_id, job = state.get("workspace_id"), state.get("job")
        if not workspace_id or not job:
            return
        token = job["token"]
        keys = WORKSPACE_SETTINGS | {
            f"sportsbox_enabled_{token}", f"sportsbox_method_{token}", f"sportsbox_sway_method_{token}",
            f"sportsbox_show_turn_{token}", f"sportsbox_show_sway_{token}",
            f"sportsbox_iron_profile_{token}",
        }
        settings = {key: state[key] for key in keys if key in state}
        saved_job = {key: value for key, value in job.items()
                     if key not in {"sportsbox_upload", "sportsbox_sway_upload", "sportsbox_sway_upload_2",
                                    "output_images", "pelvis_track"}}
        try:
            payload = json.dumps({"job": saved_job, "settings": settings}, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            state["workspace_save_failed"] = True
            return
        digest = hashlib.sha256(payload.encode()).hexdigest()
        if digest == state.get("workspace_digest"):
            return
        path = workspace_file(workspace_id)
        temporary = None
        try:
            path.parent.mkdir(mode=0o700, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(payload)
            temporary.replace(path)
            state["workspace_digest"] = digest
            state.pop("workspace_save_failed", None)
        except OSError:
            state["workspace_save_failed"] = True
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    async def start(self) -> None:
        try:
            await self.client.connected(timeout=60)
        except TimeoutError:
            return
        await self.restore_workspace()
        self.update(upload=True, sportsbox=True, export_original=True)


@ui.page("/")
async def index(client: Client) -> None:
    ui.dark_mode(True)
    ui.colors(primary="#68E5BD", dark="#172a30", dark_page="#101c21")
    page = GolfPage(client)
    page.build()
    await page.start()


if __name__ in {"__main__", "__mp_main__"}:
    # Hugging Face Spaces expects 0.0.0.0:7860. start_windows.bat sets HOST=127.0.0.1 for local use.
    ui.run(host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "7860")),
           title="ゴルフスイング分析", favicon="🏌️",
           dark=True, reload=False, show=False, reconnect_timeout=60)
