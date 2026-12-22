"""Full-resolution desktop view of FoundationPose inference frames."""

import multiprocessing as mp
from queue import Empty, Full
from dataclasses import dataclass
import threading
import time

import cv2


@dataclass(frozen=True)
class PreviewOverlay:
    """Thread-safe preview state payload.

    ``image`` is an optional already-composited RGB image.  Keeping the payload
    image-based lets the GUI process remain independent of FoundationPose and
    CUDA.  Callers that need a different overlay representation can place it in
    ``payload`` and provide a ``compose`` callback to :class:`CameraPreviewWorker`.
    """

    image: object = None
    status: str = ""
    target: object = None
    visible: bool = True
    payload: object = None


class PreviewOverlayState:
    """Small lock-protected holder for the latest pose overlay and status."""

    def __init__(self):
        self._lock = threading.RLock()
        self._state = PreviewOverlay()

    def update(self, *, image=None, status=None, target=None, visible=None, payload=None):
        """Replace only supplied fields and publish one coherent snapshot."""
        with self._lock:
            old = self._state
            self._state = PreviewOverlay(
                image=old.image if image is None else image,
                status=old.status if status is None else str(status),
                target=old.target if target is None else target,
                visible=old.visible if visible is None else bool(visible),
                payload=old.payload if payload is None else payload,
            )

    def clear(self, status=""):
        """Remove the pose overlay immediately while retaining a status string."""
        with self._lock:
            self._state = PreviewOverlay(status=str(status), visible=False)

    def snapshot(self):
        with self._lock:
            state = self._state
            image = state.image
            if hasattr(image, "copy"):
                image = image.copy()
            return PreviewOverlay(
                image=image,
                status=state.status,
                target=state.target,
                visible=state.visible,
                payload=state.payload,
            )


class _TkView:
    """One tkinter window showing a single image; callers choose caption or title."""

    def __init__(self, title, *, waiting=None):
        import tkinter as tk
        from PIL import Image, ImageTk

        self.root = tk.Tk()
        self.root.title(title)
        self.label = (
            tk.Label(self.root, text=waiting, compound="top")
            if waiting is not None
            else tk.Label(self.root)
        )
        self.label.pack()
        self._Image = Image
        self._PhotoImage = ImageTk.PhotoImage
        self.photo = None

    def bind_stop(self, callback):
        self.root.protocol("WM_DELETE_WINDOW", callback)
        for key in ("<Escape>", "<q>", "<Q>"):
            self.root.bind(key, lambda _: callback())

    def show(self, rgb, *, caption=None, title=None):
        if title is not None:
            self.root.title(title)
        self.photo = self._PhotoImage(self._Image.fromarray(rgb))
        self.label.configure(image=self.photo)
        if caption is not None:
            self.label.configure(text=caption)

    def destroy(self):
        self.root.destroy()


def _read_selection(selection):
    if selection is not None:
        with selection.get_lock():
            return tuple(selection[:])
    return None


def _set_selection(selection, class_id):
    with selection.get_lock():
        if selection[1] == class_id:
            return False
        selection[:] = (selection[0] + 1, class_id)
        return True


def _caption(status, source):
    """Build the common caption without requiring a pose-processing thread."""
    if source is None:
        return status or ""
    try:
        number, timestamp = source
        return f"{status}\nSource frame {number} | ROS {timestamp / 1000:.3f} s"
    except (TypeError, ValueError):
        return status or ""


def _overlay_image(rgb, overlay):
    """Return an RGB frame for the GUI from an optional overlay snapshot."""
    if overlay is None:
        return rgb
    if isinstance(overlay, PreviewOverlay):
        if not overlay.visible or overlay.image is None:
            return rgb
        overlay = overlay.image
    elif isinstance(overlay, dict):
        if not overlay.get("visible", True):
            return rgb
        overlay = overlay.get("image")
    if overlay is None:
        return rgb
    image = getattr(overlay, "shape", None)
    if image != getattr(rgb, "shape", None):
        return rgb
    return overlay


def _display(title, updates, stopped, stats, selection, names):
    view = _TkView(f"FoundationPose | {title}", waiting="Waiting for pose")
    view.bind_stop(stopped.set)
    if selection is not None:
        from tkinter import ttk

        row = ttk.Frame(view.root, padding=(8, 6))
        row.pack(side="top", fill="x", before=view.label)
        ttk.Label(row, text="管件类别 / Pipe type").pack(side="left", padx=(0, 8))
        selector = ttk.Combobox(row, state="readonly", values=names, width=23)
        selector.current(_read_selection(selection)[1])
        selector.pack(side="left")
        ttk.Label(row, text="黄色：YOLO 2D 框    彩色轴：FoundationPose").pack(side="left", padx=12)

        def on_select(_event):
            if selector.current() >= 0 and _set_selection(selection, selector.current()):
                view.label.configure(image="", text=f"{selector.get()} | 切换模型并重新注册…")
                view.photo = None

        selector.bind("<<ComboboxSelected>>", on_select)
    first = None
    try:
        while not stopped.is_set():
            view.root.update()
            try:
                target, status, rgb = updates.get(timeout=0.02)
            except Empty:
                continue
            if target != _read_selection(selection):
                continue  # A queued frame belongs to the previous target.
            view.show(rgb, caption=status)
            now = time.monotonic()
            if first is None:
                first = now
            with stats.get_lock():
                stats[0] += 1
                stats[1] = now - first
    except KeyboardInterrupt:
        stopped.set()
    finally:
        view.destroy()


class GeminiPreview:
    def __init__(self, title, *, names=(), initial_class=0):
        ctx = mp.get_context("spawn")  # Do not fork the initialized CUDA runtime.
        self.updates = ctx.Queue(maxsize=1)
        self.stop = ctx.Event()
        self.stats = ctx.Array("d", 2)
        self.selection = ctx.Array("q", [0, initial_class]) if names else None
        self.process = ctx.Process(
            target=_display,
            daemon=True,
            args=(title, self.updates, self.stop, self.stats, self.selection, names),
        )
        self.process.start()
        self.source = None

    @property
    def closed(self):
        if self.process.exitcode not in (None, 0):
            raise RuntimeError(f"Gemini preview exited with status {self.process.exitcode}")
        return self.stop.is_set()

    def selected(self):
        return _read_selection(self.selection)

    def present(self, bgr, status, *, target=None):
        if self.closed or target != self.selected():
            return False
        number, timestamp = self.source
        caption = _caption(status, self.source)
        try:
            self.updates.put_nowait((target, caption, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        except Full:
            pass  # Never block inference on a busy display.
        return True

    def present_camera(self, rgb, status="", *, source=None, target=None, overlay=None):
        """Submit the newest RGB frame without waiting for FoundationPose.

        ``rgb`` is RGB8.  ``overlay`` may be a :class:`PreviewOverlay`, a
        compatible mapping, or an RGB image with the same shape as ``rgb``.
        Submission is latest-only and never blocks the inference or capture
        thread.
        """
        if self.closed or (target is not None and target != self.selected()):
            return False
        image = _overlay_image(rgb, overlay)
        caption = _caption(status, source)
        update = (target, caption, image)
        try:
            self.updates.put_nowait(update)
        except Full:
            # Camera preview is latest-only.  Remove the stale frame before
            # retrying so a slow Tk paint cannot make the display lag behind
            # the camera indefinitely.
            try:
                self.updates.get_nowait()
            except Empty:
                pass
            try:
                self.updates.put_nowait(update)
            except Full:
                pass
        return True

    def measurements(self):
        with self.stats.get_lock():
            count, seconds = self.stats[:]
        return {
            "preview_frames": int(count),
            "preview_duration_s": seconds,
            "preview_fps": (count - 1) / seconds if seconds > 0 else None,
        }

    def close(self):
        self.stop.set()
        self.process.join(timeout=3)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()
        self.updates.cancel_join_thread()
        self.updates.close()


class CameraPreviewWorker:
    """Push latest camera RGB frames to a :class:`GeminiPreview` instance.

    The camera object must expose ``read_latest_color(last_revision, timeout)``
    or the equivalent ``latest_color`` callable
    and return ``(rgb, revision, timestamp_ms)``.  This worker never calls the
    RGB-D ``read_frame`` method, so it cannot consume frames needed by tracking.
    """

    def __init__(
        self,
        camera,
        preview,
        overlay_state=None,
        *,
        target_provider=None,
        status_provider=None,
        compose=None,
        fps=30.0,
    ):
        self.camera = camera
        self.preview = preview
        self.overlay_state = overlay_state
        self.target_provider = target_provider
        self.status_provider = status_provider
        self.compose = compose
        self.period = 1.0 / max(float(fps), 1.0)
        self.stop = threading.Event()
        self.error = None
        self._thread = None
        self._revision = 0

    @property
    def alive(self):
        return bool(self._thread and self._thread.is_alive())

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="fdpose-preview", daemon=True)
            self._thread.start()
        return self

    def _read_latest(self, timeout):
        reader = getattr(self.camera, "read_latest_color", None)
        if reader is None:
            reader = getattr(self.camera, "latest_color", None)
        if reader is None:
            raise RuntimeError(
                "Camera preview requires read_latest_color/latest_color(last_revision, timeout)"
            )
        try:
            return reader(self._revision, timeout=timeout)
        except TypeError:
            return reader(self._revision)

    def _run(self):
        next_tick = time.monotonic()
        try:
            while not self.stop.is_set():
                if getattr(self.preview, "closed", False):
                    break
                now = time.monotonic()
                wait = max(0.0, next_tick - now)
                frame = self._read_latest(wait)
                if frame is None:
                    next_tick = max(next_tick, time.monotonic() + self.period)
                    continue
                rgb, revision, timestamp = frame
                if revision <= self._revision:
                    next_tick = max(next_tick, time.monotonic() + self.period)
                    continue
                self._revision = revision
                overlay = (
                    self.overlay_state.snapshot() if self.overlay_state is not None else None
                )
                target = (
                    self.target_provider()
                    if self.target_provider is not None
                    else getattr(overlay, "target", None) if overlay is not None else None
                )
                if overlay is not None and overlay.target != target:
                    overlay = None
                status = (
                    self.status_provider(overlay)
                    if self.status_provider is not None
                    else getattr(overlay, "status", "") if overlay is not None else ""
                )
                if self.compose is not None:
                    rgb = self.compose(rgb, overlay)
                    overlay = None
                if not self.preview.present_camera(
                    rgb,
                    status,
                    source=(revision, timestamp),
                    target=target,
                    overlay=overlay,
                ):
                    break
                next_tick = max(next_tick + self.period, time.monotonic())
        except BaseException as exc:
            self.error = exc
            self.preview.stop.set()
        finally:
            self.stop.set()

    def close(self, timeout=2.0):
        self.stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)


class PreviewWindow:
    """Show FoundationPose overlays on the Jetson desktop."""

    def __init__(self, camera_name):
        self.title = f"FoundationPose | {camera_name}"
        self.view = _TkView(self.title)
        self.view.bind_stop(self.request_close)
        self.closed = False

    def request_close(self, _event=None):
        self.closed = True

    def present(self, bgr, status):
        self.view.show(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), title=f"{self.title} | {status}")
        self.view.root.update()
        return not self.closed

    def close(self):
        self.view.destroy()


def make_preview(camera_name, *, show, spawned, names=(), initial_class=0):
    """Return (live_preview, preview); only the spawned view reports measurements."""
    if not show:
        return None, None
    if spawned:
        view = GeminiPreview(camera_name, names=names, initial_class=initial_class)
        return view, view
    return None, PreviewWindow(camera_name)
