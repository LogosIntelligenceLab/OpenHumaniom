"""Continuous three-camera MP4 recording, independent of inference latency."""

from datetime import datetime
from fractions import Fraction
from pathlib import Path
import shutil
import threading
import time
import uuid

import av


class VideoEpisode:
    """Only a committed episode survives; no state/action/debug records are written."""

    def __init__(self, root, cameras, fps=30, *, wait_for_fresh_images=False, encoder_threads=None,
                 encoder_preset='veryfast'):
        self.root = Path(root).absolute()
        self.cameras, self.fps = tuple(cameras), fps
        self.pending = None
        self.thread = None
        self.error = None
        self.frames = 0
        self.stopping = threading.Event()
        self.ready = threading.Event()
        self.wait_for_fresh_images = wait_for_fresh_images
        self.encoder_threads = encoder_threads
        self.encoder_preset = encoder_preset

    def start(self, read_images, *, wait_for_first_frame=True):
        if self.pending is not None:
            raise RuntimeError("Previous video must be committed or discarded")
        self.root.mkdir(parents=True, exist_ok=True)
        self.pending = self.root / (".pending_" + uuid.uuid4().hex)
        self.pending.mkdir()
        self.frames, self.error = 0, None
        self.stopping.clear()
        self.ready.clear()
        self.thread = threading.Thread(target=self._capture, args=(read_images,), daemon=True)
        self.thread.start()
        if wait_for_first_frame:
            if not self.ready.wait(10):
                self.discard()
                raise RuntimeError("Camera video initialization timed out")
            self.check()

    def _capture(self, read_images):
        outputs = {}
        streams = {}
        try:
            origin = time.monotonic()
            last_tick = -1
            while not self.stopping.is_set():
                try:
                    images = read_images()
                except TimeoutError:
                    if not self.wait_for_fresh_images:
                        raise
                    # A gap retains real elapsed PTS; never encode a stale frame.
                    self.stopping.wait(1 / self.fps)
                    continue
                if set(images) != set(self.cameras):
                    raise ValueError("Recording camera contract mismatch")
                elapsed = time.monotonic() - origin
                tick = max(last_tick + 1, round(elapsed * self.fps))
                for key in self.cameras:
                    image = images[key]
                    if key not in outputs:
                        outputs[key] = av.open(str(self.pending / f"{key}.mp4"), "w",
                                               options={"movflags": "+faststart"})
                        stream = outputs[key].add_stream("libx264", rate=self.fps)
                        stream.width, stream.height = image.shape[1], image.shape[0]
                        stream.pix_fmt = "yuv420p"
                        if self.encoder_threads is not None:
                            stream.codec_context.thread_count = self.encoder_threads
                        stream.options = {"crf": "22", "preset": self.encoder_preset}
                        streams[key] = stream
                    frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                    frame.pts, frame.time_base = tick, Fraction(1, self.fps)
                    for packet in streams[key].encode(frame):
                        outputs[key].mux(packet)
                self.frames += 1
                last_tick = tick
                self.ready.set()
                self.stopping.wait(max(0, origin + (tick + 1) / self.fps - time.monotonic()))
        except BaseException as error:
            self.error = error
        finally:
            for key, output in outputs.items():
                try:
                    for packet in streams[key].encode():
                        output.mux(packet)
                    output.close()
                except Exception as error:
                    if self.error is None:
                        self.error = error
            self.ready.set()

    def check(self):
        if self.error is not None:
            raise RuntimeError("Video recording failed; episode will not be accepted") from self.error

    def stop(self):
        self.stopping.set()
        if self.thread is not None:
            self.thread.join(timeout=15)
            if self.thread.is_alive():
                raise RuntimeError("Video capture did not stop; pending files retained for diagnosis")
            self.thread = None

    def commit(self, episode):
        self.stop()
        self.check()
        if self.frames == 0:
            raise RuntimeError("Refusing to save an empty video episode")
        tag = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
        destination = self.root / f"{tag}_episode_{episode:04d}_{uuid.uuid4().hex[:6]}"
        self.pending.rename(destination)
        self.pending = None
        print(f"VIDEO_SAVED {destination} frames={self.frames}", flush=True)
        return destination

    def discard(self):
        self.stop()
        if self.pending is not None:
            # The only deletion target is the temporary directory we created.
            target = self.pending
            if target.is_symlink() or target.resolve().parent != self.root.resolve() or not target.name.startswith(".pending_"):
                raise RuntimeError("Unsafe video discard target")
            shutil.rmtree(target)
            self.pending = None


class NoVideo:
    """No-output implementation with the same episode lifecycle."""
    def start(self, read_images, *, wait_for_first_frame=True):
        pass
    def check(self):
        pass
    def stop(self):
        pass
    def commit(self, episode):
        pass
    def discard(self):
        pass
