"""Link to the Raspberry Pi: JSON WebSocket for commands, raw MJPEG relay for the live view.

Both links reconnect on their own:
  PiClient    pings the Pi every PING_EVERY s; if nothing (message or pong) has arrived for DEAD_AFTER s the
              socket is treated as dead, closed and reopened with a short backoff (0.5 s -> 4 s max).
  MjpegRelay  if no complete frame has arrived for STALL_S s the HTTP stream is dropped and reopened.

Status for the screens (see health.py):
  PiClient:   connected, last_msg_t, reconnects, down_since, last_error
  MjpegRelay: live, fps (frames in the last 3 s), last_frame_t, connected, reconnects, last_error
"""
import collections
import json
import queue
import threading
import time
import urllib.request

from websockets.sync.client import connect


class PiClient:
    """WebSocket to pi_server.py in a background thread. Incoming messages land in self.inbox."""

    PING_EVERY = 2.0       # s between keep-alive pings when the Pi is quiet
    DEAD_AFTER = 5.0       # s with nothing received (not even a pong) = dead socket
    BACKOFF = (0.5, 4.0)   # reconnect delay: first, max (doubles each failed attempt)

    def __init__(self, url):
        self.url = url
        self.ws = None
        self.inbox = queue.Queue()
        self.lock = threading.Lock()
        self.last_msg_t = 0.0          # time.time() of the last message OR pong from the Pi
        self.connected_t = 0.0         # when the current connection opened
        self.down_since = time.time()  # when the link went down (0 while connected)
        self.reconnects = 0            # successful re-connections after the first one
        self.last_error = ""
        self._ever = False
        threading.Thread(target=self._run, daemon=True, name="pilink-ws").start()

    @property
    def connected(self):
        return self.ws is not None

    def _run(self):
        delay = self.BACKOFF[0]
        while True:
            try:
                ws = connect(self.url, proxy=None, open_timeout=3, close_timeout=1, max_size=None,
                             ping_interval=None, ping_timeout=None)   # our own keep-alive below
            except Exception as e:
                self.last_error = f"connect: {e}"
                time.sleep(delay)
                delay = min(self.BACKOFF[1], delay * 2)
                continue
            now = time.time()
            self.ws, self.last_msg_t, self.connected_t, self.down_since = ws, now, now, 0.0
            if self._ever:
                self.reconnects += 1
            self._ever = True
            delay = self.BACKOFF[0]
            print(f"[pi] connected {self.url}" + (f" (reconnect #{self.reconnects})" if self.reconnects else ""))
            try:
                self._pump(ws)
            except Exception as e:
                self.last_error = str(e) or type(e).__name__
                print("[pi] disconnected:", self.last_error)
            self.ws = None
            self.down_since = time.time()
            try:
                ws.close()
            except Exception:
                pass
            time.sleep(delay)

    def _pump(self, ws):
        """Read messages until the socket dies. Raises on a dead/closed socket."""
        pong = None
        ping_t = 0.0
        while True:
            try:
                raw = ws.recv(timeout=0.5)
            except TimeoutError:
                raw = None
            now = time.time()
            if raw is not None:
                self.last_msg_t = now
                try:
                    self.inbox.put(json.loads(raw))
                except ValueError:
                    pass
                continue
            if pong is not None and pong.is_set():
                self.last_msg_t = max(self.last_msg_t, now)
                pong = None
            if now - self.last_msg_t > self.DEAD_AFTER:
                raise ConnectionError(f"no reply from the Pi for {now - self.last_msg_t:.0f} s")
            if pong is None and now - max(ping_t, self.last_msg_t) > self.PING_EVERY:
                ping_t = now
                with self.lock:
                    pong = ws.ping()

    def send(self, msg):
        ws = self.ws
        if ws is None:
            return False
        try:
            with self.lock:
                ws.send(json.dumps(msg))
            return True
        except Exception as e:
            self.last_error = f"send: {e}"
            return False

    def info(self):
        now = time.time()
        return {"connected": self.connected, "last_msg_age": round(now - self.last_msg_t, 1) if self.last_msg_t else None,
                "down_for": round(now - self.down_since, 1) if self.down_since else 0.0,
                "reconnects": self.reconnects, "last_error": self.last_error}


class MjpegRelay:
    """Reads the Pi's MJPEG stream and keeps the latest JPEG bytes (no re-encoding)."""

    STALL_S = 2.0          # no frame for this long = reconnect
    FPS_WINDOW = 3.0

    def __init__(self, url):
        self.url = url
        self.jpeg = None
        self.stamp = 0.0               # time.time() of the newest frame (kept for server.py)
        self.connected = False         # HTTP stream currently open
        self.reconnects = 0
        self.last_error = ""
        self.started_t = time.time()
        self._times = collections.deque(maxlen=200)
        threading.Thread(target=self._run, daemon=True, name="pilink-mjpeg").start()

    @property
    def last_frame_t(self):
        return self.stamp

    @property
    def live(self):
        return self.jpeg is not None and time.time() - self.stamp < 3

    @property
    def fps(self):
        now = time.time()
        n = sum(1 for t in list(self._times) if now - t <= self.FPS_WINDOW)
        return round(n / self.FPS_WINDOW, 1)

    def _run(self):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # LAN: skip system proxy
        ever = False
        while True:
            try:
                # timeout = socket read timeout too: a silent stream raises after STALL_S
                with opener.open(self.url, timeout=self.STALL_S) as r:
                    self.connected = True
                    if ever:
                        self.reconnects += 1
                    ever = True
                    opened, got = time.time(), 0.0
                    buf = b""
                    while True:
                        chunk = r.read1(65536)          # return as soon as any bytes arrive
                        if not chunk:
                            raise ConnectionError("stream closed by the Pi")
                        buf += chunk
                        while True:                     # keep only the newest complete frame
                            a = buf.find(b"\xff\xd8")
                            b = buf.find(b"\xff\xd9", a + 2) if a != -1 else -1
                            if a == -1 or b == -1:
                                break
                            now = time.time()
                            self.jpeg, self.stamp = buf[a:b + 2], now
                            self._times.append(now)
                            got = now
                            buf = buf[b + 2:]
                        if len(buf) > 2_000_000:
                            buf = b""
                        if time.time() - max(got, opened) > self.STALL_S:   # bytes trickle but no frames
                            raise ConnectionError(f"no frame for {self.STALL_S:.0f} s")
            except Exception as e:
                msg = str(e) or type(e).__name__
                if self.connected or msg != self.last_error:
                    print("[video] reconnecting:", msg)
                self.last_error = msg
            self.connected = False
            time.sleep(0.5)

    def info(self):
        now = time.time()
        return {"connected": self.connected, "fps": self.fps,
                "frame_age": round(now - self.stamp, 1) if self.stamp else None,
                "reconnects": self.reconnects, "last_error": self.last_error}
