"""
SyncCast Protocol (SCP) - YouTube & Local Audio Streaming Engine
====================================================================
Synchronized multi-channel audio playback. Streams audio progressively
through an ffmpeg subprocess pipe -> PyAudio, instead of downloading
the whole track into memory before playing anything.

Prerequisites:
  pip install yt-dlp pyaudio
  pip install numpy          (optional, for faster volume scaling)
  ffmpeg must be installed and available on PATH
    (https://ffmpeg.org/download.html)

Run:
  Server:  python scp.py server [port] --token SECRET
           optional: --cert cert.pem --key key.pem   (enables TLS)
           optional: --serve-dir ./shared             (local files live here)
           optional: --advertise-ip 192.168.1.50       (for local file URLs)

  Client:  python scp.py client <server_ip> <node_name> [port] --token SECRET
           optional: --zone "Living Room"    (default zone: 'default')
           optional: --tls [--cafile ca.pem | --insecure]

Server console commands:
  play <zone> <youtube_url_or_filename>   -- start a track in a zone
  pause <zone> | resume <zone>            -- pause/resume that zone only
  volume <zone> <0-100>                   -- zone (room) master volume
  clientvol <node_id> <0-100>             -- one device's own volume
  mute <node_id> | unmute <node_id>       -- mute/unmute one device
  move <node_id> <zone>                   -- move a device to another zone
  zones                                   -- list zones, tracks, members
  list                                    -- list all connected devices
  quit

Note on local files: place the file inside the server's --serve-dir
folder and refer to it by filename (not a path). The server streams
the bytes to every client over HTTP -- clients no longer need their
own copy.
"""

import argparse
import array
import functools
import hmac
import http.server
import json
import os
import secrets
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
import uuid
from urllib.parse import quote, urlsplit, parse_qs

import yt_dlp
import pyaudio

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False

DEFAULT_PORT = 5555
BUFFER_SIZE = 4096

PCM_RATE = 44100
PCM_CHANNELS = 2
PCM_SAMPLE_WIDTH = 2  # bytes (16-bit)
CHUNK_FRAMES = 1024   # frames read from ffmpeg stdout per iteration
FRAME_BYTES = PCM_CHANNELS * PCM_SAMPLE_WIDTH

# --- ongoing drift correction tuning ---
CLOCK_RESYNC_INTERVAL_S = 20    # re-run the NTP-style clock sync this often
DRIFT_SOFT_MS = 8.0             # below this, do nothing (measurement noise)
DRIFT_HARD_MS = 250.0           # above this, a single-frame nudge is too slow -- reseek instead

DEFAULT_ZONE = "default"        # zone a client lands in if it doesn't specify one


# ============================================================
#  Message Protocol Helpers (length-prefixed JSON framing)
# ============================================================
# Wire format: 4-byte big-endian length, then that many bytes of
# UTF-8 JSON: {"method": "...", "fields": {...}}
# This avoids all the ad-hoc "\n\n" delimiter / "key: value" line
# parsing from v1, which broke if a field ever contained a newline.

_LEN_STRUCT = struct.Struct(">I")


def build_message_bytes(method, fields=None):
    payload = json.dumps(
        {"method": method, "fields": fields or {}}, ensure_ascii=False
    ).encode("utf-8")
    return _LEN_STRUCT.pack(len(payload)) + payload


def send_message(sock, method, fields=None, send_lock=None):
    data = build_message_bytes(method, fields)
    if send_lock:
        with send_lock:
            sock.sendall(data)
    else:
        sock.sendall(data)


def recv_message(sock, buffer):
    while len(buffer) < _LEN_STRUCT.size:
        try:
            data = sock.recv(BUFFER_SIZE)
        except (ConnectionResetError, ConnectionAbortedError, OSError):
            return None, None, buffer
        if not data:
            return None, None, buffer
        buffer.extend(data)
 
    (length,) = _LEN_STRUCT.unpack(buffer[: _LEN_STRUCT.size])
    total_needed = _LEN_STRUCT.size + length
 
    while len(buffer) < total_needed:
        try:
            data = sock.recv(BUFFER_SIZE)
        except (ConnectionResetError, ConnectionAbortedError, OSError):
            return None, None, buffer
        if not data:
            return None, None, buffer
        buffer.extend(data)
 
    payload = bytes(buffer[_LEN_STRUCT.size:total_needed])
    rest = bytearray(buffer[total_needed:])
 
    try:
        obj = json.loads(payload.decode("utf-8"))
        method = obj.get("method")
        fields = obj.get("fields", {}) or {}
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, None, rest
 
    return method, fields, rest


def now_micros():
    return int(time.time() * 1_000_000)
 
 
def is_youtube_url(s):
    return "youtube.com" in s or "youtu.be" in s


def resolve_youtube(url):
    ydl_opts = {"format": "bestaudio[protocol!=http_dash_segments]", "quiet": True, "no_warnings": True}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        stream_url = info["url"]
        headers = info.get("http_headers", {}) or {}
        user_agent = headers.get("User-Agent", "Mozilla/5.0")
        duration = info.get("duration")
        return stream_url, user_agent, duration


def scale_volume(chunk, volume):
    if volume >= 0.999:
        return chunk
    if len(chunk) % 2 != 0:
        chunk = chunk[:-1]
 
    if _HAS_NUMPY:
        samples = np.frombuffer(chunk, dtype="<i2")
        scaled = np.clip(samples.astype(np.int32) * volume, -32768, 32767)
        return scaled.astype("<i2").tobytes()
 
    samples = array.array("h")
    samples.frombytes(chunk)
    for i in range(len(samples)):
        v = int(samples[i] * volume)
        samples[i] = max(-32768, min(32767, v))
    return samples.tobytes()


def get_local_ip_guess():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


# ============================================================
#  Embedded HTTP server for local audio files
# ============================================================
# Local files are served from --serve-dir over plain HTTP so that
# clients can stream them with ffmpeg exactly like a YouTube URL --
# no more requirement that every client already has an identical
# copy on disk under an identical path. Access requires the same
# shared token as the control protocol (as a query parameter, since
# ffmpeg can't send custom auth headers per-request easily).

class _TokenAuthHandler(http.server.SimpleHTTPRequestHandler):
    token = ""  # set via functools.partial / class patch before use

    def log_message(self, fmt, *args):
        pass  # keep the console clean; the SCP control log is enough

    def _authorized(self):
        qs = parse_qs(urlsplit(self.path).query)
        supplied = (qs.get("token") or [""])[0]
        return hmac.compare_digest(supplied, self.token)

    def do_GET(self):
        if not self._authorized():
            self.send_error(403, "Forbidden")
            return
        # strip the query string before delegating to the file handler
        self.path = urlsplit(self.path).path
        super().do_GET()


def start_file_server(serve_dir, token, http_port):
    os.makedirs(serve_dir, exist_ok=True)
    bound_handler_cls = type("BoundHandler", (_TokenAuthHandler,), {"token": token})
    handler = functools.partial(bound_handler_cls, directory=serve_dir)
    httpd = http.server.ThreadingHTTPServer(("0.0.0.0", http_port), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd


# ============================================================
#  SERVER (Host)
# ============================================================

class SCPServer:
    def __init__(self, port, token, cert=None, key=None,
                 serve_dir="./scp_shared", advertise_ip=None, http_port=None):
        self.port = port
        self.token = token
        self.cert = cert
        self.key = key
        self.serve_dir = os.path.abspath(serve_dir)
        self.advertise_ip = advertise_ip or get_local_ip_guess()
        self.http_port = http_port or (port + 1)
 
        self.clients = {}
        self.lock = threading.Lock()
        self.next_id = 1
        self.server_sock = None
        self.http_server = None
 
        self.zones = {}

    @staticmethod
    def _new_zone_state():
        return {
            "current_track": None,
            "stream_source": None,
            "user_agent": None,
            "duration_sec": None,
            "play_started_at": None,
            "is_paused": False,
            "paused_since": None,
            "volume": "100",
        }
 
    @staticmethod
    def _clear_zone_track(state):
        state["current_track"] = None
        state["stream_source"] = None
        state["user_agent"] = None
        state["duration_sec"] = None
        state["play_started_at"] = None
        state["is_paused"] = False
        state["paused_since"] = None

    # ---------------- lifecycle ----------------

    def start(self):
        ssl_ctx = None
        if self.cert and self.key:
            ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_ctx.load_cert_chain(self.cert, self.key)
            print("[SERVER] TLS enabled.")
 
        self.http_server = start_file_server(self.serve_dir, self.token, self.http_port)
        print(f"[SERVER] Local-file HTTP server on port {self.http_port}, "
              f"serving files from {self.serve_dir}")
 
        self.server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_sock.bind(("0.0.0.0", self.port))
        self.server_sock.listen(5)
        print(f"[SERVER] SyncCast Server started on port {self.port}")
 
        threading.Thread(target=self.admin_console, daemon=True).start()
 
        while True:
            try:
                conn, addr = self.server_sock.accept()
            except OSError:
                break
 
            if ssl_ctx:
                try:
                    conn = ssl_ctx.wrap_socket(conn, server_side=True)
                except ssl.SSLError as e:
                    print(f"[SERVER] TLS handshake failed with {addr}: {e}")
                    conn.close()
                    continue
 
            threading.Thread(target=self.handle_client, args=(conn, addr), daemon=True).start()
 
        print("[SERVER] Accept loop stopped. Shutting down.")
        try:
            self.http_server.shutdown()
        except Exception:
            pass

    # ---------------- per-connection handling ----------------

    def _catch_up_fields_for_state(self, state):
        if state is None or state["current_track"] is None:
            return {}
        if state["is_paused"]:
            position_ms = (state["paused_since"] - state["play_started_at"]) // 1000
        else:
            position_ms = (now_micros() - state["play_started_at"]) // 1000
        position_ms = max(0, position_ms)
        fields = {
            "Track-Source": state["stream_source"],
            "Position-Ms": int(position_ms),
            "Is-Paused": "true" if state["is_paused"] else "false",
        }
        if state["user_agent"]:
            fields["User-Agent"] = state["user_agent"]
        if state["duration_sec"] is not None:
            fields["Duration-Sec"] = state["duration_sec"]
        return fields

    def handle_client(self, conn, addr):
        buffer = bytearray()
        node_id = None
        print(f"[SERVER] New connection from {addr}")
 
        while True:
            method, fields, buffer = recv_message(conn, buffer)
            if method is None:
                break
 
            req_id = fields.get("Req-ID")
            print(f"[SERVER] Received <<< {method}  {fields}")
 
            if method == "JOIN":
                supplied_token = fields.get("Token", "")
                if not hmac.compare_digest(supplied_token, self.token):
                    resp = {"Reason": "BadToken"}
                    if req_id:
                        resp["Req-ID"] = req_id
                    send_message(conn, "401 Unauthorized", resp)
                    print(f"[SERVER] Rejected {addr}: bad token")
                    break
 
                with self.lock:
                    node_id = f"NODE-{self.next_id:02d}"
                    self.next_id += 1
                    node_name = fields.get("Node-Name", "unknown")
                    zone = fields.get("Zone") or DEFAULT_ZONE
                    self.clients[node_id] = {
                        "conn": conn, "name": node_name, "zone": zone,
                        "client_volume": "100", "muted": False,
                    }
                    zone_state = self.zones.get(zone)
                    response_fields = {"Node-ID": node_id, "Zone": zone}
                    response_fields.update(self._catch_up_fields_for_state(zone_state))
                    current_zone_volume = zone_state["volume"] if zone_state else "100"
                if req_id:
                    response_fields["Req-ID"] = req_id
                send_message(conn, "201 Joined", response_fields)
                print(f"[SERVER] Sent    >>> 201 Joined  {response_fields}")
 
                if current_zone_volume != "100":
                    send_message(conn, "SET_VOLUME", {"Level": current_zone_volume})
                    print(f"[SERVER] Sent    >>> SET_VOLUME  Level={current_zone_volume}")
 
            elif method == "SYNC_REQUEST":
                if node_id is None:
                    resp = {"Reason": "NotJoined"}
                    if req_id:
                        resp["Req-ID"] = req_id
                    send_message(conn, "404 NotJoined", resp)
                    continue
                t1 = fields.get("T1")
                t2 = now_micros()
                t3 = now_micros()
                resp = {"T1": t1, "T2": t2, "T3": t3}
                if req_id:
                    resp["Req-ID"] = req_id
                send_message(conn, "SYNC_RESPONSE", resp)
 
            elif method == "REFRESH_SOURCE":
                if node_id is None:
                    continue
                requested_track = fields.get("Track")
 
                # --- phase 1: quick staleness check, lock held briefly ---
                with self.lock:
                    client_zone = self.clients.get(node_id, {}).get("zone")
                    zone_state = self.zones.get(client_zone)
                    stale = (zone_state is None) or (requested_track != zone_state["current_track"])
                    track_to_resolve = zone_state["current_track"] if not stale else None
 
                # --- phase 2: the actual network I/O, NO lock held ---
                # resolve_youtube() can take several seconds (yt-dlp hits
                # the network). Doing this while holding self.lock would
                # stall every other zone's admin commands AND every
                # client's SYNC_REQUEST across the whole server for that
                # long. Resolve first, exactly like the admin "play"
                # command already does, then take the lock again only
                # to apply the result.
                new_source = new_ua = new_duration = None
                resolve_failed = False
                if not stale and is_youtube_url(track_to_resolve):
                    try:
                        new_source, new_ua, new_duration = resolve_youtube(track_to_resolve)
                    except Exception as e:
                        print(f"[SERVER] Re-resolve failed for {node_id}: {e}")
                        resolve_failed = True
 
                # --- phase 3: apply the result, lock held briefly again ---
                # Re-check staleness here too: the zone could have moved
                # on (admin played something else, or another client's
                # refresh already updated it) during the several seconds
                # phase 2 ran without the lock.
                resp_fields = None
                with self.lock:
                    zone_state = self.zones.get(client_zone)
                    still_current = (
                        zone_state is not None and zone_state["current_track"] == track_to_resolve
                    )
                    if stale or resolve_failed or not still_current:
                        stale = True
                    else:
                        if new_source is not None:
                            zone_state["stream_source"] = new_source
                            zone_state["user_agent"] = new_ua
                            zone_state["duration_sec"] = new_duration
                        resp_fields = self._catch_up_fields_for_state(zone_state)
 
                if stale or resp_fields is None:
                    resp = {"Reason": "TrackChangedOrResolveFailed"}
                    if req_id:
                        resp["Req-ID"] = req_id
                    send_message(conn, "409 Conflict", resp)
                else:
                    if req_id:
                        resp_fields["Req-ID"] = req_id
                    send_message(conn, "REFRESH_RESPONSE", resp_fields)
                    print(f"[SERVER] Sent    >>> REFRESH_RESPONSE  {resp_fields} -> {node_id}")
 
            elif method == "TRACK_ENDED":
                if node_id is None:
                    continue
                reported_track = fields.get("Track")
                with self.lock:
                    client_zone = self.clients.get(node_id, {}).get("zone")
                    zone_state = self.zones.get(client_zone)
                    cleared = bool(zone_state and zone_state["current_track"] is not None)
                    if cleared:
                        self._clear_zone_track(zone_state)
                if cleared:
                    print(f"[SERVER] Zone '{client_zone}': track ended, zone is now idle.")
                    self.broadcast_to_zone(client_zone, "ZONE_TRACK_ENDED", {})
 
            elif method == "LEAVE":
                resp = {}
                if req_id:
                    resp["Req-ID"] = req_id
                send_message(conn, "200 OK", resp)
                break
 
            else:
                send_message(conn, "400 BadRequest", {"Reason": "UnknownMethod"})
 
        with self.lock:
            if node_id and node_id in self.clients:
                del self.clients[node_id]
        conn.close()
        print(f"[SERVER] Connection closed: {node_id} ({addr})\n")

    def broadcast_to_zone(self, zone, method, fields=None):
        with self.lock:
            targets = [(nid, info) for nid, info in self.clients.items() if info["zone"] == zone]
        if not targets:
            return
        for node_id, info in targets:
            try:
                send_message(info["conn"], method, fields)
            except Exception as e:
                print(f"[SERVER] Failed to send to {node_id}: {e}")
 
    def broadcast_all(self, method, fields=None):
        with self.lock:
            targets = list(self.clients.items())
        for node_id, info in targets:
            try:
                send_message(info["conn"], method, fields)
            except Exception as e:
                print(f"[SERVER] Failed to send to {node_id}: {e}")

    def send_to_client(self, node_id, method, fields=None):
        with self.lock:
            info = self.clients.get(node_id)
        if not info:
            print(f"[SERVER] ไม่พบ {node_id}")
            return False
        try:
            send_message(info["conn"], method, fields)
            print(f"[SERVER] Sent    >>> {method}  {fields}  -> {node_id} ({info['name']})")
            return True
        except Exception as e:
            print(f"[SERVER] Failed to send to {node_id}: {e}")
            return False

    # ---------------- admin console ----------------

    def _resolve_play_target(self, target):
        """Turn what the admin typed into (current_track, stream_source,
        user_agent, duration_sec). Raises ValueError with a user-facing
        message on failure. duration_sec is None when unknown (local
        files, livestreams)."""
        if is_youtube_url(target):
            print("[SERVER] Resolving YouTube audio stream...")
            stream_source, user_agent, duration_sec = resolve_youtube(target)
            print("[SERVER] Resolved successfully.")
            return target, stream_source, user_agent, duration_sec

        # Local file: must already live inside serve_dir. We serve it
        # over HTTP so every client can stream it, regardless of what's
        # on their own disk.
        safe_name = os.path.basename(target)
        full_path = os.path.join(self.serve_dir, safe_name)
        if not os.path.isfile(full_path):
            raise ValueError(
                f"ไม่พบไฟล์ '{safe_name}' ใน {self.serve_dir} "
                f"(ต้องวางไฟล์ไว้ในโฟลเดอร์นี้ก่อน)"
            )
        url = (f"http://{self.advertise_ip}:{self.http_port}/"
               f"{quote(safe_name)}?token={quote(self.token)}")
        return target, url, None, None

    def admin_console(self):
        while True:
            try:
                cmd = input().strip()
            except EOFError:
                break
            if not cmd:
                continue
            parts = cmd.split(maxsplit=1)
            action = parts[0].lower()
            rest = parts[1] if len(parts) > 1 else ""

            if action == "play":
                if " " not in rest:
                    print("ใช้: play <zone> <youtube_url หรือ filename ใน serve_dir>")
                    continue
                zone, target = rest.split(maxsplit=1)
                try:
                    current_track, stream_source, user_agent, duration_sec = self._resolve_play_target(target)
                except Exception as e:
                    print(f"[SERVER] play failed: {e}")
                    continue

                play_at = now_micros() + 3_000_000
                with self.lock:
                    state = self.zones.setdefault(zone, self._new_zone_state())
                    state["current_track"] = current_track
                    state["stream_source"] = stream_source
                    state["user_agent"] = user_agent
                    state["duration_sec"] = duration_sec
                    state["play_started_at"] = play_at
                    state["is_paused"] = False
                    state["paused_since"] = None

                fields = {"Track-Source": stream_source, "Play-At": play_at}
                if user_agent:
                    fields["User-Agent"] = user_agent
                if duration_sec is not None:
                    fields["Duration-Sec"] = duration_sec
                self.broadcast_to_zone(zone, "PLAY", fields)

            elif action == "pause":
                zone = rest.strip()
                if not zone:
                    print("ใช้: pause <zone>")
                    continue
                pause_at = now_micros() + 1_000_000
                with self.lock:
                    state = self.zones.get(zone)
                    if state is None or state["current_track"] is None:
                        print(f"[SERVER] Zone '{zone}' ไม่มีเพลงเล่นอยู่")
                        continue
                    state["is_paused"] = True
                    state["paused_since"] = pause_at
                self.broadcast_to_zone(zone, "PAUSE", {"Pause-At": pause_at})

            elif action == "resume":
                zone = rest.strip()
                if not zone:
                    print("ใช้: resume <zone>")
                    continue
                resume_at = now_micros() + 1_000_000
                with self.lock:
                    state = self.zones.get(zone)
                    if state is None or state["current_track"] is None:
                        print(f"[SERVER] Zone '{zone}' ไม่มีเพลงเล่นอยู่")
                        continue
                    if state["is_paused"] and state["paused_since"] is not None and state["play_started_at"] is not None:
                        state["play_started_at"] += (resume_at - state["paused_since"])
                    state["is_paused"] = False
                    state["paused_since"] = None
                self.broadcast_to_zone(zone, "RESUME", {"Resume-At": resume_at})

            elif action == "volume":
                if " " not in rest:
                    print("ใช้: volume <zone> <0-100>")
                    continue
                zone, level = rest.split(maxsplit=1)
                with self.lock:
                    state = self.zones.setdefault(zone, self._new_zone_state())
                    state["volume"] = level
                self.broadcast_to_zone(zone, "SET_VOLUME", {"Level": level})

            elif action == "clientvol":
                if " " not in rest:
                    print("ใช้: clientvol <node_id> <0-100>  (ปรับเฉพาะเครื่องนั้น ซ้อนทับ zone volume)")
                    continue
                node_id_t, level = rest.split(maxsplit=1)
                with self.lock:
                    info = self.clients.get(node_id_t)
                    if info:
                        info["client_volume"] = level
                self.send_to_client(node_id_t, "SET_CLIENT_VOLUME", {"Level": level})

            elif action in ("mute", "unmute"):
                node_id_t = rest.strip()
                if not node_id_t:
                    print(f"ใช้: {action} <node_id>")
                    continue
                muted = (action == "mute")
                with self.lock:
                    info = self.clients.get(node_id_t)
                    if info:
                        info["muted"] = muted
                self.send_to_client(node_id_t, "SET_MUTE", {"Muted": "true" if muted else "false"})

            elif action == "move":
                if " " not in rest:
                    print("ใช้: move <node_id> <zone>   (ย้าย client ไปอีก zone แบบ real-time)")
                    continue
                node_id_t, new_zone = rest.split(maxsplit=1)
                with self.lock:
                    info = self.clients.get(node_id_t)
                    if not info:
                        print(f"[SERVER] ไม่พบ {node_id_t}")
                        continue
                    info["zone"] = new_zone
                    catch_up_fields = self._catch_up_fields_for_state(self.zones.get(new_zone))
                move_fields = {"Zone": new_zone}
                move_fields.update(catch_up_fields)
                self.send_to_client(node_id_t, "ZONE_CHANGED", move_fields)

            elif action == "zones":
                with self.lock:
                    all_zone_names = set(self.zones.keys()) | {info["zone"] for info in self.clients.values()}
                    if not all_zone_names:
                        print("  (ยังไม่มี zone ใดๆ)")
                    for zname in sorted(all_zone_names):
                        state = self.zones.get(zname)
                        members = [nid for nid, info in self.clients.items() if info["zone"] == zname]
                        if state and state["current_track"]:
                            status = "PAUSED" if state["is_paused"] else "PLAYING"
                            print(f"  Zone '{zname}': {state['current_track']}  [{status}]  "
                                  f"volume={state['volume']}  clients={members or '(none)'}")
                        else:
                            print(f"  Zone '{zname}': (ไม่มีเพลงเล่นอยู่)  clients={members or '(none)'}")

            elif action == "list":
                with self.lock:
                    if not self.clients:
                        print("  (ไม่มี client เชื่อมต่ออยู่)")
                    for node_id, info in self.clients.items():
                        vol_tag = "MUTED" if info["muted"] else f"vol={info['client_volume']}"
                        print(f"  {node_id}: {info['name']}  zone={info['zone']}  {vol_tag}")

            elif action == "quit":
                print("[SERVER] Shutting down gracefully...")
                self.broadcast_all("SERVER_SHUTDOWN", {"Reason": "AdminQuit"})
                time.sleep(0.5)  # give clients a chance to read the message
                with self.lock:
                    targets = list(self.clients.items())
                for node_id, info in targets:
                    try:
                        info["conn"].shutdown(socket.SHUT_RDWR)
                    except Exception:
                        pass
                    try:
                        info["conn"].close()
                    except Exception:
                        pass
                # Closing the listening socket unblocks accept() in the
                # main thread, which then returns from start() normally.
                # No os._exit(0): every other thread here is a daemon
                # thread, so the process exits cleanly once main returns.
                try:
                    self.server_sock.close()
                except Exception:
                    pass
                return

            else:
                print("คำสั่งไม่รู้จัก: play <zone> <url/filename> | pause <zone> | resume <zone> | "
                      "volume <zone> <0-100> | clientvol <node_id> <0-100> | mute <node_id> | "
                      "unmute <node_id> | move <node_id> <zone> | zones | list | quit")


# ============================================================
#  CLIENT (Speaker Node)
# ============================================================

class SCPClient:
    def __init__(self, server_ip, port, node_name, token, zone=DEFAULT_ZONE,
                 use_tls=False, cafile=None, insecure=False):
        self.server_ip = server_ip
        self.port = port
        self.node_name = node_name
        self.token = token
        self.zone = zone
        self.use_tls = use_tls
        self.cafile = cafile
        self.insecure = insecure

        self.sock = None
        self.buffer = bytearray()
        self.send_lock = threading.Lock()
        self.node_id = None
        self.offset = 0
        self.synced = False
        self.running = True

        # request/response correlation for the shared reader thread
        self.pending_lock = threading.Lock()
        self.pending = {}  # req_id -> (threading.Event, dict box)

        self.pending_sync = None
        self.pending_sync_received_at = None

        self.pyaudio_instance = pyaudio.PyAudio()
        self.audio_lock = threading.Lock()
        self.playback_generation = 0
        self.ffmpeg_proc = None
        self.audio_state = "STOPPED"   # STOPPED / PLAYING / PAUSED

        # Final output volume = zone_volume * client_volume_mult, forced
        # to 0 if muted. zone_volume comes from the room-wide "volume"
        # admin command; client_volume_mult/muted are per-device and set
        # independently via "clientvol"/"mute"/"unmute".
        self.zone_volume = 1.0
        self.client_volume_mult = 1.0
        self.muted = False

        self.current_track_raw = None  # original track (for REFRESH_SOURCE)

    def effective_volume(self):
        if self.muted:
            return 0.0
        return max(0.0, min(1.0, self.zone_volume * self.client_volume_mult))

    # ---------------- lifecycle ----------------

    def start(self):
        try:
            self.connect()
        except Exception as e:
            print(f"[CLIENT:{self.node_name}] Initial connection failed: {e}")
            if not self.reconnect():
                return

        # Re-measure the clock offset periodically for the whole session
        # (not just once at connect) so long-running sessions don't
        # slowly desync as each machine's system clock drifts.
        threading.Thread(target=self.periodic_resync_loop, daemon=True).start()

        print("พิมพ์ 'quit' เพื่อออกจากโปรแกรม\n")
        while self.running:
            try:
                cmd = input()
            except EOFError:
                break
            if cmd.strip().lower() == "quit":
                self.running = False
                self.stop_playback()
                self.leave()
                break

        try:
            self.pyaudio_instance.terminate()
        except Exception:
            pass

    def connect(self):
        raw_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        raw_sock.settimeout(5)
        raw_sock.connect((self.server_ip, self.port))
        raw_sock.settimeout(None)

        if self.use_tls:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            if self.insecure:
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
            elif self.cafile:
                ctx.load_verify_locations(self.cafile)
            else:
                ctx.load_default_certs()
            self.sock = ctx.wrap_socket(raw_sock, server_hostname=self.server_ip)
        else:
            self.sock = raw_sock

        self.buffer = bytearray()
        print(f"[CLIENT:{self.node_name}] Connected to server {self.server_ip}:{self.port}")

        # Start the single reader thread FIRST -- it now owns all recv()
        # calls on this socket. Requests from any thread (join, sync,
        # refresh) go through self.request() and get their reply routed
        # back via the pending-response table.
        threading.Thread(target=self.listen_loop, daemon=True).start()

        self.join()
        self.sync_clock(rounds=5)
        print(f"[CLIENT:{self.node_name}] พร้อมรับคำสั่งจาก Server (offset = {self.offset} µs)")

        self.catch_up_if_needed()

    def reconnect(self):
        try:
            self.sock.close()
        except Exception:
            pass
        max_attempts = 5
        attempt = 0
        while self.running and attempt < max_attempts:
            attempt += 1
            wait = min(2 ** attempt, 10)
            print(f"[CLIENT:{self.node_name}] Reconnect attempt {attempt}/{max_attempts} in {wait}s...")
            time.sleep(wait)
            try:
                self.connect()
                print(f"[CLIENT:{self.node_name}] Reconnected successfully.")
                return True
            except Exception as e:
                print(f"[CLIENT:{self.node_name}] Reconnect failed: {e}")
        print(f"[CLIENT:{self.node_name}] Giving up after {max_attempts} attempts. Exiting.")
        self.running = False
        return False

    # ---------------- request/response plumbing ----------------

    def send(self, method, fields=None):
        send_message(self.sock, method, fields, send_lock=self.send_lock)
        print(f"[CLIENT:{self.node_name}] Sent    >>> {method}  {fields}")

    def request(self, method, fields=None, timeout=5.0):
        """Send a message and block until the reader thread routes back
        the matching response (correlated by Req-ID), or raise
        TimeoutError. Safe to call from any thread."""
        req_id = uuid.uuid4().hex
        fields = dict(fields or {})
        fields["Req-ID"] = req_id
        ev = threading.Event()
        box = {}
        with self.pending_lock:
            self.pending[req_id] = (ev, box)
        try:
            self.send(method, fields)
            if not ev.wait(timeout):
                raise TimeoutError(f"No response to {method} within {timeout}s")
            return box["method"], box["fields"]
        finally:
            with self.pending_lock:
                self.pending.pop(req_id, None)

    def join(self):
        method, fields = self.request(
            "JOIN", {"Node-Name": self.node_name, "Token": self.token, "Zone": self.zone}
        )
        if method == "401 Unauthorized":
            print(f"[CLIENT:{self.node_name}] !!! Server rejected token. Exiting.")
            self.running = False
            raise PermissionError("Bad token")
        self.node_id = fields.get("Node-ID")
        self.zone = fields.get("Zone", self.zone)
        print(f"[CLIENT:{self.node_name}] Joined zone '{self.zone}' as {self.node_id}")
        if fields.get("Track-Source"):
            self.pending_sync = fields
            self.pending_sync_received_at = now_micros()
            self.current_track_raw = fields.get("Track-Source")
        else:
            self.pending_sync = None

    def catch_up_if_needed(self):
        if not self.pending_sync:
            return
        fields = self.pending_sync
        position_ms = int(fields.get("Position-Ms", 0))
        is_paused = fields.get("Is-Paused") == "true"

        if is_paused:
            print(f"[CLIENT:{self.node_name}] >>> Catching up (paused) at {position_ms / 1000:.1f}s <<<")
            self.begin_playback(fields, start_position_sec=position_ms / 1000.0, start_paused=True)
            self.pending_sync = None
            return

        lead_time_us = 3_000_000
        target_local_time = self.pending_sync_received_at + lead_time_us
        target_position_ms = position_ms + (lead_time_us / 1000)

        wait_s = max(0, (target_local_time - now_micros()) / 1_000_000)
        print(f"[CLIENT:{self.node_name}] >>> Catching up: will start at "
              f"{target_position_ms / 1000:.1f}s in {wait_s:.1f}s (synchronized start) <<<")

        self.begin_playback(fields, start_position_sec=target_position_ms / 1000.0, start_paused=True)
        threading.Thread(
            target=self._release_scheduled_start,
            args=(target_local_time, self.playback_generation),
            daemon=True,
        ).start()

        self.pending_sync = None

    def _release_scheduled_start(self, target_local_time, my_generation):
        wait_seconds = (target_local_time - now_micros()) / 1_000_000
        if wait_seconds > 0:
            time.sleep(wait_seconds)
        with self.audio_lock:
            if my_generation != self.playback_generation:
                return
            self.audio_state = "PLAYING"
        print(f"[CLIENT:{self.node_name}] >>> PLAYING NOW at {time.strftime('%H:%M:%S')} <<<")

    def sync_clock(self, rounds=5):
        offsets = []
        for _ in range(rounds):
            t1 = now_micros()
            try:
                method, fields = self.request("SYNC_REQUEST", {"T1": t1})
            except TimeoutError:
                continue
            t4 = now_micros()
            if method == "SYNC_RESPONSE":
                t1r = int(fields["T1"])
                t2 = int(fields["T2"])
                t3 = int(fields["T3"])
                offset = ((t2 - t1r) + (t3 - t4)) // 2
                offsets.append(offset)
            time.sleep(0.2)
        if offsets:
            self.offset = sum(offsets) // len(offsets)
            self.synced = True

    def periodic_resync_loop(self):
        """Runs for the whole client session. Re-measures self.offset
        every CLOCK_RESYNC_INTERVAL_S seconds so PAUSE/RESUME/PLAY
        scheduling stays accurate even hours into a session, instead of
        relying on a single measurement taken at connect time."""
        while self.running:
            time.sleep(CLOCK_RESYNC_INTERVAL_S)
            if not self.running:
                break
            try:
                self.sync_clock(rounds=3)
            except Exception as e:
                print(f"[CLIENT:{self.node_name}] Periodic resync failed: {e}")

    def refresh_source(self):
        """Ask the server to re-resolve the current track (used when a
        YouTube direct-media URL has expired mid-playback) and restart
        ffmpeg at the correct live position."""
        if not self.current_track_raw:
            return
        try:
            method, fields = self.request(
                "REFRESH_SOURCE", {"Track": self.current_track_raw}, timeout=8.0
            )
        except TimeoutError:
            print(f"[CLIENT:{self.node_name}] Refresh timed out.")
            return
        if method != "REFRESH_RESPONSE":
            print(f"[CLIENT:{self.node_name}] Refresh failed/stale ({method}); giving up on this track.")
            return

        position_ms = int(fields.get("Position-Ms", 0))
        is_paused = fields.get("Is-Paused") == "true"
        print(f"[CLIENT:{self.node_name}] >>> Refreshed source, resuming at {position_ms/1000:.1f}s <<<")
        self.begin_playback(fields, start_position_sec=position_ms / 1000.0, start_paused=is_paused)

    # ---------------- background reader / dispatch ----------------

    def listen_loop(self):
        """The ONLY thread that ever calls recv() on self.sock. Routes
        responses to whoever is waiting (via self.pending) and dispatches
        unsolicited push messages (PLAY/PAUSE/RESUME/...) to handlers."""
        while self.running:
            method, fields, self.buffer = recv_message(self.sock, self.buffer)

            if method is None:
                if not self.running:
                    break
                print(f"[CLIENT:{self.node_name}] Server disconnected — attempting to reconnect...")
                self.synced = False
                if not self.reconnect():
                    break
                continue

            req_id = fields.get("Req-ID")
            print(f"[CLIENT:{self.node_name}] Received <<< {method}  {fields}")

            if req_id:
                with self.pending_lock:
                    waiter = self.pending.get(req_id)
                if waiter:
                    ev, box = waiter
                    box["method"] = method
                    box["fields"] = fields
                    ev.set()
                    continue  # this was a response, not a push message

            if method == "PLAY":
                if not self.synced:
                    self.send("423 ClockUnsynced")
                else:
                    self.current_track_raw = fields.get("Track-Source")
                    threading.Thread(target=self.schedule_play, args=(fields,), daemon=True).start()

            elif method == "PAUSE":
                threading.Thread(target=self.schedule_pause, args=(fields,), daemon=True).start()

            elif method == "RESUME":
                threading.Thread(target=self.schedule_resume, args=(fields,), daemon=True).start()

            elif method == "SET_VOLUME":
                level = fields.get("Level", "100")
                with self.audio_lock:
                    self.zone_volume = max(0, min(100, int(level))) / 100.0
                print(f"[CLIENT:{self.node_name}] >>> Zone volume set to {level} <<<")

            elif method == "SET_CLIENT_VOLUME":
                level = fields.get("Level", "100")
                with self.audio_lock:
                    self.client_volume_mult = max(0, min(100, int(level))) / 100.0
                print(f"[CLIENT:{self.node_name}] >>> Device volume set to {level} <<<")

            elif method == "SET_MUTE":
                muted = fields.get("Muted") == "true"
                with self.audio_lock:
                    self.muted = muted
                print(f"[CLIENT:{self.node_name}] >>> {'Muted' if muted else 'Unmuted'} <<<")

            elif method == "ZONE_TRACK_ENDED":
                # Server-wide confirmation that this zone's track is over
                # (one member reported it via TRACK_ENDED). Everyone else
                # in the zone converges to STOPPED too, even if their own
                # local EOF detection hasn't fired yet for some reason.
                print(f"[CLIENT:{self.node_name}] >>> Zone '{self.zone}' track ended <<<")
                self.stop_playback()
                self.current_track_raw = None

            elif method == "ZONE_CHANGED":
                new_zone = fields.get("Zone", self.zone)
                print(f"[CLIENT:{self.node_name}] >>> Moved to zone '{new_zone}' <<<")
                self.zone = new_zone
                self.current_track_raw = fields.get("Track-Source")
                if fields.get("Track-Source"):
                    # Same catch-up flow as a fresh JOIN: figure out where
                    # the new zone's track is and start there, synchronized.
                    self.pending_sync = fields
                    self.pending_sync_received_at = now_micros()
                    threading.Thread(target=self.catch_up_if_needed, daemon=True).start()
                else:
                    # New zone is idle -- stop whatever was playing before.
                    self.stop_playback()

            elif method == "SERVER_SHUTDOWN":
                print(f"[CLIENT:{self.node_name}] !!! Server is shutting down ({fields.get('Reason')}). "
                      f"Stopping playback.")
                self.stop_playback()
                self.running = False
                try:
                    self.sock.close()
                except Exception:
                    pass
                break

    def schedule_play(self, fields):
        play_at = int(fields.get("Play-At"))
        local_play_time = play_at + self.offset
        print(f"[CLIENT:{self.node_name}] Preparing playback (pre-buffering before scheduled start)...")
        self.begin_playback(fields, start_position_sec=0.0, start_paused=True)
        threading.Thread(
            target=self._release_scheduled_start,
            args=(local_play_time, self.playback_generation),
            daemon=True,
        ).start()

    def schedule_pause(self, fields):
        pause_at = int(fields.get("Pause-At"))
        local_pause_time = pause_at + self.offset
        wait_seconds = (local_pause_time - now_micros()) / 1_000_000
        if wait_seconds > 0:
            time.sleep(wait_seconds)
        with self.audio_lock:
            self.audio_state = "PAUSED"
        print(f"[CLIENT:{self.node_name}] >>> PAUSED at {time.strftime('%H:%M:%S')} <<<")

    def schedule_resume(self, fields):
        resume_at = int(fields.get("Resume-At"))
        local_resume_time = resume_at + self.offset
        wait_seconds = (local_resume_time - now_micros()) / 1_000_000
        if wait_seconds > 0:
            time.sleep(wait_seconds)
        with self.audio_lock:
            self.audio_state = "PLAYING"
        print(f"[CLIENT:{self.node_name}] >>> RESUMED at {time.strftime('%H:%M:%S')} <<<")
        # ffmpeg was never killed on pause, just stopped being read from --
        # OS-level pipe backpressure paused its own decoding meanwhile.

    # ---------------- audio pipeline ----------------

    def stop_playback(self):
        with self.audio_lock:
            self.audio_state = "STOPPED"
            self.playback_generation += 1
            proc = self.ffmpeg_proc
            self.ffmpeg_proc = None
        if proc:
            try:
                proc.kill()
            except Exception:
                pass

    def begin_playback(self, fields, start_position_sec, start_paused):
        self.stop_playback()
        with self.audio_lock:
            my_generation = self.playback_generation
            self.audio_state = "PAUSED" if start_paused else "PLAYING"
        threading.Thread(
            target=self.pcm_stream_worker,
            args=(fields, start_position_sec, my_generation),
            daemon=True,
        ).start()

    def pcm_stream_worker(self, fields, start_position_sec, my_generation):
        source = fields.get("Track-Source")
        user_agent = fields.get("User-Agent")
        is_youtube_source = bool(user_agent)  # server only sets this for YouTube
        duration_sec = fields.get("Duration-Sec")  # known track length, if any (None if unknown)

        cmd = ["ffmpeg", "-loglevel", "quiet"]
        cmd += [
            "-reconnect", "1",
            "-reconnect_streamed", "1",
            "-reconnect_delay_max", "5",
        ]

        # Two-stage seek for sample-accurate positioning.
        if start_position_sec > 0:
            margin = min(5.0, start_position_sec)
            coarse_position = start_position_sec - margin
            if coarse_position > 0:
                cmd += ["-ss", f"{coarse_position:.3f}"]
        if user_agent:
            cmd += ["-user_agent", user_agent]
        cmd += ["-i", source]
        if start_position_sec > 0:
            cmd += ["-ss", f"{margin:.3f}"]  # output-side: accurate trim
        cmd += ["-f", "s16le", "-ar", str(PCM_RATE), "-ac", str(PCM_CHANNELS), "-"]

        print(f"[CLIENT:{self.node_name}] Starting ffmpeg stream (seek={start_position_sec:.2f}s)...")
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
        except FileNotFoundError:
            print(f"[CLIENT:{self.node_name}] !!! ไม่พบ ffmpeg -- ต้องติดตั้งและเพิ่มใน PATH ก่อน")
            return
        except Exception as e:
            print(f"[CLIENT:{self.node_name}] !!! เปิด ffmpeg ไม่สำเร็จ: {e}")
            return

        with self.audio_lock:
            if my_generation != self.playback_generation:
                proc.kill()
                return
            self.ffmpeg_proc = proc

        try:
            stream = self.pyaudio_instance.open(
                format=pyaudio.paInt16, channels=PCM_CHANNELS, rate=PCM_RATE, output=True,
            )
        except Exception as e:
            print(f"[CLIENT:{self.node_name}] !!! เปิด audio output ไม่สำเร็จ: {e}")
            proc.kill()
            return

        chunk_bytes = CHUNK_FRAMES * PCM_CHANNELS * PCM_SAMPLE_WIDTH
        ended_unexpectedly = False

        # --- ongoing drift correction state ---
        # We track "where playback should be" (a straight line from a
        # local wall-clock reference point) against "where playback
        # actually is" (frames genuinely written so far). The two slowly
        # diverge because each machine's sound card clock runs at a
        # very slightly different rate than its system clock -- that's
        # the whole reason multi-room audio drifts apart over long
        # sessions even when everyone started perfectly in sync.
        total_frames_written = 0
        drift_ref_wallclock = None    # local time.time()-style µs when this PLAYING run began
        drift_ref_position_sec = None # track position at that reference point
        was_paused = True             # begin_playback always starts us PAUSED

        try:
            while self.running:
                with self.audio_lock:
                    if my_generation != self.playback_generation:
                        break
                    state = self.audio_state
                    vol = self.effective_volume()

                if state == "PAUSED":
                    # Tight poll so the moment audio_state flips to PLAYING
                    # (either the scheduled release or a RESUME) we resume
                    # writing PCM with minimal extra jitter on top of the
                    # seek accuracy fix above.
                    was_paused = True
                    time.sleep(0.001)
                    continue

                if was_paused:
                    # Just started/resumed -- reset the drift reference so
                    # we measure drift relative to *this* run, not across
                    # a pause (which has no drift of its own).
                    drift_ref_wallclock = now_micros()
                    drift_ref_position_sec = start_position_sec + (total_frames_written / PCM_RATE)
                    was_paused = False

                chunk = proc.stdout.read(chunk_bytes)
                if not chunk:
                    try:
                        returncode = proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        returncode = None

                    with self.audio_lock:
                        still_current = (my_generation == self.playback_generation)

                    actual_position_sec = start_position_sec + (total_frames_written / PCM_RATE)
                    near_known_end = (
                        duration_sec is not None and actual_position_sec >= duration_sec - 1.0
                    )

                    if returncode == 0 or near_known_end:
                        if still_current and self.running:
                            print(f"[CLIENT:{self.node_name}] Track finished "
                                  f"(returncode={returncode}, position={actual_position_sec:.1f}s"
                                  + (f"/{duration_sec:.0f}s)." if duration_sec is not None else ")."))
                            try:
                                self.send("TRACK_ENDED", {
                                    "Zone": self.zone,
                                    "Track": self.current_track_raw,
                                })
                            except Exception as e:
                                print(f"[CLIENT:{self.node_name}] Failed to report track end: {e}")
                    elif is_youtube_source and still_current and self.running:
                        ended_unexpectedly = True
                    break

                # --- evaluate & apply drift correction ---
                expected_position_sec = drift_ref_position_sec + (
                    (now_micros() - drift_ref_wallclock) / 1_000_000
                )
                actual_position_sec = start_position_sec + (total_frames_written / PCM_RATE)
                drift_ms = (expected_position_sec - actual_position_sec) * 1000.0

                if duration_sec is not None and expected_position_sec >= duration_sec + 2.0:
                    # We're well past the track's known length but ffmpeg
                    # hasn't given us an empty read yet (e.g. stuck
                    # retrying a dead connection). Don't wait for it --
                    # wrap up now so the zone doesn't stay stuck PLAYING.
                    print(f"[CLIENT:{self.node_name}] Past known duration "
                          f"({duration_sec:.0f}s) -- wrapping up track.")
                    with self.audio_lock:
                        still_current = (my_generation == self.playback_generation)
                    if still_current and self.running:
                        try:
                            self.send("TRACK_ENDED", {
                                "Zone": self.zone,
                                "Track": self.current_track_raw,
                            })
                        except Exception as e:
                            print(f"[CLIENT:{self.node_name}] Failed to report track end: {e}")
                    break

                if abs(drift_ms) > DRIFT_HARD_MS:
                    # Too far off for a gentle nudge to catch up in a
                    # reasonable time (e.g. the app was frozen/swapped out
                    # for a moment). Cut our losses: restart decoding at
                    # the currently-expected position, same trick used for
                    # late-join catch-up, just without the pre-buffer hold
                    # since we're already mid-song.
                    print(f"[CLIENT:{self.node_name}] !!! Drift {drift_ms:+.0f}ms exceeds "
                          f"{DRIFT_HARD_MS:.0f}ms -- reseeking <<<")
                    self.begin_playback(
                        fields,
                        start_position_sec=max(0.0, expected_position_sec),
                        start_paused=False,
                    )
                    break  # this worker's generation has been superseded

                elif drift_ms > DRIFT_SOFT_MS and len(chunk) >= FRAME_BYTES:
                    # We're behind schedule -> drop one frame to nudge
                    # forward. Losing a single 16-bit stereo frame out of
                    # a 1024-frame chunk is inaudible.
                    chunk = chunk[:-FRAME_BYTES]
                elif drift_ms < -DRIFT_SOFT_MS:
                    # We're ahead of schedule -> duplicate one frame to
                    # hold back slightly.
                    if len(chunk) >= FRAME_BYTES:
                        chunk = chunk + chunk[-FRAME_BYTES:]

                total_frames_written += len(chunk) // FRAME_BYTES
                chunk = scale_volume(chunk, vol)
                stream.write(chunk)
        finally:
            stream.stop_stream()
            stream.close()
            try:
                proc.kill()
            except Exception:
                pass
            print(f"[CLIENT:{self.node_name}] Playback stream ended.")

        if ended_unexpectedly:
            print(f"[CLIENT:{self.node_name}] Stream source likely expired -- requesting refresh...")
            threading.Thread(target=self.refresh_source, daemon=True).start()

    def leave(self):
        try:
            self.send("LEAVE", {"Node-ID": self.node_id})
        except Exception:
            pass
        time.sleep(0.3)
        try:
            self.sock.close()
        except Exception:
            pass


# ============================================================
#  MAIN
# ============================================================

def build_arg_parser():
    parser = argparse.ArgumentParser(description="SyncCast Protocol (SCP)")
    sub = parser.add_subparsers(dest="role", required=True)

    server_p = sub.add_parser("server", help="Run as the host/controller")
    server_p.add_argument("port", nargs="?", type=int, default=DEFAULT_PORT)
    server_p.add_argument("--token", default=None,
                           help="Shared secret clients must present. Auto-generated if omitted.")
    server_p.add_argument("--cert", default=None, help="TLS certificate (PEM). Enables TLS with --key.")
    server_p.add_argument("--key", default=None, help="TLS private key (PEM). Enables TLS with --cert.")
    server_p.add_argument("--serve-dir", default="./scp_shared",
                           help="Directory local audio files are served from.")
    server_p.add_argument("--advertise-ip", default=None,
                           help="IP clients should use to reach this server's file HTTP endpoint. Auto-detected if omitted.")
    server_p.add_argument("--http-port", type=int, default=None,
                           help="Port for the local-file HTTP server (default: control port + 1).")

    client_p = sub.add_parser("client", help="Run as a speaker node")
    client_p.add_argument("server_ip")
    client_p.add_argument("node_name")
    client_p.add_argument("port", nargs="?", type=int, default=DEFAULT_PORT)
    client_p.add_argument("--token", required=True, help="Shared secret matching the server's --token.")
    client_p.add_argument("--zone", default=DEFAULT_ZONE,
                           help=f"Room/zone name to join (default: '{DEFAULT_ZONE}'). "
                                f"Clients in the same zone play the same track in sync; "
                                f"different zones are fully independent.")
    client_p.add_argument("--tls", action="store_true", help="Use TLS to connect to the server.")
    client_p.add_argument("--cafile", default=None, help="CA bundle to verify the server's TLS cert.")
    client_p.add_argument("--insecure", action="store_true",
                           help="With --tls: skip certificate verification (self-signed/testing only).")

    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.role == "server":
        token = args.token or secrets.token_urlsafe(16)
        if not args.token:
            print(f"[SERVER] No --token given, generated one for this session:")
            print(f"[SERVER]   {token}")
            print(f"[SERVER] Share this with clients: --token {token}\n")
        SCPServer(
            port=args.port,
            token=token,
            cert=args.cert,
            key=args.key,
            serve_dir=args.serve_dir,
            advertise_ip=args.advertise_ip,
            http_port=args.http_port,
        ).start()

    elif args.role == "client":
        if args.insecure and not args.tls:
            parser.error("--insecure only makes sense together with --tls")
        SCPClient(
            server_ip=args.server_ip,
            port=args.port,
            node_name=args.node_name,
            token=args.token,
            zone=args.zone,
            use_tls=args.tls,
            cafile=args.cafile,
            insecure=args.insecure,
        ).start()


if __name__ == "__main__":
    main()