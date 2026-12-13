import io
import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Optional, Tuple

import numpy as np
from PIL import Image


CAMERA_CHUNK_HEADER_SIZE = 8
CAMERA_SIZE_PREFIX_SIZE = 4


@dataclass
class CameraFrame:
    port: int
    sender: Tuple[str, int]
    packet_id: Optional[int]
    total_chunks: int
    image_size: int
    jpeg_bytes: bytes
    image_rgb: np.ndarray
    received_at: float


class _ChunkState:
    def __init__(self):
        self.current_packet_id: Optional[int] = None
        self.expected_total_chunks: int = 0
        self.packet_buffer: Dict[int, bytes] = {}
        self.packet_start_time: Optional[float] = None

    def reset(self) -> None:
        self.current_packet_id = None
        self.expected_total_chunks = 0
        self.packet_buffer.clear()
        self.packet_start_time = None


def is_valid_chunk_header(data: bytes) -> bool:
    if len(data) < CAMERA_CHUNK_HEADER_SIZE:
        return False
    try:
        packet_id, chunk_idx, total_chunks = struct.unpack_from("<IHH", data, 0)
    except struct.error:
        return False
    if packet_id == 0:
        return False
    if total_chunks == 0:
        return False
    if chunk_idx >= total_chunks:
        return False
    if total_chunks > 10000:
        return False
    return True


def decode_headerless_camera_payload(data: bytes) -> Tuple[int, bytes]:
    if len(data) < CAMERA_SIZE_PREFIX_SIZE:
        raise ValueError("payload too small for image size prefix")
    image_size = struct.unpack_from("<I", data, 0)[0]
    if image_size == 0:
        raise ValueError("image size is zero")
    payload_end = CAMERA_SIZE_PREFIX_SIZE + image_size
    if len(data) < payload_end:
        raise ValueError(
            f"truncated image payload: need {payload_end}, got {len(data)}"
        )
    return image_size, data[CAMERA_SIZE_PREFIX_SIZE:payload_end]


def decode_jpeg_rgb(jpeg_bytes: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
    return np.asarray(image)


class MultiCameraUdpReceiver:
    def __init__(
        self,
        bind_ip: str = "0.0.0.0",
        ports: Iterable[int] = (9092, 9093, 9094, 9095, 9096),
        packet_assembly_timeout: float = 5.0,
        recv_buffer_size: int = 8 * 1024 * 1024,
        on_frame: Optional[Callable[[CameraFrame], None]] = None,
    ):
        self.bind_ip = bind_ip
        self.ports = tuple(int(port) for port in ports)
        self.packet_assembly_timeout = float(packet_assembly_timeout)
        self.recv_buffer_size = int(recv_buffer_size)
        self.on_frame = on_frame

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._threads = []
        self._sockets: Dict[int, socket.socket] = {}
        self._chunk_states: Dict[Tuple[int, Tuple[str, int]], _ChunkState] = {}
        self._latest_frames: Dict[int, CameraFrame] = {}
        self._frame_counts: Dict[int, int] = {port: 0 for port in self.ports}
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        for port in self.ports:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self.recv_buffer_size)
            except OSError:
                pass
            sock.bind((self.bind_ip, port))
            sock.settimeout(0.5)
            self._sockets[port] = sock
            thread = threading.Thread(
                target=self._run_port, args=(port, sock), daemon=True
            )
            thread.start()
            self._threads.append(thread)

    def close(self) -> None:
        self._stop_event.set()
        for sock in self._sockets.values():
            try:
                sock.close()
            except OSError:
                pass
        for thread in self._threads:
            thread.join(timeout=1.0)

    def get_latest_frame(self, port: int) -> Optional[CameraFrame]:
        with self._lock:
            return self._latest_frames.get(int(port))

    def get_frame_count(self, port: int) -> int:
        with self._lock:
            return self._frame_counts.get(int(port), 0)

    def snapshot_latest(self) -> Dict[int, CameraFrame]:
        with self._lock:
            return dict(self._latest_frames)

    def wait_for_first_frames(
        self, timeout: float, required_ports: Optional[Iterable[int]] = None
    ) -> Dict[int, CameraFrame]:
        deadline = time.time() + float(timeout)
        ports = tuple(int(port) for port in (required_ports or self.ports))
        while time.time() < deadline:
            with self._lock:
                if all(port in self._latest_frames for port in ports):
                    return {port: self._latest_frames[port] for port in ports}
            time.sleep(0.05)
        with self._lock:
            return {
                port: self._latest_frames[port]
                for port in ports
                if port in self._latest_frames
            }

    def wait_for_next_frames(
        self,
        timeout: float,
        required_ports: Optional[Iterable[int]] = None,
        baseline_counts: Optional[Dict[int, int]] = None,
    ) -> Dict[int, CameraFrame]:
        """Wait until each required port has produced at least one newer frame."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        ports = tuple(int(port) for port in (required_ports or self.ports))
        baseline = {
            int(port): int(count)
            for port, count in (baseline_counts or {}).items()
        }
        while True:
            with self._lock:
                ready = {}
                for port in ports:
                    if self._frame_counts.get(port, 0) <= baseline.get(port, 0):
                        break
                    frame = self._latest_frames.get(port)
                    if frame is None:
                        break
                    ready[port] = frame
                else:
                    return ready
            if time.monotonic() >= deadline:
                break
            time.sleep(0.002)
        with self._lock:
            return {
                port: self._latest_frames[port]
                for port in ports
                if self._frame_counts.get(port, 0) > baseline.get(port, 0)
                and port in self._latest_frames
            }

    def _run_port(self, port: int, sock: socket.socket) -> None:
        while not self._stop_event.is_set():
            try:
                data, sender = sock.recvfrom(self.recv_buffer_size)
            except socket.timeout:
                self._expire_stale_packets(port)
                continue
            except OSError:
                break
            try:
                frame = self._handle_datagram(port, data, sender)
            except Exception:
                continue
            if frame is None:
                continue
            with self._lock:
                self._latest_frames[port] = frame
                self._frame_counts[port] = self._frame_counts.get(port, 0) + 1
            if self.on_frame is not None:
                try:
                    self.on_frame(frame)
                except Exception:
                    pass

    def _expire_stale_packets(self, port: int) -> None:
        now = time.time()
        stale_keys = []
        with self._lock:
            for key, state in self._chunk_states.items():
                key_port, _sender = key
                if key_port != port:
                    continue
                if (
                    state.packet_start_time is not None
                    and now - state.packet_start_time > self.packet_assembly_timeout
                ):
                    stale_keys.append(key)
            for key in stale_keys:
                self._chunk_states[key].reset()

    def _handle_datagram(
        self, port: int, data: bytes, sender: Tuple[str, int]
    ) -> Optional[CameraFrame]:
        if is_valid_chunk_header(data):
            return self._handle_chunked_datagram(port, data, sender)
        return self._build_frame(
            port=port,
            sender=sender,
            packet_id=None,
            total_chunks=1,
            full_payload=data,
        )

    def _handle_chunked_datagram(
        self, port: int, data: bytes, sender: Tuple[str, int]
    ) -> Optional[CameraFrame]:
        packet_id, chunk_idx, total_chunks = struct.unpack_from("<IHH", data, 0)
        payload = data[CAMERA_CHUNK_HEADER_SIZE:]
        key = (port, sender)

        with self._lock:
            state = self._chunk_states.get(key)
            if state is None:
                state = _ChunkState()
                self._chunk_states[key] = state

            if state.current_packet_id != packet_id:
                state.reset()
                state.current_packet_id = packet_id
                state.expected_total_chunks = total_chunks
                state.packet_start_time = time.time()

            state.packet_buffer[chunk_idx] = payload

            if len(state.packet_buffer) != state.expected_total_chunks:
                return None

            try:
                chunks = [
                    state.packet_buffer[idx]
                    for idx in range(state.expected_total_chunks)
                ]
            except KeyError:
                state.reset()
                return None

            full_payload = b"".join(chunks)
            state.reset()

        return self._build_frame(
            port=port,
            sender=sender,
            packet_id=packet_id,
            total_chunks=total_chunks,
            full_payload=full_payload,
        )

    def _build_frame(
        self,
        port: int,
        sender: Tuple[str, int],
        packet_id: Optional[int],
        total_chunks: int,
        full_payload: bytes,
    ) -> CameraFrame:
        image_size, jpeg_bytes = decode_headerless_camera_payload(full_payload)
        image_rgb = decode_jpeg_rgb(jpeg_bytes)
        return CameraFrame(
            port=port,
            sender=sender,
            packet_id=packet_id,
            total_chunks=total_chunks,
            image_size=image_size,
            jpeg_bytes=jpeg_bytes,
            image_rgb=image_rgb,
            received_at=time.time(),
        )
