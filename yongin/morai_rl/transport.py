"""UDP/TCP transport layer for MORAI simulator communication.

Handles:
- VehicleInfoReceiver: UDP 9090, 108B packets (position, rotation, velocity)
- CollisionEventReceiver: UDP 9094, collision events for one or more entities
- ManualControlSender: UDP 9095, 24B packets (throttle, brake, steering)
- TransformControlSender: UDP 9096, 28B packets (teleport)
- CmdClient: TCP 7200, text commands (start, stop, reset, status)
"""

import socket
import struct
import time
import threading

# Vehicle Info: INT64 seconds + INT32 nanos + 24s id + 18 floats = 108B
VINFO_FMT = '<qi24s18f'
VINFO_SIZE = struct.calcsize(VINFO_FMT)  # 108

# TransformControl: 7 floats = 28B
TRANSFORM_FMT = '<7f'

# ManualControl: 3 doubles = 24B
MANUAL_FMT = '<ddd'
COLLISION_BASE_FMT = '<24sI'
COLLISION_BASE_SIZE = struct.calcsize(COLLISION_BASE_FMT)  # 28
COLLISION_REPEAT_FMT = '<24sIqi18f'
COLLISION_REPEAT_SIZE = struct.calcsize(COLLISION_REPEAT_FMT)  # 112


def _decode_cstr24(raw):
    return raw.split(b'\x00', 1)[0].decode('utf-8', errors='ignore')


class VehicleInfoReceiver:
    """Receives Vehicle Info UDP packets from MORAI on port 9090.

    Non-blocking mode for training loop integration.
    Supports multi-vehicle packets (108B x N).
    """

    def __init__(self, port=9090):
        self._port = port
        self._sock = None

    def open(self):
        """Bind UDP socket."""
        if self._sock is not None:
            return
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.setblocking(False)
        self._sock.bind(('0.0.0.0', self._port))

    def close(self):
        if self._sock:
            self._sock.close()
            self._sock = None

    def _parse_packet(self, data):
        """Parse all vehicles from one UDP packet. Returns list of dicts.

        Multi-car packet layout (192 bytes per car):
          [Car_1 base 108B][Car_1 wc 4B] [Car_2 base 108B][Car_2 wc 4B] ...
          [Car_1 wheels 80B] [Car_2 wheels 80B] ...

        Each car record = 112B (base) + 80B (wheels) = 192B total.
        """
        WHEEL_FIELDS = 5  # x, y, z, slip_angle, slip_ratio
        RECORD_SIZE = VINFO_SIZE + 4  # 108 + 4 = 112 (base + wheel_count)
        WHEEL_DATA_PER_CAR = 4 * WHEEL_FIELDS * 4  # 4 wheels × 5 floats × 4 bytes = 80
        PER_CAR_TOTAL = RECORD_SIZE + WHEEL_DATA_PER_CAR  # 192

        if len(data) < VINFO_SIZE:
            return []

        # Determine number of cars from packet size
        n_cars = len(data) // PER_CAR_TOTAL
        if n_cars < 1:
            n_cars = 1  # fallback: single car without wheel data

        vehicles = []
        for i in range(n_cars):
            base_off = i * RECORD_SIZE
            if base_off + VINFO_SIZE > len(data):
                break

            fields = struct.unpack_from(VINFO_FMT, data, base_off)
            vid_raw = fields[2].rstrip(b'\x00').decode('utf-8', errors='replace')
            # MORAI may report the same id for all cars; use position index
            vid = f'Car_{i + 1}' if n_cars > 1 else vid_raw
            veh = {
                'id': vid,
                'seconds': fields[0],
                'nanos': fields[1],
                'x': fields[3],
                'y': fields[4],
                'z': fields[5],
                'rot_x': fields[6],
                'rot_y': fields[7],
                'rot_z': fields[8],
                # MORAI v1.79 sends velocity in m/s (verified empirically:
                # position-delta over known sim time ≈ reported vx). The MORAI
                # DriveExample's `/3.6` in udp_manager.py:78 appears to target
                # an older sim version or be a bug in the example.
                'vx': fields[9],
                'vy': fields[10],
                'vz': fields[11],
                'accel_x': fields[12],
                'accel_y': fields[13],
                'accel_z': fields[14],
                'ang_vx': fields[15],
                'ang_vy': fields[16],
                'ang_vz': fields[17],
                'throttle': fields[18],
                'brake': fields[19],
                'steer_angle': fields[20],
            }

            # Wheel data is after all car records
            wheel_off = n_cars * RECORD_SIZE + i * WHEEL_DATA_PER_CAR
            wc_off = base_off + VINFO_SIZE
            if wc_off + 4 <= len(data):
                wc = struct.unpack_from('<i', data, wc_off)[0]
                if (0 < wc <= 4 and
                        wheel_off + wc * WHEEL_FIELDS * 4 <= len(data)):
                    labels = ['fl', 'fr', 'rl', 'rr']
                    wo = wheel_off
                    for w in range(wc):
                        wv = struct.unpack_from(f'<{WHEEL_FIELDS}f', data, wo)
                        wo += WHEEL_FIELDS * 4
                        veh[f'slip_angle_{labels[w]}'] = wv[3]
                        veh[f'slip_ratio_{labels[w]}'] = wv[4]

            vehicles.append(veh)
        return vehicles

    def recv(self, timeout=1.0):
        """Receive vehicle info packets. Returns list of vehicle dicts.

        Handles both formats: multi-vehicle in one packet, or one per packet.
        """
        if self._sock is None:
            self.open()

        if timeout and timeout > 0:
            deadline = time.monotonic() + timeout
            while True:
                try:
                    data, _ = self._sock.recvfrom(65536)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        return []
                    time.sleep(0.001)
                except OSError:
                    return []
        else:
            try:
                data, _ = self._sock.recvfrom(65536)
            except (BlockingIOError, OSError):
                return []

        vehicles = []
        seen_ids = set()
        # Parse the first packet that satisfied the timeout path.
        for veh in self._parse_packet(data):
            if veh['id'] not in seen_ids:
                vehicles.append(veh)
                seen_ids.add(veh['id'])
        # Read remaining queued packets without any select()-based readiness check.
        for _ in range(19):
            try:
                data, _ = self._sock.recvfrom(65536)
            except (BlockingIOError, OSError):
                break
            for veh in self._parse_packet(data):
                if veh['id'] not in seen_ids:
                    vehicles.append(veh)
                    seen_ids.add(veh['id'])

        return vehicles

    def recv_single(self, timeout=1.0, entity_id='Car_1'):
        """Receive and return vehicle dict for entity_id, or None.

        Filters multi-vehicle packets to find the specific car we control.
        Falls back to first vehicle if entity_id not found (single-car mode).
        """
        vehicles = self.recv(timeout)
        if not vehicles:
            return None
        if entity_id:
            for v in vehicles:
                if v['id'] == entity_id:
                    return v
        return vehicles[0]

    def drain(self):
        """Read and discard all pending packets to get fresh data."""
        if self._sock is None:
            return
        while True:
            try:
                self._sock.recvfrom(65536)
            except (BlockingIOError, OSError):
                break


class CollisionEventReceiver:
    """Receives Collision Event Data UDP packets from MORAI."""

    def __init__(self, port=9094):
        self._port = port
        self._sock = None

    def open(self):
        if self._sock is not None:
            return
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.setblocking(False)
        self._sock.bind(('0.0.0.0', self._port))

    def close(self):
        if self._sock:
            self._sock.close()
            self._sock = None

    def _parse_packet(self, data):
        if len(data) < COLLISION_BASE_SIZE:
            return None

        entity_raw, count = struct.unpack_from(COLLISION_BASE_FMT, data, 0)
        entity_id = _decode_cstr24(entity_raw)
        expected = COLLISION_BASE_SIZE + count * COLLISION_REPEAT_SIZE
        if len(data) < expected:
            return None

        items = []
        offset = COLLISION_BASE_SIZE
        for _ in range(count):
            tup = struct.unpack_from(COLLISION_REPEAT_FMT, data, offset)
            offset += COLLISION_REPEAT_SIZE
            floats = tup[4:]
            items.append({
                'collision_object_id': _decode_cstr24(tup[0]),
                'object_type': int(tup[1]),
                'location': {
                    'x': float(floats[0]),
                    'y': float(floats[1]),
                    'z': float(floats[2]),
                },
                'velocity': {
                    'x': float(floats[9]),
                    'y': float(floats[10]),
                    'z': float(floats[11]),
                },
            })
        return {'entity_id': entity_id, 'count': int(count), 'items': items}

    def recv(self, timeout=0.0):
        if self._sock is None:
            self.open()
        if timeout and timeout > 0.0:
            self._sock.settimeout(timeout)
        else:
            self._sock.settimeout(0.0)

        events = []
        for _ in range(32):
            try:
                data, _ = self._sock.recvfrom(65535)
            except (BlockingIOError, TimeoutError, socket.timeout, OSError):
                break
            parsed = self._parse_packet(data)
            if parsed and parsed.get('count', 0) > 0:
                events.append(parsed)
        self._sock.settimeout(0.0)
        return events

    def drain(self):
        if self._sock is None:
            return
        while True:
            try:
                self._sock.recvfrom(65535)
            except (BlockingIOError, OSError):
                break


class ManualControlSender:
    """Sends ManualControl UDP packets to MORAI on port 9095.

    Packet format: <ddd> = 3 doubles (throttle, brake, steering)
    """

    def __init__(self, port=9095, host='127.0.0.1'):
        self._addr = (host, port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, throttle=0.0, brake=0.0, steering=0.0):
        """Send manual control command.

        Args:
            throttle: [0, 1]
            brake: [0, 1]
            steering: [-1, 1] (negative=left, positive=right)  — normalized;
                      MORAI sim expects this normalized range directly
                      (matches MORAI DriveExample CtrlCmdSender convention).
        """
        data = struct.pack(MANUAL_FMT, float(throttle), float(brake), float(steering))
        self._sock.sendto(data, self._addr)

    def close(self):
        self._sock.close()


class TransformControlSender:
    """Sends TransformControl UDP packets to MORAI on port 9096.

    Packet format: <7f> = 7 floats (x, y, z, rot_x, rot_y, rot_z, steer)
    """

    def __init__(self, port=9096, host='127.0.0.1'):
        self._addr = (host, port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, x, y, z, rot_x=0.0, rot_y=0.0, rot_z=0.0, steer=0.0):
        data = struct.pack(TRANSFORM_FMT,
                           float(x), float(y), float(z),
                           float(rot_x), float(rot_y), float(rot_z),
                           float(steer))
        self._sock.sendto(data, self._addr)

    def close(self):
        self._sock.close()


class FstepClient:
    """TCP client for MORAI Fixed Step protocol (port 9093+).

    Binary protocol for frame-by-frame simulation control:
    - Step: advance simulation by N frames
    - SaveData: trigger VehicleInfo UDP broadcast

    Header: 16 bytes (magic, class, msg_type, payload_size, request_id, flag)
    """

    MAGIC = 0x4D
    CLASS_REQ = 0x01
    TYPE_STEP = 0x1200
    TYPE_SAVEDATA = 0x1101
    TYPE_STATUS = 0x1201
    TYPE_TRANSFORM_BY_ID = 0x1105

    def __init__(self, host='127.0.0.1', port=9093, timeout=10):
        self._host = host
        self._port = port
        self._timeout = timeout
        self._sock = None
        self._req_id = 0

    def connect(self):
        """Connect to fstep TCP port."""
        if self._sock is not None:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(self._timeout)
        try:
            sock.connect((self._host, self._port))
        except OSError:
            sock.close()
            raise
        self._sock = sock
        self._req_id = 0

    def close(self):
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def _header(self, msg_type, payload_size):
        self._req_id += 1
        return struct.pack('<BBIIIH', self.MAGIC, self.CLASS_REQ,
                           msg_type, payload_size, self._req_id, 0)

    def _recv(self):
        """Receive response: returns (msg_type, payload_bytes)."""
        hdr = b''
        while len(hdr) < 16:
            chunk = self._sock.recv(16 - len(hdr))
            if not chunk:
                raise ConnectionError('fstep connection closed')
            hdr += chunk
        _, _, mtype, psize, _, _ = struct.unpack('<BBIIIH', hdr)
        payload = b''
        while len(payload) < psize:
            chunk = self._sock.recv(psize - len(payload))
            if not chunk:
                raise ConnectionError('fstep connection closed during payload')
            payload += chunk
        return mtype, payload

    def step(self, count=1):
        """Advance simulation by count frames.

        Returns (msg_type, payload).
        """
        self._sock.sendall(
            self._header(self.TYPE_STEP, 4) + struct.pack('<I', count))
        return self._recv()

    def savedata(self):
        """Trigger VehicleInfo UDP broadcast.

        Returns (msg_type, payload).
        """
        self._sock.sendall(self._header(self.TYPE_SAVEDATA, 0))
        return self._recv()

    def step_and_save(self, count=1):
        """Step + SaveData in sequence (most common RL pattern).

        Returns savedata payload.
        """
        self.step(count)
        _, payload = self.savedata()
        return payload

    def get_status(self):
        """Query fstep parameters.

        Returns dict with fixed_delta, step_index, etc.
        """
        self._sock.sendall(self._header(self.TYPE_STATUS, 0))
        _, payload = self._recv()
        if len(payload) >= 24:
            rc, dc = struct.unpack_from('<II', payload, 0)
            fd, si, sec, ns = struct.unpack_from('<fIqI', payload, 8)
            return {'result': rc, 'fixed_delta': fd,
                    'step_index': si, 'seconds': sec, 'nanos': ns}
        return {'result': -1}

    def transform_by_id(self, entity_id, x, y, z,
                        roll=0.0, pitch=0.0, yaw=0.0, steer_angle=0.0):
        """Send v1.76 TCP 0x1105 TransformControlById.

        The validated wire order is (pitch, yaw, roll) rather than
        (roll, pitch, yaw); keep this aligned with tools/v176_control.py.
        """
        entity_id_bytes = str(entity_id).encode('utf-8')
        payload = bytearray()
        payload += struct.pack('<I', len(entity_id_bytes))
        payload += entity_id_bytes
        payload += struct.pack(
            '<7f',
            float(x), float(y), float(z),
            float(pitch), float(yaw), float(roll),
            float(steer_angle),
        )
        self._sock.sendall(
            self._header(self.TYPE_TRANSFORM_BY_ID, len(payload)) + payload)
        return self._recv()

    @property
    def connected(self):
        return self._sock is not None


class CmdClient:
    """TCP client for the MORAI command port (default 7200).

    Sends text commands: start, stop, pause, status, refresh, reset [path]
    """

    def __init__(self, port=7200, host='127.0.0.1', timeout=30):
        self._host = host
        self._port = port
        self._timeout = timeout

    def send(self, command):
        """Send text command, return response string.

        Args:
            command: e.g. 'start', 'stop', 'reset C:/path/to.msuite'

        Returns:
            Response string from the command service.
        """
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(self._timeout)
        try:
            s.connect((self._host, self._port))
            s.sendall((command + '\n').encode())
            buf = b''
            while True:
                chunk = s.recv(4096)
                if not chunk:
                    break
                buf += chunk
                if b'\n' in buf:
                    break
            return buf.decode('utf-8', errors='replace').strip()
        finally:
            s.close()

    def start(self):
        return self.send('start')

    def stop(self):
        return self.send('stop')

    def pause(self):
        return self.send('pause')

    def status(self):
        return self.send('status')

    def refresh(self):
        return self.send('refresh')

    def reset(self, suite_path=None):
        """Atomic Stop→[LoadFile→]Start.

        Args:
            suite_path: If given, does full reset (Stop→LoadFile→Start ~900ms).
                       If None, does fast reset (Stop→Start ~560ms).
        """
        if suite_path:
            return self.send(f'reset {suite_path}')
        else:
            return self.send('reset')


def _recv_exact(sock, size):
    """Receive exactly size bytes or raise if the peer disconnects."""
    chunks = bytearray()
    while len(chunks) < size:
        data = sock.recv(size - len(chunks))
        if not data:
            raise ConnectionError('native control connection closed')
        chunks.extend(data)
    return bytes(chunks)


def _pack_native_str(text):
    encoded = str(text).encode('utf-8')
    return struct.pack('<I', len(encoded)) + encoded


def _parse_native_result(payload):
    if len(payload) < 8:
        return None
    result_code, detail_code = struct.unpack_from('<II', payload, 0)
    return {'result_code': result_code, 'detail_code': detail_code}


class NativeControlHub:
    """Shared persistent TCP connection for v1.78+ native control."""

    MAGIC = 0x4D
    FLAG = 0

    MSG_CLASS_REQ = 0x01
    MSG_CLASS_RESP = 0x02

    HEADER_FMT = '<BBIIIH'
    HEADER_SIZE = struct.calcsize(HEADER_FMT)

    def __init__(self, host='127.0.0.1', port=20000, timeout=5.0):
        self._host = host
        self._port = int(port)
        self._timeout = float(timeout)
        self._sock = None
        self._lock = threading.RLock()
        self._request_id = 0

    def connect(self):
        with self._lock:
            if self._sock is not None:
                return
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(self._timeout)
            try:
                sock.connect((self._host, self._port))
            except OSError:
                sock.close()
                raise
            self._sock = sock
            self._request_id = 0

    def close(self):
        with self._lock:
            if self._sock is not None:
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None

    @property
    def connected(self):
        return self._sock is not None

    def request(self, msg_type, payload=b''):
        """Send one request and return (resp_type, resp_payload)."""
        with self._lock:
            if self._sock is None:
                self.connect()

            self._request_id += 1
            header = struct.pack(
                self.HEADER_FMT,
                self.MAGIC,
                self.MSG_CLASS_REQ,
                int(msg_type),
                len(payload),
                self._request_id,
                self.FLAG,
            )

            try:
                self._sock.sendall(header + payload)
                resp_header = _recv_exact(self._sock, self.HEADER_SIZE)
                magic, msg_class, resp_type, payload_size, _, _ = struct.unpack(
                    self.HEADER_FMT, resp_header)
                if magic != self.MAGIC:
                    raise ValueError(f'unexpected native magic: {magic}')
                if msg_class != self.MSG_CLASS_RESP:
                    raise ValueError(f'unexpected native msg class: {msg_class}')
                resp_payload = (
                    _recv_exact(self._sock, payload_size)
                    if payload_size > 0 else b'')
                return resp_type, resp_payload
            except Exception:
                self.close()
                raise


class NativeFstepClient:
    """v1.78+ fixed-step/native-control client over the port-20000 protocol."""

    MSG_TYPE_GET_SIMULATION_TIME_STATUS = 0x1101
    MSG_TYPE_SET_SIMULATION_TIME_MODE_COMMAND = 0x1102
    MSG_TYPE_FIXED_STEP = 0x1201
    MSG_TYPE_SAVE_DATA = 0x1202
    MSG_TYPE_MANUAL_CONTROL_BY_ID_COMMAND = 0x1302
    MSG_TYPE_TRANSFORM_CONTROL_BY_ID_COMMAND = 0x1303

    LEGACY_STATUS_FMT = '<IffQqI'
    LEGACY_STATUS_SIZE = struct.calcsize(LEGACY_STATUS_FMT)
    V21_STATUS_FMT = '<IIIiiiiQqi'
    V21_STATUS_SIZE = struct.calcsize(V21_STATUS_FMT)

    def __init__(self, host='127.0.0.1', port=20000, timeout=10, hub=None):
        self._owns_hub = hub is None
        self._hub = hub or NativeControlHub(host=host, port=port, timeout=timeout)

    def connect(self):
        self._hub.connect()

    def close(self):
        self._hub.close()

    @property
    def connected(self):
        return self._hub.connected

    def step(self, count=1):
        _, payload = self._hub.request(
            self.MSG_TYPE_FIXED_STEP, struct.pack('<I', int(count)))
        return _parse_native_result(payload)

    def savedata(self):
        _, payload = self._hub.request(self.MSG_TYPE_SAVE_DATA)
        return _parse_native_result(payload)

    def step_and_save(self, count=1):
        self.step(count)
        return self.savedata()

    def get_status(self):
        _, payload = self._hub.request(self.MSG_TYPE_GET_SIMULATION_TIME_STATUS)
        if len(payload) >= self.V21_STATUS_SIZE:
            (
                result_code,
                detail_code,
                mode,
                target_fps,
                physics_delta_time,
                rtf,
                user_control,
                step_index,
                seconds,
                nanos,
            ) = struct.unpack_from(self.V21_STATUS_FMT, payload, 0)
            return {
                'result': result_code,
                'detail_code': detail_code,
                'mode': mode,
                'target_fps': target_fps,
                'physics_delta_time': physics_delta_time,
                'rtf': rtf,
                'user_control': user_control,
                'step_index': step_index,
                'seconds': seconds,
                'nanos': nanos,
                'protocol': 'v2.1',
            }
        if len(payload) < 8 + self.LEGACY_STATUS_SIZE:
            return {'result': -1}
        result_code, detail_code = struct.unpack_from('<II', payload, 0)
        mode, fixed_delta, simulation_speed, step_index, seconds, nanos = (
            struct.unpack_from(self.LEGACY_STATUS_FMT, payload, 8))
        return {
            'result': result_code,
            'detail_code': detail_code,
            'mode': mode,
            'fixed_delta': fixed_delta,
            'simulation_speed': simulation_speed,
            'step_index': step_index,
            'seconds': seconds,
            'nanos': nanos,
            'protocol': 'legacy',
        }

    def transform_by_id(self, entity_id, x, y, z,
                        roll=0.0, pitch=0.0, yaw=0.0, steer_angle=0.0,
                        speed=0.0):
        # v2.1 0x1303 schema: 7×float32 + 1×float64.
        # Wire order: (x, y, z, roll, pitch, yaw, steer_angle, speed).
        # Default speed=0.0 → reset velocity on respawn.
        payload = bytearray()
        payload += _pack_native_str(entity_id)
        payload += struct.pack(
            '<7fd',
            float(x), float(y), float(z),
            float(roll), float(pitch), float(yaw),
            float(steer_angle),
            float(speed),
        )
        _, resp_payload = self._hub.request(
            self.MSG_TYPE_TRANSFORM_CONTROL_BY_ID_COMMAND,
            bytes(payload),
        )
        return _parse_native_result(resp_payload)


class NativeManualControlSender:
    """v1.78+ by-id manual control sender."""

    MSG_TYPE_MANUAL_CONTROL_BY_ID_COMMAND = 0x1302

    def __init__(self, host='127.0.0.1', port=20000, entity_id='Car_1',
                 timeout=10, hub=None):
        self._entity_id = entity_id
        self._owns_hub = hub is None
        self._hub = hub or NativeControlHub(host=host, port=port, timeout=timeout)

    def send(self, throttle=0.0, brake=0.0, steering=0.0):
        # MORAI sim expects normalized [-1, +1] directly (matches MORAI
        # DriveExample CtrlCmdSender convention).
        payload = (
            _pack_native_str(self._entity_id) +
            struct.pack('<ddd', float(throttle), float(brake), float(steering))
        )
        _, resp_payload = self._hub.request(
            self.MSG_TYPE_MANUAL_CONTROL_BY_ID_COMMAND,
            payload,
        )
        return _parse_native_result(resp_payload)

    def close(self):
        if self._owns_hub:
            self._hub.close()


class NativeTransformControlSender:
    """v1.78+ by-id transform control sender."""

    MSG_TYPE_TRANSFORM_CONTROL_BY_ID_COMMAND = 0x1303

    def __init__(self, host='127.0.0.1', port=20000, entity_id='Car_1',
                 timeout=10, hub=None):
        self._entity_id = entity_id
        self._owns_hub = hub is None
        self._hub = hub or NativeControlHub(host=host, port=port, timeout=timeout)

    def send(self, x, y, z, roll=0.0, pitch=0.0, yaw=0.0, steer=0.0,
             speed=0.0):
        # v2.1 0x1303 schema: 7×float32 + 1×float64.
        # Wire order: (x, y, z, roll, pitch, yaw, steer, speed).
        payload = (
            _pack_native_str(self._entity_id) +
            struct.pack(
                '<7fd',
                float(x), float(y), float(z),
                float(roll), float(pitch), float(yaw),
                float(steer),
                float(speed),
            )
        )
        _, resp_payload = self._hub.request(
            self.MSG_TYPE_TRANSFORM_CONTROL_BY_ID_COMMAND,
            payload,
        )
        return _parse_native_result(resp_payload)

    def close(self):
        if self._owns_hub:
            self._hub.close()
