"""UDP/TCP transport layer for MORAI simulator communication.

Handles:
- VehicleInfoReceiver: UDP 9090, 108B packets (position, rotation, velocity)
- CollisionEventReceiver: UDP 9094, collision events for one or more entities
- ManualControlSender: UDP 9095, 24B packets (throttle, brake, steering)
- TransformControlSender: UDP 9096, 28B packets (spawn placement)
"""

import os
import socket
import struct
import time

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


def _transform_uses_rpy_wire_order():
    """True for MORAI versions where TransformControl wire order is R/P/Y."""
    value = os.environ.get('MORAI_TRANSFORM_RPY_ORDER', '')
    return value.strip().lower() in ('1', 'true', 'yes', 'on')


def _transform_rotation_wire_values(roll, pitch, yaw):
    if _transform_uses_rpy_wire_order():
        return float(roll), float(pitch), float(yaw)
    return float(pitch), float(yaw), float(roll)


def _decode_cstr24(raw):
    return raw.split(b'\x00', 1)[0].decode('utf-8', errors='ignore')


class VehicleInfoReceiver:
    """Receives Vehicle Info UDP packets from MORAI on port 9090.

    Non-blocking mode for real-time control loops.
    Supports vehicle-info UDP packet batches.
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

    def _parse_packet(self, data, recv_wall_time=None, recv_mono_time=None):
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

        # DEBUG: log packet size to identify template type (108B=no-wheel, 192B=with-wheel)
        import os as _os
        if _os.environ.get("VINFO_DEBUG"):
            print(f"[VINFO] packet size={len(data)} n_cars_raw={len(data)//PER_CAR_TOTAL}", flush=True)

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
                'sim_time_s': float(fields[0]) + float(fields[1]) * 1e-9,
                'recv_wall_time': recv_wall_time,
                'recv_mono_time': recv_mono_time,
                'x': fields[3],
                'y': fields[4],
                'z': fields[5],
                'rot_x': fields[6],
                'rot_y': fields[7],
                'rot_z': fields[8],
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
                    recv_wall_time = time.time()
                    recv_mono_time = time.monotonic()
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
                recv_wall_time = time.time()
                recv_mono_time = time.monotonic()
            except (BlockingIOError, OSError):
                return []

        vehicles = []
        seen_ids = set()
        # Parse the first packet that satisfied the timeout path.
        for veh in self._parse_packet(
            data,
            recv_wall_time=recv_wall_time,
            recv_mono_time=recv_mono_time,
        ):
            if veh['id'] not in seen_ids:
                vehicles.append(veh)
                seen_ids.add(veh['id'])
        # Read remaining queued packets without any select()-based readiness check.
        for _ in range(19):
            try:
                data, _ = self._sock.recvfrom(65536)
                recv_wall_time = time.time()
                recv_mono_time = time.monotonic()
            except (BlockingIOError, OSError):
                break
            for veh in self._parse_packet(
                data,
                recv_wall_time=recv_wall_time,
                recv_mono_time=recv_mono_time,
            ):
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

    def recv_latest(self, timeout=1.0):
        """Receive vehicle info packets, preferring the newest packet per entity."""
        if self._sock is None:
            self.open()

        if timeout and timeout > 0:
            deadline = time.monotonic() + timeout
            while True:
                try:
                    data, _ = self._sock.recvfrom(65536)
                    recv_wall_time = time.time()
                    recv_mono_time = time.monotonic()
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
                recv_wall_time = time.time()
                recv_mono_time = time.monotonic()
            except (BlockingIOError, OSError):
                return []

        latest_by_id = {}
        arrival_order = []

        def _ingest(packet_data, packet_recv_wall_time, packet_recv_mono_time):
            for veh in self._parse_packet(
                packet_data,
                recv_wall_time=packet_recv_wall_time,
                recv_mono_time=packet_recv_mono_time,
            ):
                vid = veh['id']
                if vid not in latest_by_id:
                    arrival_order.append(vid)
                latest_by_id[vid] = veh

        _ingest(data, recv_wall_time, recv_mono_time)
        for _ in range(63):
            try:
                data, _ = self._sock.recvfrom(65536)
                recv_wall_time = time.time()
                recv_mono_time = time.monotonic()
            except (BlockingIOError, OSError):
                break
            _ingest(data, recv_wall_time, recv_mono_time)

        return [latest_by_id[vid] for vid in arrival_order]

    def recv_latest_single(self, timeout=1.0, entity_id='Car_1'):
        """Receive and return the newest vehicle dict for entity_id, or None."""
        vehicles = self.recv_latest(timeout)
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

    def __init__(self, port=9095, host='127.0.0.1', steering_scale=1.0):
        self._addr = (host, port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._steering_scale = float(steering_scale)

    def send(self, throttle=0.0, brake=0.0, steering=0.0):
        """Send manual control command.

        Args:
            throttle: [0, 1]
            brake: [0, 1]
            steering: [-1, 1] (negative=left, positive=right)
                      The transmitted UDP steering is clamped to [-1, 1].
        """
        steering_wire = max(
            -1.0,
            min(1.0, float(steering) * self._steering_scale),
        )
        data = struct.pack(MANUAL_FMT, float(throttle), float(brake), steering_wire)
        self._sock.sendto(data, self._addr)

    def close(self):
        self._sock.close()


class TransformControlSender:
    """Sends TransformControl UDP packets to MORAI on port 9096."""

    def __init__(self, port=9096, host='127.0.0.1'):
        self._addr = (host, port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, x, y, z, rot_x=0.0, rot_y=0.0, rot_z=0.0, steer=0.0):
        wire_roll, wire_pitch, wire_yaw = _transform_rotation_wire_values(
            rot_x, rot_y, rot_z)
        data = struct.pack(TRANSFORM_FMT,
                           float(x), float(y), float(z),
                           wire_roll, wire_pitch, wire_yaw,
                           float(steer))
        self._sock.sendto(data, self._addr)

    def close(self):
        self._sock.close()
