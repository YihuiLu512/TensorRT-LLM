# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Zero-pickle binary HMAC frame transport primitives for trtllm.serve_engine.v1 over ZeroMQ.

Wire layout (little-endian):
    [0]       magic        : 1B  0x53 ('S') — serves to distinguish raw serve_engine proto frames
                             from Python pickle frames (which begin with 0x80).
    [1]       channel_tag  : 1B  ChannelTag enum (0x01..0x05)
    [2:6]     sub_tag      : 4B  u32_le (e.g. RPC method_id or frontend_id)
    [6:-32]   payload      : N B serialized protobuf bytes (or empty for ShutdownSentinel)
    [-32:]    mac          : 32B HMAC-SHA256(hmac_key, header + payload)

HMAC is verified in constant time (hmac.compare_digest) BEFORE parsing any bytes.
In strict mode (TLLM_SERVE_ENGINE_ZMQ=strict), any pickle fallback immediately raises
StrictProtoWireError; pickle.loads/dumps is never imported or invoked on the raw proto path.
"""

from __future__ import annotations

import collections
import dataclasses
import enum
import hashlib
import hmac
import os
import queue
import struct
import threading
import time
from typing import Any, Callable, Optional

# 1B magic ('S' = 0x53) + 1B channel_tag + 4B u32_le sub_tag
FRAME_MAGIC = 0x53
_HEADER_STRUCT = struct.Struct("<BBI")
HEADER_SIZE = _HEADER_STRUCT.size  # 6 bytes
HMAC_SIZE = 32
MIN_FRAME_SIZE = HEADER_SIZE + HMAC_SIZE  # 38 bytes

ENV_VAR_NAME = "TLLM_SERVE_ENGINE_ZMQ"

_MODE_MAP: dict[str, str] = {
    "": "off",
    "0": "off",
    "off": "off",
    "false": "off",
    "auto": "auto",
    "1": "auto",
    "true": "auto",
    "strict": "strict",
}


class ChannelTag(enum.IntEnum):
    """Frame channel discriminator for trtllm.serve_engine.v1 over ZMQ."""

    CLIENT_MESSAGE = 0x01
    SERVER_MESSAGE = 0x02
    CONTROL_REQUEST = 0x03
    CONTROL_RESPONSE = 0x04
    SHUTDOWN_SENTINEL = 0x05


_VALID_CHANNEL_TAGS = frozenset(int(t) for t in ChannelTag)


class ServeEngineZmqError(RuntimeError):
    """Base error for serve_engine_zmq transport and protocol failures."""


class StrictProtoWireError(ServeEngineZmqError):
    """Raised when strict zero-pickle mode encounters a pickle fallback or unsupported payload."""


class FrameAuthError(ServeEngineZmqError):
    """Raised when HMAC-SHA256 verification fails on a raw proto frame."""


class FrameFormatError(ServeEngineZmqError):
    """Raised when a raw proto frame has invalid magic, truncation, or unknown channel_tag."""


class UnsupportedCallableError(StrictProtoWireError):
    """Raised when an arbitrary Python callable (e.g. logits_processor) cannot cross strict proto wire."""


def get_zmq_wire_mode(override: Optional[str] = None) -> str:
    """Resolve TLLM_SERVE_ENGINE_ZMQ mode into one of {'off', 'auto', 'strict'}."""
    raw = os.environ.get(ENV_VAR_NAME, "off") if override is None else override
    key = str(raw).strip().lower()
    if key not in _MODE_MAP:
        raise ValueError(
            f"Invalid {ENV_VAR_NAME}={raw!r}; expected one of '0'/'off', 'auto', 'strict'"
        )
    return _MODE_MAP[key]


def is_raw_proto_frame(raw: bytes | bytearray | memoryview) -> bool:
    """Return True if `raw` begins with the serve_engine raw proto magic and meets minimum length."""
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        return False
    if len(raw) < MIN_FRAME_SIZE:
        return False
    return raw[0] == FRAME_MAGIC and raw[1] in _VALID_CHANNEL_TAGS


def pack_raw_frame(
    channel_tag: int | ChannelTag,
    sub_tag: int,
    payload: bytes | bytearray | memoryview,
    hmac_key: bytes,
) -> bytes:
    """Pack header + protobuf payload + 32B HMAC-SHA256. Never calls pickle."""
    tag_int = int(channel_tag)
    if tag_int not in _VALID_CHANNEL_TAGS:
        raise FrameFormatError(f"Unknown channel_tag: {channel_tag!r}")
    if not isinstance(hmac_key, (bytes, bytearray)) or len(hmac_key) == 0:
        raise ValueError("hmac_key must be non-empty bytes")
    if not (0 <= sub_tag <= 0xFFFFFFFF):
        raise ValueError(f"sub_tag out of u32 range: {sub_tag}")
    header = _HEADER_STRUCT.pack(FRAME_MAGIC, tag_int, sub_tag)
    body = bytes(payload) if not isinstance(payload, bytes) else payload
    mac = hmac.new(hmac_key, header + body, hashlib.sha256).digest()
    return header + body + mac


def unpack_raw_frame(
    raw: bytes | bytearray | memoryview,
    hmac_key: bytes,
) -> tuple[ChannelTag, int, bytes]:
    """Verify HMAC-SHA256 in constant time, then unpack (ChannelTag, sub_tag, payload_bytes).

    Never calls pickle.loads. Raises FrameFormatError on structural errors and FrameAuthError
    when HMAC verification fails.
    """
    if not isinstance(hmac_key, (bytes, bytearray)) or len(hmac_key) == 0:
        raise ValueError("hmac_key must be non-empty bytes")
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise FrameFormatError(f"Expected bytes-like frame, got {type(raw).__name__}")
    raw_bytes = bytes(raw) if not isinstance(raw, bytes) else raw
    if len(raw_bytes) < MIN_FRAME_SIZE:
        raise FrameFormatError(
            f"Truncated raw proto frame: {len(raw_bytes)}B < minimum {MIN_FRAME_SIZE}B"
        )
    if raw_bytes[0] != FRAME_MAGIC:
        raise FrameFormatError(
            f"Invalid frame magic 0x{raw_bytes[0]:02x} (expected 0x{FRAME_MAGIC:02x})"
        )
    body_with_header = raw_bytes[:-HMAC_SIZE]
    actual_mac = raw_bytes[-HMAC_SIZE:]
    expected_mac = hmac.new(hmac_key, body_with_header, hashlib.sha256).digest()
    if not hmac.compare_digest(expected_mac, actual_mac):
        raise FrameAuthError("serve_engine raw proto frame HMAC-SHA256 verification failed")

    _magic, tag_int, sub_tag = _HEADER_STRUCT.unpack_from(body_with_header, 0)
    if tag_int not in _VALID_CHANNEL_TAGS:
        raise FrameFormatError(f"Unknown channel_tag 0x{tag_int:02x} in verified frame")
    payload = body_with_header[HEADER_SIZE:]
    return ChannelTag(tag_int), sub_tag, payload


@dataclasses.dataclass
class WireStats:
    """Thread-safe counters for serve_engine ZMQ wire frames and pickle fallbacks."""

    proto_frames_sent: int = 0
    proto_frames_recv: int = 0
    control_frames_sent: int = 0
    control_frames_recv: int = 0
    pickle_fallbacks: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "proto_frames_sent": self.proto_frames_sent,
            "proto_frames_recv": self.proto_frames_recv,
            "control_frames_sent": self.control_frames_sent,
            "control_frames_recv": self.control_frames_recv,
            "pickle_fallbacks": self.pickle_fallbacks,
        }


class InMemoryZmqQueue:
    """In-memory raw-bytes transport double supporting PAIR and ROUTER/DEALER patterns.

    Exposes a pyzmq-compatible surface (send, recv, send_multipart, recv_multipart, poll)
    so ZmqRawSocketWrapper, ZmqSessionClient/Server, and ZmqControlClient/Server can run
    identically with either real pyzmq sockets or pure-Python unit tests without pyzmq.
    """

    def __init__(self, *, is_router: bool = False, name: str = "inmem") -> None:
        self.is_router = is_router
        self.name = name
        self._peer: Optional[InMemoryZmqQueue] = None
        self._peers_by_id: dict[bytes, InMemoryZmqQueue] = {}
        self._identity: bytes = f"{name}-{id(self)}".encode("utf-8")
        self._inbox: collections.deque[Any] = collections.deque()
        self._cond = threading.Condition()
        self._closed = False

    @classmethod
    def make_pair(
        cls, name_a: str = "client", name_b: str = "server"
    ) -> tuple[InMemoryZmqQueue, InMemoryZmqQueue]:
        """Create a bidirectional pair of connected queues."""
        a = cls(is_router=False, name=name_a)
        b = cls(is_router=False, name=name_b)
        a._peer = b
        b._peer = a
        return a, b

    @classmethod
    def make_router(cls, name: str = "router") -> InMemoryZmqQueue:
        """Create a ROUTER-like queue that multiple DEALER queues can connect to."""
        return cls(is_router=True, name=name)

    def connect_dealer(self, router: InMemoryZmqQueue, identity: Optional[bytes] = None) -> None:
        """Attach this queue as a DEALER client of `router`."""
        if not router.is_router:
            raise ValueError("Target queue is not a router")
        if identity is not None:
            self._identity = bytes(identity)
        self._peer = router
        router._peers_by_id[self._identity] = self

    def _enqueue_local(self, item: Any) -> None:
        with self._cond:
            if self._closed:
                raise ServeEngineZmqError(f"Queue {self.name!r} is closed")
            self._inbox.append(item)
            self._cond.notify_all()

    def send(self, data: bytes, flags: int = 0) -> None:
        del flags
        if self._peer is None:
            raise ServeEngineZmqError(f"Queue {self.name!r} is not connected to a peer")
        raw = bytes(data)
        if self._peer.is_router:
            self._peer._enqueue_local([self._identity, raw])
        else:
            self._peer._enqueue_local(raw)

    def send_multipart(self, parts: list[bytes], flags: int = 0) -> None:
        del flags
        if self.is_router:
            if len(parts) < 2:
                raise ValueError("ROUTER send_multipart requires [identity, payload, ...]")
            identity = bytes(parts[0])
            peer = self._peers_by_id.get(identity)
            if peer is None:
                raise ServeEngineZmqError(f"Unknown ROUTER client identity: {identity!r}")
            if len(parts) == 2:
                peer._enqueue_local(bytes(parts[1]))
            else:
                peer._enqueue_local([bytes(p) for p in parts[1:]])
        else:
            if self._peer is None:
                raise ServeEngineZmqError(f"Queue {self.name!r} is not connected")
            if self._peer.is_router:
                self._peer._enqueue_local([self._identity] + [bytes(p) for p in parts])
            else:
                self._peer._enqueue_local([bytes(p) for p in parts])

    def recv(self, flags: int = 0, timeout: Optional[float] = None) -> bytes:
        item = self._recv_raw(flags=flags, timeout=timeout)
        if isinstance(item, list):
            return item[-1]
        return item

    def recv_multipart(self, flags: int = 0, timeout: Optional[float] = None) -> list[bytes]:
        item = self._recv_raw(flags=flags, timeout=timeout)
        if isinstance(item, list):
            return item
        return [item]

    def _recv_raw(self, *, flags: int = 0, timeout: Optional[float] = None) -> Any:
        # Support pyzmq NOBLOCK (= 1) semantics
        noblock = bool(flags & 1)
        deadline = None if (timeout is None or noblock) else (time.monotonic() + timeout)
        with self._cond:
            while not self._inbox:
                if self._closed:
                    raise ServeEngineZmqError(f"Queue {self.name!r} is closed")
                if noblock:
                    raise queue.Empty()
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise queue.Empty()
                    self._cond.wait(timeout=remaining)
                else:
                    self._cond.wait()
            return self._inbox.popleft()

    def poll(self, timeout: int = 0) -> int:
        """Poll for readability; `timeout` is in milliseconds (matching pyzmq Socket.poll)."""
        deadline = None if timeout < 0 else (time.monotonic() + timeout / 1000.0)
        with self._cond:
            while not self._inbox:
                if self._closed:
                    return 0
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return 0
                    self._cond.wait(timeout=remaining)
                else:
                    self._cond.wait()
            return 1

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


class ZmqRawSocketWrapper:
    """Wrapper over a real pyzmq socket (or ZeroMqQueue.socket) OR InMemoryZmqQueue.

    Provides zero-pickle raw protobuf framing with mandatory HMAC-SHA256 verification and
    strict mode enforcement. Tracks frame and fallback counters atomically.
    """

    def __init__(
        self,
        socket_or_queue: Any,
        hmac_key: bytes,
        *,
        mode: Optional[str] = None,
        is_router: Optional[bool] = None,
        stats: Optional[WireStats] = None,
        pickle_send_fallback: Optional[Callable[[Any, Optional[bytes]], None]] = None,
        pickle_recv_fallback: Optional[Callable[[bytes], Any]] = None,
    ) -> None:
        if not isinstance(hmac_key, (bytes, bytearray)) or len(hmac_key) == 0:
            raise ValueError("hmac_key must be non-empty bytes")
        self._sock = socket_or_queue
        self._hmac_key = bytes(hmac_key)
        self._mode = get_zmq_wire_mode(mode)
        if is_router is None:
            self._is_router = self._detect_router(socket_or_queue)
        else:
            self._is_router = bool(is_router)
        self._stats = stats if stats is not None else WireStats()
        self._lock = threading.Lock()
        self._last_identity: Optional[bytes] = None
        self._pickle_send_fallback = pickle_send_fallback
        self._pickle_recv_fallback = pickle_recv_fallback

    @staticmethod
    def _detect_router(sock: Any) -> bool:
        if isinstance(sock, InMemoryZmqQueue):
            return sock.is_router
        sock_type = getattr(sock, "socket_type", None)
        if sock_type is None:
            sock_type = getattr(sock, "type", None)
        try:
            import zmq

            return sock_type == zmq.ROUTER
        except ImportError:
            return False

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def hmac_key(self) -> bytes:
        return self._hmac_key

    @property
    def stats(self) -> WireStats:
        return self._stats

    @property
    def proto_frames_sent(self) -> int:
        return self._stats.proto_frames_sent

    @property
    def proto_frames_recv(self) -> int:
        return self._stats.proto_frames_recv

    @property
    def control_frames_sent(self) -> int:
        return self._stats.control_frames_sent

    @property
    def control_frames_recv(self) -> int:
        return self._stats.control_frames_recv

    @property
    def pickle_fallbacks(self) -> int:
        return self._stats.pickle_fallbacks

    def get_wire_stats(self) -> dict[str, int]:
        with self._lock:
            return self._stats.as_dict()

    def _raw_socket(self) -> Any:
        """Return underlying raw socket if wrapped in a ZeroMqQueue-like object."""
        if hasattr(self._sock, "setup_lazily"):
            self._sock.setup_lazily()
        if hasattr(self._sock, "socket") and self._sock.socket is not None:
            return self._sock.socket
        return self._sock

    def send_proto(
        self,
        channel_tag: int | ChannelTag,
        sub_tag: int,
        message_or_bytes: Any,
        *,
        routing_id: Optional[bytes] = None,
        flags: int = 0,
    ) -> bytes:
        """Serialize protobuf message (or raw bytes), wrap in HMAC frame, and send."""
        if hasattr(message_or_bytes, "SerializeToString"):
            payload = message_or_bytes.SerializeToString()
        elif isinstance(message_or_bytes, (bytes, bytearray, memoryview)):
            payload = bytes(message_or_bytes)
        else:
            raise TypeError(
                f"send_proto expects protobuf Message or bytes, got {type(message_or_bytes).__name__}"
            )
        tag = ChannelTag(int(channel_tag))
        frame = pack_raw_frame(tag, sub_tag, payload, self._hmac_key)
        sock = self._raw_socket()
        if self._is_router:
            ident = routing_id if routing_id is not None else self._last_identity
            if ident is None:
                raise ValueError("ROUTER socket requires routing_id")
            sock.send_multipart([ident, frame], flags=flags)
        else:
            sock.send(frame, flags=flags)
        with self._lock:
            self._stats.proto_frames_sent += 1
            if tag in (ChannelTag.CONTROL_REQUEST, ChannelTag.CONTROL_RESPONSE):
                self._stats.control_frames_sent += 1
        return frame

    def send_raw_bytes(
        self, raw_frame: bytes, *, routing_id: Optional[bytes] = None, flags: int = 0
    ) -> None:
        """Send an already-constructed raw bytes buffer (e.g. for tamper/protocol tests)."""
        sock = self._raw_socket()
        if self._is_router:
            ident = routing_id if routing_id is not None else self._last_identity
            if ident is None:
                raise ValueError("ROUTER socket requires routing_id")
            sock.send_multipart([ident, raw_frame], flags=flags)
        else:
            sock.send(raw_frame, flags=flags)

    def send_shutdown(self, sub_tag: int = 0, *, routing_id: Optional[bytes] = None) -> bytes:
        """Send a signed SHUTDOWN_SENTINEL frame without touching pickle."""
        return self.send_proto(ChannelTag.SHUTDOWN_SENTINEL, sub_tag, b"", routing_id=routing_id)

    def send_with_fallback(
        self, obj: Any, *, routing_id: Optional[bytes] = None, reason: str = "unspecified"
    ) -> None:
        """Explicitly invoke fallback send path; raises StrictProtoWireError in strict mode."""
        if self._mode == "strict":
            raise StrictProtoWireError(
                f"Pickle fallback forbidden in strict mode (send reason: {reason})"
            )
        with self._lock:
            self._stats.pickle_fallbacks += 1
        if self._pickle_send_fallback is not None:
            self._pickle_send_fallback(obj, routing_id)
            return
        if hasattr(self._sock, "put"):
            self._sock.put(obj, routing_id=routing_id)
            return
        raise StrictProtoWireError(f"No pickle fallback transport available (reason: {reason})")

    def poll(self, timeout_s: float = 0.0) -> bool:
        """Return True if a frame is available within `timeout_s` seconds."""
        sock = self._raw_socket()
        timeout_ms = -1 if timeout_s < 0 else int(timeout_s * 1000)
        return bool(sock.poll(timeout_ms))

    def recv_frame(
        self,
        *,
        timeout: Optional[float] = None,
        return_identity: bool = False,
    ) -> Any:
        """Receive one frame.

        Returns:
            For raw proto frames: (ChannelTag, sub_tag, payload_bytes) or
            ((ChannelTag, sub_tag, payload_bytes), identity) when return_identity=True.
            For non-proto frames:
              - In strict mode: raises StrictProtoWireError immediately (never calls pickle).
              - In auto/off mode: records pickle_fallbacks += 1 and delegates to
                pickle_recv_fallback, returning ('pickle', obj) or (('pickle', obj), identity).
        """
        sock = self._raw_socket()
        identity: Optional[bytes] = None

        if isinstance(sock, InMemoryZmqQueue):
            if self._is_router:
                parts = sock.recv_multipart(timeout=timeout)
                identity = parts[0]
                raw = parts[1]
                self._last_identity = identity
            else:
                raw = sock.recv(timeout=timeout)
        else:
            if timeout is not None and not sock.poll(int(timeout * 1000)):
                raise queue.Empty()
            if self._is_router:
                identity, raw = sock.recv_multipart()
                self._last_identity = identity
            else:
                raw = sock.recv()

        if is_raw_proto_frame(raw):
            tag, sub_tag, payload = unpack_raw_frame(raw, self._hmac_key)
            with self._lock:
                self._stats.proto_frames_recv += 1
                if tag in (ChannelTag.CONTROL_REQUEST, ChannelTag.CONTROL_RESPONSE):
                    self._stats.control_frames_recv += 1
            result = (tag, sub_tag, payload)
            return (result, identity) if return_identity else result

        # Non-proto frame (e.g. legacy pickled payload starting with 0x80)
        if self._mode == "strict":
            first_byte = raw[0] if raw else -1
            raise StrictProtoWireError(
                f"Received non-proto frame (first_byte=0x{first_byte:02x}, len={len(raw)}) "
                "in strict zero-pickle mode"
            )
        with self._lock:
            self._stats.pickle_fallbacks += 1
        if self._pickle_recv_fallback is not None:
            obj = self._pickle_recv_fallback(raw)
        elif hasattr(self._sock, "_parse_data"):
            obj = self._sock._parse_data(raw)
        else:
            raise StrictProtoWireError(
                "Received non-proto frame and no pickle fallback parser is configured"
            )
        wrapped = ("pickle", obj)
        return (wrapped, identity) if return_identity else wrapped

    def close(self) -> None:
        if hasattr(self._sock, "close"):
            self._sock.close()


__all__ = [
    "ChannelTag",
    "ENV_VAR_NAME",
    "FRAME_MAGIC",
    "FrameAuthError",
    "FrameFormatError",
    "HEADER_SIZE",
    "HMAC_SIZE",
    "InMemoryZmqQueue",
    "MIN_FRAME_SIZE",
    "ServeEngineZmqError",
    "StrictProtoWireError",
    "UnsupportedCallableError",
    "WireStats",
    "ZmqRawSocketWrapper",
    "get_zmq_wire_mode",
    "is_raw_proto_frame",
    "pack_raw_frame",
    "unpack_raw_frame",
]
