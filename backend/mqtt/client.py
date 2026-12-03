"""Minimal asyncio MQTT 3.1.1 client (QoS 0 publish/subscribe, retained messages, LWT).

Pure Python so Anvil-LLM needs no new dependency (paho-mqtt is not required). Supports
username/password auth, optional TLS, keepalive pings and a last-will "offline" message.
"""

from __future__ import annotations

import asyncio
import ssl
import struct
from typing import Awaitable, Callable

CONNECT, CONNACK, PUBLISH, PUBACK, SUBSCRIBE, SUBACK, PINGREQ, PINGRESP, DISCONNECT = 1, 2, 3, 4, 8, 9, 12, 13, 14
CONNACK_ERRORS = {
    1: "unacceptable protocol version",
    2: "client identifier rejected",
    3: "server unavailable",
    4: "bad username or password",
    5: "not authorised",
}
MAX_PACKET = 1024 * 1024

MessageHandler = Callable[[str, bytes], Awaitable[None]]


class MQTTError(Exception):
    pass


def encode_length(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value % 128
        value //= 128
        if value:
            byte |= 0x80
        out.append(byte)
        if not value:
            return bytes(out)


def encode_string(text: str | bytes) -> bytes:
    data = text.encode("utf-8") if isinstance(text, str) else text
    if len(data) > 65535:
        raise MQTTError("MQTT string too long")
    return struct.pack("!H", len(data)) + data


def packet(kind: int, flags: int, body: bytes) -> bytes:
    return bytes([(kind << 4) | flags]) + encode_length(len(body)) + body


def connect_packet(client_id: str, *, username: str = "", password: str = "", keepalive: int = 60,
                   will_topic: str = "", will_payload: bytes = b"", will_retain: bool = True) -> bytes:
    flags = 0x02  # clean session
    payload = encode_string(client_id)
    if will_topic:
        flags |= 0x04 | (0x20 if will_retain else 0)
        payload += encode_string(will_topic) + encode_string(will_payload)
    if username:
        flags |= 0x80
        payload += encode_string(username)
        if password:
            flags |= 0x40
            payload += encode_string(password)
    variable = encode_string("MQTT") + bytes([4, flags]) + struct.pack("!H", keepalive)
    return packet(CONNECT, 0, variable + payload)


def publish_packet(topic: str, payload: bytes, retain: bool = False) -> bytes:
    return packet(PUBLISH, 0x01 if retain else 0x00, encode_string(topic) + payload)


def subscribe_packet(packet_id: int, topics: list[str]) -> bytes:
    body = struct.pack("!H", packet_id)
    for topic in topics:
        body += encode_string(topic) + bytes([0])
    return packet(SUBSCRIBE, 0x02, body)


def parse_publish(flags: int, body: bytes) -> tuple[str, bytes]:
    if len(body) < 2:
        raise MQTTError("short PUBLISH")
    length = struct.unpack("!H", body[:2])[0]
    topic = body[2 : 2 + length].decode("utf-8", "replace")
    offset = 2 + length
    qos = (flags >> 1) & 0x03
    if qos:
        offset += 2
    return topic, body[offset:]


class MQTTClient:
    def __init__(self, host: str, port: int = 1883, *, client_id: str = "anvil-llm", username: str = "", password: str = "",
                 keepalive: int = 60, use_tls: bool = False, tls_insecure: bool = False, timeout: float = 10.0) -> None:
        self.host = host
        self.port = int(port)
        self.client_id = client_id
        self.username = username
        self.password = password
        self.keepalive = max(10, int(keepalive))
        self.use_tls = use_tls
        self.tls_insecure = tls_insecure
        self.timeout = timeout
        self.reader: asyncio.StreamReader | None = None
        self.writer: asyncio.StreamWriter | None = None
        self._packet_id = 0
        self._write_lock = asyncio.Lock()
        self.connected = False

    async def connect(self, *, will_topic: str = "", will_payload: bytes = b"offline") -> None:
        context = None
        if self.use_tls:
            context = ssl.create_default_context()
            if self.tls_insecure:
                context.check_hostname = False
                context.verify_mode = ssl.CERT_NONE
        self.reader, self.writer = await asyncio.wait_for(
            asyncio.open_connection(self.host, self.port, ssl=context), timeout=self.timeout
        )
        await self._send(connect_packet(self.client_id, username=self.username, password=self.password,
                                        keepalive=self.keepalive, will_topic=will_topic, will_payload=will_payload))
        kind, _flags, body = await asyncio.wait_for(self.read_packet(), timeout=self.timeout)
        if kind != CONNACK or len(body) < 2:
            raise MQTTError("broker did not answer CONNECT")
        if body[1] != 0:
            raise MQTTError(f"broker refused the connection: {CONNACK_ERRORS.get(body[1], body[1])}")
        self.connected = True

    async def _send(self, data: bytes) -> None:
        if self.writer is None:
            raise MQTTError("not connected")
        async with self._write_lock:
            self.writer.write(data)
            await self.writer.drain()

    async def read_packet(self) -> tuple[int, int, bytes]:
        if self.reader is None:
            raise MQTTError("not connected")
        header = await self.reader.readexactly(1)
        multiplier, length = 1, 0
        for _ in range(4):
            byte = (await self.reader.readexactly(1))[0]
            length += (byte & 0x7F) * multiplier
            if not byte & 0x80:
                break
            multiplier *= 128
        else:
            raise MQTTError("malformed remaining length")
        if length > MAX_PACKET:
            raise MQTTError("packet too large")
        body = await self.reader.readexactly(length) if length else b""
        return header[0] >> 4, header[0] & 0x0F, body

    async def publish(self, topic: str, payload: str | bytes, *, retain: bool = False) -> None:
        data = payload.encode("utf-8") if isinstance(payload, str) else payload
        await self._send(publish_packet(topic, data, retain))

    async def subscribe(self, topics: list[str]) -> None:
        if not topics:
            return
        self._packet_id = (self._packet_id % 65535) + 1
        await self._send(subscribe_packet(self._packet_id, topics))

    async def ping(self) -> None:
        await self._send(packet(PINGREQ, 0, b""))

    async def disconnect(self) -> None:
        if self.writer is None:
            return
        try:
            await self._send(packet(DISCONNECT, 0, b""))
        except Exception:  # noqa: BLE001
            pass
        await self.close()

    async def close(self) -> None:
        writer, self.writer = self.writer, None
        self.reader = None
        self.connected = False
        if writer is not None:
            writer.close()
            try:
                await asyncio.wait_for(writer.wait_closed(), timeout=2)
            except Exception:  # noqa: BLE001
                pass

    async def loop(self, on_message: MessageHandler) -> None:
        """Read packets until the connection drops; pings keep the session alive."""
        async def _pinger() -> None:
            while True:
                await asyncio.sleep(self.keepalive / 2)
                await self.ping()

        pinger = asyncio.create_task(_pinger())
        try:
            while True:
                kind, flags, body = await self.read_packet()
                if kind == PUBLISH:
                    topic, payload = parse_publish(flags, body)
                    try:
                        await on_message(topic, payload)
                    except Exception:  # noqa: BLE001
                        pass
        finally:
            pinger.cancel()
