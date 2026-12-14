from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from bleak import BleakClient
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from . import util
from .const import (
    RESPONSE_FRAME_LEN,
    SECURE_READ_CHARACTERISTIC,
    SECURE_WRITE_CHARACTERISTIC,
)
from .session import ResponseError, Session

_LOGGER = logging.getLogger(__name__)


class SecureSession(Session):
    _write_characteristic = SECURE_WRITE_CHARACTERISTIC
    _read_characteristic = SECURE_READ_CHARACTERISTIC

    def __init__(
        self,
        client: BleakClient,
        name: str,
        lock: asyncio.Lock,
        disconnected_futures: set[asyncio.Future[None]],
        failed_write_disconnects: set[asyncio.Task[None]],
        closing: asyncio.Event,
        key_index: int,
        disconnect_failed: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        super().__init__(
            client,
            name,
            lock,
            disconnected_futures,
            failed_write_disconnects,
            closing,
            disconnect_failed=disconnect_failed,
        )
        self.key_index = key_index
        self.write_characteristic = client.services.get_characteristic(
            self._write_characteristic
        )
        self.read_characteristic = client.services.get_characteristic(
            self._read_characteristic
        )

    def set_key(self, key: bytes | bytearray) -> None:
        self.cipher_encrypt = Cipher(  # nosec
            algorithms.AES(key), modes.ECB()
        ).encryptor()
        self.cipher_decrypt = Cipher(  # nosec
            algorithms.AES(key), modes.ECB()
        ).decryptor()

    def build_command(self, opcode: int) -> bytearray:
        cmd = bytearray(RESPONSE_FRAME_LEN)
        cmd[0x00] = opcode
        cmd[0x10] = 0x0F
        cmd[0x11] = self.key_index
        return cmd

    def _write_checksum(self, command: bytearray) -> None:
        checksum = util._security_checksum(command)
        checksum_bytes = checksum.to_bytes(4, byteorder="little", signed=False)
        util._copy(command, checksum_bytes, destLocation=0x0C)

    def _validate_response(self, data: bytes | bytearray) -> None:
        response_checksum = int.from_bytes(
            data[0x0C:0x10], byteorder="little", signed=False
        )
        expected = util._security_checksum(data)
        _LOGGER.debug(
            "%s: Response security checksum: %s, expected: %s",
            self.name,
            response_checksum,
            expected,
        )
        if expected != response_checksum:
            raise ResponseError(
                f"Security checksum mismatch: {response_checksum} != {expected}"
            )
