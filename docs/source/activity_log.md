# Activity log

A consumer reads a lock's activity log by registering an async callback with `PushLock.register_log_record_callback`. While a callback is registered, the library reads the log and passes each reply unchanged to the callback, in a `LogRead`. The callback passes the reply and the lock's brand to the decoder of the [yalexs-ble-activity-log](https://github.com/michaelp1742/yalexs-ble-activity-log) package. This page says what the log is and why the library leaves its decoding to the callback, what a callback receives, and when and how the library reads the log.

## The lock's activity log

The lock keeps a log of what happened to it: lock operations and how each was made, with the slot or key when there is one; keypad entries; credential changes; door events; battery reports; tamper alarms, factory resets and reboots.

The lock serves the log oldest first, one record for each `GetLog` (`0x2D`) command, as an 18-byte reply. Byte 4 of the reply is the record type, `log_type`. When nothing is unread, the lock answers a `GetLog` with a `GetLogError`, whose `log_type` is `0x80`.

The lock keeps one read position, shared by every client. A record that any client reads is gone for every other client, the vendor's apps and cloud included. So a record that a callback receives never shows in the vendor app's activity. Figures that the cloud builds from uploaded records also stop at the last record an app uploaded. The lock's and the keypad's battery are such figures. A record that another client reads never reaches a callback.

The lock also keeps a count of the records no client has read. The `LOCK_EVENTS_UNREAD` (`0x09`) status poll reads the count at bytes 8 to 11, and reading it does not move the read position.

Both brands number the record types `0x00` to `0x13`, `0x20`, `0x40` and `0x80` alike. Every other type is numbered by the brand. A lock's brand is that of the app it is paired with, Yale's or August's. The lock does not report its brand over Bluetooth. Its model string does not give the brand of every lock, because the same hardware ships under both brands. The consumer knows the brand from the lock's cloud record, which the `yale` or `august` integration reads.

So the library does not take a brand. A callback decodes `LogRead.reply` with `parse_log_event_packet(response_packet, brand)` from `yalexs-ble-activity-log`. The `brand` argument is required: `Brand.YALE` or `Brand.AUGUST`. The function returns the record for the `log_type` in that brand's numbering. For a type with no decoder, it returns a plain `LogRecord` that holds the 18 bytes in `raw`.

## What a callback receives

A callback receives every reply the library reads from the log, as a `LogRead`, the `0x80` replies included. Every registered callback receives the same `LogRead` for a reply. `LogRead` is a frozen dataclass exported from `yalexs_ble`:

| Field     | Type            | What it holds                                                                                                                          |
| --------- | --------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `reply`   | `bytes`         | the 18-byte reply, unchanged                                                                                                           |
| `backlog` | `bool`          | `True` on the records of the backlog, as a later section says; `False` on every other reply, every `0x80` included                     |
| `times`   | `ExchangeTimes` | `request_written` is when the `GetLog` was written and `reply_received` is when its reply arrived, both in host seconds since 1970 UTC |

`ExchangeTimes`, `LOG_TYPE_GET_LOG_ERROR` (`0x80`) and `GET_LOG_ERROR_DIRTY_BIT` (`0x08`) are exported from `yalexs_ble` too.

Before a callback sees a reply, the library has checked that the reply is 18 bytes, that its checksum is right, and that it starts `BB 2D`.

`times` says when the library read the reply. The times are the host's `time.time()`, so a step of the host clock can put `reply_received` before `request_written`. A `GetLog` whose answer fails the checks is written again, up to three writes, and `request_written` is then the time of the last write.

The `time_stamp` field of a decoded record is a reading of the lock's clock taken when the lock wrote the record, before any read of it.

The `log_records` key of `PushLock.supported_options()` tells a consumer that the installed library passes its callbacks a `LogRead` (see [Options](options.md)). `configure()` accepts the key with a `bool` or `None`, and no library code acts on its value.

## A worked example

The example registers one callback before `start()`, so the first connection reads the records waiting in the log. The callback skips each `0x80` reply and decodes every record in the lock's brand. It prints the record with the host's time of the read and whether the record is in the backlog. After ten minutes the example removes the callback and stops.

```python
import asyncio
import logging
import time

from bleak import BleakScanner
from yalexs_ble_activity_log import Brand, parse_log_event_packet

from yalexs_ble import LOG_TYPE_GET_LOG_ERROR, LogRead, PushLock

ADDRESS = "AA:BB:CC:DD:EE:FF"
KEY = "00112233445566778899aabbccddeeff"
KEY_INDEX = 1
# The app the lock is paired with: Brand.YALE or Brand.AUGUST.
BRAND = Brand.YALE


async def on_log_read(read: LogRead) -> None:
    """Print each record with the host's time of its read."""
    if read.reply[4] == LOG_TYPE_GET_LOG_ERROR:
        return
    record = parse_log_event_packet(read.reply, BRAND)
    when = time.strftime("%H:%M:%S", time.localtime(read.times.reply_received))
    print(when, "backlog" if read.backlog else "new", record)


async def main() -> None:
    push_lock = PushLock(address=ADDRESS, key=KEY, key_index=KEY_INDEX)
    remove = push_lock.register_log_record_callback(on_log_read)
    cancel = await push_lock.start()
    scanner = BleakScanner(detection_callback=push_lock.update_advertisement)
    await scanner.start()
    await push_lock.wait_for_first_update(30)
    await asyncio.sleep(600)
    remove()
    await scanner.stop()
    cancel()


logging.basicConfig(level=logging.INFO)
asyncio.run(main())
```

A record that the lock writes while the example runs reaches the callback at the next connection, lock change or door change, as the next sections say.

## `PushLock.register_log_record_callback()`

```python
# In yalexs_ble.activity_drain, not exported.
LogRecordCallback = Callable[[LogRead], Awaitable[None]]


def register_log_record_callback(
    self, callback: LogRecordCallback
) -> Callable[[], None]: ...
```

`callback` is an async function that takes one `LogRead`. `register_log_record_callback` does not check it. A function that is not async is called with each `LogRead`. Its return value cannot be awaited, so the library logs a warning, as for a callback that raises. One callable registered twice is called twice for each reply.

`register_log_record_callback` returns the remover. Calling the remover removes that callback. A removed callback is not called again, even for the reply the library is delivering at its removal.

When the last callback is removed, the library stops reading the log. A read can already be under way when the last callback is removed. Its reply then does not reach a callback, and the lock has already removed that record from its log.

A callback registered while no other is registered starts the backlog, as the section on the backlog says.

## When the library reads the log

While at least one callback is registered, the library reads the log in a task of its own. A drain is one run of `GetLog` commands to the log's end. With no callback registered, the library does not read the log.

A drain is due:

- when a callback registers while no other is registered;
- on each new connection;
- after each change of `PushLock.lock_status` to a position the lock holds, such as locked or unlocked;
- after each change of `PushLock.door_status`.

A due drain starts at once while the `PushLock` is running and its link is up. Otherwise it starts at the next connection. On a link that is already up, the next update of the lock's status also starts a drain that is still due.

A record that the lock writes without a lock change or a door change stays on the lock until the next drain. A keypad entry of a wrong code is such a record. It reaches the callbacks at the next new connection, lock change or door change.

An advertisement does not start a drain itself. When an advertisement schedules an update with the link down, the update connects, and that connection starts a drain. With the link up, as with `always_connected` on, a drain runs only at the next lock change, door change or new connection.

The drain never connects to the lock. Each `GetLog` waits its turn as a command does, and the drain keeps that turn for one read only. So a lock command or an update can run between two reads.

A drain keeps the link up. Each read restarts the idle-disconnect timer and the keep-alive, and the first connection stays up until its drain ends.

Calling the function that `start()` returned stops the `PushLock` and cancels a running drain. A callback being awaited then sees `asyncio.CancelledError`. A read under way is cancelled too: its reply does not reach a callback, and the lock has already removed that record from its log. The callbacks stay registered.

## The backlog

The `backlog` flag tells apart two kinds of record: the records a callback missed while no callback was registered, and the records written since. When a callback registers while no other is registered, the next drain reads the unread count first. That drain then flags that many records `backlog`, or fewer when the log ends first.

The flagged records are those unread when that drain reads the count. It reads the count at once when the link is up at registration. Otherwise it reads the count at the next connection, and the backlog then includes the records written in between.

When a failed read or a lost link ends that drain early, the rest of the count is left. The next drain flags that many of its records `backlog`.

No other drain reads the count. A record that the lock writes while the link is down is read at the next connection with `backlog` set to `False`.

## How a drain ends

A drain ends when the lock answers a `GetLog` with a `GetLogError` whose dirty bit is clear. The lock sets the dirty bit while it writes a record. A `GetLogError` with the dirty bit set therefore means the log is not yet empty, and the drain reads on.

The drain reads two values from a reply, both to find the log's end: `log_type` at byte 4, and the dirty bit in byte 5 of a `GetLogError`. Every reply has the same frame:

| Bytes     | What they hold                        |
| --------- | ------------------------------------- |
| 0         | `0xBB`                                |
| 1         | `0x2D`                                |
| 2         | a header index                        |
| 3         | the checksum                          |
| 4 to 15   | the record, with `log_type` at byte 4 |
| 16 and 17 | a type field, `02 00`                 |

A `GetLogError` holds these fields in its record:

| Bytes    | What they hold                                                                                                                            |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| 4        | `log_type`, `0x80`                                                                                                                        |
| 5 and 6  | a little-endian 16-bit value: `error` in bits 0 to 2, the dirty bit in bit 3 (`GET_LOG_ERROR_DIRTY_BIT`), and `log_count` in bits 4 to 15 |
| 7        | `key_slot`                                                                                                                                |
| 8 to 11  | `dirty_bit_set_time`, a little-endian 32-bit reading of the lock's clock in seconds since 1970 UTC                                        |
| 12 to 15 | `dirty_bit_cleared_time`, in the same form                                                                                                |

Of the fields after `log_type`, the library reads only the dirty bit.

`dirty_bit_set_time` is the `time_stamp` of the first record written after the log was last emptied. `dirty_bit_cleared_time` is the lock's time at the read of the last unread record, the read that emptied the log. It is not the time of the `GetLog` that the `GetLogError` answers. The `times` of the last unread record's `LogRead` bound it.

After a change of `PushLock.lock_status` to a position the lock holds, the library allows the lock 2 s (`ACTIVITY_DRAIN_WINDOW`) to write the change's first record. Within those 2 s, a `GetLogError` whose dirty bit is clear does not end the drain, and the drain reads on. Once the drain has read a record after the change, such a `GetLogError` ends it. The callbacks receive each `GetLogError` that the drain reads on past.

## The pacing

A slow callback slows the drain rather than losing records. The callbacks are awaited one at a time, in the order they were registered, and the next `GetLog` waits for every callback.

Each `GetLog` waits 0.25 s (`COOLDOWN_TIME`) after the lock's last frame, as every command does. The drain does not add a wait of its own.

A callback that has not returned within 2 s (`LOG_RECORD_CALLBACK_WARNING_TIME`) is logged as a warning that names the callback and the reply's `log_type`, and the drain waits on. A callback that never returns blocks that drain and every later one, while lock commands and updates still run.

The drain gives up its turn while it awaits the callbacks. So a callback that takes longer than the idle-disconnect delay lets the link close, unless `always_connected` is on. The drain then ends without counting a failure and goes on at the next connection. The delay is 2.1 s on the connection of the first update (`FIRST_CONNECTION_DISCONNECT_TIME`). On every other connection it is the constructor's `idle_disconnect_delay`, 5.1 s (`DISCONNECT_DELAY`) when not given.

A callback may await a `PushLock` call, such as a command or `get_status`. The call waits its turn, and the drain waits for the callback.

## `Lock.get_log()` and `Lock.unread_event_count()`

Code that drives a `Lock` itself reads the log with the two reads the drain is built from:

```python
async def get_log(self) -> tuple[bytes, ExchangeTimes]: ...


async def unread_event_count(self) -> int: ...
```

| Read                        | Command                                       | Returns                                                                                                         |
| --------------------------- | --------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| `Lock.get_log()`            | `GetLog` (`0x2D`)                             | the reply's 18 bytes and the read's `ExchangeTimes`; the lock removes the record it returns from its unread log |
| `Lock.unread_event_count()` | the `LOCK_EVENTS_UNREAD` (`0x09`) status poll | bytes 8 to 11 of the reply as an unsigned integer; the read does not move the read position                     |

`PushLock` has neither method and does not expose its `Lock`. A `PushLock` consumer reads the count with `PushLock.get_status(StatusType.LOCK_EVENTS_UNREAD)`, which returns a `StatusReply` holding bytes 8 to 11 as an unsigned integer, with the poll's times.

A `get_log()` outside the drain takes the record from every callback, since the lock keeps one read position.

## On the locks tested

On the two Yale Unity locks tested:

- The log held 512 records. The record that overflowed it emptied the log: the 512 unread records were lost at once, and the count read 1. So records are lost when the lock writes more than 512 records between two drains. The time between two drains includes any hour in which the library stops reading the log after failures.
- A `GetLog` took about 0.61 s, so a drain of 512 records takes about 5 minutes.
- A `GetLog` made after the log was already empty was answered by a `GetLogError` with the same two times as the `GetLogError` before it. So the `times` of the later `LogRead` bound neither time.
- `error` read 2 and `log_count` read 0 on every `GetLogError`.

## Failures

A callback that raises an `Exception` loses that record, because no reply is delivered again. The library logs a warning with the traceback and the reply's `log_type`. The other callbacks still receive the reply, and the drain goes on.

A lost link ends the drain without counting a failure, and the next connection starts a drain.

A read that times out or raises a Bluetooth error or a `ResponseError` fails the drain. A `GetLog` write that fails or hangs ends the link and also fails the drain. A failed drain stays due and runs again at the next update.

The library stops reading the log for an hour (`ACTIVITY_DRAIN_FAILURE_BACKOFF`) after three failed drains in a row, and logs a warning. It also stops for an hour and logs a warning when a drain reads 128 replies (`ACTIVITY_DRAIN_MARGIN`) in a row without a `GetLogError` whose dirty bit is clear. For a drain that reads the backlog, the limit is the unread count plus 128 replies. After each such hour, the stopped drain goes on and reads up to 128 more replies.

When a drain that reads the backlog finds an unread count of 1024 or more (`UNREAD_COUNT_LIMIT`), it sends `ClearLog` and reads the count again. The lock discards the records it clears, so no callback receives them. When the second count is below 1024, the drain logs a warning and reads the backlog that count gives. If it is still 1024 or more, the drain fails with a `ResponseError`, and the next drain reads the count again.

## What raises

- `register_log_record_callback` raises nothing.
- Each call of the remover removes one registration of its callable, and the remover raises `ValueError` when none is left.
- `Lock.get_log()` and `Lock.unread_event_count()` raise `DisconnectedError` before any frame when the lock is not connected. Otherwise they raise what any command raises:
  - `TimeoutError` when the lock has not answered within 10 s (`RESPONSE_TIMEOUT`);
  - `ResponseError` after three writes whose answers each fail the checks;
  - `DisconnectedError` when the link drops;
  - a Bluetooth error that is not a disconnect, as raised;
  - `AuthError` when the read is the first command on a connection and the error means a wrong key or slot.
- A callback's error never reaches the library's caller, because the library logs it, as the section on failures says.
