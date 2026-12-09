# Options

A consumer of yalexs-ble, such as an integration, sets each `PushLock`'s options with `configure()` before `start()`. This page says why the consumer sets them, how the call stays compatible as the consumer and the library change, and how to use it.

## Why the consumer sets the options

The consumer knows the lock: its brand, its model, and what it has, such as a door sensor, a keypad or the Unity parameters. In Home Assistant the consumer is the `yalexs_ble` integration, which knows each lock from its user's choices. In a designed flow, not yet built, it also learns each lock from the cloud's record of the lock, which the `yale` and `august` integrations read.

The brand is the consumer's to know, and going forward the library does not infer it. In this version `LockInfo.brand` and `PushLock.brand` still infer the brand from the model, and a later PR removes them. Until then, `PushLock.brand` returns the brand that `LockInfo.brand` gives for the model, otherwise the `brand` given to the constructor, otherwise August.

The consumer passes the behavior it expects down to the library with `configure()`, and the library operates the lock as configured. The library already leaves the meaning to the consumer for the lock's parameters and status: `set_parameter` writes the value the consumer gives, and `get_status` returns a `StatusReply` with the value the lock reports. For the lock (`0x02`), door (`0x2E`), door-and-lock (`0x2F`) and battery (`0x0F`) status types, the library also updates the published lock state from the reply.

With `configure()`, the library does not infer a lock's characteristics from its model: the consumer's values decide. The one exception is a safety check: the library never sends a door request to August's first- and second-generation locks, `ASL-01` and `ASL-02`, even with `door_sense` set to `True`, because they have no door sensor. `NO_DOOR_SENSE_MODELS` lists those two models. For backward compatibility, `door_sense` or `battery_reporting` at `None` falls back to the model's default, `LockInfo.door_sense` or `LockInfo.battery_reporting`, so that an integration that does not pass options behaves as before.

## Compatibility

A consumer passes `configure()` a message, a mapping of keys to values, and the call is compatible both ways.

- A string key this version does not know comes back in the `ConfigureReport`'s `ignored` set, and the call does not raise for it.
- On a new `PushLock`, a key the consumer leaves out keeps its default.
- On the same `PushLock`, a later `configure()` call that leaves a key out keeps the value the key holds: a missing key means no change.

So the consumer and the library can each add or remove a key without breaking the other.

A consumer reads what the library holds from these:

| Call or property                                    | Returns                                                                                                            |
| --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `PushLock.supported_options()`                      | the keys this version knows; it is a classmethod, so a consumer can call it before it creates a `PushLock`         |
| `PushLock.configure_report`                         | the `ConfigureReport` of the last `configure()` call that returned, or `None` before any call                      |
| `PushLock.options`                                  | a new dict of each key `supported_options()` names and each unknown key a call gave, with the value each holds now |
| `PushLock.door_sense`, `PushLock.battery_reporting` | the answers the library acts on                                                                                    |

A `ConfigureReport`'s `accepted` set holds the keys passed that this version knows, whether or not a value takes effect.

## The keys

Every key takes `True`, `False` or `None`. `None` restores the value the key held before the first `configure()` call on that `PushLock`: the constructor's `always_connected` argument for `always_connected`, and the library's default for every other key.

The library acts on four keys:

| Key                 | `True`                                                                                                                                                                                                     | `False`                                                                                                             | Default                                                             |
| ------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| `activity_count`    | polls the activity log's unread count at most once every 15 minutes after the first update cycle, and publishes every count it reads, the activity log drain's included, in `LockState.unread_event_count` | the library does not poll the count every 15 minutes or publish one; a consumer can still poll it with `get_status` | the same as `False`                                                 |
| `always_connected`  | keeps the link to the lock up: no idle disconnect, a keep-alive, a reconnect after a drop, and a battery poll every 10 minutes while `PushLock.battery_reporting` is `True`                                | disconnects after an idle delay                                                                                     | the constructor's `always_connected` argument, `False` unless given |
| `battery_reporting` | polls the lock's battery on any model                                                                                                                                                                      | the library does not send battery requests; a consumer can still send one with `get_status`                         | polls unless the model is on `NO_BATTERY_SUPPORT_MODELS`            |
| `door_sense`        | asks the lock for the door's state in one request with the lock's state, unless the model is on `NO_DOOR_SENSE_MODELS`                                                                                     | the library does not ask for the door's state; a consumer can still ask with `get_status`                           | asks unless the model is empty or on `NO_DOOR_SENSE_MODELS`         |

A door state the lock pushes, and a battery reading above 3.0 V, update the published lock state whatever the option says.

Before the lock info is read, `PushLock.door_sense` and `PushLock.battery_reporting` each return the option's value, or `False` when the option is `None`. Once the lock info is read, the model decides an option left at `None`, and `door_sense` returns `False` for a model on `NO_DOOR_SENSE_MODELS` whatever the option says.

No library code acts on the other six keys. `PushLock.options` returns each one's value, `None` by default, and a key's acceptance tells a consumer that the installed library has the key's calls:

| Key                | Calls on `PushLock`                          |
| ------------------ | -------------------------------------------- |
| `clock`            | `sync_rtc`, `set_rtc`, `set_timezone_info`   |
| `parameters`       | `get_parameter`, `set_parameter`             |
| `secure_mode`      | `securemode`                                 |
| `status`           | `get_status`                                 |
| `unity_parameters` | `get_unity_parameter`, `set_unity_parameter` |
| `unlatch`          | `unlatch`                                    |

A key that names calls never names more: a call added later gets a key of its own. A key is removed when any of its calls is, and a new key then names the calls that remain.

## A worked call

The consumer calls `configure()` before `start()`, and reads the two answers once the first update has read the lock info.

```python
import asyncio
import logging

from bleak import BleakScanner

from yalexs_ble import PushLock

ADDRESS = "AA:BB:CC:DD:EE:FF"
KEY = "00112233445566778899aabbccddeeff"
KEY_INDEX = 1


async def main() -> None:
    push_lock = PushLock(address=ADDRESS, key=KEY, key_index=KEY_INDEX)
    report = push_lock.configure(
        {
            "always_connected": True,
            "battery_reporting": None,
            "door_sense": True,
            "secure_mode": True,
        }
    )
    print("securemode call:", "secure_mode" in report.accepted)

    cancel = await push_lock.start()
    scanner = BleakScanner(detection_callback=push_lock.update_advertisement)
    await scanner.start()
    await push_lock.wait_for_first_update(30)
    # Both answers can change when the lock info is read, so they are read now.
    print("door sensor:", push_lock.door_sense)
    print("battery poll:", push_lock.battery_reporting)
    await scanner.stop()
    cancel()


logging.basicConfig(level=logging.INFO)
asyncio.run(main())
```

The call returns a `ConfigureReport` whose `accepted` set holds the four keys and whose `ignored` set is empty, and logs this line at INFO:

```text
AA:BB:CC:DD:EE:FF: Configured options: always_connected=True, battery_reporting=None, door_sense=True, secure_mode=True; ignored none
```

## What raises

`configure()` raises in three cases:

- `RuntimeError` while the `PushLock` is running, so the call goes before `start()`.
- `TypeError` for a key that is not a `str`.
- `TypeError` for a known key whose value is not a `bool` or `None`; the value of a key this version does not know is not checked.

A call that raises changes nothing: it stores none of the values, an unknown key's included, and leaves `PushLock.configure_report` as it was, because every check runs before any value is stored.
