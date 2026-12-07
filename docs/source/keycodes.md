# Keycodes

A consumer stores, reads and clears a lock's PINs with five calls of `PushLock`: `get_keycode`, `set_keycode`, `clear_keycode`, `clear_all_keycodes` and `set_keycode_schedule`. This page describes the values a consumer supplies, what each call sends, the credential types, the schedules, and what each call raises.

This page is a limited, best-effort description. It is derived from static analysis of the vendor's apps, from how locks behave with credentials the apps issued, and from the results of these calls on the locks named under "What was tested on which lock". It does not promise how a lock model it does not name behaves.

## The library does not enforce the lock's capabilities

A lock holds each PIN in a numbered slot, and a slot's PIN can be limited to a schedule.

Over Bluetooth a lock does not report its slot range, its PIN length, the credential types it takes or the schedule frames it needs. The vendor's apps do not know these lock characteristics either and download them from the lock's cloud record before use.

The library writes each value into its frame as given. It checks only that the value fits its field, and it makes every check before it connects. The supply of valid values is the responsibility of the consumer that supplies each value and applies the lock's bounds:

| Argument                 | The library's check         | The consumer's part                         |
| ------------------------ | --------------------------- | ------------------------------------------- |
| `slot`                   | an `int`, 0 to `0xFFFF`     | the lock's range                            |
| `pin`                    | 1 to 14 digits              | the lock's PIN length                       |
| `credential_type`        | an `int`, 0 to `0xFF`       | the type, from the Credential types section |
| `access_type`            | an `int`, 0 to `0xFF`       | the schedule, from the Schedules section    |
| `start_time`, `end_time` | an `int`, 0 to `0xFFFFFFFF` | the schedule's two times                    |

The library applies neither the lock's bounds nor any rule the vendor's apps apply before a load. Each of them is the consumer's to apply.

These keys of the lock's cloud record give the lock's bounds and the credentials and schedules it takes:

| Key                                               | What it gives                                                                          |
| ------------------------------------------------- | -------------------------------------------------------------------------------------- |
| `pinSlotMin`, `pinSlotMax`                        | the first and the last PIN slot; a lock can number its slots from 0                    |
| `pinLength`, or `pinLengthMin` and `pinLengthMax` | the number of digits of a PIN, exact or as a range                                     |
| `masterPinSlot`                                   | the master code's slot, which these calls do not cover                                 |
| `supportsInsideDoorPinCredential`                 | the lock takes inside-door PINs, credential type `0x05`                                |
| `supportsSchedulePerUser`                         | the lock takes a user's schedule by slot, with `set_keycode_schedule`                  |
| `supportsSchedulePerCredential`                   | the lock takes one credential's schedule by slot and type, with `set_keycode_schedule` |

Before a load, the vendor's apps apply these rules:

A PIN has `pinLengthMin` to `pinLengthMax` digits when the record gives both. With `pinLengthMin` and no `pinLengthMax`, a PIN has `pinLengthMin` to the default number of digits. With no `pinLengthMin`, a PIN has exactly the default number of digits. The default is `pinLength` when it is above 0, and 5 otherwise.

PINs (`0x00`) are offered only on a lock whose record has a `keypad` block or has `integratedKeypad` true. `supportsEntryCodes` is not this gate.

A Temporary or a Recurring schedule is offered when `rtc` or `accessSchedulesAllowed` is true.

The Unity locks tested do not apply the PIN length or the keypad gate themselves. One takes 5-digit and 7-digit PINs against its record's `pinLength` of 6 and opens with them. The other has no `keypad` block in its record and takes a load, a Clear and a read as the one with a keypad does.

### Yale Home's rules

An inside-door PIN (`0x05`) must fit the record's `insideDoorPinRegex`. The app reads two parts of the regex: its first `[...]` class gives the allowed digits, and its `{N}` count gives the exact length. For example, `[1-4]{6}` would mean six digits, each 1 to 4. With no regex, or a regex with no `{N}`, the app does not accept an inside-door PIN. When it saves one, it also applies the PIN length rule above.

The app offers PINs only when it reads the lock setting `entryCodeManagementEnabled` and finds it true. Beyond the schedule rule above, it offers a Temporary or a Recurring schedule on a 400-series lock with a bridge. When the record's `uxCapabilities` has `noEntryCodeSchedule` true, it gives a PIN user the Always schedule alone.

The app refuses a new PIN that equals another user's credential of the same type on the lock. Its older PIN list compares credentials of every type. On a lock whose record has a `keypad` block, the app also refuses a PIN that equals the linked keypad's reset code, which it reads from the cloud.

### August Home's rules

August Home's older entry-code screen refuses a new PIN equal to another PIN in the cloud's list of PINs.

The same screen refuses a PIN equal to the lock's master code. It reads the master code from the cloud.

## The calls

The five calls are methods of `PushLock`:

```python
async def get_keycode(self, slot: int) -> str | None: ...


async def set_keycode(
    self,
    slot: int,
    pin: str,
    *,
    credential_type: int = 0x00,
    access_type: int = 0x80,
    start_time: int = 0,
    end_time: int = 0,
) -> None: ...


async def clear_keycode(
    self, slot: int, pin: str | None = None, *, credential_type: int = 0x00
) -> None: ...


async def clear_all_keycodes(self) -> None: ...


async def set_keycode_schedule(
    self,
    slot: int,
    credential_type: int = 0xFF,
    *,
    access_type: int = 0x80,
    start_time: int = 0,
    end_time: int = 0,
) -> None: ...
```

Each call checks its arguments before it connects, and sends its frames in order. A step completes on the reply that returns the fields of its command that the table names.

| Call                   | Frame                                                                                                                       | What the lock does                                                            | The reply returns                           | Result read                  |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- | ------------------------------------------- | ---------------------------- |
| `get_keycode`          | `UnityGetKeyCode` (`0x39`)                                                                                                  | returns the PIN in the slot                                                   | the slot                                    | yes                          |
| `set_keycode`          | 1. `KeyCode_Set` (`0x27`), with the PIN and the credential type                                                             | stages the PIN                                                                | the PIN's digits                            | no                           |
|                        | 2. `KeyCode_Access` (`0x2B`), with the schedule and the credential type                                                     | stages the schedule                                                           | the two times and the access type           | no                           |
|                        | 3. `KeyCode_Commit` (`0x2C`), with the PIN, the slot and the credential type                                                | writes the staged PIN and schedule to the slot                                | the slot and the credential type            | yes                          |
| `clear_keycode`        | `KeyCode_Clear` (`0x28`), with the slot, the credential type and the PIN field: `pin`, or seven `0xFF` when `pin` is `None` | empties the slot                                                              | nothing is compared                         | yes                          |
| `clear_all_keycodes`   | `KeyCode_ClearAll` (`0x29`), with the opcode alone                                                                          | clears the lock's PINs                                                        | nothing is compared                         | yes                          |
| `set_keycode_schedule` | one `KeyCode_Access` (`0x2B`), with the schedule, the credential type and the slot                                          | takes the schedule for the slot and the credential type; `0xFF` is every type | the two times, the access type and the slot | no: this reply has no result |

`set_keycode` does not send a `KeyCode_Clear`. A consumer that wants the slot cleared before a load calls `clear_keycode` first.

Both apps send a `KeyCode_Clear` with the credential's own PIN in its PIN field, never seven `0xFF`. Before a load the PIN field holds the PIN being loaded, and in a delete the PIN the slot holds. Whether a lock other than the Unity and the Smart Code Handle tested empties a slot for a Clear whose PIN field does not hold the slot's PIN is not established.

`get_keycode` does not take a credential type: its frame has none.

With no keyword given, `set_keycode` stores a PIN (`0x00`) that is always valid (`0x80`), and `set_keycode_schedule` sends "always" for every type (`0xFF`).

## Credential types

These are the values of the type byte that a consumer gives these calls, with the vendor's name for each. The library writes the value as given:

| Value  | The vendor's name | The credential                                                                                                                |
| ------ | ----------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `0x00` | `pin`             | a PIN typed on the lock's keypad or on a keypad linked to the lock; the default of `set_keycode` and `clear_keycode`          |
| `0x01` | `rf`              | a card or tag                                                                                                                 |
| `0x02` | `finger`          | a fingerprint                                                                                                                 |
| `0x04` | `face`            | a face                                                                                                                        |
| `0x05` | `inside_door_pin` | an inside-door PIN, on a lock with `supportsInsideDoorPinCredential`: the code typed on a Yale Smart Code Handle's own keypad |
| `0x06` | `palm`            | a palm                                                                                                                        |
| `0xFF` | `All`             | every type; the default of `set_keycode_schedule`                                                                             |

`set_keycode` and `clear_keycode` store and clear a PIN (`0x00`) or an inside-door PIN (`0x05`). The other types name a credential that `set_keycode` does not enroll (see "What the calls do not cover"); a consumer gives one to `set_keycode_schedule` for that credential's schedule.

The type is an argument of `set_keycode`, `clear_keycode` and `set_keycode_schedule` because one lock can hold codes of more than one type. A Smart Code Handle with a keypad linked to it holds a PIN for the keypad and an inside-door PIN for its own keypad, for the same user.

The library does not map a lock model to the types it takes. Which types a lock takes is in its cloud record.

## Schedules

A schedule is three fields of `KeyCode_Access`: `access_type`, `start_time` and `end_time`.

| Schedule  | `access_type`                                                        | `start_time` and `end_time`                                                                                                   | Needs                                    |
| --------- | -------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------- |
| Always    | `0x80`                                                               | 0 and 0                                                                                                                       | nothing                                  |
| Temporary | `0x81`                                                               | the start and the end as UTC epoch seconds, both given, the end not before the start                                          | the lock's clock                         |
| Recurring | a weekday mask, `0x01` to `0x7F`: Sunday is bit 0, Saturday is bit 6 | the start and the end as seconds of the day, 0 to 86399, in the `timeZone` of the lock's record, the end not before the start | the lock's clock and its time zone table |

The library checks none of this. It writes any value that fits its field.

**Which call a lock needs.** The cloud record decides:

| The lock's record                                                     | The schedule is written with                                                     | When                                                                                                                                           |
| --------------------------------------------------------------------- | -------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| any lock                                                              | `set_keycode`, in the load's own `KeyCode_Access`                                | with every load                                                                                                                                |
| `supportsSchedulePerUser`                                             | also `set_keycode_schedule(slot, …)`, credential type `0xFF`                     | after a load, with the same three values; and at a change of the user's schedule, once for each slot the user holds, with no reload of the PIN |
| `supportsSchedulePerCredential`                                       | `set_keycode_schedule(slot, credential_type, …)`, with the credential's own type | at a change of that credential's schedule                                                                                                      |
| neither `supportsSchedulePerUser` nor `supportsSchedulePerCredential` | `clear_keycode`, then `set_keycode` with the new schedule                        | at a change of the user's schedule, for each PIN the user holds                                                                                |

On a lock with `supportsSchedulePerUser`, the schedule belongs to the user: `set_keycode_schedule` gives the lock that user's schedule by slot, for every credential type at once.

Both apps report a new PIN as a failed add when its load succeeds and its per-user `KeyCode_Access` fails. The Unity lock tested has `supportsSchedulePerUser`. On that lock, a PIN loaded with the Always schedule and without `set_keycode_schedule` opens the lock at the keypad.

**The clock.** In the apps' design, a lock judges a Temporary or a Recurring schedule by its own clock. Whether a lock refuses a PIN outside the schedule's window is not established. No keycode call reads or writes the clock; `sync_rtc()` sets it to the host's time. The apps set the clock on every lock.

A Recurring schedule also needs the lock's time zone table. `set_timezone_info` writes the table's 12 bytes as given. Their values come from the vendor's cloud and their encoding is not established, so no consumer can produce a table yet. On a lock with `rtc`, the apps write the table for the phone's time zone when they sync the lock.

**Nothing reads a schedule back.** No command returns a slot's schedule, and `get_keycode` returns the PIN alone. The consumer keeps its own record.

**Nothing clears a slot when a schedule ends.** The consumer calls `clear_keycode`.

## A worked example

The script loads a new PIN with a Temporary schedule on a lock whose cloud record has `supportsSchedulePerUser`, then deletes it. `SLOT` is the record's `pinSlotMax`, as "Slots shared with the vendor's apps and cloud" recommends. `PIN` is the consumer's, inside the bounds the lock's record gives. `SCHEDULE_PER_USER` is the record's `supportsSchedulePerUser`. The two times are computed from the current time.

```python
import asyncio
import contextlib
import logging
import time

from bleak import BleakScanner

from yalexs_ble import KeycodeError, PushLock

# The lock's Bluetooth address, its offline key and that key's slot, as PushLock
# takes them. The offline key is the 16-byte key the vendor's cloud issues for the
# lock, in hex.
ADDRESS = "AA:BB:CC:DD:EE:FF"
KEY = "00112233445566778899aabbccddeeff"
KEY_INDEX = 1
# SLOT is the cloud record's pinSlotMax, and PIN is the consumer's.
SLOT = 100
PIN = "123456"
# The cloud record's supportsSchedulePerUser.
SCHEDULE_PER_USER = True


async def main() -> None:
    # Make a new connection to the lock. The scanner passes the lock's advertisements
    # to the PushLock, and the PushLock's first update connects to the lock.
    # A consumer that already runs a PushLock for the lock uses that one instead.
    push_lock = PushLock(address=ADDRESS, key=KEY, key_index=KEY_INDEX)
    cancel = await push_lock.start()
    scanner = BleakScanner(detection_callback=push_lock.update_advertisement)
    await scanner.start()
    await push_lock.wait_for_first_update(30)

    start = int(time.time())
    end = start + 24 * 60 * 60
    # Set the lock's clock to the host's time: the schedule needs the clock.
    await push_lock.sync_rtc()
    # Clear first and ignore a refusal: the load runs whatever the Clear answers.
    with contextlib.suppress(KeycodeError):
        await push_lock.clear_keycode(SLOT, PIN)
    # Load the PIN: KeyCode_Set, KeyCode_Access with the schedule, KeyCode_Commit.
    await push_lock.set_keycode(
        SLOT, PIN, access_type=0x81, start_time=start, end_time=end
    )
    # With supportsSchedulePerUser, also send the schedule for every type (0xFF).
    if SCHEDULE_PER_USER:
        await push_lock.set_keycode_schedule(
            SLOT, access_type=0x81, start_time=start, end_time=end
        )

    # Delete the PIN: the Clear empties the slot.
    await push_lock.clear_keycode(SLOT, PIN)
    # Stop the scanner and the PushLock.
    await scanner.stop()
    cancel()


logging.basicConfig(level=logging.INFO)
asyncio.run(main())
```

`sync_rtc()` sets the lock's clock to the host's time, because the schedule needs the clock. The first `clear_keycode` sends a `KeyCode_Clear` with the PIN, and the script ignores a `KeycodeError` from it, because the load runs whatever the Clear answers. `set_keycode` sends `KeyCode_Set`, then `KeyCode_Access` with the Temporary schedule, then `KeyCode_Commit`. On a lock with `supportsSchedulePerUser`, `set_keycode_schedule` then sends one `KeyCode_Access` with the same three values for every credential type (`0xFF`). The last `clear_keycode` empties the slot.

An inside-door PIN is the same sequence with `credential_type=0x05` in both `clear_keycode` calls and in `set_keycode`.

## Reading a slot

`get_keycode` returns the digits in the PIN field of the lock's reply as a string, and `None` for a PIN field of seven `0xFF`. A PIN field that is not digits followed by `0xF` padding raises `ValueError` (see "What raises").

What a lock returns for a slot nobody has written depends on the lock. The Unity locks tested and a YRD256 with an MD-01 module return a PIN field of seven `0xFF`, and `get_keycode` returns `None`. A Yale Smart Code Handle returns a PIN field of seven `0x00`, and `get_keycode` returns `"00000000000000"`.

On a Smart Code Handle, a read alone cannot tell a slot nobody has written from a slot that holds a PIN of fourteen zeros, because `get_keycode` returns `"00000000000000"` for both. `set_keycode` sends a PIN of fourteen zeros to any lock.

A read past the top of a lock's range does not give the range. The Unity locks tested answer it as they answer an empty slot.

## Slots shared with the vendor's apps and cloud

The slot of every PIN the vendor's apps load comes from the cloud. Neither Yale Home nor August Home reads the lock's slots, a capacity or a slot count before a load, on any lock model.

Yale Home sends a `KeyCode_Clear` at the cloud's slot before every load. On the Unity lock tested, a Clear empties the slot even when its PIN field does not hold the slot's PIN. So a Yale Home load at a slot a consumer used removes the consumer's PIN.

On the Unity lock tested, a load with no Clear replaces the slot's PIN. August Home loads a changed PIN with no Clear. Whether any lock refuses a load with `KEYCODE_SLOT_IN_USE` (`0x45`) is not established. So on the Unity lock tested, a consumer's load at a slot the app uses replaces the user's PIN.

On the Unity lock tested, a load of a PIN that another slot holds is refused with `KEYCODE_EXISTING_KEY` (`0x06`). So on that lock, a consumer's PIN and a user's PIN cannot have the same digits.

Over Bluetooth a consumer cannot tell whether a slot is in use. `get_keycode` does not see a PIN the cloud has issued and not yet loaded. What it returns at a slot that holds an inside-door PIN, a card, a fingerprint, a face or a palm is not established for any lock. Whether a PIN and an inside-door PIN can share a slot number is not established either.

The cloud appears to allocate the app's PINs from the bottom of the range up. This was seen with Yale Home on two locks. On a Unity lock, the app's PIN is at slot 1, a PIN added in the app at slot 2, and a 10-digit PIN associated with a keypad fingerprint at slot 9. So the cloud's slots are not one block. On a Doorman Classic with the Yale Access Module, the app's first codes are at slots 0 and 1. No allocation by August's cloud has been seen.

We recommend that a consumer load its own PINs from `pinSlotMax` down, as far as possible from the slots the app uses.

`clear_all_keycodes` sends `KeyCode_ClearAll` (`0x29`). It clears the lock's PINs: those the vendor's apps and cloud loaded, as well as the consumer's own. Whether it clears every credential slot or only the PINs is not established.

`clear_all_keycodes` does not change the cloud, which still lists the PINs removed from the lock. When Yale Home syncs the lock, it sends a PIN again only while the PIN's state in the cloud is pending, so a PIN already loaded stays off the lock until it is added again in the app.

Both apps send `KeyCode_ClearAll` at some actions, so those actions also clear the consumer's PINs. Yale Home sends it at these actions:

- keypad connection, keypad disconnect and the Smart Keypad 2 reset;
- the keypad settings, after the keypad's reset code;
- the "Entry Code Management" choice;
- module enrollment and unenrollment;
- a factory reset, and the firmware update's factory reset;
- the Unity lost-key reload, which then reloads only the cloud's PINs.

August Home sends it from ten screens and steps.

## What was tested on which lock

| Lock                                                                                     | What ran                                                                                                                                                                                      | What the lock did                                                                                                                                                   |
| ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Yale Unity Entrance Lock (firmware 2.1.0), with a Yale Smart Keypad 2 linked and without | `get_keycode`, `set_keycode` and `clear_keycode` with a PIN (`0x00`) and the always-valid schedule; a load with and without a Clear first; `set_keycode_schedule` with `0x80` and type `0xFF` | every step answered. A Clear answers success whatever its PIN field holds. A Clear past the top slot is refused with `NO_BUFS` (`0x39`).                            |
| Yale Doorman Classic with the Yale Access Module                                         | `set_keycode` with a Temporary schedule (`0x81`)                                                                                                                                              | the lock accepts the frames; its slots number from 0                                                                                                                |
| Yale Smart Code Handle (firmware 3.1.1)                                                  | `set_keycode` and `clear_keycode` with `0x00` and with `0x05`                                                                                                                                 | a PIN stored with `0x00` is stored and read back, and the handle's own keypad does not accept it; with `0x05` the keypad accepts it; a Clear with `0x05` removes it |
| Yale YRD256 with the Yale Access module (MD-01)                                          | `get_keycode`, `set_keycode` and `clear_keycode` with a PIN and the always-valid schedule                                                                                                     | the three calls work; an empty slot reads seven `0xFF`                                                                                                              |

The Unity lock's loads ran with the reply checks of the table under "The calls", and each reply returned the fields its step compares.

The Doorman Classic's, the Smart Code Handle's and the YRD256's runs completed each step on the first reply with the command's opcode. They do not show that those locks return the fields a step compares; a lock that does not return them ends the step in `TimeoutError`.

A Recurring schedule has run on no lock. A Temporary schedule has run in `set_keycode` only.

`clear_all_keycodes` has run on no lock.

## What the calls do not cover

The calls do not cover two things:

- **The master code.** Its `KeyCode_Set` and `KeyCode_Access` also hold the slot, and `set_keycode` does not write the slot in those two frames.
- **Credentials enrolled at the lock.** A card, a fingerprint, a face or a palm is enrolled and deleted with other commands, which the library does not have. A 400-series lock's fingerprint (`0x02`) is the exception: it is enrolled with `KeyCode_Set`, `KeyCode_Access` and `KeyCode_Commit`, and deleted with `KeyCode_Clear`. Its Set, Access and Commit hold a two-byte slot. Its Set, Commit and Clear hold a PIN field of seven `0x00`. Its Commit waits for the finger. `set_keycode` does not send that sequence. On a lock with `supportsSchedulePerUser` or `supportsSchedulePerCredential`, such a credential's schedule is still written with `set_keycode_schedule`.

## What raises

| When                                                                                                     | The call                                                                                                                                                                                                                                                |
| -------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| a `slot`, `pin`, `credential_type` or schedule value does not fit its field                              | raises `ValueError` before it connects, and nothing is sent                                                                                                                                                                                             |
| a `slot`, a `credential_type` or a schedule value is a `bool` or not an `int`, or a `pin` is not a `str` | raises `TypeError` before it connects, and nothing is sent                                                                                                                                                                                              |
| the `PushLock` is not running, or is stopped while the call makes its first connection                   | raises `NotRunningError`, and nothing is sent                                                                                                                                                                                                           |
| the `PushLock` is stopped during the call, after its first connection                                    | raises `ResultUnknownError`                                                                                                                                                                                                                             |
| the lock's reply to `UnityGetKeyCode` holds a PIN field that is not digits followed by `0xF` padding     | `get_keycode` raises `ValueError` after the read, and the link is kept                                                                                                                                                                                  |
| the lock refuses a `KeyCode_Clear`, a `KeyCode_ClearAll`, a `KeyCode_Commit` or a `UnityGetKeyCode`      | raises `KeycodeError`: `command` is the `Commands` member of the refused command, and `error` is the result the lock returned: an `OperationError` member, or the `int` when `OperationError` has no member for it                                      |
| the lock does not answer a step within `RESPONSE_TIMEOUT` (10 s), or answers with other fields           | raises `TimeoutError`, whose message says "no matching" only when a reply with other fields arrived; the link is kept and nothing is sent again                                                                                                         |
| the link is lost during the call                                                                         | the library runs the whole call again, up to four attempts                                                                                                                                                                                              |
| every attempt fails                                                                                      | raises the last attempt's error: `DisconnectedError` for a lost link or a failed authentication, `ResponseError` for a reply that failed validation on three writes of one frame, and otherwise one of bleak-retry-connector's `BLEAK_RETRY_EXCEPTIONS` |
| authentication fails for the fifth time in a row, counted across calls and the `PushLock`'s updates      | raises `AuthError` at once, even on the call's first attempt                                                                                                                                                                                            |
| the connection does not find the lock, or times out                                                      | raises `BleakNotFoundError`, and the call is not run again                                                                                                                                                                                              |

`set_keycode_schedule` never raises `KeycodeError`, because its reply has no result.

A load can be refused with `KEYCODE_EXISTING_KEY` (`0x06`), `KEYCODE_NOSPACE` (`0x07`), `KEYCODE_TIMEOUT` (`0x08`) or `KEYCODE_SLOT_IN_USE` (`0x45`). August Home reports a Commit refused with `NACK` (`0x3B`) or `KEYCODE_TIMEOUT` as a duplicate PIN when the master code at `masterPinSlot` equals the PIN.

**The known limit.** A reply that arrives after its step timed out can answer a later call's step of the same command. The reply answers that step when it arrives during the step's wait and it returns the fields the step compares. A late `KeyCode_Clear` or `KeyCode_ClearAll` reply answers any such step, because those steps compare nothing. A call that takes a late Clear, ClearAll, Commit or Get reply reports the earlier command's result, and `get_keycode` then returns the earlier read's PIN.
