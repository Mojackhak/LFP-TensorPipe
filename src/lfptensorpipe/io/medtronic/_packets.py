"""Recover sample-grid holes from one Percept BrainSense Streaming channel."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from itertools import pairwise
from math import ceil, floor, isfinite
from typing import Any


_CLOCK_PERIOD_MS = 65_536 * 50


def _numbers(value: Any) -> list[Decimal | None]:
    if isinstance(value, str):
        text = value.strip().removesuffix(",")
        value = text.split(",") if text else []
    if value is None:
        return []
    if not isinstance(value, list):
        return [None]
    result: list[Decimal | None] = []
    for token in value:
        try:
            number = Decimal(str(token))
            result.append(number if isfinite(number) else None)
        except (InvalidOperation, ValueError):
            result.append(None)
    return result


@dataclass(frozen=True, slots=True)
class _Batch:
    packet: int  # Last packet in this delivery, numbered from one.
    tick: int  # Unwrapped end tick in milliseconds.
    stop: int  # Exclusive end in the original waveform.
    last_size: int


def _packet_batches(
    ticks: list[Decimal | None],
    sizes: list[Decimal | None],
    sequences: list[Decimal | None],
) -> list[_Batch]:
    batches: list[_Batch] = []
    stop = epoch = 0
    for i, (clock, length) in enumerate(zip(ticks, sizes, strict=True)):
        if clock is None or clock < 0 or clock != clock.to_integral_value():
            raise ValueError(f"Invalid TicksInMses at packet {i + 1}.")
        if length is None or length <= 0 or length != length.to_integral_value():
            raise ValueError(f"Invalid GlobalPacketSizes at packet {i + 1}.")
        size = int(length)
        stop += size
        tick = int(clock) + epoch
        if batches and tick < batches[-1].tick:
            forward = tick + _CLOCK_PERIOD_MS - batches[-1].tick
            if not 0 < forward < _CLOCK_PERIOD_MS // 2:
                raise ValueError(
                    f"Unresolved backward clock at packet {i + 1}, tick {clock}."
                )
            epoch += _CLOCK_PERIOD_MS
            tick += _CLOCK_PERIOD_MS
        if i + 1 < len(ticks) and ticks[i + 1] == clock:
            if not sequences or sequences[i] is None or sequences[i + 1] is None:
                raise ValueError(
                    f"Missing packet identities at coincident tick {clock}, packet {i + 1}."
                )
            continue
        batches.append(_Batch(i + 1, tick, stop, size))
    return batches


def _missing_samples(
    periods: int, slot: Fraction, received: int, previous_size: int
) -> int | None:
    """Find the unique missing prefix before a batch of complete trailing slots.

    For a fractional sample phase f at the preceding tick (0 <= f < 1),
    a span of x sample periods contains floor(f + x) sample positions.
    Counts change only at the fractional boundaries tested below. For three
    62.5-sample slots after a 62-point packet, the expected sizes are 63,
    62 and 63. Receiving only the final 63 leaves a 125-point prefix.
    """
    min_covered = max(1, floor((received - 1) / slot) + 1)
    max_covered = min(periods, ceil((received + 1) / slot) - 1)
    total = periods * slot
    regular_previous = previous_size in (floor(slot), ceil(slot))
    possible = set()
    for covered in range(min_covered, max_covered + 1):
        prefix = (periods - covered) * slot
        for phase in {Fraction(0), slot % 1, (-total) % 1, (-prefix) % 1}:
            if regular_previous and ceil(slot - phase) != previous_size:
                continue
            missing = floor(phase + prefix)
            if floor(phase + total) - missing == received:
                possible.add(missing)
    return possible.pop() if len(possible) == 1 else None


def packet_timeline(
    entry: dict[str, Any], n_samples: int, sfreq: float
) -> tuple[tuple[tuple[int, int], ...], tuple[int, int] | None]:
    """Return sample gaps and the first delivery's end tick and sample count."""
    ticks = _numbers(entry.get("TicksInMses"))
    if not ticks:
        return (), None
    sequences = _numbers(entry.get("GlobalSequences"))
    seen = set()
    previous_tick = None
    for i, (seq, tick) in enumerate(zip(sequences, ticks), 1):
        if tick is None:
            continue
        if previous_tick is not None and previous_tick - tick > _CLOCK_PERIOD_MS // 2:
            seen.clear()
        previous_tick = tick
        if seq is None:
            continue
        if (seq, tick) in seen:
            raise ValueError(
                f"Duplicate packet {i}: GlobalSequences={seq}, TicksInMses={tick}."
            )
        seen.add((seq, tick))

    sizes = _numbers(entry.get("GlobalPacketSizes"))
    if not sizes:
        return (), None
    if len(ticks) != len(sizes) or (sequences and len(sequences) != len(ticks)):
        raise ValueError(
            f"Packet column lengths disagree: {len(ticks)} ticks, {len(sizes)} "
            f"sizes, {len(sequences)} sequence IDs."
        )
    batches = _packet_batches(ticks, sizes, sequences)
    if batches[-1].stop != n_samples:
        raise ValueError(
            f"Packet sizes sum to {batches[-1].stop}, expected {n_samples} samples."
        )
    first_delivery = (batches[0].tick, batches[0].stop)
    if len(batches) == 1:
        return (), first_delivery

    samples_per_ms = Fraction(str(sfreq)) / 1000
    cadence: Counter[int] = Counter()
    for previous, current in pairwise(batches):
        delta = current.tick - previous.tick
        nominal_samples = delta * samples_per_ms
        received = current.stop - previous.stop
        if nominal_samples >= 1 and abs(received - nominal_samples) < 1:
            cadence[delta] += 1
    if not cadence:
        raise ValueError(
            f"Cannot establish cadence from the ticks and sizes of packets 1 to {batches[-1].packet}."
        )
    most = max(cadence.values())
    modes = [p for p, count in cadence.items() if count == most]
    period = min(modes)
    if any(p % period for p in modes):
        raise ValueError(f"Ambiguous packet cadences in milliseconds: {sorted(modes)}.")

    gaps = []
    inserted = 0
    slot = period * samples_per_ms
    anchor_index = 0
    while anchor_index + 1 < len(batches):
        anchor = batches[anchor_index]
        end_index = anchor_index + 1
        batch = batches[end_index]
        if batch.tick - anchor.tick != period:
            # A delayed delivery can be followed by a short interval or a
            # larger batch. Account for these together before declaring loss.
            while end_index + 1 < len(batches):
                following = batches[end_index + 1]
                if (batch.tick - anchor.tick) % period == 0 and (
                    following.stop - batch.stop
                    <= ceil((following.tick - batch.tick) * samples_per_ms)
                ):
                    break
                end_index += 1
                batch = following
            elapsed = batch.tick - anchor.tick
            received = batch.stop - anchor.stop
            periods, remainder = divmod(elapsed, period)
            missing = None
            if not remainder:
                missing = _missing_samples(periods, slot, received, anchor.last_size)
            if missing is None or (
                missing
                and (batch.packet != anchor.packet + 1 or elapsed >= _CLOCK_PERIOD_MS)
            ):
                raise ValueError(
                    f"Unresolved packet timing after packet {anchor.packet} through {batch.packet} "
                    f"(ticks {anchor.tick} to {batch.tick}, {received} received samples)."
                )
            if missing:
                start = anchor.stop + inserted
                gaps.append((start, start + missing))
                inserted += missing
        anchor_index = end_index
    return tuple(gaps), first_delivery
