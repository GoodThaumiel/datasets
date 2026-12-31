"""Choose equal successful-update counts for the two fixed training windows.

Use measured wall seconds per *successful optimizer update* in arm order.
Include skipped attempts and gradient accumulation in the elapsed time. Use
conservative measurements under the planned concurrency. Fixed overheads
(validation, launches, checkpoint I/O and switches) share a separate reserve.
This is a planning tool, not a scheduler. Enforce the H24/H52 cutoff separately.
Pass the verified immutable --start-utc on every live invocation. A plan before
the opening time is only a forecast. The caller must check the system clock
against its persisted time watermark across invocations and reject rollbacks.
"""
import argparse
import json
import math
import re
from datetime import datetime, timedelta, timezone
from fractions import Fraction


# Start, hard end, CLI order, synchronization barriers and allowed total steps.
PLANS = {
    "selector": (12, 24, ("S1", "S2", "S3", "S4"),
                 (("S1", "S3"), ("S2", "S4")), (1000, 500, 250, 100)),
    "joint": (36, 52, ("J0", "J1"), (("J0",), ("J1",)), (1125, 750, 500, 250)),
}


def positive(value):
    """Use decimal arithmetic for deadlines and round conservatively to seconds."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Expected a numeric value") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError("Rates, margins and hours must be finite and positive")
    return Fraction(str(value))


def utc(value):
    if not isinstance(value, str) or not re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
            r"(?:\.[0-9]{1,6})?(?:Z|\+00:00)", value):
        raise ValueError("Expected UTC such as 2026-01-02T03:04:05Z")
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def wall_clock(start, end, start_utc, now_utc):
    origin = utc(start_utc)
    current = datetime.now(timezone.utc) if now_utc is None else utc(now_utc)
    if current < origin:
        raise ValueError("Current UTC is earlier than the immutable run start")
    try:
        opening = origin + timedelta(hours=start)
        cutoff = origin + timedelta(hours=end)
    except OverflowError as exc:
        raise ValueError("Window exceeds the supported UTC date range") from exc
    # Time before opening cannot be borrowed. Floor to full usable seconds.
    remaining = max(timedelta(), cutoff - max(opening, current))
    phase = "before" if current < opening else "open" if current < cutoff else "expired"

    def stamp(t):
        return t.isoformat().replace("+00:00", "Z")

    return dict(start_utc=stamp(origin), now_utc=stamp(current),
                open_utc=stamp(opening), cutoff_utc=stamp(cutoff), phase=phase,
                source="system" if now_utc is None else "offline",
                wall_seconds=remaining.days * 86400 + remaining.seconds)


def plan(mode, seconds_per_update, *, reserve_hours=2, margin=0.2,
         remaining_hours=None, completed=None, cap=None, start_utc=None, now_utc=None):
    """Estimate remaining work. A restart never raises the previous step target."""
    if mode not in PLANS:
        raise ValueError("Expected selector or joint")
    start, end, arms, waves, levels = PLANS[mode]
    if len(seconds_per_update) != len(arms):
        raise ValueError("Supply one time per arm in order: " + " ".join(arms))
    rates = dict(zip(arms, map(positive, seconds_per_update)))
    reserve = math.ceil(3600 * positive(reserve_hours))
    multiplier = 1 + positive(margin)
    if cap is not None and (type(cap) is not int or cap not in levels):
        raise ValueError("The step cap must be a tier for this mode")
    if now_utc is not None and start_utc is None:
        raise ValueError("--now-utc requires --start-utc")
    if completed is not None and (cap is None or (start_utc is None and remaining_hours is None)):
        raise ValueError("On restart supply --cap and either --start-utc or --remaining-hours")
    if remaining_hours is None:
        remaining_hours = end - start
    hours = positive(remaining_hours)
    if start_utc is None and hours > end - start:
        raise ValueError("Remaining time must not extend the fixed window")
    available = math.floor(3600 * hours)
    metadata = {}
    if start_utc is not None:
        clock = wall_clock(start, end, start_utc, now_utc)
        available = min(available, clock["wall_seconds"])
        metadata["clock"] = clock
    if cap is None:
        cap = levels[0]
    if completed is None:
        completed = [0] * len(arms)
    if len(completed) != len(arms) or any(
            type(x) is not int or x < 0 or x > cap for x in completed):
        raise ValueError("Completed counts must be integers in [0, cap], one per arm")
    done = dict(zip(arms, completed))
    candidates = []
    for target in levels:
        if target > cap or target < max(completed):
            reason = "above_cap" if target > cap else "below_completed"
            candidates.append(dict(target_steps=target, feasible=False, reason=reason))
            continue
        left = {arm: target - done[arm] for arm in arms}
        times = {arm: math.ceil(left[arm] * rates[arm] * multiplier) for arm in arms}
        wave_times = [max(times[arm] for arm in wave) for wave in waves]
        slack = available - reserve - sum(wave_times)
        candidates.append(dict(target_steps=target, feasible=slack >= 0,
                               remaining_steps=left, arm_seconds=times,
                               wave_seconds=wave_times, slack_seconds=slack))
    best = next((r for r in candidates if r["feasible"]), None)
    return dict(mode=mode, start_hour=start, cutoff_hour=end, waves=waves,
                seconds_per_update={k: float(v) for k, v in rates.items()},
                available_seconds=available, reserve_seconds=reserve,
                margin=float(multiplier - 1), cap=cap, completed=done,
                target_steps=best["target_steps"] if best else None,
                status="ok" if best else "no_feasible_tier", candidates=candidates, **metadata)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=PLANS)
    parser.add_argument("--seconds-per-update", required=True, nargs="+",
                        help="Wall seconds per successful update, S1 S2 S3 S4 or J0 J1")
    parser.add_argument("--reserve-hours", default="2", help="Fixed overhead remaining (default 2)")
    parser.add_argument("--margin", default="0.2", help="Fraction added to training time (default 0.2)")
    parser.add_argument("--start-utc", help="Verified immutable first run start, e.g. 2026-01-02T03:04:05Z")
    parser.add_argument("--now-utc", help="Offline tests only. Default: current system UTC")
    parser.add_argument("--remaining-hours", help="Further limit on time left before reserve")
    parser.add_argument("--completed", type=int, nargs="+",
                        help="Successful updates in the resumed checkpoints, same arm order")
    parser.add_argument("--cap", type=int, help="Previous total step tier, mandatory with --completed")
    args = parser.parse_args(argv)
    try:
        result = plan(**vars(args))
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["target_steps"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
