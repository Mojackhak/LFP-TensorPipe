"""Read-only duration and progress estimates for the selected Build Tensor path."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

from lfptensorpipe.lfp import accelerator

from .connectivity_coordinator import _UNDIRECTED_ESTIMATOR_BY_METRIC
from .m6_reference import _split

_INDEPENDENT = ("raw_power", "periodic_aperiodic", "burst")


def workload(point, params, internal_pairs):
    """Map effective planner counts to the units in the measured reference table."""
    p = point.profile
    method = p.method
    if method == "hilbert":
        method = params.get("hilbert_filter_method", "iir")
    if p.mode and p.mode != "fixed":
        method += "_" + p.mode
    amount = point.work
    if p.metric in ("raw_power", "periodic_aperiodic"):
        amount *= p.frequencies
    elif p.metric == "burst":
        if p.method != "hilbert":
            amount *= p.frequencies / p.bands
    elif p.metric == "trgc":
        amount *= p.frequencies * internal_pairs * p.lags
    elif p.metric == "psi":
        amount *= p.series * p.frequencies / p.bands
    else:
        amount *= p.series
    if p.method == "multitaper" and p.metric not in ("periodic_aperiodic", "trgc"):
        amount *= int(params["mt_time_bandwidth_product"] - 1)
    return p.metric + "/" + method, amount


def _route(plans, slots, gpu, *, specparam_device=False):
    """Match the worker selection without initializing a GPU or a numerical library."""
    mac = accelerator.APPLE_SILICON
    if mac:
        system, filename = "mac", "tensor_metal.dylib"
    elif sys.platform == "win32":
        system, filename = "win", "tensor_cuda.dll"
    elif accelerator.LINUX_X86_64:
        system, filename = "linux", "tensor_cuda.so"
    else:
        return None, "Standard CPU", set()
    native = accelerator.native_cpu()
    if not native and not gpu:
        return system + "_standard", "Standard CPU", set()
    cpu = "ARM64 CPU" if mac else "AVX2 CPU"
    device = "Metal" if mac else "CUDA"
    device_plans = plans & {"raw_power", "connectivity"} if gpu else set()
    if gpu and specparam_device:
        device_plans.add("periodic_aperiodic")
    if mac and "connectivity" in device_plans:
        allocation = accelerator.plan_threads(plans, slots, gpu=True)
        if allocation["connectivity"] > accelerator.METAL_WINDOW_THREADS:
            device_plans.remove("connectivity")
    if not device_plans:
        return (system + "_cpu" if native else None), cpu, device_plans
    available = native and Path(accelerator.__file__).with_name(filename).is_file()
    return (system + "_gpu" if available else None), f"{cpu} + {device}", device_plans


def _duration(times, work, sizes, slots, reference_slots):
    """Scale the measured plan, retaining its nonnegative fixed part."""
    short, serial, full, wall, _ = times
    low, high = sizes
    rate = min(full / high, max(0.0, (full - short) / (high - low)))
    duration = full + (work - high) * rate
    if serial is not None and slots < reference_slots:
        # Interpolate between the observed one-slot and 75% runs in 1/slots.
        position = (reference_slots / slots - 1) / (reference_slots - 1)
        duration *= 1 + position * (serial / short - 1)
    return duration, wall - full


def _cohort_cost(estimates):
    """Share the spectral pool, retaining each metric's own output work."""
    shared = individual = 0.0
    for cost, timing in estimates:
        pool = cost * timing[4] / timing[2]
        shared = max(shared, pool)
        individual += cost - pool
    return shared + individual


def _overlap(durations):
    return sum(durations) - max(durations)


def _joint_rates(joint, measurements, method):
    """Compare simultaneous plan durations with isolated costs on the same grid."""
    wall, raw, fit, connectivity, burst = joint
    cohort = _cohort_cost(
        (data[2], data)
        for data in (
            measurements[k + "/" + method] for k in _UNDIRECTED_ESTIMATOR_BY_METRIC
        )
    )
    taper = method == "multitaper"
    isolated = {
        "raw_power": measurements["raw_power/" + method][2],
        "periodic_aperiodic": measurements[
            "periodic_aperiodic/" + ("multitaper_fixed_floor" if taper else "morlet")
        ][2],
        "burst": measurements["burst/" + ("multitaper" if taper else "iir")][2],
        "connectivity": cohort
        + measurements["trgc/" + method][2]
        + measurements["psi/" + method][2],
    }
    return {
        "raw_power": raw / isolated["raw_power"],
        "periodic_aperiodic": fit / isolated["periodic_aperiodic"],
        "burst": burst / isolated["burst"],
        "connectivity": connectivity / isolated["connectivity"],
        "overhead": wall - max(raw, fit, connectivity, burst),
        "overlap": _overlap(isolated.values()),
    }


def apply_timing(summary, *, gpu: bool):
    """Refresh only the displayed projection, leaving the scientific plan intact."""
    summary.use_gpu = gpu
    summary.runtime = None
    summary.reference = ""
    summary.basis = "Workload only"
    rows = list(summary.metrics.values())
    owners = [r.key if r.key in _INDEPENDENT else "connectivity" for r in rows]
    plans = set(owners)
    specparam = summary.metrics.get("periodic_aperiodic")
    route, summary.backend, device_plans = _route(
        plans,
        summary.slots or 1,
        gpu,
        specparam_device=bool(specparam and specparam.gpu_steps),
    )
    for row, owner in zip(rows, owners):
        row.weight = row.units = None
        row.processor = "CPU"
        if owner in device_plans:
            row.processor = "CPU + Metal" if accelerator.APPLE_SILICON else "CPU + CUDA"
    if not route or not rows or not summary.slots or not all(r.point for r in rows):
        return

    from lfptensorpipe.resources.tensor_timing import BENCHMARKS, WORK

    if route not in BENCHMARKS:
        return
    machine, slots, joint, measurements = BENCHMARKS[route]
    if any(r.timing_key not in measurements for r in rows):
        return
    summary.reference = machine
    costs, startup = [], []
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        seconds, overhead = _duration(
            measurements[row.timing_key],
            row.effort,
            WORK[row.timing_key],
            summary.slots,
            slots,
        )
        costs.append(seconds if row.effort else 0.0)
        startup.append(overhead)
        groups[row.group].append(i)

    # The shared transform is paid once. Coherence and imaginary coherence
    # also share one estimator and therefore split that estimator's share.
    for members in groups.values():
        if len(members) == 1:
            continue
        common = _cohort_cost(
            (costs[i], measurements[rows[i].timing_key]) for i in members
        )
        for i in members:
            costs[i] = common
    costs = _split(costs, [r.point for r in rows], [r.group for r in rows])
    overhead = median(startup)
    if len(plans) > 1 and summary.slots > 1:
        # Only work outside the longest branch can overlap that branch.
        isolated = defaultdict(float)
        for owner, cost in zip(owners, costs):
            isolated[owner] += cost
        rates = [
            _joint_rates(run, measurements, method)
            for run, method in zip(joint, ("morlet", "multitaper"))
        ]
        scales = [rates[row.point.profile.method == "multitaper"] for row in rows]
        share = min(
            1.0, _overlap(isolated.values()) / median(s["overlap"] for s in scales)
        )
        overhead += share * (median(s["overhead"] for s in scales) - overhead)
        costs = [
            amount * (1 + share * (scale[owner] - 1))
            for amount, owner, scale in zip(costs, owners, scales)
        ]
    total = sum(costs)
    if total <= 0:
        return
    elapsed = defaultdict(float)
    for row, owner, cost in zip(rows, owners, costs):
        row.units = cost
        row.weight = 100.0 * cost / total
        elapsed[owner] += cost
    summary.runtime = max(0.0, overhead) + max(
        max(elapsed.values()), total / summary.slots
    )
    outside = any(
        not WORK[r.timing_key][0] <= r.effort <= WORK[r.timing_key][1] for r in rows
    )
    scaling = "Extrapolated" if outside else "Scaled"
    summary.basis = (
        f"{scaling} from CLI timings at 75% CPU · Includes startup and saving · "
        "Shared work counts once"
    )
    if specparam and route.endswith("_standard"):
        summary.basis += " · Standard CPU timings predate joint fitting"
