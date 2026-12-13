"""Draw the five original and aligned timing comparisons in Figure S19."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from paper.pd.validation import alignment_replay as replay
from paper.pd.viz import defaults as pub


def _timing(ax, title, ticks, *, limits, guides=(), labels=None):
    ax.set_xticks(ticks, labels or [f"{t:g}" for t in ticks])
    ax.set_xlim(limits)
    if title:
        pub.place_per_axis_xlabel_edge_gap(ax.figure, ax, title, gap_mm=1.03)
    for x in guides:
        ax.axvline(x, color="0.45", lw=0.5, ls=(0, (1, 2)), zorder=0)


def _plot(group, data):
    manifest, checks, tensor, times = replay._load_inputs(data)
    raw = next(replay._recording_clocks(group, manifest, data / "annotations.csv"))
    step = manifest["decimation"]
    unwarped = None
    with np.load(data / "alignment_outputs.npz", allow_pickle=False) as outputs:
        runs = replay._runs(group, manifest, checks, outputs)
        baseline = next(r for r in runs if r.name == "baseline")
        _, aligned, axis = replay._check_run(
            raw, replay.METHODS[group], baseline, tensor, times, step
        )
        if group == "line_up_key_events":
            original = next(r for r in runs if r.name == "original_timing")
            _, unwarped, _ = replay._check_run(
                raw, replay.METHODS[group], original, tensor, times, step
            )

    source = tensor[0, 0]
    values = aligned[:, 0, 0]
    rate = raw.info["sfreq"]
    dt = step / rate
    fig = plt.figure(figsize=(80 / 25.4, 43 / 25.4), dpi=pub.DPI)
    left, right = [fig.add_axes([(10 + 33 * i) / 80, 8 / 43, 30 / 80, 25 / 43]) for i in range(2)]
    for ax, label in zip((left, right), ("Original timing", "Aligned timing")):
        pub.style_1d_axis(ax)
        ax.tick_params(length=2)
        pub.add_opaque_top_strip(fig, ax, label)
    right.tick_params(labelleft=False)

    epochs = baseline.expected_epochs
    params = baseline.parameters
    truth = baseline.truth[:, 0, 0]
    colors = pub.NPG_PALETTE[:2]
    reference = dict(color="0.2", lw=1, ls=(0, (3, 2)))
    legend_ax, loc = right, "upper left"
    ylabel = "Tensor value (a.u.)"
    yticks, limits = range(1, 6), (0.7, 6.1)
    indices = (0, 1)
    seam = None

    if group == "stitch_trials":
        origin = epochs[0][0]
        start = origin // step - round(0.14 / dt)
        end = origin // step + round(4 / dt) + 1
        left.step(
            times[start:end] - origin / rate, source[start:end], where="post", color="0.55", lw=0.6
        )
        # The third interval intersects BAD and is absent from the stitched result.
        rejected = checks["bad_exclusion_disabled"]["merged_segments_raw_samples"][-1]
        left.axvspan(*((np.asarray(rejected) - origin) / rate), color="#E1E5E7", lw=0)
        for (a, b), color in zip(epochs, colors):
            window = slice(a // step, b // step)
            left.plot(times[window] - origin / rate, source[window], color=color, lw=1)
        seam = (epochs[0][1] - origin) / rate
        labels = ("First segment", "Second segment")
        _timing(left, "Original time (s)", [0, 1, 2, 3, 4], limits=(-0.14, 4.04))
        _timing(
            right,
            "Stitched time (s)",
            [0, seam / 2, seam, len(axis) * dt],
            limits=(-0.03, 1.23),
            guides=[seam],
            labels=["0", "0.36", "0.72", "1.20"],
        )
        yticks, limits = [2, 5, 8, 10], (1, 11)
        loc = "center right"
    elif group == "clip_around_event":
        a, b = epochs[-1]
        duration = (b - a) / rate
        lo = a // step - round(params["pad_left"] / dt)
        hi = b // step + round(params["pad_right"] / dt)
        x = times[lo:hi] - a / rate
        y = source[lo:hi] * 1000
        left.plot(x, y, color="0.55", lw=0.6)
        cut = duration - params["anno_right"]
        left.axvspan(params["anno_left"], cut, color="#ECEEEF", lw=0)
        for row in raw.annotations:
            if row["description"].startswith("BAD") and a / rate < row["onset"] < b / rate:
                start = row["onset"] - a / rate
                left.axvspan(start, start + row["duration"], color="0.73", lw=0)
        seam = params["pad_left"] + params["anno_left"]
        windows = (slice(0, round(seam / dt)), slice(round((params["pad_left"] + cut) / dt), None))
        for region, color in zip(windows, colors):
            left.plot(x[region], y[region], color=color, lw=1)
        labels = ("Left window", "Right window")
        _timing(
            left,
            "Time from onset (s)",
            [-params["pad_left"], 0, duration / 2, duration],
            limits=(-0.28, 1.18),
        )
        _timing(
            right,
            "Clip time (s)",
            [0, seam, len(axis) * dt],
            limits=(-0.018, 0.658),
            guides=[seam],
            labels=["0", "0.360", "0.648"],
        )
        values, truth = values * 1000, truth * 1000
        ylabel = "Tensor value (10⁻³ a.u.)"
        yticks, limits = [316, 319, 322], (315, 324)
        loc = "center right"
    elif group == "cue_response":
        cue = params["cue_response"]
        pre, target, post = cue["pre_cue_s"], cue["response_target_s"], cue["post_response_s"]
        onsets = dict(zip(raw.annotations.description, raw.annotations.onset))
        rts = []
        for pair, color in zip(cue["event_pairs"], colors):
            a, b = onsets[pair["cue_label"]], onsets[pair["response_label"]]
            rts.append(b - a)
            signal = source[round((a - pre) / dt) : round((b + post) / dt)]
            left.plot(np.arange(signal.size) * dt, signal, color=color, lw=1)
        labels = [f"{t:.3f} s RT" for t in rts]
        _timing(
            left,
            "Source time (s)",
            [0, pre, pre + rts[0], pre + rts[1], pre + rts[1] + post],
            limits=(-0.025, 1.268),
            guides=[pre],
        )
        _timing(
            right,
            "Aligned time (s)",
            [0, pre, pre + target, pre + target + post],
            limits=(-0.02, 1.032),
            guides=[pre, pre + target],
        )
        markers = ([0, 4, 10, 16, 21, 26, 30, 36, 41], [2, 7, 12, 18, 24, 28, 33, 39])
    else:
        indices = (-2, -1) if unwarped is not None else (0, 2)
        labels = []
        for i, color in zip(indices, colors):
            a, b = epochs[i]
            labels.append(f"{(b - a) / rate:.3f} s epoch")
            if unwarped is not None:
                left.plot(axis, unwarped[i, 0, 0], color=color, lw=1)
            else:
                signal = source[a // step : b // step]
                left.plot(np.arange(signal.size) * dt, signal, color=color, lw=1)
        if unwarped is not None:
            anchors = sorted(map(float, params["anchors_percent"]))
            for ax in (left, right):
                _timing(ax, "", anchors, limits=(-2, 102), guides=anchors[1:-1])
            left.plot(axis, truth[-1], **reference)
            pub.place_per_axis_xlabel_edge_gap(fig, [left, right], "Cycle phase (%)", gap_mm=1.03)
            legend_ax, limits = left, (0.7, 7.6)
            markers = (
                [0, 10, 18, 33, 46, 56, 68, 81, 93, 100],
                [4, 14, 26, 39, 50, 62, 74, 87, 97],
            )
        else:
            markers = ((0, 20), (10, 20))
            _timing(left, "Elapsed time (s)", [0, 1, 2], limits=(-0.035, 2.04))
            _timing(right, "Stacked phase (%)", [0, 50, 100], limits=(-2, 102))

    for ax in (left, right):
        ax.set(yticks=yticks, ylim=limits)
    pub.place_per_axis_ylabel_edge_gap(fig, left, ylabel)
    # Draw each side of a join separately to avoid interpolating across it.
    if seam is not None:
        split = round(seam / dt)
        parts = [(-1, slice(None, split)), (-1, slice(split, None))]
        markers = (2, slice(1, -1, 2) if group == "stitch_trials" else 2)
    else:
        parts = [(i, slice(None)) for i in indices]
    template = group in ("line_up_key_events", "cue_response")
    # Marker positions distinguish epochs whose aligned values coincide.
    handles = []
    for j, (i, section) in enumerate(parts):
        (line,) = right.plot(
            axis[section],
            values[i, section],
            color=colors[j],
            lw=1,
            marker=("o", "^")[j],
            mfc="none",
            ms=2.5,
            mew=0.75,
            ls="none",
            markevery=markers[j],
            label=labels[j],
        )
        handles.append(line)
        if j == 0 or seam is not None:
            t, expected = axis[section], truth[i, section]
            if group == "stitch_trials":
                # Each plateau covers its full half-open interval.
                t = np.append(t, t[-1] + dt)
                expected = np.append(expected, expected[-1])
            (ref,) = right.plot(
                t,
                expected,
                **reference,
                label="Analytic template" if template else "Analytic reference",
                zorder=1,
            )
    legend = legend_ax.legend(
        handles=[*handles, ref],
        loc=loc,
        fontsize=6,
        borderpad=0.24,
        labelspacing=0.24,
        handlelength=1.2,
        handletextpad=0.35,
        borderaxespad=0.3,
    )
    pub.style_legend(legend)
    for line in legend.get_lines()[:2]:
        line.set_linestyle("-")
    return fig


def render(archive: Path, output: Path) -> None:
    """Export S19A–E from the public fixtures in panel order."""
    with plt.rc_context(pub.rc_style()):
        for group in replay.METHODS:
            name = "alignment_cycle" if group == "line_up_key_events" else group
            fig = _plot(group, archive / group / "data")
            pub.save_pdf(fig, output / f"{name}_mapping.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    render(args.archive, args.output)


if __name__ == "__main__":
    main()
