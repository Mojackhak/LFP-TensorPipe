"""Compare the Table S8 and S9 windows with MNE and optionally FieldTrip."""

from __future__ import annotations

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import mne
import numpy as np
from scipy.io import loadmat, savemat

# (method, replay run) -> epoch within the run, start, exclusive stop, event.
# All indices refer to the tensor clock, with the first column numbered zero.
WINDOWS = {
    ("clip_around_event", "point_windows"): (1, 2840, 2855, 2850),
    ("stack_trials", "fixed_window"): (0, 10, 35, 10),
}


def _fieldtrip(inputs, root):
    """Pass the complete synthetic channels to one MATLAB batch process."""
    with TemporaryDirectory(prefix="lfptp-epochs-") as work:
        source = Path(work) / "inputs.mat"
        result = Path(work) / "results.mat"
        savemat(source, inputs)
        paths = (Path(__file__).resolve().parent, root.resolve(), source, result)
        folder, *args = ["'" + str(p).replace("'", "''") + "'" for p in paths]
        command = (
            f"restoredefaultpath; addpath({folder}); "
            f"run_fieldtrip_alignment({', '.join(args)})"
        )
        subprocess.run(["matlab", "-batch", command], cwd=work, check=True)
        return loadmat(result, squeeze_me=True)


def compare_windows(windows, fieldtrip_root: Path | None, comparison_dir: Path | None):
    """Check sample values and event-relative times before exporting any results."""
    inputs, results = {}, {}
    for key, (epoch, start, stop, event) in WINDOWS.items():
        group, _ = key
        signal, rate, values, axis = windows[key]
        indices = np.arange(start, stop)
        times = (indices - event) / rate
        raw = mne.io.RawArray(
            signal[None, :], mne.create_info(["Synthetic"], rate, "dbs"), verbose=False
        )
        epochs = mne.Epochs(
            raw,
            np.array([[event, 0, 1]]),
            event_id=1,
            tmin=times[0],
            tmax=times[-1],
            baseline=None,
            proj=False,
            reject_by_annotation=False,
            preload=True,
            verbose=False,
        )
        # Stack's percent axis spans the first and last sample centers.
        # Clip's elapsed time starts ten tensor columns before the event.
        if group == "stack_trials":
            tensorpipe_time = axis / 100 * (indices.size - 1) / rate
        else:
            tensorpipe_time = axis + times[0]
        np.testing.assert_allclose(tensorpipe_time, times, rtol=0, atol=1e-12)
        results[group] = dict(
            reference=signal[indices],
            indices=indices,
            time_s=times,
            event_tensor_index=event,
            tensorpipe=values[epoch, 0, 0],
            mne=epochs.get_data()[0, 0],
            mne_time_s=epochs.times,
        )
        inputs[group] = dict(
            signal=signal, rate=rate, start=start, stop=stop, event=event
        )

    if fieldtrip_root is not None:
        ft = _fieldtrip(inputs, fieldtrip_root)
        for group, result in results.items():
            result.update(
                fieldtrip=ft[group + "_trial"],
                fieldtrip_time_s=ft[group + "_time"],
                fieldtrip_sampleinfo=ft[group + "_sampleinfo"],
            )
            np.testing.assert_array_equal(
                result["fieldtrip_sampleinfo"], result["indices"][[0, -1]] + 1
            )

    tools = ("mne", "fieldtrip") if fieldtrip_root is not None else ("mne",)
    for group, result in results.items():
        reference = result["reference"]
        np.testing.assert_allclose(result["tensorpipe"], reference, rtol=0, atol=1e-12)
        for tool in tools:
            np.testing.assert_array_equal(result[tool], reference)
            np.testing.assert_allclose(
                result[tool + "_time_s"], result["time_s"], rtol=0, atol=1e-12
            )
        print(
            f"{group}: {reference.size} samples and times matched ({', '.join(tools)})"
        )

    if comparison_dir is not None:
        comparison_dir.mkdir(parents=True)
        for group, result in results.items():
            folder = comparison_dir / group / "data"
            folder.mkdir(parents=True)
            np.savez_compressed(folder / "fixed_window_comparison.npz", **result)
