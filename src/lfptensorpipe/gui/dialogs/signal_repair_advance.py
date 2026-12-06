"""Independent gap and peak interpolation parameters."""

from __future__ import annotations

from copy import deepcopy

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
)

from lfptensorpipe.lfp.interp.registry import (
    METHOD_LABELS,
    METHOD_TOOLTIPS,
    allowed_methods,
)
from lfptensorpipe.preproc.signal_repair import default_signal_repair_params


class SignalRepairAdvanceDialog(QDialog):
    def __init__(
        self,
        *,
        params,
        sfreq: float,
        default_params=None,
        set_default_callback=None,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Signal Repair - Advance")
        self.selected_params = None
        self._params = deepcopy(params)
        self._default_params = deepcopy(
            default_params
            if default_params is not None
            else default_signal_repair_params()
        )
        self._set_default_callback = set_default_callback
        self._groups = {}
        self._group_boxes = {}
        layout = QVBoxLayout(self)
        layout.setSizeConstraint(QLayout.SetFixedSize)
        layout.setSpacing(10)
        for kind, title in (
            ("gaps", "Gap interpolation"),
            ("peaks", "Peak interpolation"),
        ):
            values = {**default_signal_repair_params()[kind], **params[kind]}
            group = QGroupBox(title)
            group.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
            group.setEnabled(values["enabled"])
            form = QFormLayout(group)
            widgets = {}
            detection = None
            if kind == "peaks":
                detection = QComboBox()
                for label, key, tooltip in (
                    (
                        "Amplitude MAD",
                        "amplitude_mad",
                        "Compare baseline-removed amplitude with a local median "
                        "and 1.4826 × MAD scale.",
                    ),
                    (
                        "Local discontinuity",
                        "local_discontinuity",
                        "Test a one-sample prediction residual and both boundary "
                        "slopes against left and right backgrounds.",
                    ),
                    (
                        "Local z-score",
                        "local_zscore",
                        "Compare baseline-removed amplitude with the local mean "
                        "and standard deviation.",
                    ),
                ):
                    detection.addItem(label, key)
                    detection.setItemData(
                        detection.count() - 1, tooltip, Qt.ToolTipRole
                    )
                detection.setCurrentIndex(
                    detection.findData(values["detection_method"])
                )
                detection.setObjectName("repair_peaks_detection_method")
                form.addRow("Detection method", detection)
                widgets["detection_method"] = detection
            method = QComboBox()
            for key in allowed_methods(kind):
                method.addItem(METHOD_LABELS[key], key)
                method.setItemData(
                    method.count() - 1, METHOD_TOOLTIPS.get(key, ""), Qt.ToolTipRole
                )
            method.setCurrentIndex(method.findData(values["method"]))
            method.setObjectName(f"repair_{kind}_method")
            form.addRow("Interpolation method", method)
            widgets["method"] = method
            if kind == "gaps":
                per_channel = QCheckBox()
                per_channel.setChecked(bool(values["per_channel"]))
                per_channel.setObjectName("repair_gaps_per_channel")
                per_channel.setToolTip(
                    "Unchecked interpolates and reviews each gap across all eligible "
                    "channels together; checked evaluates and reviews each channel independently."
                )
                form.addRow("Interpolate per channel", per_channel)
                widgets["per_channel"] = per_channel
            maximum = QSpinBox()
            maximum.setRange(1, 2147483647)
            maximum.setValue(values["max_samples"])
            maximum.setObjectName(f"repair_{kind}_max_samples")
            if kind == "gaps":
                maximum.setToolTip(
                    "Maximum consecutive lost samples per channel (excluding anchors)."
                )
            else:
                maximum.setToolTip(
                    "Maximum consecutive detected peak samples to replace. Longer "
                    "peaks remain unrepaired."
                )
            form.addRow(
                "Max gap samples" if kind == "gaps" else "Max peak samples", maximum
            )
            duration = QLabel()

            def update_duration(value, label=duration, detector=detection):
                if (
                    detector is not None
                    and detector.currentData() == "local_discontinuity"
                ):
                    value = 1
                label.setText(
                    f"{value / sfreq * 1000:.3g} ms at {sfreq:g} Hz (excluding anchors)"
                )

            maximum.valueChanged.connect(update_duration)
            update_duration(maximum.value())
            form.addRow("Duration", duration)
            widgets["max_samples"] = maximum
            context = QSpinBox()
            context.setRange(2, 2147483647)
            context.setValue(values["context_samples"])
            context.setObjectName(f"repair_{kind}_context_samples")
            context.setToolTip("Surrounding samples on each side used by PCHIP.")
            form.addRow("Context samples per side", context)
            widgets["context_samples"] = context

            def update_method(_index, combo=method, control=context, rows=form):
                rows.setRowVisible(control, combo.currentData() == "pchip")

            method.currentIndexChanged.connect(update_method)
            update_method(method.currentIndex())
            if kind == "peaks":
                single_sample = QSpinBox()
                single_sample.setRange(1, 1)
                single_sample.setEnabled(False)
                single_sample.setToolTip(
                    "Local discontinuity repairs isolated single samples only."
                )
                form.insertRow(3, "Max peak samples", single_sample)
                for key, label in (
                    ("baseline_window_s", "Baseline window (s)"),
                    ("detection_window_s", "Detection window (s)"),
                    ("mad_threshold", "MAD threshold"),
                    ("zscore_threshold", "Z-score threshold"),
                    ("background_window_s", "Background window (s)"),
                    ("guard_interval_ms", "Guard interval (ms)"),
                    ("prediction_threshold", "Prediction residual threshold"),
                    ("slope_threshold", "Boundary slope threshold"),
                ):
                    spin = QDoubleSpinBox()
                    spin.setDecimals(3)
                    spin.setRange(0 if key == "guard_interval_ms" else 0.001, 1000000)
                    spin.setValue(values[key])
                    spin.setObjectName(f"repair_{kind}_{key}")
                    form.addRow(label, spin)
                    widgets[key] = spin
                    if key in ("prediction_threshold", "slope_threshold"):
                        spin.setToolTip(
                            "Strict robust z threshold: abs(value - background median) / (1.4826 * MAD). Must exceed the threshold against both backgrounds."
                        )
                    elif key == "background_window_s":
                        spin.setToolTip(
                            "Total background duration: half on each side, excluding the guard intervals."
                        )
                    elif key == "guard_interval_ms":
                        spin.setToolTip(
                            "Additional excluded duration on each side of the candidate sample."
                        )
                    elif key == "baseline_window_s":
                        spin.setToolTip(
                            "Duration of the rolling-median baseline removed before detection."
                        )
                    elif key == "detection_window_s":
                        spin.setToolTip(
                            "Duration of the local window used to estimate the detector's center and scale."
                        )
                    elif key == "mad_threshold":
                        spin.setToolTip(
                            "Robust deviations (1.4826 × MAD) a sample must exceed to become a candidate."
                        )
                    elif key == "zscore_threshold":
                        spin.setToolTip(
                            "Standard deviations a sample must exceed to become a candidate."
                        )

                def update_detection(_index):
                    local = detection.currentData() == "local_discontinuity"
                    for key in (
                        "baseline_window_s",
                        "detection_window_s",
                    ):
                        form.setRowVisible(widgets[key], not local)
                    form.setRowVisible(
                        widgets["mad_threshold"],
                        detection.currentData() == "amplitude_mad",
                    )
                    form.setRowVisible(
                        widgets["zscore_threshold"],
                        detection.currentData() == "local_zscore",
                    )
                    for key in (
                        "background_window_s",
                        "guard_interval_ms",
                        "prediction_threshold",
                        "slope_threshold",
                    ):
                        form.setRowVisible(widgets[key], local)
                    form.setRowVisible(maximum, not local)
                    form.setRowVisible(single_sample, local)
                    update_duration(maximum.value())

                detection.currentIndexChanged.connect(update_detection)
                update_detection(detection.currentIndex())
            self._groups[kind] = widgets
            self._group_boxes[kind] = group
            layout.addWidget(group)
        buttons = QHBoxLayout()
        tooltips = {
            "Set as Default": (
                "Save current Interpolate gaps / Interpolate peaks toggle states "
                "and Advance settings as defaults."
            ),
            "Restore Default": (
                "Restore saved default toggle states and Advance settings into "
                "this dialog."
            ),
        }
        for title, callback in (
            ("Save", self.accept),
            ("Set as Default", self._set_as_default),
            ("Restore Default", self._restore_default),
            ("Cancel", self.reject),
        ):
            button = QPushButton(title)
            if title in tooltips:
                button.setToolTip(tooltips[title])
            button.clicked.connect(callback)
            buttons.addWidget(button)
        buttons.addStretch(1)
        layout.addLayout(buttons)

    def _collect_params(self):
        params = deepcopy(self._params)
        for kind, widgets in self._groups.items():
            for key, control in widgets.items():
                params[kind][key] = (
                    control.currentData()
                    if isinstance(control, QComboBox)
                    else (
                        control.isChecked()
                        if isinstance(control, QCheckBox)
                        else control.value()
                    )
                )
        return params

    def _set_as_default(self):
        params = self._collect_params()
        if self._set_default_callback is not None:
            self._set_default_callback(deepcopy(params))
        self._default_params = deepcopy(params)

    def _restore_default(self):
        defaults = default_signal_repair_params()
        for kind, widgets in self._groups.items():
            enabled = bool(
                self._default_params[kind].get("enabled", defaults[kind]["enabled"])
            )
            self._params[kind]["enabled"] = enabled
            self._group_boxes[kind].setEnabled(enabled)
            for key, control in widgets.items():
                value = self._default_params[kind].get(key, defaults[kind][key])
                if isinstance(control, QComboBox):
                    control.setCurrentIndex(control.findData(value))
                elif isinstance(control, QCheckBox):
                    control.setChecked(bool(value))
                else:
                    control.setValue(value)

    def accept(self):
        self.selected_params = self._collect_params()
        super().accept()
