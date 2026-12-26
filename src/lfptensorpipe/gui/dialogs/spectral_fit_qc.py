"""Edit post-fit limits for the selected spectral background model."""

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
)

from lfptensorpipe.lfp.tfr.fit_qc import KNEE, SHARE, validate_fit_qc


class SpectralFitQCDialog(QDialog):
    def __init__(self, parent, mode, limits, r2, rules, defaults):
        super().__init__(parent)
        self.setWindowTitle("Spectral Fit QC")
        self.mode = mode
        self.limits = limits
        form = QFormLayout(self)
        form.addRow("Aperiodic mode", QLabel(mode))
        form.addRow("Fitting range", QLabel(f"{limits[0]}–{limits[1]} Hz"))
        self.r2 = QLineEdit()
        self.r2.setToolTip(
            "Minimum squared correlation between observed and fitted log power."
        )
        form.addRow("Minimum R²", self.r2)
        self.rows = {}
        for key, title, hint in (
            (
                "exponent_range",
                "Exponent range",
                "Inclusive bounds on the fitted exponent.",
            ),
            (
                "offset_range",
                "Offset range",
                "Log-power bounds depend on the input power units.",
            ),
            (
                KNEE,
                "Knee frequency (Hz)",
                "Frequency calculated as knee raised to the reciprocal exponent.",
            ),
            (
                SHARE,
                "Minimum contribution (%)",
                "Power-law share of aperiodic power at the lowest fitted frequency.",
            ),
        ):
            if (key == KNEE and mode != "knee") or (
                key == SHARE and mode != "fixed_floor"
            ):
                continue
            check = QCheckBox(title)
            check.setToolTip(hint)
            line = QHBoxLayout()
            if key == KNEE:
                self.source = QComboBox()
                self.source.addItems(["Fit range", "Custom"])
                self.source.currentIndexChanged.connect(self.sync)
                line.addWidget(self.source)
            fields = []
            for label in ["%"] if key == SHARE else ["Min", "Max"]:
                field = QLineEdit()
                field.setPlaceholderText(label)
                field.setAccessibleName(title + " " + label)
                field.setToolTip(hint)
                line.addWidget(field)
                fields.append(field)
            self.rows[key] = check, fields
            check.toggled.connect(self.sync)
            form.addRow(check, line)
        if mode == "fixed_floor":
            form.addRow("Reference frequency", QLabel(f"{limits[0]} Hz"))
        form.addRow(
            QLabel("Invalid fits are masked in both Periodic and Aperiodic tensors.")
        )
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        restore = QPushButton("Restore Defaults")
        buttons.addButton(restore, QDialogButtonBox.ResetRole)
        restore.clicked.connect(
            lambda: self.load(
                defaults.get("fit_qc_threshold", 0.6),
                defaults.get("fit_qc", {}).get(mode, {}),
            )
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.load(r2, rules)

    def load(self, r2, rules):
        self.r2.setText(str(r2))
        for key, (check, fields) in self.rows.items():
            value = rules.get(key)
            check.setChecked(value is not None)
            if key == KNEE:
                self.source.setCurrentIndex(int(isinstance(value, list)))
            values = value if isinstance(value, list) else [value]
            for i, field in enumerate(fields):
                field.setText(
                    ""
                    if value is None
                    else str(values[i])
                    if value != "fit_range"
                    else ""
                )
        self.sync()

    def sync(self):
        for key, (check, fields) in self.rows.items():
            if key == KNEE:
                self.source.setEnabled(check.isChecked())
            for i, field in enumerate(fields):
                auto = key == KNEE and self.source.currentIndex() == 0
                field.setEnabled(check.isChecked() and not auto)
                if auto:
                    field.setText(str(self.limits[i]))

    def accept(self):
        try:
            self.threshold = float(self.r2.text())
            if not 0 <= self.threshold <= 1:
                raise ValueError("Minimum R² must be between 0 and 1.")
            rules = {}
            for key, (check, fields) in self.rows.items():
                if not check.isChecked():
                    rules[key] = None
                elif key == KNEE and self.source.currentIndex() == 0:
                    rules[key] = "fit_range"
                elif key == SHARE:
                    rules[key] = float(fields[0].text())
                else:
                    rules[key] = [float(f.text()) for f in fields]
            validate_fit_qc({self.mode: rules})
        except ValueError as exc:
            QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        self.rules = rules
        super().accept()
