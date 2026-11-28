"""Read-only measurements from a Filter CleanLine run."""

from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)


def _extremum_text(point):
    if not point:
        return "—"
    return (
        f"{point['frequency_hz']:.2f} Hz   "
        f"{point['input_db']:+.2f} → {point['output_db']:+.2f} "
        f"({point['change_db']:+.2f})"
    )


class CleanLineQCDialog(QDialog):
    def __init__(self, rows, role, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"CleanLine QC | {role}")
        self.resize(1080, 460)
        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                "Power is relative to the input sidebands. Each pair is measured at the same output peak or trough frequency."
            )
        )
        columns = [
            "Channel",
            "Segment (s)",
            "Target (Hz)",
            "Detected / eligible",
            "Status",
            "Coefficient",
            "Peak · input → output (Δ dB)",
            "Trough · input → output (Δ dB)",
        ]
        table = QTableWidget(len(rows), len(columns), self)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setHorizontalHeaderLabels(columns)
        table.verticalHeader().hide()
        table.setAlternatingRowColors(True)
        for i, row in enumerate(rows):
            pair = row.get("paired_power") or {}
            values = (
                row["channel"],
                f"{row['segment_start_s']:.2f}–{row['segment_stop_s']:.2f}",
                f"{row['target_hz']:g}",
                f"{row.get('detected_windows', '—')} / {row.get('eligible_windows', '—')}",
                row["status"],
                f"{row['coefficient']:.3g}",
                _extremum_text(pair.get("peak")),
                _extremum_text(pair.get("trough")),
            )
            for j, text in enumerate(values):
                table.setItem(i, j, QTableWidgetItem(text))
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        layout.addWidget(table)
        buttons = QDialogButtonBox(QDialogButtonBox.Close, parent=self)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
