"""Localize panel builder extracted from MainWindow."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QGridLayout,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QWidget,
)

from lfptensorpipe.gui.stages.indicator_group_box import IndicatorGroupBox
from lfptensorpipe.app.localize.paths import LEAD_DBS, USER_LABELS

GRID_SPACING = 0


def _grid_spacing(owner) -> int:
    getter = getattr(owner, "_stage_panel_grid_spacing", None)
    return GRID_SPACING if getter is None else int(getter())


def _build_localize_panel(self) -> QGroupBox:
    panel = IndicatorGroupBox("Localize")
    grid = QGridLayout(panel)
    grid_spacing = _grid_spacing(self)
    grid.setHorizontalSpacing(grid_spacing)
    grid.setVerticalSpacing(grid_spacing)

    self._localize_indicator = panel.indicator_label()
    self._localize_indicator.setToolTip(
        "Localize panel state: gray=not run, yellow=failed or draft differs, "
        "green=current draft matches last apply."
    )

    self._localize_match_button = QPushButton("Configure...")
    self._localize_match_button.clicked.connect(self._on_localize_match)
    self._localize_match_button.setToolTip(
        "Map each record channel to Lead-DBS contacts for this record."
    )
    self._localize_match_status_label = QLabel("0/0 mapped")
    self._localize_match_status_label.setToolTip(
        "Mapped channels / total channels. Apply requires full mapping."
    )
    self._localize_matlab_status_label = QLabel("MATLAB: Idle")
    self._localize_matlab_status_label.setToolTip(
        "MATLAB runtime status. Actions auto-connect when needed."
    )
    self._space_value_edit = QLineEdit()
    self._space_value_edit.setReadOnly(True)
    self._space_value_edit.setPlaceholderText("Space inferred from normalization")
    self._localize_elmodel_edit = QLineEdit()
    self._localize_elmodel_edit.setReadOnly(True)
    self._localize_elmodel_edit.setPlaceholderText("Load from reconstruction")

    self._localize_atlas_button = QPushButton("Configure...")
    self._localize_atlas_button.clicked.connect(self._on_localize_atlas_configure)
    self._localize_atlas_button.setToolTip(
        "Select an atlas, a region assignment method, and the regions to evaluate."
    )
    self._localize_atlas_summary_label = QLabel("0/0 regions selected")
    self._localize_atlas_summary_label.setToolTip(
        "Saved interested-region count for the current Localize atlas config."
    )

    self._localize_apply_button = QPushButton("Apply")
    config_button = QPushButton("Configs")
    menu = QMenu(config_button)
    self._localize_import_button = menu.addAction("Import Configs...")
    self._localize_export_button = menu.addAction("Export Configs...")
    config_button.setMenu(menu)
    config_button.setToolTip(
        "Import or export contact mappings, atlas selection, region assignment, and selected regions."
    )
    self._localize_configs_button = config_button
    self._contact_viewer_button = QPushButton("Contact Viewer")
    self._localize_apply_button.setToolTip(
        "Generate representative localize artifacts for the current record."
    )
    self._localize_import_button.setToolTip(
        "Import saved Localize atlas and match config for the current record."
    )
    self._localize_export_button.setToolTip(
        "Export saved Localize atlas and match config for the current record."
    )
    self._contact_viewer_button.setToolTip(
        "View the applied Lead-DBS localization, representative coordinates, and available contact geometry in MNI space."
    )
    self._localize_apply_button.clicked.connect(self._on_localize_apply)
    self._localize_import_button.triggered.connect(self._on_localize_import_config)
    self._localize_export_button.triggered.connect(self._on_localize_export_config)
    self._contact_viewer_button.clicked.connect(self._on_contact_viewer)
    self._localize_apply_button.setEnabled(False)
    self._localize_import_button.setEnabled(False)
    self._localize_export_button.setEnabled(False)
    if self._localize_match_button is not None:
        self._localize_match_button.setEnabled(False)
    if self._localize_atlas_button is not None:
        self._localize_atlas_button.setEnabled(False)
    self._contact_viewer_button.setEnabled(False)

    match_row = QWidget()
    match_layout = QHBoxLayout(match_row)
    match_layout.setContentsMargins(0, 0, 0, 0)
    match_layout.setSpacing(grid_spacing)
    match_layout.addWidget(self._localize_match_button)
    match_layout.addWidget(self._localize_match_status_label)
    match_layout.addStretch(1)

    panel.set_title_status(self._localize_matlab_status_label)
    grid.addWidget(QLabel("Match"), 0, 0)
    grid.addWidget(match_row, 0, 1)
    grid.addWidget(QLabel("Atlas"), 1, 0)
    atlas_row = QWidget()
    atlas_row_layout = QHBoxLayout(atlas_row)
    atlas_row_layout.setContentsMargins(0, 0, 0, 0)
    atlas_row_layout.setSpacing(grid_spacing)
    atlas_row_layout.addWidget(self._localize_atlas_button)
    atlas_row_layout.addWidget(self._localize_atlas_summary_label)
    atlas_row_layout.addStretch(1)
    grid.addWidget(atlas_row, 1, 1)

    self._localize_labels_button = QPushButton("Edit / Import...")
    self._localize_labels_button.setToolTip(
        "Assign channels to regions manually or from a CSV, without MATLAB."
    )
    self._localize_labels_button.clicked.connect(self._on_localize_user_labels)
    self._localize_labels_summary = QLabel("0/0 assessed")
    labels_row = QHBoxLayout()
    labels_row.addWidget(self._localize_labels_button)
    labels_row.addWidget(self._localize_labels_summary)
    labels_row.addStretch()
    grid.addWidget(QLabel("User Labels"), 2, 0)
    grid.addLayout(labels_row, 2, 1)

    self._localize_source_combo = QComboBox()
    self._localize_source_combo.addItem("Lead-DBS atlas", LEAD_DBS)
    self._localize_source_combo.addItem("User Labels", USER_LABELS)
    self._localize_source_combo.setMinimumWidth(
        self._localize_source_combo.fontMetrics().horizontalAdvance("Lead-DBS atlas")
        + 34
    )
    self._localize_source_combo.setCurrentIndex(-1)
    self._localize_source_combo.setPlaceholderText("—")
    self._localize_source_combo.currentIndexChanged.connect(
        self._on_localize_source_changed
    )
    self._localize_active_label = QLabel("Active: —")
    source_row = QHBoxLayout()
    source_row.setSpacing(4)
    source_row.addWidget(QLabel("Source"))
    source_row.addWidget(self._localize_source_combo)
    source_row.addWidget(self._localize_active_label)
    self._localize_orientation_warning = QLabel("⚠")
    self._localize_orientation_warning.setStyleSheet("color: #E5AC00;")
    warning = (
        "The reconstructed orientation was used for directional contacts, "
        "but its source could not be confirmed. Review the electrode orientation in Lead-DBS."
    )
    self._localize_orientation_warning.setToolTip(warning)
    self._localize_orientation_warning.setAccessibleName(warning)
    self._localize_orientation_warning.hide()
    source_row.addWidget(self._localize_orientation_warning)
    source_row.addStretch()
    grid.addLayout(source_row, 3, 0, 1, 2)

    button_row = QWidget()
    button_row_layout = QHBoxLayout(button_row)
    button_row_layout.setContentsMargins(0, 0, 0, 0)
    button_row_layout.setSpacing(grid_spacing)
    button_row_layout.addWidget(self._localize_apply_button)
    button_row_layout.addWidget(self._contact_viewer_button)
    button_row_layout.addWidget(config_button)

    grid.addWidget(button_row, 4, 0, 1, 2)
    return panel
