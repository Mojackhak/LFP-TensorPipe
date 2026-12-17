"""MainWindow layout and sizing helpers."""

from __future__ import annotations

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QGroupBox, QHBoxLayout, QPushButton, QStatusBar, QWidget

from lfptensorpipe.app.features.derive_axes import (
    normalize_feature_axis_rows as normalize_feature_axis_rows,
)


def build_ui(
    self,
    *,
    root_margin: int,
    root_spacing: int,
    stage_content_min_width: int,
) -> None:
    root = QWidget()
    root_layout = QHBoxLayout(root)
    root_layout.setContentsMargins(root_margin, root_margin, root_margin, root_margin)
    root_layout.setSpacing(root_spacing)

    self._left_column_widget = self._build_left_column()
    root_layout.addWidget(self._left_column_widget)

    self._stage_stack = self._build_stage_stack()
    self._stage_stack.setMinimumWidth(stage_content_min_width)
    root_layout.addWidget(self._stage_stack, stretch=1)

    self.setCentralWidget(root)
    self.setStatusBar(QStatusBar(self))
    from lfptensorpipe.gui.stages.tensor_task_status import TensorTaskStatus

    self._tensor_task_status = TensorTaskStatus(self)
    self.statusBar().addPermanentWidget(self._tensor_task_status, 1)
    self._tensor_task_status.hide()
    self._tensor_cpu_percent_edit.editingFinished.connect(
        self._tensor_task_status.queue_preview
    )
    self._tensor_mask_edge_checkbox.toggled.connect(
        self._tensor_task_status.queue_preview
    )
    self._tensor_gpu_checkbox.toggled.connect(self._tensor_task_status.refresh_timing)
    self._build_menu_bar()
    self._apply_panel_title_style()
    self._enforce_button_text_fit()
    self._update_left_column_width()


def build_menu_bar(self) -> None:
    menu_bar = self.menuBar()
    settings_menu = menu_bar.addMenu("Settings")
    configs_action = QAction("Configs", self)
    configs_action.triggered.connect(self._on_settings_configs)
    settings_menu.addAction(configs_action)
    self._settings_configs_action = configs_action


def compute_left_column_width(
    window_width: int,
    *,
    left_width_ratio: float,
    left_width_min: int,
    left_width_max: int,
) -> int:
    target = int(round(window_width * left_width_ratio))
    return max(left_width_min, min(left_width_max, target))


def update_left_column_width(
    self,
    *,
    left_width_ratio: float,
    left_width_min: int,
    left_width_max: int,
) -> None:
    if self._left_column_widget is None:
        return
    width = compute_left_column_width(
        self.width(),
        left_width_ratio=left_width_ratio,
        left_width_min=left_width_min,
        left_width_max=left_width_max,
    )
    self._left_column_widget.setFixedWidth(width)


def apply_panel_title_style(
    self, *, button_cls: type[QPushButton] = QPushButton
) -> None:
    probe_button = button_cls("Apply", self)
    probe_font = probe_button.font()
    point_size = probe_font.pointSizeF()
    probe_button.deleteLater()
    if point_size <= 0:
        point_size = self.font().pointSizeF()
    if point_size <= 0:
        point_size = 10.0

    self.setStyleSheet(
        "QGroupBox::title {" f"font-size: {point_size:.1f}pt;" "font-weight: 700;" "}"
    )


def enforce_button_text_fit(self, *, button_text_horizontal_padding: int) -> None:
    for button in self.findChildren(QPushButton):
        text = button.text().replace("&", "")
        required_width = (
            button.fontMetrics().horizontalAdvance(text)
            + button_text_horizontal_padding
        )
        if not button.icon().isNull():
            required_width += button.iconSize().width() + 6
        button.setMinimumWidth(max(button.minimumWidth(), required_width))


def placeholder_block(title: str) -> QGroupBox:
    raise NotImplementedError(title)
