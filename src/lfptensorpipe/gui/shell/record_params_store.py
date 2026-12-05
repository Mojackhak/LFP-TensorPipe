"""Record-parameter UI-state IO MainWindow methods."""

from __future__ import annotations

from lfptensorpipe.gui.shell.common import (
    Any,
    PathResolver,
    RecordContext,
    read_ui_state,
    write_ui_state,
)


class MainWindowRecordParamsStoreMixin:
    def _load_record_params_payload(
        self, context: RecordContext
    ) -> tuple[bool, dict[str, Any], str]:
        resolver = PathResolver(context)
        path = resolver.record_ui_state_path(create=False)
        if not path.is_file():
            return True, {}, ""
        try:
            payload = read_ui_state(path)
        except Exception as exc:  # noqa: BLE001
            return False, {}, str(exc)
        if not isinstance(payload, dict):
            return True, {}, ""
        return True, payload, ""

    def _write_record_params_payload(
        self,
        context: RecordContext,
        *,
        params: dict[str, Any],
        reason: str,
    ) -> bool:
        readonly = self._demo_data_source_readonly
        if readonly is not None and context.project_root.resolve() == readonly.resolve():
            return False
        resolver = PathResolver(context)
        if (
            reason in {"app_close", "record_context_switch", "record_rename"}
            and not self._record_param_dirty_keys
            and not resolver.lfp_root.exists()
        ):
            return True
        path = resolver.record_ui_state_path(create=True)
        try:
            write_ui_state(path, params)
            return True
        except Exception as exc:  # noqa: BLE001
            self.statusBar().showMessage(f"Could not write the parameter log: {exc}")
            return False
