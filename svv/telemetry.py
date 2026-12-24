"""Opt-in crash reporting for the svVascularize GUI."""
from __future__ import annotations

import os
import sys
from traceback import walk_tb
from typing import Optional

_client = None
_EXCEPTHOOK_INSTALLED = False

_DEFAULT_GUI_DSN: str = (
    "https://c76b4f3a871ce81fb7d5b55df436e6fc@"
    "o4510450670174208.ingest.us.sentry.io/4510450824577024"
)


def _is_identifier(value) -> bool:
    return isinstance(value, str) and value.isidentifier()


def _before_send(event, hint):
    """Rebuild the event after SDK enrichment, keeping only diagnostic fields."""
    clean = {key: event[key] for key in ("event_id", "timestamp", "release") if key in event}
    clean["platform"] = "python"
    level = event.get("level", "error")
    action = event.get("tags", {}).get("action", "unknown")
    if level not in ("error", "warning", "info") or not _is_identifier(action):
        return None
    clean["level"] = level
    clean["tags"] = {"action": action}

    values = []
    for error in event.get("exception", {}).get("values", []):
        name = error.get("type")
        if not _is_identifier(name):
            continue
        value = {"type": name}
        frames = [
            {"function": frame["function"], "lineno": frame["lineno"]}
            for frame in error.get("stacktrace", {}).get("frames", [])
            if _is_identifier(frame.get("function")) and isinstance(frame.get("lineno"), int)
        ]
        if frames:
            value["stacktrace"] = {"frames": frames}
        values.append(value)
    if values:
        clean["exception"] = {"values": values}
    else:
        clean["message"] = action
    return clean


def init_telemetry(dsn: Optional[str], release: str, environment: str = "gui") -> None:
    """Initialize an isolated client after opt-in, using the GUI DSN by default."""
    global _client, _EXCEPTHOOK_INSTALLED

    if _client is not None or os.environ.get("SVV_TELEMETRY_DISABLED", "").strip() == "1":
        return

    try:
        import sentry_sdk

        # Do not replace a host's client or inherit its scope, attachments or hooks.
        _client = sentry_sdk.Client(
            dsn=dsn or _DEFAULT_GUI_DSN,
            release=release,
            environment=environment,
            default_integrations=False,
            auto_session_tracking=False,
            send_default_pii=False,
            before_send=_before_send,
        )
        if not _EXCEPTHOOK_INSTALLED:
            _install_global_excepthook()
            _EXCEPTHOOK_INSTALLED = True
    except Exception:
        # An unavailable or misconfigured SDK must not prevent GUI startup.
        _client = None


def _install_global_excepthook() -> None:
    """Report unhandled GUI errors and preserve the host's exception hook."""
    original_hook = sys.excepthook

    def _hook(exc_type, exc_value, exc_traceback):
        if telemetry_enabled() and exc_type is not KeyboardInterrupt and any(
            str(frame.f_globals.get("__name__")).startswith("svv.visualize.gui")
            for frame, _ in walk_tb(exc_traceback)
        ):
            capture_exception(exc_value, action="unhandled_exception")
        if original_hook:
            original_hook(exc_type, exc_value, exc_traceback)

    sys.excepthook = _hook


def telemetry_enabled() -> bool:
    """Check the environment override on every report, including worker errors."""
    return _client is not None and os.environ.get("SVV_TELEMETRY_DISABLED", "").strip() != "1"


def _capture(action: str, level: str, exc: Optional[BaseException] = None) -> None:
    if not telemetry_enabled():
        return
    try:
        event = {"level": level, "tags": {"action": action}}
        if exc is not None:
            # Walk code objects without rendering exception text, source or locals.
            frames = [
                {"function": frame.f_code.co_name, "lineno": line}
                for frame, line in walk_tb(exc.__traceback__)
            ]
            error = {"type": type(exc).__name__, "stacktrace": {"frames": frames}}
            event["exception"] = {"values": [error]}
        _client.capture_event(event)
        _client.flush(timeout=2.0)
    except Exception:
        # Reporting must never interrupt the GUI or mask the original error.
        pass


def capture_exception(exc: BaseException, *, action: str = "unknown") -> None:
    """Report a handled or unhandled exception with its GUI action."""
    _capture(action, "error", exc)


def capture_message(message: str = "", level: str = "info", *, action: str = "unknown", **tags) -> None:
    """Report the action and severity only. Discard free text and other tags."""
    _capture(action, level)
