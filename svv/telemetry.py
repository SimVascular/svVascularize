"""Opt-in crash reporting for the svVascularize GUI."""
from __future__ import annotations

import os
import sys
from traceback import walk_tb
from typing import Optional

_client = None
_previous_hook = None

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


def disabled_by_environment() -> bool:
    return os.environ.get("SVV_TELEMETRY_DISABLED", "").strip() == "1"


def disable_telemetry() -> None:
    """Stop reporting when the GUI closes or a new session declines consent."""
    global _client, _previous_hook
    client, _client = _client, None
    if sys.excepthook is _excepthook:
        sys.excepthook = _previous_hook
        _previous_hook = None
    if client is not None:
        try:
            client.close(timeout=0)
        except Exception:
            pass


def init_telemetry(dsn: Optional[str], release: str, environment: str = "gui") -> None:
    """Initialize an isolated client after opt-in, using the GUI DSN by default."""
    global _client, _previous_hook

    if disabled_by_environment():
        disable_telemetry()
        return
    if _client is not None:
        return

    try:
        import sentry_sdk

        # Use a private client so the host's scope and attachments stay separate.
        _client = sentry_sdk.Client(
            dsn=(
                dsn
                or os.environ.get("SVV_SENTRY_DSN", "").strip()
                or os.environ.get("SENTRY_DSN", "").strip()
                or _DEFAULT_GUI_DSN
            ),
            release=release,
            environment=environment,
            default_integrations=False,
            auto_session_tracking=False,
            # No option for personal data: sentry-sdk 3 rejects send_default_pii, and
            # _before_send only keeps fields without any.
            before_send=_before_send,
        )
        if _previous_hook is None:
            _previous_hook = sys.excepthook
            sys.excepthook = _excepthook
    except Exception:
        # An unavailable or misconfigured SDK must not prevent GUI startup.
        _client = None


def _excepthook(exc_type, exc_value, exc_traceback):
    """Report unhandled GUI errors and preserve the host's exception hook."""
    if exc_type is not KeyboardInterrupt and any(
        frame.f_globals.get("__package__") == "svv.visualize.gui"
        for frame, _ in walk_tb(exc_traceback)
    ):
        capture_exception(exc_value, action="unhandled_exception")
    if _previous_hook is not None:
        _previous_hook(exc_type, exc_value, exc_traceback)


def telemetry_enabled() -> bool:
    """Check the environment override on every report, including worker errors."""
    return _client is not None and not disabled_by_environment()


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
