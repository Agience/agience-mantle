import json
import logging
import logging.config
import re
import time
from pathlib import Path


_ID = re.compile(r"[0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{12}", re.I)


class RedactAccessFilter(logging.Filter):
    """Keep who and what out of uvicorn's request lines.

    Uvicorn's access and WebSocket lines start with the client's address and carry the raw request
    target, whose query can hold secrets (OAuth `code`, share tokens) and whose path names
    artifacts. A line keeps the method, the route's shape and the status: the address becomes
    `-`, the query is dropped and each id in the path becomes `:id`. The host's journal then holds
    nothing that names a person or what they opened, whatever its own retention.
    """

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        try:
            args = record.args
            if not isinstance(args, tuple):
                return True
            new_args = list(args)
            if new_args and str(record.msg).startswith('%s - "'):
                new_args[0] = "-"
            for i, arg in enumerate(new_args):
                if isinstance(arg, str) and arg.startswith("/"):
                    new_args[i] = _ID.sub(":id", arg.split("?", 1)[0])
            record.args = tuple(new_args)
        except Exception:
            # Never break logging.
            pass
        return True


class UTCFormatter(logging.Formatter):
    """Logging formatter that renders %(asctime)s in UTC."""

    converter = time.gmtime


# ---------------------------------------------------------------------------
# Shared logging config
# ---------------------------------------------------------------------------
# `uvicorn_log_config.json` (this file's sibling) is the SINGLE source of truth
# for log formatting. It is consumed two ways:
#   1. A process supervisor passes it to uvicorn via `--log-config`.
#   2. `configure_logging()` applies the same dict in-process at app import.
# (2) is the reliable path: uvicorn configures its own loggers in
# `Config.__init__`, which runs BEFORE the app module is imported, so a
# dictConfig at import time wins and stamps timestamps onto uvicorn's own
# startup + access lines — even when the `--log-config` flag never reaches the
# server (e.g. an embedding host calls `uvicorn.run()` directly, or an image
# predates the flag). `disable_existing_loggers` is false in the JSON, so loggers created by
# earlier imports (platform.*, services.*) keep working.
#
# The JSON names every class in this module by dotted path, and that is the only way any of
# them is reached — there is no registration in code. So a filter or formatter absent from the
# JSON is not "available but off", it is unreachable, and does not belong in this file.
_LOG_CONFIG_PATH = Path(__file__).resolve().parent / "uvicorn_log_config.json"


def build_log_config() -> dict:
    """Return the shared logging dictConfig parsed from the sibling JSON."""
    return json.loads(_LOG_CONFIG_PATH.read_text(encoding="utf-8"))


def configure_logging() -> None:
    """Apply the shared logging config in-process. Safe to call at import."""
    logging.config.dictConfig(build_log_config())
