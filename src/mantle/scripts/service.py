"""Run a local shard as a per-user launchd agent on macOS: installed once, started at login, and started
again after a crash.

    mantle-service install --data-dir ~/.agience/mantle [--port 8081]
    mantle-service start|stop|status|remove --data-dir ~/.agience/mantle

`install` writes the agent's plist into ``~/Library/LaunchAgents`` and loads it. The agent runs
``mantle-serve`` from this install's Python, bound to 127.0.0.1 only, in the data directory, with
``AGIENCE_BASE_DIR`` set to it. Its output goes to ``<data>/.data/logs/mantle-service.log``. launchd
starts it again when it exits non-zero (a crash, a kill) and leaves it stopped when it exits cleanly
(``stop``). Settings that are set when it is installed and that a node reads at start
(`CARRIED_ENV`) go into the agent too, so a node set to read its keys from the Keychain keeps doing so.

One agent serves one data directory: its label is derived from the directory, and `install` refuses
a second agent for a directory that already has one, under any label. `remove` unloads the agent and
deletes its plist; the data stays.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import plistlib
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

from mantle.scripts.serve import DEFAULT_HOST, _DEFAULT_PORT

#: Every agent's label starts with this; the rest is derived from its data directory.
LABEL_PREFIX = "com.agience.mantle."
#: The log file, under the data directory.
LOG = Path(".data") / "logs" / "mantle-service.log"
#: How soon launchd may start the agent again after it exits, in seconds.
THROTTLE_S = 2
#: Settings a node reads at start that the agent keeps from the shell that installs it.
CARRIED_ENV = ("KEYS_DIR", "MANTLE_LATTICE_PATH", "MANTLE_KEY_PROVIDER", "MANTLE_KEYCHAIN_SERVICE",
               "MANTLE_LEXICAL_BODY", "MANTLE_KEY_MODES")


class ServiceError(Exception):
    """A refusal, said to the person as it is."""


def agents_dir(home: Optional[Path] = None) -> Path:
    return Path(home or Path.home()) / "Library" / "LaunchAgents"


def label_for(data_dir: Path) -> str:
    """The agent's label for a data directory: one directory, one label."""
    return LABEL_PREFIX + hashlib.sha256(str(Path(data_dir).resolve()).encode()).hexdigest()[:12]


def agent(data_dir: Path, port: int = _DEFAULT_PORT, python: Optional[str] = None,
          env: Optional[Dict[str, str]] = None) -> dict:
    """The launchd plist for the shard in `data_dir`, as a dict."""
    data = Path(data_dir).resolve()
    carried = {k: v for k, v in (env if env is not None else os.environ).items() if k in CARRIED_ENV and v}
    log = str(data / LOG)
    return {
        "Label": label_for(data),
        "ProgramArguments": [python or sys.executable, "-m", "mantle.scripts.serve",
                             "--host", DEFAULT_HOST, "--port", str(int(port))],
        "WorkingDirectory": str(data),
        "EnvironmentVariables": {**carried, "AGIENCE_BASE_DIR": str(data)},
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": THROTTLE_S,
        "StandardOutPath": log,
        "StandardErrorPath": log,
        "ProcessType": "Background",
    }


def _installed(agents: Path) -> List[dict]:
    out = []
    for p in sorted(agents.glob(LABEL_PREFIX + "*.plist")) if agents.is_dir() else []:
        try:
            with open(p, "rb") as f:
                out.append({**plistlib.load(f), "_path": str(p)})
        except (OSError, plistlib.InvalidFileException, ValueError):
            continue
    return out


def installed_for(data_dir: Path, agents: Path) -> Optional[dict]:
    """The agent already installed for `data_dir`, under any label, else None."""
    data = str(Path(data_dir).resolve())
    return next((a for a in _installed(agents) if a.get("WorkingDirectory") == data
                 or (a.get("EnvironmentVariables") or {}).get("AGIENCE_BASE_DIR") == data), None)


def _launchctl(args: List[str]) -> subprocess.CompletedProcess:
    return subprocess.run(["launchctl", *args], capture_output=True, text=True)


def _domain() -> str:
    return "gui/%d" % getattr(os, "getuid", lambda: 0)()


def install(data_dir: Path, port: int = _DEFAULT_PORT, *, agents: Optional[Path] = None,
            launchctl: Callable = _launchctl, env: Optional[Dict[str, str]] = None) -> Path:
    """Write and load the agent for `data_dir`; its plist path. Refused when one is installed."""
    data = Path(data_dir).resolve()
    if not data.is_dir():
        raise ServiceError("%s is not a directory: make it and write its keys first (mantle-init-keys)" % data)
    agents = agents or agents_dir()
    there = installed_for(data, agents)
    if there is not None:
        raise ServiceError("an agent already serves %s: %s (mantle-service remove --data-dir %s first)"
                           % (data, there["_path"], data))
    plist = agent(data, port, env=env)
    (data / LOG).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    agents.mkdir(parents=True, exist_ok=True)
    path = agents / (plist["Label"] + ".plist")
    with open(path, "wb") as f:
        plistlib.dump(plist, f)
    got = launchctl(["bootstrap", _domain(), str(path)])
    if got.returncode != 0:
        path.unlink()
        raise ServiceError("launchctl did not load the agent: %s" % (got.stderr or got.stdout).strip())
    return path


def _target(data_dir: Path, agents: Path) -> dict:
    there = installed_for(data_dir, agents)
    if there is None:
        raise ServiceError("no agent serves %s (mantle-service install --data-dir %s)"
                           % (Path(data_dir).resolve(), Path(data_dir).resolve()))
    return there


def control(op: str, data_dir: Path, *, agents: Optional[Path] = None,
            launchctl: Callable = _launchctl) -> str:
    """start, stop, status or remove the agent for `data_dir`; what launchctl said."""
    agents = agents or agents_dir()
    a = _target(data_dir, agents)
    service = "%s/%s" % (_domain(), a["Label"])
    if op == "start":
        got = launchctl(["kickstart", service])
    elif op == "stop":
        got = launchctl(["kill", "SIGTERM", service])
    elif op == "status":
        got = launchctl(["print", service])
    elif op == "remove":
        got = launchctl(["bootout", service])
        Path(a["_path"]).unlink(missing_ok=True)
        return "removed %s; the data in %s stays" % (a["_path"], a.get("WorkingDirectory"))
    else:
        raise ServiceError("no such operation: %s" % op)
    if got.returncode != 0:
        raise ServiceError("launchctl %s: %s" % (op, (got.stderr or got.stdout).strip()))
    return (got.stdout or "").strip()


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(prog="mantle-service",
                                 description="Run a local shard as a per-user launchd agent (macOS).")
    ap.add_argument("op", choices=("install", "start", "stop", "status", "remove"))
    ap.add_argument("--data-dir", default=os.getenv("AGIENCE_BASE_DIR"),
                    help="the shard's data directory (default $AGIENCE_BASE_DIR)")
    ap.add_argument("--port", type=int, default=_DEFAULT_PORT,
                    help="the port it listens on, on 127.0.0.1 only (default %(default)s)")
    args = ap.parse_args(argv)
    if not args.data_dir:
        ap.error("no data directory: pass --data-dir or set AGIENCE_BASE_DIR")
    if sys.platform != "darwin":
        print("mantle-service: launchd agents are macOS only", file=sys.stderr)
        return 2
    try:
        if args.op == "install":
            path = install(Path(args.data_dir), args.port)
            print("installed %s; it serves %s on %s:%d and starts at login"
                  % (path, Path(args.data_dir).resolve(), DEFAULT_HOST, args.port))
        else:
            said = control(args.op, Path(args.data_dir))
            if said:
                print(said)
    except (ServiceError, OSError) as e:
        print("mantle-service: %s" % e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
