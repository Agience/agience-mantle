"""Run a local shard as a per-user service: installed once, started at login, and started again within
seconds after a crash. On macOS it is a launchd agent; on Windows, a supervisor the user's Run key
starts at logon; on Linux (a server, WSL, a Raspberry Pi), a systemd user unit, kept running with no
one signed in. The command is the same on each.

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

On Windows, `install` writes a value under the user's ``Run`` key (no administrator needed) that
starts this module's supervisor (``run``) with ``pythonw`` at logon, with no window, and starts it at
once. Its port and the carried settings are kept in `SETTINGS`. The supervisor runs ``mantle-serve``
on 127.0.0.1 in the data directory, starts it again `THROTTLE_S` after it exits non-zero, and ends
when it exits cleanly or `stop` asks it to (a stop file beside the log). It keeps its own and the
node's process ids in `PIDS`. `remove` stops it and deletes the Run value; the data stays.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import plistlib
import re
import subprocess
import sys
import time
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
        "ProgramArguments": node_argv(port, python),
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


#: The systemd user unit's name prefix (Linux); one data directory, one unit, as with the agent's label.
UNIT_PREFIX = "agience-mantle-"


def units_dir(home: Optional[Path] = None) -> Path:
    return Path(home or Path.home()) / ".config" / "systemd" / "user"


def unit_name(data_dir: Path) -> str:
    return UNIT_PREFIX + label_for(data_dir)[len(LABEL_PREFIX):] + ".service"


def unit(data_dir: Path, port: int = _DEFAULT_PORT, python: Optional[str] = None,
         env: Optional[Dict[str, str]] = None) -> str:
    """The systemd user unit for the shard in `data_dir`: started again after a crash, left stopped after a
    clean exit, as the launchd agent is."""
    data = Path(data_dir).resolve()
    carried = {k: v for k, v in (env if env is not None else os.environ).items() if k in CARRIED_ENV and v}
    environment = {**carried, "AGIENCE_BASE_DIR": str(data)}
    log = data / LOG
    return "\n".join([
        "[Unit]", "Description=Agience Mantle node for %s" % data, "",
        "[Service]",
        "ExecStart=%s" % " ".join(_quoted(a) for a in node_argv(port, python)),
        "WorkingDirectory=%s" % data,
        *("Environment=%s" % _quoted("%s=%s" % kv) for kv in sorted(environment.items())),
        "Restart=on-failure", "RestartSec=%d" % THROTTLE_S,
        "StandardOutput=append:%s" % log, "StandardError=append:%s" % log, "",
        "[Install]", "WantedBy=default.target", ""])


def _quoted(word: str) -> str:
    return '"%s"' % word.replace("\\", "\\\\").replace('"', '\\"') if re.search(r'[\s"\\]', word) else word


def _systemctl(args: List[str]) -> subprocess.CompletedProcess:
    return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True)


def unit_for(data_dir: Path, units: Path) -> Optional[Path]:
    """The unit already installed for `data_dir`, under any name, else None."""
    line = "WorkingDirectory=%s" % Path(data_dir).resolve()
    for p in sorted(units.glob(UNIT_PREFIX + "*.service")) if units.is_dir() else []:
        try:
            if line in p.read_text(encoding="utf-8").splitlines():
                return p
        except OSError:
            continue
    return None


def linux_control(op: str, data_dir: Path, port: int = _DEFAULT_PORT, *, units: Optional[Path] = None,
                  systemctl: Callable = _systemctl, linger: Optional[Callable] = None,
                  env: Optional[Dict[str, str]] = None) -> str:
    """install, start, stop, status or remove the systemd user unit for `data_dir`; what was done."""
    data = Path(data_dir).resolve()
    units = units or units_dir()
    there = unit_for(data, units)
    if op == "install":
        if not data.is_dir():
            raise ServiceError("%s is not a directory: make it and write its keys first (mantle-init-keys)" % data)
        if there is not None:
            raise ServiceError("a unit already serves %s: %s (mantle-service remove --data-dir %s first)"
                               % (data, there, data))
        (data / LOG).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        units.mkdir(parents=True, exist_ok=True)
        path = units / unit_name(data)
        path.write_text(unit(data, port, env=env), encoding="utf-8")
        for step in (["daemon-reload"], ["enable", "--now", path.name]):
            got = systemctl(step)
            if got.returncode != 0:
                path.unlink(missing_ok=True)
                systemctl(["daemon-reload"])
                raise ServiceError("systemctl %s: %s" % (" ".join(step), (got.stderr or got.stdout).strip()))
        # Kept running with no one signed in, so a node on a server or a Pi starts at boot.
        kept = (linger or _linger)()
        return "installed %s; it serves %s on %s:%d%s" % (
            path, data, DEFAULT_HOST, port, "" if kept else ", while its user is signed in (loginctl "
            "enable-linger did not answer; run it to keep the node up at boot)")
    if there is None:
        raise ServiceError("no unit serves %s (mantle-service install --data-dir %s)" % (data, data))
    if op == "remove":
        systemctl(["disable", "--now", there.name])
        there.unlink(missing_ok=True)
        systemctl(["daemon-reload"])
        return "removed %s; the data in %s stays" % (there, data)
    if op not in ("start", "stop", "status"):
        raise ServiceError("no such operation: %s" % op)
    got = systemctl([op, there.name])
    if got.returncode != 0 and op != "status":
        raise ServiceError("systemctl %s: %s" % (op, (got.stderr or got.stdout).strip()))
    return (got.stdout or got.stderr or "").strip()


def _linger() -> bool:
    try:
        return subprocess.run(["loginctl", "enable-linger"], capture_output=True).returncode == 0
    except OSError:
        return False


#: The supervisor's and the node's process ids, the stop file and the port and carried settings, under the
#: data directory (Windows).
PIDS = Path(".data") / "mantle-service.pids"
SETTINGS = Path(".data") / "mantle-service.json"
STOP = Path(".data") / "mantle-service.stop"
#: The user's Run key, whose values Windows starts at logon.
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"


def node_argv(port: int, python: Optional[str] = None) -> List[str]:
    return [python or sys.executable, "-m", "mantle.scripts.serve", "--host", DEFAULT_HOST, "--port", str(int(port))]


def node_env(data: Path, env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """The node's environment: the caller's, the carried settings and AGIENCE_BASE_DIR."""
    base = dict(env if env is not None else os.environ)
    return {**base, "AGIENCE_BASE_DIR": str(data)}


def supervise(data_dir: Path, *, popen: Callable = subprocess.Popen, sleep: Callable = time.sleep,
              env: Optional[Dict[str, str]] = None, kill: Optional[Callable] = None) -> int:
    """Run the node in `data_dir`, on the port and with the settings `SETTINGS` keeps, until it exits
    cleanly or the stop file is there; started again `THROTTLE_S` after any other exit. The stop file
    is read before each start and again once the new node's pid is written, so a stop at any moment
    leaves no node running: `win_control` writes it before it reads the pid it ends. Answers the
    number of starts."""
    data = Path(data_dir).resolve()
    kept = json.loads((data / SETTINGS).read_text(encoding="utf-8"))
    port, env = kept["port"], {**(env if env is not None else os.environ), **kept["env"]}
    (data / LOG).parent.mkdir(parents=True, exist_ok=True)
    (data / STOP).unlink(missing_ok=True)
    starts = 0
    try:
        while not (data / STOP).exists():
            with open(data / LOG, "ab") as log:
                child = popen(node_argv(port), cwd=str(data), env=node_env(data, env), stdout=log,
                              stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            starts += 1
            (data / PIDS).write_text("%d %d" % (os.getpid(), child.pid), encoding="ascii")
            if (data / STOP).exists():          # a stop that read the pid file before this start
                (kill or _kill)(child.pid)
                child.wait()
                return starts
            if child.wait() == 0:
                return starts
            if not (data / STOP).exists():
                sleep(THROTTLE_S)
        return starts
    finally:
        (data / PIDS).unlink(missing_ok=True)
        (data / STOP).unlink(missing_ok=True)


def _alive(pid: int) -> bool:
    """Whether process `pid` is running (Windows)."""
    import ctypes
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    ok = k.GetExitCodeProcess(h, ctypes.byref(code))
    k.CloseHandle(h)
    return bool(ok) and code.value == 259  # STILL_ACTIVE


class RunKey:
    """The user's Run key (Windows), as a mapping of value name to command."""

    def _key(self, write: bool = False):
        import winreg
        return winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0,
                              winreg.KEY_READ | (winreg.KEY_SET_VALUE if write else 0))

    def get(self, name: str) -> Optional[str]:
        import winreg
        try:
            with self._key() as k:
                return winreg.QueryValueEx(k, name)[0]
        except OSError:
            return None

    def __setitem__(self, name: str, command: str) -> None:
        import winreg
        with self._key(True) as k:
            winreg.SetValueEx(k, name, 0, winreg.REG_SZ, command)

    def pop(self, name: str, default=None):
        import winreg
        try:
            with self._key(True) as k:
                winreg.DeleteValue(k, name)
        except OSError:
            pass
        return default


def _pythonw() -> str:
    w = Path(sys.executable).with_name("pythonw.exe")
    return str(w) if w.exists() else sys.executable


def supervisor_argv(data: Path, python: Optional[str] = None) -> List[str]:
    return [python or _pythonw(), "-m", "mantle.scripts.service", "run", "--data-dir", str(data)]


def _spawn(argv: List[str]) -> None:
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen(argv, creationflags=flags, close_fds=True, stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _pids(data: Path) -> List[int]:
    try:
        return [int(x) for x in (data / PIDS).read_text(encoding="ascii").split()]
    except (OSError, ValueError):
        return []


def win_control(op: str, data_dir: Path, port: int = _DEFAULT_PORT, *, run: Optional[RunKey] = None,
                spawn: Callable = _spawn, alive: Callable = _alive, kill: Optional[Callable] = None,
                env: Optional[Dict[str, str]] = None, answers: Optional[Callable] = None) -> str:
    """install, start, stop, status or remove the Windows service for `data_dir`; what to say."""
    data = Path(data_dir).resolve()
    run = run if run is not None else RunKey()
    name = label_for(data)
    held = run.get(name)
    if op == "install":
        if not data.is_dir():
            raise ServiceError("%s is not a directory: make it and write its keys first (mantle-init-keys)" % data)
        if held is not None:
            raise ServiceError("a service already serves %s (mantle-service remove --data-dir %s first)" % (data, data))
        carried = {k: v for k, v in (env if env is not None else os.environ).items() if k in CARRIED_ENV and v}
        (data / SETTINGS).parent.mkdir(parents=True, exist_ok=True)
        (data / SETTINGS).write_text(json.dumps({"port": int(port), "env": carried}), encoding="utf-8")
        run[name] = subprocess.list2cmdline(supervisor_argv(data))
        spawn(supervisor_argv(data))
        return ("installed; it serves %s on %s:%d, starts at logon and again after a crash"
                % (data, DEFAULT_HOST, int(port)))
    if held is None:
        raise ServiceError("no service serves %s (mantle-service install --data-dir %s)" % (data, data))
    pids = _pids(data)
    up = bool(pids) and alive(pids[0])
    if op == "status":
        if not up:
            return "stopped: %s" % data
        kept = json.loads((data / SETTINGS).read_text(encoding="utf-8"))
        if (answers or answering)(kept["port"]):
            return "running: supervisor %d, node %d, on %s:%d" % (pids[0], pids[1], DEFAULT_HOST, kept["port"])
        return ("not answering on %s:%d: supervisor %d starts the node again after each exit. Its log says: %s"
                % (DEFAULT_HOST, kept["port"], pids[0], last_error(data)))
    if op == "start":
        if up:
            return "already running: supervisor %d" % pids[0]
        spawn(supervisor_argv(data))
        return "started %s" % data
    if op in ("stop", "remove"):
        if up:
            # The stop file first, then the pid read again: the supervisor reads the stop file after it
            # writes a new node's pid, so either it ends that node or this reads its pid (supervise).
            (data / STOP).write_text("", encoding="ascii")
            (kill or _kill)((_pids(data) or pids)[1])
        if op == "remove":
            run.pop(name)
            return "removed the service for %s; the data stays" % data
        return "stopped %s" % data if up else "already stopped: %s" % data
    raise ServiceError("no such operation: %s" % op)


#: How long `install` waits for the node to answer its first request.
FIRST_ANSWER_S = 60


def answering(port: int, timeout: float = 2.0) -> bool:
    """Whether a node answers /health on 127.0.0.1:`port`."""
    import urllib.request
    try:
        with urllib.request.urlopen("http://%s:%d/health" % (DEFAULT_HOST, int(port)), timeout=timeout) as r:
            return r.status < 500
    except OSError:
        return False


def last_error(data_dir: Path) -> str:
    """The log's last line that names an error, else its last line."""
    try:
        lines = [ln.strip() for ln in (Path(data_dir) / LOG).read_text(errors="replace").splitlines() if ln.strip()]
    except OSError:
        return "the node wrote no log"
    named = [ln for ln in lines if re.search(r"error|refus|fail|denied|missing|not found", ln, re.I)]
    return ((named or lines or ["the node's log is empty"])[-1])[:300]


def first_answer(data_dir: Path, port: int, remove: Callable[[], object], *, answers: Callable = answering,
                 within: float = FIRST_ANSWER_S, sleep: Callable = time.sleep,
                 now: Callable = time.monotonic) -> None:
    """Wait for a freshly installed node to answer once; when it does not within `within` seconds, `remove`
    what was installed and refuse with the log's last error, so no service is left starting a node that
    cannot start."""
    end = now() + within
    while not answers(port):
        if now() >= end:
            remove()
            raise ServiceError("the node did not answer on %s:%d within %ds, so nothing is installed. Its log "
                               "says: %s (%s)" % (DEFAULT_HOST, int(port), int(within), last_error(data_dir),
                                                  Path(data_dir).resolve() / LOG))
        sleep(0.5)


def _kill(pid: int) -> None:
    subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"], capture_output=True)


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(prog="mantle-service",
                                 description="Run a local shard as a per-user service: a launchd agent "
                                             "on macOS, a logon supervisor on Windows, a systemd user unit "
                                             "on Linux.")
    ap.add_argument("op", choices=("install", "start", "stop", "status", "remove", "run"))
    ap.add_argument("--data-dir", default=os.getenv("AGIENCE_BASE_DIR"),
                    help="the shard's data directory (default $AGIENCE_BASE_DIR)")
    ap.add_argument("--port", type=int, default=_DEFAULT_PORT,
                    help="the port it listens on, on 127.0.0.1 only (default %(default)s)")
    args = ap.parse_args(argv)
    if not args.data_dir:
        ap.error("no data directory: pass --data-dir or set AGIENCE_BASE_DIR")
    if sys.platform not in ("darwin", "win32") and not sys.platform.startswith("linux"):
        print("mantle-service: macOS, Windows and Linux only", file=sys.stderr)
        return 2
    try:
        if args.op == "run":
            supervise(Path(args.data_dir))
        elif sys.platform.startswith("linux"):
            said = linux_control(args.op, Path(args.data_dir), args.port)
            if args.op == "install":
                first_answer(Path(args.data_dir), args.port,
                             lambda: linux_control("remove", Path(args.data_dir)))
            print(said)
        elif sys.platform == "win32":
            said = win_control(args.op, Path(args.data_dir), args.port)
            if args.op == "install":
                first_answer(Path(args.data_dir), args.port,
                             lambda: win_control("remove", Path(args.data_dir)))
            print(said)
        elif args.op == "install":
            path = install(Path(args.data_dir), args.port)
            first_answer(Path(args.data_dir), args.port, lambda: control("remove", Path(args.data_dir)))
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
