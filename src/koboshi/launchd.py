"""Install the server as a launchd agent, so macOS starts it at login and restarts it if it dies."""
from __future__ import annotations

import os
import plistlib
import subprocess
import sys
import time
from pathlib import Path

# macOS asks for permission when a background service reads these, and there is nobody to click.
GUARDED = ("Desktop", "Documents", "Downloads")


def label(name: str) -> str:
    return f"dev.koboshi.{name}"


def plist_path(name: str) -> Path:
    return Path.home() / "Library/LaunchAgents" / f"{label(name)}.plist"


def program() -> list[str]:
    """How to start koboshi again: the installed command, so that modules in the working directory
    cannot shadow Python's own, as they can with `python -m`."""
    script = Path(sys.argv[0]).absolute()
    if script.name == "koboshi" and os.access(script, os.X_OK):
        return [str(script)]
    return [sys.executable, "-m", "koboshi"]


def describe(name: str, arguments: list[str], data_dir: Path) -> dict[str, object]:
    return {"Label": label(name),
            "ProgramArguments": [*program(), "run", *arguments],
            "WorkingDirectory": os.getcwd(),
            "EnvironmentVariables": {"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
            "RunAtLoad": True, "KeepAlive": True, "ThrottleInterval": 10, "ExitTimeOut": 60,
            "ProcessType": "Interactive",  # background throttling slows generation
            "StandardOutPath": str(data_dir / "launchd.log"), "StandardErrorPath": str(data_dir / "launchd.log")}


def guarded_paths(arguments: list[str]) -> list[str]:
    roots = tuple(str(Path.home() / folder) + os.sep for folder in GUARDED)
    paths = [os.path.abspath(argument) for argument in arguments if os.path.exists(argument)]
    return [path for path in [os.getcwd() + os.sep, *paths, sys.executable] if path.startswith(roots)]


def launchctl(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["launchctl", *arguments], capture_output=True, text=True)


def install(name: str, arguments: list[str], data_dir: Path) -> Path:
    path = plist_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    uninstall(name)
    path.write_bytes(plistlib.dumps(describe(name, arguments, data_dir)))
    for _ in range(5):
        result = launchctl("bootstrap", f"gui/{os.getuid()}", str(path))
        if not result.returncode:
            break
        time.sleep(1)
    if result.returncode:
        path.unlink()
        raise SystemExit(f"koboshi: launchctl refused the service: {result.stderr.strip()}")
    return path


def uninstall(name: str) -> bool:
    path = plist_path(name)
    if not path.exists():
        return False
    service = f"gui/{os.getuid()}/{label(name)}"
    launchctl("bootout", service)
    path.unlink()
    for _ in range(70):  # bootout returns before the service has ended
        if launchctl("print", service).returncode:
            break
        time.sleep(1)
    return True
