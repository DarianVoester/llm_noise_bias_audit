"""Command ``llm-noise-bias-audit-app``: start the web app on this computer.

Runs ``streamlit run app.py`` from this folder, so Streamlit also picks up the app's
light/dark theme in ``.streamlit/config.toml``. Extra arguments are passed on to
Streamlit, e.g. ``llm-noise-bias-audit-app --server.port 8502``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

UI_DIR = Path(__file__).resolve().parent


def build_command(extra_args: list[str]) -> list[str]:
    """Streamlit command line. Binds to this computer only unless the user overrides it."""
    args = list(extra_args)
    if not any(a.startswith("--server.address") for a in args):
        args = ["--server.address", "127.0.0.1", *args]
    if not any(a.startswith("--browser.gatherUsageStats") for a in args):
        args = ["--browser.gatherUsageStats", "false", *args]
    return [sys.executable, "-m", "streamlit", "run", str(UI_DIR / "app.py"), *args]


_LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def exposure_warning(args: list[str]) -> str:
    """A warning if the user makes the app reachable from other computers."""
    for i, a in enumerate(args):
        if a.startswith("--server.address"):
            value = a.split("=", 1)[1] if "=" in a else (args[i + 1] if i + 1 < len(args) else "")
            if value.strip("[]") not in _LOOPBACK:
                return ("WARNING: the app has no login. With --server.address " + value +
                        " anyone who can reach this computer can use it, and with it your "
                        "API keys. Only do this in a network you fully trust.")
    return ""


def main(argv: list[str] | None = None) -> int:
    try:
        import streamlit  # noqa: F401
    except ImportError:
        print('The app needs the optional extra. Install it with:\n'
              '    pip install "llm-noise-bias-audit[ui]"', file=sys.stderr)
        return 1
    args = sys.argv[1:] if argv is None else argv
    warning = exposure_warning(args)
    if warning:
        print(warning, file=sys.stderr)
    cmd = build_command(args)
    env = dict(os.environ)
    env.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    try:
        return subprocess.call(cmd, cwd=UI_DIR, env=env)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
