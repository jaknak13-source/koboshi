"""Keep a local LLM server answering: supervised engine, requests held across restarts."""
import sys

__version__ = "0.1.0"

if sys.platform == "win32":
    raise SystemExit("koboshi needs macOS or Linux")
