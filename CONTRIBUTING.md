# Contributing

Bug reports are most useful with the Koboshi version, the engine and its version, the command, and
the part of the log around the failure. Remove prompts and keys first.

For a change:
- Add a test to `tests/test_koboshi.py`. The tests run the whole server against
  `tests/fake_engine.py`, whose behaviour the prompt controls, so a new failure mode is a few lines there.
- `PYTHONPATH=src python3 -m unittest discover tests`, `uvx ruff check .` and `uvx mypy` have to pass.
- The package has no dependencies and runs on the Python 3.9 that comes with Apple's command line
  tools. Please keep it that way.

How the parts fit together:
- `engine.py` owns the process. One thread starts it, watches it and restarts it.
- `proxy.py` owns the client connections and never closes its port while the engine restarts.
- `cache.py` is the optional response cache, `launchd.py` the service file, `cli.py` the commands.
