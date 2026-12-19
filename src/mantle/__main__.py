"""`python -m mantle COMMAND [ARGS...]` runs the console command `mantle-COMMAND` with ARGS, read from this install's
entry points, so a machine whose application control blocks the unsigned `mantle-*.exe` launchers runs every command
through Python itself. With no COMMAND it lists them."""
import sys
import tomllib
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path

PREFIX = "mantle-"


#: The project file of a source checkout, beside the package's src folder.
PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def commands():
    """The console commands of the code that runs, by the name after PREFIX: the scripts of the pyproject.toml beside
    it when it runs from a checkout, whose installed metadata can be older, else the install's entry points."""
    if PYPROJECT.is_file():
        scripts = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["scripts"]
        found = [EntryPoint(n, v, "console_scripts") for n, v in scripts.items()]
    else:
        found = entry_points(group="console_scripts")
    return {e.name[len(PREFIX):]: e for e in found if e.name.startswith(PREFIX)}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    have = commands()
    if not argv or argv[0] not in have:
        said = "unknown command %r; " % argv[0] if argv else ""
        print("usage: python -m mantle COMMAND [ARGS...]; %scommands: %s" % (said, ", ".join(sorted(have))),
              file=sys.stderr)
        return 2
    name = PREFIX + argv[0]
    sys.argv = [name] + argv[1:]
    return have[argv[0]].load()()


if __name__ == "__main__":
    sys.exit(main())
