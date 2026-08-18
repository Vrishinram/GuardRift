"""
Entry point for `python -m guardrift`.

Forwards to the Typer CLI app defined in cli.py.
"""

from guardrift.cli import app

if __name__ == "__main__":
    app()
