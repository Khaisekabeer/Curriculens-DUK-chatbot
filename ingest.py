"""Shortcut: `python ingest.py [--resume]` rebuilds the indexes (see duk_tutor/ingest.py)."""

import runpy

if __name__ == "__main__":
    runpy.run_module("duk_tutor.ingest", run_name="__main__")
