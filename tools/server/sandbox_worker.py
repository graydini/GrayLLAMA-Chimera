#!/usr/bin/env python3
"""Runs inside the GrayLLAMA sandbox cage and executes the model-written edit script."""
import runpy
import sys
import traceback


def main():
    if len(sys.argv) < 2:
        print("sandbox_worker: missing script path")
        return 2
    try:
        runpy.run_path(sys.argv[1], run_name="__main__")
        return 0
    except SystemExit as e:
        if e.code is None:
            return 0
        return e.code if isinstance(e.code, int) else 1
    except BaseException:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
