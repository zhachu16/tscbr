"""Launcher used by PyInstaller and for running from source: python main.py"""

import sys

from tscbr.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
