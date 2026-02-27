"""
Process MP3D dataset: capture pinhole/ERP visuals, binaural audio,
and multi-order ambisonics (1st–4th) for all complete sequences.

This is the main entry point — delegates to process_sequences.py.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from process_sequences import main as process_main


if __name__ == "__main__":
    process_main()
