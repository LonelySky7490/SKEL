#!/usr/bin/env python3
"""Single-run worker entry; use run_experiments.sh for the complete experiment suite."""
from skel_exp.trainer import main
if __name__ == '__main__':
    raise SystemExit(main())
