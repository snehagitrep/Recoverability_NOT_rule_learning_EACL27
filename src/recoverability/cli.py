"""Command-line and logging setup shared by the pipeline scripts."""
from __future__ import annotations

import argparse
import logging

from .config import load_config


def parse_args(description: str, add_arguments=None) -> tuple[argparse.Namespace, dict]:
    """Parse ``--config`` plus script-specific options and load the configuration."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/config.yaml")
    if add_arguments:
        add_arguments(parser)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return args, load_config(args.config)
