#!/bin/bash
# Copyright 2026 Luis M. B. Varona
#
# Licensed under the MIT license <LICENSE or
# http://opensource.org/licenses/MIT>. This file may not be copied, modified, or
# distributed except according to those terms.

set -euo pipefail

cd "$(dirname "$0")"  # Change to the directory containing this script

# Sync and activate (and create, if no environment already exists) a virtual
# environment exactly matching the dependencies used in development
uv sync --locked
source .venv/bin/activate

# Run the validation test both on the minimum supported versions of the
# dependencies and on the actual up-to-date environment's versions
uv run --isolated --python 3.13 --resolution lowest-direct pytest
pytest

# Run the main script to produce the data and figures used for the project
python src/main.py
