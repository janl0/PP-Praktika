#!/bin/bash
# Usage: source setup.sh   (loads the modules and activates the Python venv; creates it on first use)

module load gcc/13.5.0-z3yq openmpi/5.0.11-cdbr scorep/10.1-uvey cmake/4.4

VENV=/work/scratch/kurse/kurs00107/$(whoami)/venv
if [ ! -d "$VENV" ]; then
  echo "Creating venv: $VENV"
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q plotille matplotlib
fi
source "$VENV/bin/activate"
