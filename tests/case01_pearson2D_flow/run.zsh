#!/bin/zsh

# this script is intended to run the cavity flow case with an increasing 
# refined mesh and to save the outputs to ~/results/convergence_study_{date}.

set -e

PROJECT_DIR="${0:A:h:h:h}"
PYTHON="$PROJECT_DIR/.venv/bin/python"

# echo "$PROJECT_DIR"
# echo "$PYTHON"

nx=32
ny=32
nz=32
dt=1e-2
t=2
re=100
ulid=1
ord=2
case="pearson"

PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}" \
    "$PYTHON" -m src.solver.run \
            --nx "$nx"       \
            --ny "$ny"       \
            --nz "$nz"       \
            --dt "$dt"      \
            --t "$t"        \
            --re "$re"      \
            --ulid "$ulid"  \
            --ord "$ord"    \
            --case "$case" \
            # --o "$o" \
        

