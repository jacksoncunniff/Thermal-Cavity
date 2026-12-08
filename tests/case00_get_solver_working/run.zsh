#!/bin/zsh

# this script is intended to run the cavity flow case with an increasing 
# refined mesh and to save the outputs to ~/results/convergence_study_{date}.

set -e

PROJECT_DIR="${0:A:h:h:h}"
PYTHON="$PROJECT_DIR/.venv/bin/python"

# echo "$PROJECT_DIR"
# echo "$PYTHON"

nx=128
ny=128
nz=32
dt=1e-3
t=8
re=1000
ulid=5
ord=2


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
            # --o "$o" \
        

