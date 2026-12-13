#!/bin/zsh

# this script is intended to run the cavity flow case with an increasing 
# refined mesh and to save the outputs to ~/results/convergence_study_{date}.

set -e

PROJECT_DIR="${0:A:h:h:h}"
PYTHON="$PROJECT_DIR/.venv/bin/python"

# echo "$PROJECT_DIR"
# echo "$PYTHON"

nx=64
ny=64
nz=32
dt=1e-3
t=30
re=100
gr=1e8
pr=0.71
ulid=1
o="output/${nx}x${ny}_Re${re}_Gr${gr}_Pr${pr}"
ord=2


PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}" \
    "$PYTHON" -m src.solver.run \
            --nx "$nx"       \
            --ny "$ny"       \
            --nz "$nz"       \
            --dt "$dt"      \
            --t "$t"        \
            --re "$re"      \
            --pr "$pr"      \
            --gr "$gr"      \
            --ulid "$ulid"  \
            --ord "$ord"    \
            --o "$o" \
        

