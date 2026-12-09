#!/bin/zsh

# this script is intended to run the cavity flow case with an increasing 
# refined mesh and to save the outputs to ~/results/convergence_study_{date}.

set -e

PROJECT_DIR="${0:A:h:h:h}"
PYTHON="$PROJECT_DIR/.venv/bin/python"

grids=(32x32 64x64 128x128)
re_values=(100 400 1000)

nz=32
dt=1e-3
t=30
ulid=1
ord=2

for grid in "${grids[@]}"; do
    nx=${grid%x*}
    ny=${grid#*x}

    for re in "${re_values[@]}"; do
        o="output/${nx}x${ny}_Re${re}"
        print -r -- "Running ${nx}x${ny} at Re=${re} -> ${o}"

        PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}" \
            "$PYTHON" -m src.solver.run \
                --nx "$nx" \
                --ny "$ny" \
                --nz "$nz" \
                --dt "$dt" \
                --t "$t" \
                --re "$re" \
                --ulid "$ulid" \
                --ord "$ord" \
                --o "$o"
    done
done