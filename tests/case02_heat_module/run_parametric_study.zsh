#!/bin/zsh

set -e

PROJECT_DIR="${0:A:h:h:h}"
PYTHON="$PROJECT_DIR/.venv/bin/python"

grids=(64x64)
re_values=(100 400 1000)
gr_values=(1e2 1e4 1e6)

nz=32
dt=1e-3
t=30
ulid=1
ord=2
pr=0.71

for grid in "${grids[@]}"; do
    nx=${grid%x*}
    ny=${grid#*x}

    for re in "${re_values[@]}"; do
        for gr in "${gr_values[@]}"; do
            o="output/${nx}x${ny}_Re${re}_Gr${gr}_Pr${pr}"
            print -r -- "Running ${nx}x${ny} at Re=${re} -> ${o}"

            PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}" \
                "$PYTHON" -m src.solver.run \
                    --nx "$nx"      \
                    --ny "$ny"      \
                    --nz "$nz"      \
                    --dt "$dt"      \
                    --t "$t"        \
                    --re "$re"      \
                    --pr "$pr"      \
                    --gr "$gr"      \
                    --ulid "$ulid"  \
                    --ord "$ord"    \
                    --o "$o"        \
                    
        done
    done
done