Found. CFD
sync
#!/usr/bin/env zsh
set -eu

docs_dir="${0:A:h}"
overleaf_dir="$docs_dir/overleaf"

if [[ ! -d "$docs_dir/figures" ]]; then
  print -u2 -- "Expected figures/ beside this script."
  exit 1
fi

if [[ ! -e "$overleaf_dir/.git" ]]; then
  print -u2 -- "Expected an Overleaf Git checkout at $overleaf_dir."
  exit 1
fi

if ! git -C "$overleaf_dir" diff --cached --quiet; then
  print -u2 -- "Overleaf has staged changes. Commit or unstage them before syncing."
  exit 1
fi

git -C "$overleaf_dir" pull --ff-only origin main

sync_dirs=(figures)
if [[ -d "$docs_dir/tables" ]]; then
  sync_dirs+=(tables)
fi

for folder in "${sync_dirs[@]}"; do
  rsync -av --delete "$docs_dir/$folder/" "$overleaf_dir/$folder/"
done

git -C "$overleaf_dir" add -A -- "${sync_dirs[@]}"

if git -C "$overleaf_dir" diff --cached --quiet; then
  print -- "No figure or table changes to commit."
else
  git -C "$overleaf_dir" commit -m "Sync figures and tables"
fi

git -C "$overleaf_dir" push origin HEAD:main
print -- "Overleaf sync complete."