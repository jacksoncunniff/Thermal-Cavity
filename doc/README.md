# ~/doc/README.md

This folder contains all of the documentation, writing, figures and tables saved for this project. Within this directory is ~/doc/overleaf which contains a linked git submodule that will allow for access to the code base's generated figures and tables automatically, circumventing the need to manually move images and figures. Another upside to this is the ability to update and reference the tex files locally while taking advantage of the overleaf Zotero integrations.

~/doc/sync.zsh is a simple zsh script that will sync up the ~/doc/overleaf/ directory /figures and /tables when ./sync is called. If /tables is empty it will clear out the overleaf/tables. If tables is missing, the table update will be skipped. 

./sync will pull the latest overleaf changes, copy the local figures and tables into the overleaf directory and push a commit with the latest changes. If there are no overleaf updates to pull, it will still execute the update.

Tables should be .tex files and figures should be .eps or .pdf for proper rendering in overleaf.

