# Keep this environment isolated from per-user site-packages
# (~/AppData/Roaming/Python/Python312/site-packages), which otherwise leak
# into every conda env and break plugin auto-loading (e.g. pytest).
export PYTHONNOUSERSITE=1
