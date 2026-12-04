# Keep this environment isolated from per-user site-packages
# ($env:APPDATA\Python\Python312\site-packages), which otherwise leak into
# every conda env and break plugin auto-loading (e.g. pytest).
$env:PYTHONNOUSERSITE = "1"
