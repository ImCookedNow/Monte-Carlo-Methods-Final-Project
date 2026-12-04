@echo off
rem Keep this environment isolated from per-user site-packages
rem (%APPDATA%\Python\Python312\site-packages), which otherwise leak into
rem every conda env and break plugin auto-loading (e.g. pytest).
set PYTHONNOUSERSITE=1
