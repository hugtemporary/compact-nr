@echo off
rem The release's own program, unchanged, with the loader in mods\ (INTEGRATION I20). F2 opens the panel.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0compactnr-tools\run.ps1" -NR off -Exe larp-0.8.1-release.exe
