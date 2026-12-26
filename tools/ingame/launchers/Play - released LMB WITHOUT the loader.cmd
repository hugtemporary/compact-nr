@echo off
rem The release's own program and no mod at all: to compare with "Play - released LMB with the loader".
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0compactnr-tools\run.ps1" -NR off -NoMods -Exe larp-0.8.1-release.exe
