@echo off
rem The network through the NGX feature DLL of ours (compactnr\nvngx_dlssnr.dll), loaded by the host itself
rem and handed its queue: the same picture as "Play - compact NR ON", by the other route. No NVIDIA NGX core.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0compactnr-tools\run.ps1" -NR on -Via ngx
