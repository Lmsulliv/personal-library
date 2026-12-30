@echo off
rem cargo starts tests and programs through this on Windows (see build-native.ps1). Windows looks for
rem DLLs beside the program first; an older onnxruntime.dll that comes with it would be used otherwise.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0link-dlls.ps1" "%~1"
%*
exit /b %errorlevel%
