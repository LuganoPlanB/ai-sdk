@rem Copyright (C) 2026-2027 Denis Roio, Plan B foundation
@rem SPDX-License-Identifier: GPL-3.0-or-later
@echo off
setlocal
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%i"
if not defined VSROOT exit /b 1
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
if not defined SDK_WORK set "SDK_WORK=build"
python -B -m ci.build --mode "%MODE%" --version "%VERSION%" --revision "%GITHUB_SHA%" --work "%SDK_WORK%"
exit /b %errorlevel%
