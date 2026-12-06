@echo off
setlocal EnableExtensions
title Anvil-LLM worker
cd /d "%~dp0"

where powershell >nul 2>&1
if errorlevel 1 (
  echo PowerShell is required to install the Anvil-LLM worker.
  pause
  exit /b 1
)

set "PS1=%~dp0anvil-worker.ps1"
if not exist "%PS1%" set "PS1=%LOCALAPPDATA%\Anvil-Worker\anvil-worker.ps1"

if exist "%PS1%" (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%PS1%" %*
  goto :done
)

echo anvil-worker.ps1 was not found next to this file.
echo It will ask for the master address and download the installer from there.
echo.
powershell -NoProfile -ExecutionPolicy Bypass -Command "& { $ErrorActionPreference='Stop'; $m = Read-Host 'Master address (e.g. 192.168.1.143)'; if (-not $m) { throw 'A master address is needed.' }; $m = $m.Trim().TrimEnd('/'); if ($m -notmatch '^https?://') { $m = 'https://' + $m }; if ($m.StartsWith('https://')) { try { Add-Type 'using System.Net;using System.Security.Cryptography.X509Certificates;public class AnvilTrustAll:ICertificatePolicy{public bool CheckValidationResult(ServicePoint s,X509Certificate c,WebRequest r,int p){return true;}}' } catch {}; [Net.ServicePointManager]::CertificatePolicy = New-Object AnvilTrustAll; [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 }; $dir = Join-Path $env:LOCALAPPDATA 'Anvil-Worker'; New-Item -ItemType Directory -Force -Path $dir | Out-Null; $p = Join-Path $dir 'anvil-worker.ps1'; Invoke-WebRequest ($m + '/cluster/anvil-worker.ps1') -OutFile $p -UseBasicParsing; & $p -Master $m }"

:done
if errorlevel 1 (
  echo.
  echo The installer stopped with an error.
  pause
  exit /b 1
)
endlocal
