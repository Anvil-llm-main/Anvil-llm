@echo off
setlocal EnableExtensions
set "ANVIL_BAT_DIR=%~dp0."
title Anvil-LLM worker
cd /d "%~dp0"

where powershell >nul 2>&1
if errorlevel 1 (
  echo PowerShell is required to install the Anvil-LLM worker.
  pause
  exit /b 1
)

rem The worker lives in the folder this .bat was started from (v1.6.1c), not in %LOCALAPPDATA%\Anvil-Worker.
rem %~dp0 ends with a backslash, so "%~dp0." is passed to avoid a trailing \" quoting problem.
set "HERE=%~dp0"
set "PS1=%HERE%anvil-worker.ps1"

if exist "%PS1%" (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%PS1%" -InstallDir "%HERE%." %*
  goto :done
)

echo anvil-worker.ps1 was not found next to this file.
echo It will ask for the master address and download the installer into this folder.
echo.
powershell -NoProfile -ExecutionPolicy Bypass -Command "& { $ErrorActionPreference='Stop'; $m = Read-Host 'Master address (e.g. 192.168.1.143)'; if (-not $m) { throw 'A master address is needed.' }; $m = $m.Trim().TrimEnd('/'); if ($m -notmatch '^https?://') { $m = 'https://' + $m }; if ($m.StartsWith('https://')) { try { Add-Type 'using System.Net;using System.Security.Cryptography.X509Certificates;public class AnvilTrustAll:ICertificatePolicy{public bool CheckValidationResult(ServicePoint s,X509Certificate c,WebRequest r,int p){return true;}}' } catch {}; [Net.ServicePointManager]::CertificatePolicy = New-Object AnvilTrustAll; [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 }; $dir = (Resolve-Path -LiteralPath $env:ANVIL_BAT_DIR).Path; $p = Join-Path $dir 'anvil-worker.ps1'; $iwr = @{ Uri = ($m + '/cluster/anvil-worker.ps1'); OutFile = $p; UseBasicParsing = $true }; if ((Get-Command Invoke-WebRequest).Parameters.ContainsKey('SkipCertificateCheck')) { $iwr.SkipCertificateCheck = $true }; Invoke-WebRequest @iwr; & $p -InstallDir "$dir" -Master $m }"

:done
if errorlevel 1 (
  echo.
  echo The installer stopped with an error.
  pause
  exit /b 1
)
endlocal
