# Anvil-LLM cluster worker installer for Windows 11.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File anvil-worker.ps1
#   -Master https://192.168.1.143 -Token anvj_... -Insecure
#
# Double-click deploy/anvil-worker.bat to start this script. It installs
# Python if needed (portable embeddable build in a "python" folder next to this script),
# fetches the worker agent from the master, downloads the official llama.cpp
# Windows CUDA 12 build plus its cudart zip, opens the firewall for the RPC
# and status ports (with an elevation prompt), and starts the worker in the
# background for this session. Starting at logon (scheduled task, not a Windows
# service) is optional: setup asks, or pass -Autostart / -NoAutostart.
#   -Command "autostart on|off|status"   turn the logon task on or off, or show it
#   -Command "cache-dir"                 show where the RPC cache is and how big it is
#   -Command "cache-dir D:\Anvil-Worker\rpc-cache --move"
#                                        change the RPC cache folder and move the existing cache there
#   -Command "cache-clear"               empty the RPC tensor cache (asks first; add --yes to skip)
#
# Menu afterwards:
#   1) Add worker to master  2) Remove this worker from master  3) Uninstall  4) Status  5) Local llama-server
#   6) Autostart at logon  7) Change cache/data drive  8) Clear the RPC cache
#
# Windows Firewall must allow inbound TCP 50052 (rpc-server) and 50070 (status
# page) from the master. This script will ask for permission to add those rules.

param(
    [string]$Master = "",
    [string]$Token = "",
    [switch]$Insecure,
    [string]$Fingerprint = "",
    [string]$AgentSha256 = "",
    [string]$Name = "",
    [int]$RpcPort = 50052,
    [int]$AgentPort = 50070,
    [switch]$SkipLlama,
    [switch]$NoTask,
    [switch]$Autostart,
    [switch]$NoAutostart,
    [string]$Command = "",
    [string]$CacheDir = "",
    [string]$InstallDir = ""
)

$ErrorActionPreference = "Stop"
# v1.6.1c: the worker lives in the folder anvil-worker.bat / this script was started from,
# not in %LOCALAPPDATA%\Anvil-Worker any more. anvil-worker.bat passes -InstallDir "%~dp0.".
# The copied PowerShell/cmd commands from the Cluster tab save this script in %TEMP%, so when
# the script sits in the temp folder the current folder is used instead.
function Resolve-AnvilInstallDir([string]$Requested) {
    $dir = $Requested
    if (-not $dir) {
        $dir = $PSScriptRoot
        if (-not $dir -and $PSCommandPath) { $dir = Split-Path -Parent $PSCommandPath }
        if ($dir -and $env:TEMP) {
            try {
                $temp = [System.IO.Path]::GetFullPath($env:TEMP).TrimEnd('\', '/')
                $here = [System.IO.Path]::GetFullPath($dir).TrimEnd('\', '/')
                if ($here -ieq $temp) { $dir = (Get-Location).ProviderPath }
            } catch {}
        }
    }
    if (-not $dir) { $dir = (Get-Location).ProviderPath }
    return [System.IO.Path]::GetFullPath($dir).TrimEnd('\', '/')
}

$InstallDir = Resolve-AnvilInstallDir $InstallDir
$PythonDir = Join-Path $InstallDir "python"
# Old installs (before v1.6.1c) lived in %LOCALAPPDATA%\Anvil-Worker. If there is a config there
# and none here, copy it once so the worker keeps its id and secret. The old folder is left as it is.
$LegacyDir = ""
if ($env:LOCALAPPDATA) { $LegacyDir = Join-Path $env:LOCALAPPDATA "Anvil-Worker" }
if ($LegacyDir -and (Test-Path $LegacyDir)) {
    try {
        $legacyFull = [System.IO.Path]::GetFullPath($LegacyDir).TrimEnd('\', '/')
        if ($legacyFull -ine $InstallDir) {
            $legacyConfig = Join-Path $LegacyDir "config.json"
            $newConfig = Join-Path $InstallDir "config.json"
            if ((Test-Path $legacyConfig) -and -not (Test-Path $newConfig)) {
                New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
                Copy-Item -LiteralPath $legacyConfig -Destination $newConfig -Force
                # If the old settings don't say where the big files are, and the old folder has a
                # llama.cpp download or RPC cache, point data_dir / rpc_cache_dir at the old folder
                # so nothing is downloaded again (same as the agent's migrate_legacy_windows_home).
                try {
                    $legacyCfg = Get-Content -LiteralPath $newConfig -Raw | ConvertFrom-Json
                    $changed = $false
                    $legacyLlama = Join-Path $LegacyDir "llama"
                    $legacyCache = Join-Path $LegacyDir "rpc-cache"
                    if (-not $legacyCfg.data_dir -and ((Test-Path $legacyLlama) -or (Test-Path $legacyCache))) {
                        $legacyCfg | Add-Member -NotePropertyName "data_dir" -NotePropertyValue $legacyFull -Force
                        $changed = $true
                    }
                    if (-not $legacyCfg.rpc_cache_dir -and (Test-Path $legacyCache)) {
                        $legacyCfg | Add-Member -NotePropertyName "rpc_cache_dir" -NotePropertyValue $legacyCache -Force
                        $changed = $true
                    }
                    if ($changed) {
                        $json = $legacyCfg | ConvertTo-Json -Depth 20
                        [System.IO.File]::WriteAllText($newConfig, $json, (New-Object System.Text.UTF8Encoding($false)))
                    }
                } catch {}
                Write-Host "Copied the existing worker settings from $LegacyDir to $InstallDir (the old folder was left as it is)."
            }
        } else {
            $LegacyDir = ""
        }
    } catch {}
}
$env:ANVIL_WORKER_HOME = $InstallDir
$AgentPath = Join-Path $InstallDir "anvil_worker.py"
$TaskName = "Anvil-Worker"
$EmbedVersion = "3.12.10"
$DefaultRpcPort = 50052
$DefaultAgentPort = 50070

function Write-Info([string]$Message) {
    Write-Host $Message
}

function Ask([string]$Prompt, [string]$Default = "") {
    $suffix = if ($Default) { " [$Default]" } else { "" }
    $value = Read-Host "$Prompt$suffix"
    if ([string]::IsNullOrWhiteSpace($value)) { return $Default }
    return $value.Trim()
}

function ConvertTo-MasterUrl([string]$Value) {
    $text = ($Value | Out-String).Trim().TrimEnd("/")
    if (-not $text) { return "" }
    if ($text -notmatch "^https?://") { $text = "https://$text" }
    return $text
}

function Use-InsecureHttps {
    if ($PSVersionTable.PSVersion.Major -ge 6) { return }
    if (-not ("AnvilTrustAll" -as [type])) {
        Add-Type @"
using System.Net;
using System.Security.Cryptography.X509Certificates;
public class AnvilTrustAll : ICertificatePolicy {
    public bool CheckValidationResult(ServicePoint s, X509Certificate c, WebRequest r, int p) { return true; }
}
"@
    }
    [System.Net.ServicePointManager]::CertificatePolicy = New-Object AnvilTrustAll
    [System.Net.ServicePointManager]::SecurityProtocol = [System.Net.SecurityProtocolType]::Tls12
}

function Invoke-AnvilDownload([string]$Url, [string]$OutFile) {
    $dir = Split-Path -Parent $OutFile
    if ($dir -and -not (Test-Path $dir)) {
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
    }
    if ($PSVersionTable.PSVersion.Major -ge 6) {
        Invoke-WebRequest -Uri $Url -OutFile $OutFile -UseBasicParsing -SkipCertificateCheck
    } else {
        Use-InsecureHttps
        Invoke-WebRequest -Uri $Url -OutFile $OutFile -UseBasicParsing
    }
}

function Test-RealPython([string]$Exe) {
    if (-not $Exe -or -not (Test-Path $Exe)) { return $false }
    if ($Exe -match "\\WindowsApps\\") { return $false }
    try {
        $ok = & $Exe -c "import sys; print(sys.version_info[:2] >= (3, 8))" 2>$null
        return ($ok -eq "True")
    } catch {
        return $false
    }
}

function Get-EmbeddedPythonUrl {
    $arch = if ($env:PROCESSOR_ARCHITECTURE -match "ARM64") { "arm64" } else { "amd64" }
    return "https://www.python.org/ftp/python/$EmbedVersion/python-$EmbedVersion-embed-$arch.zip"
}

function Install-EmbeddedPython {
    $python = Join-Path $PythonDir "python.exe"
    if (Test-RealPython $python) { return $python }
    Write-Info "Python 3 was not found. Downloading a portable copy ($EmbedVersion) into $PythonDir ..."
    New-Item -ItemType Directory -Force -Path $PythonDir | Out-Null
    $zip = Join-Path $env:TEMP "anvil-python-embed.zip"
    Invoke-WebRequest -Uri (Get-EmbeddedPythonUrl) -OutFile $zip -UseBasicParsing
    Expand-Archive -Path $zip -DestinationPath $PythonDir -Force
    Remove-Item $zip -Force -ErrorAction SilentlyContinue
    Get-ChildItem -Path $PythonDir -Filter "python*._pth" | ForEach-Object {
        $text = Get-Content $_.FullName -Raw
        $text = $text -replace "(?m)^#import site", "import site"
        if ($text -notmatch "(?m)^import site") { $text = $text.TrimEnd() + "`r`nimport site`r`n" }
        Set-Content -Path $_.FullName -Value $text -NoNewline
    }
    if (-not (Test-RealPython $python)) {
        throw "Could not install a portable Python. Install Python 3.8+ from python.org and run this again."
    }
    Write-Info "  Portable Python is ready: $python"
    return $python
}

function Get-AnvilPython {
    $embedded = Join-Path $PythonDir "python.exe"
    if (Test-RealPython $embedded) { return $embedded }
    foreach ($name in @("python", "python3", "py")) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if ($cmd -and (Test-RealPython $cmd.Source)) { return $cmd.Source }
    }
    $py = Get-Command "py" -ErrorAction SilentlyContinue
    if ($py) {
        try {
            $exe = & $py.Source -3 -c "import sys; print(sys.executable)" 2>$null
            if (Test-RealPython $exe) { return $exe }
        } catch {}
    }
    return Install-EmbeddedPython
}

function Get-AgentFromMaster([string]$MasterUrl) {
    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    $url = "$MasterUrl/cluster/anvil_worker.py"
    Write-Info "  Downloading the worker agent from $url ..."
    Invoke-AnvilDownload $url $AgentPath
    if (-not (Test-Path $AgentPath) -or ((Get-Item $AgentPath).Length -lt 100)) {
        throw "The master did not return anvil_worker.py. Check the address and that Cluster Control is available."
    }
    if ($script:AgentSha256) {
        $got = (Get-FileHash -Algorithm SHA256 $AgentPath).Hash
        if ($got -ne $script:AgentSha256.ToUpperInvariant()) {
            throw "anvil_worker.py hash mismatch. Refusing to continue."
        }
    }
    $self = $PSCommandPath
    if ($self) {
        $srcDir = [System.IO.Path]::GetFullPath((Split-Path -Parent $self)).TrimEnd('\')
        $dstDir = [System.IO.Path]::GetFullPath($InstallDir).TrimEnd('\')
        if ($srcDir -ine $dstDir) {
            Copy-Item $self (Join-Path $InstallDir "anvil-worker.ps1") -Force
            $bat = Join-Path $srcDir "anvil-worker.bat"
            if (Test-Path $bat) {
                Copy-Item $bat (Join-Path $InstallDir "anvil-worker.bat") -Force
            }
        }
    }
}

function Add-AnvilFirewallRules {
    Write-Info ""
    Write-Info "Windows Firewall needs inbound rules so the master can reach this PC:"
    Write-Info "  TCP $RpcPort  rpc-server (model split)"
    Write-Info "  TCP $AgentPort  local status page"
    Write-Info "A Windows elevation prompt will appear. Please accept it so the rules can be added."
    $script = @"
`$ErrorActionPreference = 'SilentlyContinue'
netsh advfirewall firewall delete rule name='Anvil-Worker RPC' | Out-Null
netsh advfirewall firewall delete rule name='Anvil-Worker status' | Out-Null
netsh advfirewall firewall add rule name='Anvil-Worker RPC' dir=in action=allow protocol=TCP localport=$RpcPort profile=any | Out-Null
netsh advfirewall firewall add rule name='Anvil-Worker status' dir=in action=allow protocol=TCP localport=$AgentPort profile=any | Out-Null
if (`$LASTEXITCODE -ne 0) { exit 1 }
"@
    $tmp = Join-Path $env:TEMP "anvil-worker-firewall.ps1"
    Set-Content -Path $tmp -Value $script -Encoding UTF8
    try {
        $proc = Start-Process -FilePath "powershell.exe" -Verb RunAs -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $tmp) -Wait -PassThru
        if ($proc.ExitCode -eq 0) {
            Write-Info "  Firewall rules added for ports $RpcPort and $AgentPort."
        } else {
            Write-Info "  The firewall rules were not added. Add inbound TCP $RpcPort and $AgentPort yourself, or the master will not see this PC."
        }
    } catch {
        Write-Info "  The elevation prompt was declined. Add inbound TCP $RpcPort and $AgentPort yourself, or the master will not see this PC."
    }
}

function Remove-AnvilFirewallRules {
    $script = @"
`$ErrorActionPreference = 'SilentlyContinue'
netsh advfirewall firewall delete rule name='Anvil-Worker RPC' | Out-Null
netsh advfirewall firewall delete rule name='Anvil-Worker status' | Out-Null
netsh advfirewall firewall delete rule name='Anvil-Worker llama-server' | Out-Null
"@
    $tmp = Join-Path $env:TEMP "anvil-worker-firewall-remove.ps1"
    Set-Content -Path $tmp -Value $script -Encoding UTF8
    try {
        Start-Process -FilePath "powershell.exe" -Verb RunAs -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $tmp) -Wait -PassThru | Out-Null
    } catch {}
}

function Get-AgentArgs([string]$Subcommand) {
    $argsList = @($AgentPath, $Subcommand)
    if ($script:Master) { $argsList += @("--master", $script:Master) }
    if ($script:Token) { $argsList += @("--token", $script:Token) }
    if ($script:Fingerprint) { $argsList += @("--fingerprint", $script:Fingerprint) }
    if ($script:Name) { $argsList += @("--name", $script:Name) }
    if ($RpcPort -and $RpcPort -ne $DefaultRpcPort) { $argsList += @("--rpc-port", "$RpcPort") }
    if ($AgentPort -and $AgentPort -ne $DefaultAgentPort) { $argsList += @("--agent-port", "$AgentPort") }
    if ($SkipLlama) { $argsList += "--skip-llama" }
    if ($NoTask -or $NoAutostart) { $argsList += "--no-autostart" }
    if ($Autostart) { $argsList += "--autostart" }
    if ($CacheDir) { $argsList += @("--cache-dir", $CacheDir) }
    return $argsList
}

function ConvertTo-NativeArgument([string]$Value) {
    # Quote one argument the way CommandLineToArgvW / the C runtime parse it.
    if ($Value.Length -gt 0 -and $Value -notmatch '[\s"]') { return $Value }
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.Append('"')
    $slashes = 0
    foreach ($ch in $Value.ToCharArray()) {
        if ($ch -eq '\') { $slashes++; continue }
        if ($ch -eq '"') {
            [void]$sb.Append([char]'\', ($slashes * 2 + 1))
            [void]$sb.Append('"')
            $slashes = 0
            continue
        }
        if ($slashes) { [void]$sb.Append([char]'\', $slashes); $slashes = 0 }
        [void]$sb.Append($ch)
    }
    if ($slashes) { [void]$sb.Append([char]'\', ($slashes * 2)) }
    [void]$sb.Append('"')
    return $sb.ToString()
}

function Invoke-PythonConsole {
    # v1.6.1c: run the agent attached to this console, so its output and its input() prompts
    # (cache folder, autostart) show live. Do NOT use "& python ... | Out-Host": PowerShell
    # reads a pipeline line by line, so a prompt without a newline is not shown until the
    # user presses Enter. Also do not call python with "&" inside a function whose result is
    # assigned ($code = Invoke-Agent ...): that captures all of Python's stdout.
    param(
        [string]$Python,
        [string[]]$Arguments
    )
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Python
    $psi.UseShellExecute = $false   # inherit this console's stdin/stdout/stderr
    $all = @("-u") + @($Arguments)
    $psi.Arguments = (@($all | ForEach-Object { ConvertTo-NativeArgument ([string]$_) }) -join " ")
    try { $psi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1" } catch {}
    try { $psi.EnvironmentVariables["ANVIL_WORKER_HOME"] = $InstallDir } catch {}
    $proc = [System.Diagnostics.Process]::Start($psi)
    $proc.WaitForExit()
    return [int]$proc.ExitCode
}

function Invoke-Agent {
    param(
        [string]$Subcommand,
        [string]$Python
    )
    if (-not (Test-Path $AgentPath)) {
        if (-not $script:Master) { throw "The worker agent is not installed yet. Choose option 1 and enter the master address." }
        Get-AgentFromMaster $script:Master
    }
    $argList = Get-AgentArgs $Subcommand
    return (Invoke-PythonConsole -Python $Python -Arguments $argList)
}

function Show-Notes {
    Write-Info ""
    Write-Info "Notes:"
    Write-Info "  * The worker lives in $InstallDir. It only starts at logon if you chose autostart (menu 6 or 'autostart on')."
    Write-Info "  * Without autostart, start it again after a reboot by running:  anvil-worker.bat -Command run"
    Write-Info "  * Status page: http://<this-pc>:$AgentPort/"
    Write-Info "  * Splitting a model over a 1 Gbit LAN is often slow, because llama.cpp RPC moves tensors between machines. A faster link (or keeping more of the model on the 3060) works better."
    Write-Info "  * rpc-server has no password. Keep this PC on your LAN or Tailscale only."
    Write-Info "  * A local llama-server (menu 5) is advertised to the master as its own model. Running it and an RPC split on the same GPU at once will compete for VRAM."
}

function Install-Worker([string]$Python) {
    if (-not $script:Master) {
        $script:Master = ConvertTo-MasterUrl (Ask "Master address (e.g. 192.168.1.143 or https://192.168.1.143)" $script:Master)
    } else {
        $script:Master = ConvertTo-MasterUrl $script:Master
    }
    if (-not $script:Master) { throw "A master address is needed." }
    if ($script:Master.StartsWith("https://") -and -not $script:Fingerprint) {
        $script:Fingerprint = Ask "Master certificate SHA-256 fingerprint (from the Cluster tab, blank if the certificate is publicly trusted)" ""
    }
    if ($script:Master.StartsWith("https://") -and $script:Fingerprint) {
        $uri = [Uri]$script:Master
        $tcp = New-Object System.Net.Sockets.TcpClient($uri.Host, $(if ($uri.Port -gt 0) { $uri.Port } else { 443 }))
        $ssl = New-Object System.Net.Security.SslStream($tcp.GetStream(), $false, { $true })
        $ssl.AuthenticateAsClient($uri.Host)
        $hash = [BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash($ssl.RemoteCertificate.GetRawCertData())).Replace("-", "")
        $ssl.Close(); $tcp.Close()
        $want = ($script:Fingerprint -replace "[:\s]", "").ToUpperInvariant()
        if ($hash -ne $want) { throw "Master certificate fingerprint did not match. Refusing to continue." }
    }
    if (-not $script:Token) {
        $script:Token = Ask "Join token (from the Cluster tab on the master)"
    }
    if (-not $script:Token) { throw "A join token is needed. Copy it from the master's Cluster tab." }

    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    Get-AgentFromMaster $script:Master
    Add-AnvilFirewallRules
    Write-Info "Joining $script:Master ..."
    $code = Invoke-Agent -Subcommand "setup" -Python $Python
    if ($code -ne 0) { return $code }
    Show-Notes
    return 0
}

function Remove-AnvilLogonTask {
    $startup = Join-Path ([Environment]::GetFolderPath("Startup")) "$TaskName.cmd"
    if (Test-Path $startup) { Remove-Item -LiteralPath $startup -Force -ErrorAction SilentlyContinue }
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $null = & schtasks /Query /TN $TaskName 2>&1 | Out-String
        if ($LASTEXITCODE -ne 0) { return }
        $out = & schtasks /Delete /TN $TaskName /F 2>&1 | Out-String
        $code = $LASTEXITCODE
    } catch {
        $out = "$_"
        $code = 1
    } finally {
        $ErrorActionPreference = $prev
    }
    if ($code -ne 0) {
        Write-Info "  Could not remove the scheduled task '$TaskName': $($out.Trim())"
        Write-Info "  Open Command Prompt or PowerShell as administrator and run:"
        Write-Info "    schtasks /Delete /TN $TaskName /F"
    }
}

function Invoke-Autostart([string]$Python, [string]$Mode) {
    if (-not $Mode) { $Mode = "status" }
    if ($Mode -notin @("on", "off", "status")) {
        Write-Info "Use: autostart on, autostart off or autostart status"
        return 2
    }
    if (-not (Test-Path $AgentPath)) {
        Write-Info "The worker agent is not installed yet. Choose option 1 first."
        return 1
    }
    return (Invoke-PythonConsole -Python $Python -Arguments @($AgentPath, "autostart", $Mode))
}

function Split-CommandText([string]$Text) {
    # Split on spaces, keeping "quoted parts" together (paths with spaces).
    $items = @()
    foreach ($m in [regex]::Matches($Text, '"([^"]*)"|(\S+)')) {
        if ($m.Groups[1].Success) { $items += $m.Groups[1].Value } else { $items += $m.Groups[2].Value }
    }
    return $items
}

function Invoke-CacheDir([string]$Python, [string[]]$Rest) {
    if (-not (Test-Path $AgentPath)) {
        Write-Info "The worker agent is not installed yet. Choose option 1 first."
        return 1
    }
    $agentArgs = @($AgentPath, "cache-dir")
    if ($Rest) { $agentArgs += $Rest }
    return (Invoke-PythonConsole -Python $Python -Arguments $agentArgs)
}

function Uninstall-Worker([string]$Python) {
    if (Test-Path $AgentPath) {
        $null = Invoke-Agent -Subcommand "uninstall" -Python $Python
    } else {
        Remove-AnvilLogonTask
    }
    Remove-AnvilFirewallRules
    if (Test-Path $InstallDir) {
        # The agent already removes its own files. The folder is the one the .bat was run from, so
        # only remove known worker leftovers (portable Python), never the whole folder.
        Start-Sleep -Milliseconds 400
        if (Test-Path $PythonDir) {
            Remove-Item -LiteralPath $PythonDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
    Write-Info "Anvil-LLM worker removed from this PC."
    return 0
}

# ----- start -----
try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
} catch {}

Write-Info "Anvil-LLM Windows worker"
Write-Info "Install folder: $InstallDir"
if ($Master) { $script:Master = ConvertTo-MasterUrl $Master }
if ($Token) { $script:Token = $Token }
if ($Fingerprint) { $script:Fingerprint = $Fingerprint }
if ($AgentSha256) { $script:AgentSha256 = $AgentSha256 }

$python = Get-AnvilPython
Write-Info "Using Python: $python"

$action = $Command.Trim().ToLower()
if (-not $action) {
    if ($script:Master -and $script:Token) { $action = "setup" }
}

if ($action -in @("setup", "join", "1", "add")) {
    exit (Install-Worker $python)
}
if ($action -in @("leave", "remove", "2")) {
    exit (Invoke-Agent -Subcommand "leave" -Python $python)
}
if ($action -in @("uninstall", "3")) {
    exit (Uninstall-Worker $python)
}
if ($action -in @("status", "4")) {
    exit (Invoke-Agent -Subcommand "status" -Python $python)
}
if ($action -in @("server", "5")) {
    exit (Invoke-Agent -Subcommand "server" -Python $python)
}
if ($action -in @("run")) {
    exit (Invoke-Agent -Subcommand "run" -Python $python)
}
if ($action -in @("cache-clear", "cache-clear --yes")) {
    if (-not (Test-Path $AgentPath)) { Write-Info "The worker agent is not installed yet. Choose option 1 first."; exit 1 }
    $clearArgs = @($AgentPath) + @($action -split "\s+")
    exit (Invoke-PythonConsole -Python $python -Arguments $clearArgs)
}
$cacheVerbs = @("cache-dir", "cachedir", "cache")
$firstWord = ""
$commandParts = @(Split-CommandText $Command.Trim())
if ($commandParts.Count -gt 0) { $firstWord = $commandParts[0].ToLower() }
if ($cacheVerbs -contains $firstWord) {
    $rest = @()
    if ($commandParts.Count -gt 1) { $rest = @($commandParts[1..($commandParts.Count - 1)]) }
    exit (Invoke-CacheDir $python $rest)
}
if ($action -like "autostart*") {
    $mode = ($action -replace "^autostart", "").Trim()
    exit (Invoke-Autostart $python $mode)
}

# Guided menu (same as the Linux worker).
while ($true) {
    $joined = Test-Path (Join-Path $InstallDir "config.json")
    Write-Info ""
    Write-Info "Anvil-LLM worker"
    Write-Info "  1) Add worker to master"
    Write-Info "  2) Remove this worker from master"
    Write-Info "  3) Uninstall"
    Write-Info "  4) Status"
    Write-Info "  5) Configure a local llama-server"
    Write-Info "  6) Autostart at logon (on / off)"
    Write-Info "  7) Change cache/data drive"
    Write-Info "  8) Clear the RPC cache"
    Write-Info "  0) Exit"
    $choice = Ask "Choose" $(if ($joined) { "4" } else { "1" })
    switch ($choice) {
        "1" { Install-Worker $python | Out-Null }
        "2" { Invoke-Agent -Subcommand "leave" -Python $python | Out-Null }
        "3" {
            $yes = Ask "Really uninstall from this PC? (y/n)" "n"
            if ($yes -match "^y") { exit (Uninstall-Worker $python) }
        }
        "4" { Invoke-Agent -Subcommand "status" -Python $python | Out-Null }
        "5" { Invoke-Agent -Subcommand "server" -Python $python | Out-Null }
        "6" {
            if (Test-Path $AgentPath) {
                $null = Invoke-PythonConsole -Python $python -Arguments @($AgentPath, "autostart", "status")
                Write-Info "  1) Turn autostart on (start the worker when you log in)"
                Write-Info "  2) Turn autostart off"
                Write-Info "  0) Back"
                $auto = Ask "Choose" "0"
                if ($auto -eq "1") { Invoke-Autostart $python "on" | Out-Null }
                elseif ($auto -eq "2") { Invoke-Autostart $python "off" | Out-Null }
            } else {
                Write-Info "The worker agent is not installed yet. Choose option 1 first."
            }
        }
        { $_ -in @("0", "q", "exit") } { exit 0 }
        "7" {
            if (Test-Path $AgentPath) {
                # Shows the current folder, lists drives and asks for the new folder (and whether to move).
                $null = Invoke-PythonConsole -Python $python -Arguments @($AgentPath, "cache-dir", "--ask")
            } else {
                Write-Info "The worker agent is not installed yet. Choose option 1 first."
            }
        }
        "8" {
            if (Test-Path $AgentPath) {
                $null = Invoke-PythonConsole -Python $python -Arguments @($AgentPath, "cache-clear")
            } else {
                Write-Info "The worker agent is not installed yet. Choose option 1 first."
            }
        }
        default { Write-Info "Please choose 1, 2, 3, 4, 5, 6, 7, 8 or 0." }
    }
}
