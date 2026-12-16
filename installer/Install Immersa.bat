@echo off
rem Install Immersa.bat: installs Immersa on Windows for the user running it, or updates it to the latest release.
rem Double-click it: it needs internet, but no administrator rights. Run with "uninstall" (the Start menu's Uninstall
rem Immersa shortcut does) to remove Immersa again.
rem The steps are PowerShell, after the marker line further down: this batch part only hands them to PowerShell,
rem so that the installer is one file to download. Everything on the next line runs as one, so it isn't disturbed
rem when an uninstall removes this file's copy in %LOCALAPPDATA%\Immersa (cmd reads a batch file again after each
rem line).
setlocal & set "IMMERSA_INSTALLER=%~f0" & set "IMMERSA_ACTION=%~1" & powershell -NoProfile -ExecutionPolicy Bypass -Command "$t = [IO.File]::ReadAllText($env:IMMERSA_INSTALLER); Invoke-Expression $t.Substring($t.IndexOf([string][char]10 + '#' + 'POWERSHELL'))" & echo. & pause & exit /b

#POWERSHELL
# Immersa's installer, run by the batch line above (Windows PowerShell 5.1, as every Windows 10 and 11 has).
#   install / update (no argument): installs uv (Astral's Python installer, if missing), finds Immersa's latest release
#     on GitHub, and installs it with uv in an environment of its own, with its own Python and the dependency versions
#     pinned for that release (installer/requirements-windows.txt at the release's tag); then makes the shortcuts:
#     Immersa on the desktop and in the Start menu, with Update Immersa and Uninstall Immersa. Running it again updates
#     Immersa to the latest release (and its pinned dependencies).
#   uninstall: removes Immersa, its shortcuts and its folder (%LOCALAPPDATA%\Immersa); uv itself is left installed.
# Nothing needs administrator rights: uv, Python and Immersa all go in the user's own folders.

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'  # PowerShell 5's progress bar slows downloads many times over
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12  # GitHub needs TLS 1.2
$env:UV_PYTHON_PREFERENCE = 'only-managed'  # uv's own Python, never one already on the computer
$Repo = 'aldob/immersa'
$Python = '3.12'  # the Python version the pinned requirements were made for
$AppFolder = Join-Path $env:LOCALAPPDATA 'Immersa'  # a copy of this installer (Update / Uninstall), the app's log
$Desktop = [Environment]::GetFolderPath('Desktop')  # where Windows has it (OneDrive may have moved it)
$StartMenu = Join-Path ([Environment]::GetFolderPath('Programs')) 'Immersa'

function Step($text) {  # a step's heading
    Write-Host ''
    Write-Host $text -ForegroundColor Cyan
}

function Find-Uv {  # uv.exe's path; $null if it isn't installed
    $command = Get-Command uv -ErrorAction SilentlyContinue
    if ($command) { return $command.Source }
    # uv's installer puts it in one of these, and adds it to the PATH of new windows only
    foreach ($folder in @($env:UV_INSTALL_DIR, $env:XDG_BIN_HOME, (Join-Path $env:USERPROFILE '.local\bin'),
                          (Join-Path $env:USERPROFILE '.cargo\bin'))) {
        if ($folder -and (Test-Path (Join-Path $folder 'uv.exe'))) { return (Join-Path $folder 'uv.exe') }
    }
    return $null
}

function New-Shortcut($path, $target, $arguments, $icon, $description) {  # a Windows shortcut (.lnk)
    $shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut($path)
    $shortcut.TargetPath = $target
    $shortcut.Arguments = $arguments
    $shortcut.WorkingDirectory = $env:USERPROFILE  # Immersa's file dialogs open in the user's folder
    if ($icon) { $shortcut.IconLocation = "$icon,0" }
    $shortcut.Description = $description
    $shortcut.Save()
}

function Stop-IfRunning {  # Immersa can't be replaced while it runs: asks for it to be closed first
    while (Get-Process -Name 'immersa-app', 'immersa' -ErrorAction SilentlyContinue) {
        Write-Host 'Immersa is open. Close it, then press Enter to carry on.' -ForegroundColor Yellow
        [void](Read-Host)
    }
}

try {
    if ($env:IMMERSA_ACTION -eq 'uninstall') {
        Write-Host 'Uninstalling Immersa' -ForegroundColor Green
        Stop-IfRunning
        $uv = Find-Uv
        if ($uv) { & $uv tool uninstall immersa }  # (an error here just means it wasn't installed)
        Remove-Item -LiteralPath (Join-Path $Desktop 'Immersa.lnk') -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath $StartMenu -Recurse -ErrorAction SilentlyContinue
        # the folder holds this installer's copy, which may be the one running: removed once this window is done
        # with it (the batch line has already been read in full)
        $removal = "timeout /t 5 /nobreak >nul & rmdir /s /q `"$AppFolder`""
        Start-Process cmd -WindowStyle Hidden -ArgumentList '/c', $removal
        Write-Host ''
        Write-Host 'Immersa is uninstalled. (uv, the tool that installed it, is still installed: it is small and' `
                   'harmless, and other programs may use it.)' -ForegroundColor Green
        exit 0
    }

    Write-Host 'Installing Immersa (or updating it to the latest release). This needs internet; the first time it' `
               'downloads about 1 GB and takes a few minutes.' -ForegroundColor Green
    Stop-IfRunning

    Step '1/4  uv, the tool that installs Python and Immersa'
    $uv = Find-Uv
    if (-not $uv) {
        # Astral's official installer, in a PowerShell of its own (it is written to be run on its own)
        powershell -NoProfile -ExecutionPolicy Bypass -Command 'irm https://astral.sh/uv/install.ps1 | iex'
        $uv = Find-Uv
        if (-not $uv) { throw 'uv could not be installed (see the messages above).' }
    }
    Write-Host "uv: $uv"

    Step '2/4  The latest release of Immersa'
    $release = Invoke-RestMethod -UseBasicParsing -Uri "https://api.github.com/repos/$Repo/releases/latest" `
                                 -Headers @{ 'User-Agent' = 'Immersa-installer' }
    $tag = $release.tag_name
    Write-Host "Latest release: $tag"
    # the dependency versions pinned for that release, if it has them
    $pins = Join-Path $env:TEMP "immersa-requirements-$tag.txt"
    $constraints = @()
    try {
        Invoke-WebRequest -UseBasicParsing -OutFile $pins `
                          -Uri "https://raw.githubusercontent.com/$Repo/$tag/installer/requirements-windows.txt"
        $constraints = @('--constraints', $pins)
        Write-Host 'Dependency versions: as pinned for this release'
    } catch {
        Write-Host 'This release has no pinned dependency versions: the newest ones that fit are used.' `
                   -ForegroundColor Yellow
    }

    Step "3/4  Installing Immersa $tag, with Python $Python and its dependencies"
    $source = "immersa[pyqt6] @ https://github.com/$Repo/archive/refs/tags/$tag.zip"
    & $uv tool install --force --reinstall-package immersa --python $Python @constraints $source
    if ($LASTEXITCODE -ne 0) { throw 'uv could not install Immersa (see the messages above).' }

    Step '4/4  Shortcuts'
    $bin = (& $uv tool dir --bin | Out-String).Trim()
    $app = Join-Path $bin 'immersa-app.exe'
    if (-not (Test-Path $app)) { throw "Immersa was installed, but $app is missing." }
    $icon = Join-Path (& $uv tool dir | Out-String).Trim() 'immersa\Lib\site-packages\immersa\immersa.ico'
    if (-not (Test-Path $icon)) { $icon = $null }  # (an older release without the icon: Windows' default)
    New-Item -ItemType Directory -Force -Path $AppFolder, $StartMenu | Out-Null
    $copy = Join-Path $AppFolder 'Install Immersa.bat'  # the Update and Uninstall shortcuts run this copy
    if ($env:IMMERSA_INSTALLER -ne $copy) { Copy-Item -LiteralPath $env:IMMERSA_INSTALLER -Destination $copy -Force }
    New-Shortcut (Join-Path $Desktop 'Immersa.lnk') $app '' $icon 'Immersa: nuclei and DNA damage foci in napari'
    New-Shortcut (Join-Path $StartMenu 'Immersa.lnk') $app '' $icon 'Immersa: nuclei and DNA damage foci in napari'
    New-Shortcut (Join-Path $StartMenu 'Update Immersa.lnk') $copy '' $null 'Update Immersa to its latest release'
    New-Shortcut (Join-Path $StartMenu 'Uninstall Immersa.lnk') $copy 'uninstall' $null 'Remove Immersa'

    Write-Host ''
    Write-Host "Immersa $tag is installed." -ForegroundColor Green
    Write-Host 'Start it from the Immersa shortcut on the desktop or in the Start menu. Its first start takes a' `
               'minute or two (it prepares its analysis code); later starts are quicker.'
    Write-Host 'To update later: Start menu > Immersa > Update Immersa (or run this file again).'
    exit 0
} catch {
    Write-Host ''
    Write-Host "Immersa wasn't installed: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host 'Check the internet connection and try again. If it keeps failing, send a screenshot of this window' `
               'to whoever gave you Immersa.'
    exit 1
}
