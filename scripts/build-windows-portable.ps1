<#
.SYNOPSIS
  Build clean Windows portable ZIP packages for AetherHub:
  - Lite       (~0.6 MB): requires system Python 3.11+, auto-bootstraps .venv on first run.
  - Standalone (~30-40 MB): embeds official signed Python 3.12 runtime + desktop dependencies
                            (pywebview, pystray, aiohttp, etc.) for zero-Python double-click launch.
  - Both: builds both Lite and Standalone archives plus SHA256SUMS.txt.
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\build-windows-portable.ps1 -Mode Both
#>
param(
  [string]$Version = "0.3.1",
  [ValidateSet("Lite", "Standalone", "Both")]
  [string]$Mode = "Lite",
  [string]$PythonVersion = "3.12.10",
  [string]$OutputDir = "dist",
  [switch]$SkipFrontendBuild
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$OutRoot = Join-Path $RepoRoot $OutputDir
$CacheDir = Join-Path $OutRoot ".cache"

if (-not $SkipFrontendBuild) {
  Write-Host "[AetherHub] Building frontend bundle..."
  Push-Location (Join-Path $RepoRoot "frontend")
  try {
    npm install --no-audit --no-fund
    if ($LASTEXITCODE -ne 0) { throw "npm install failed" }
    npm run build
    if ($LASTEXITCODE -ne 0) { throw "npm run build failed" }
  } finally {
    Pop-Location
  }
}

if (-not (Test-Path (Join-Path $RepoRoot "web\index.html"))) {
  throw "web\index.html is missing. Run without -SkipFrontendBuild."
}

New-Item -ItemType Directory -Force -Path $OutRoot | Out-Null

function Copy-AetherHubAppFiles {
  param([string]$StageDir)

  if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
  New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

  $RootFiles = @(
    "LICENSE", "NOTICE", "README.md", "README_ZH.md", "SECURITY.md", "CONTRIBUTING.md",
    "pyproject.toml", "config.example.json", "model-manifests.json", "启动工作台.cmd"
  )
  foreach ($f in $RootFiles) {
    $src = Join-Path $RepoRoot $f
    if (Test-Path $src) {
      Copy-Item -Path $src -Destination $StageDir -Force
    }
  }

  Get-ChildItem -Path $RepoRoot -Filter "*.py" -File | ForEach-Object {
    Copy-Item -Path $_.FullName -Destination $StageDir -Force
  }

  $DirsToCopy = @("aetherhub_assets", "compute", "engines", "routes", "services", "recipes", "web", "deploy")
  foreach ($d in $DirsToCopy) {
    $srcDir = Join-Path $RepoRoot $d
    if (Test-Path $srcDir) {
      $dstDir = Join-Path $StageDir $d
      Copy-Item -Path $srcDir -Destination $dstDir -Recurse -Force
      $bundleDir = Join-Path $dstDir "bundle"
      if ($d -eq "aetherhub_assets" -and (Test-Path $bundleDir)) { Remove-Item -Recurse -Force $bundleDir -ErrorAction SilentlyContinue }
      Get-ChildItem -Path $dstDir -Directory -Recurse -Filter "__pycache__" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
      Get-ChildItem -Path $dstDir -File -Recurse -Filter "*.pyc" | Remove-Item -Force -ErrorAction SilentlyContinue
    }
  }

  # Unified Windows launcher: prefers bundled runtime\pythonw.exe (Standalone), then .venv, then first-run bootstrap (Lite).
  $StartBat = @"
@echo off
setlocal
cd /d "%~dp0"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
if exist "runtime\pythonw.exe" (
  start "" "runtime\pythonw.exe" -B -X utf8 launch.py
  exit /b 0
)
if exist ".venv\Scripts\pythonw.exe" (
  start "" ".venv\Scripts\pythonw.exe" -B -X utf8 launch.py
  exit /b 0
)
where python >nul 2>nul
if errorlevel 1 (
  echo [AetherHub] Python 3.11+ is required for the Lite package.
  echo [AetherHub] Tip: Download AetherHub-Windows-Standalone.zip from GitHub Releases for zero-Python launch,
  echo [AetherHub] or install Python 3.12 from https://www.python.org/downloads/
  pause
  exit /b 1
)
echo [AetherHub] First launch (Lite): creating local .venv and installing dependencies...
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\pip.exe install -e ".[desktop]"
start "" ".venv\Scripts\pythonw.exe" -B -X utf8 launch.py
"@
  Set-Content -Path (Join-Path $StageDir "Start-AetherHub.bat") -Value $StartBat -Encoding ASCII

  # Portable stdio MCP wrapper (works identically in Standalone & Lite packages).
  $McpCmd = @"
@echo off
setlocal
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
if exist "%~dp0runtime\python.exe" (
  "%~dp0runtime\python.exe" -B -X utf8 "%~dp0mcp_server.py" %*
  exit /b %ERRORLEVEL%
)
if exist "%~dp0.venv\Scripts\python.exe" (
  "%~dp0.venv\Scripts\python.exe" -B -X utf8 "%~dp0mcp_server.py" %*
  exit /b %ERRORLEVEL%
)
python -B -X utf8 "%~dp0mcp_server.py" %*
"@
  Set-Content -Path (Join-Path $StageDir "aetherhub-mcp.cmd") -Value $McpCmd -Encoding ASCII
}

function Add-EmbeddedPythonRuntime {
  param(
    [string]$StageDir,
    [string]$PyVer
  )

  New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null
  $EmbedZipName = "python-$PyVer-embed-amd64.zip"
  $EmbedZipPath = Join-Path $CacheDir $EmbedZipName
  $EmbedUrl = "https://www.python.org/ftp/python/$PyVer/$EmbedZipName"

  if (-not (Test-Path $EmbedZipPath)) {
    Write-Host "[AetherHub] Downloading official Python Embeddable Runtime ($PyVer)..."
    Invoke-WebRequest -Uri $EmbedUrl -OutFile $EmbedZipPath -UseBasicParsing
  } else {
    Write-Host "[AetherHub] Reusing cached $EmbedZipName"
  }

  $RuntimeDir = Join-Path $StageDir "runtime"
  New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null
  Expand-Archive -Path $EmbedZipPath -DestinationPath $RuntimeDir -Force

  # Enable isolated site-packages AND parent portable app root via python3XX._pth
  $PthFile = Get-ChildItem -Path $RuntimeDir -Filter "python*._pth" | Select-Object -First 1
  if (-not $PthFile) {
    throw "Embedded Python ._pth file not found in $RuntimeDir"
  }
  $PyZip = Get-ChildItem -Path $RuntimeDir -Filter "python*.zip" | Select-Object -First 1
  $PthLines = @(
    $PyZip.Name,
    ".",
    "..",
    "Lib\site-packages",
    "import site"
  )
  Set-Content -Path $PthFile.FullName -Value ($PthLines -join "`r`n") -Encoding ASCII

  $RuntimePy = Join-Path $RuntimeDir "python.exe"
  $SitePackages = Join-Path $RuntimeDir "Lib\site-packages"
  New-Item -ItemType Directory -Force -Path $SitePackages | Out-Null

  # Bootstrap temporary pip inside the embedded runtime so compiled C wheels match its exact ABI
  $GetPipPath = Join-Path $CacheDir "get-pip.py"
  if (-not (Test-Path $GetPipPath)) {
    Write-Host "[AetherHub] Downloading get-pip.py..."
    Invoke-WebRequest -Uri "https://bootstrap.pypa.io/get-pip.py" -OutFile $GetPipPath -UseBasicParsing
  }

  $PrevNoUser = $env:PYTHONNOUSERSITE
  $PrevPyPath = $env:PYTHONPATH
  try {
    $env:PYTHONNOUSERSITE = "1"
    $env:PYTHONPATH = ""

    Write-Host "[AetherHub] Bootstrapping pip + temporary build tools inside embedded runtime..."
    & $RuntimePy $GetPipPath --no-warn-script-location --no-cache-dir --disable-pip-version-check | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Failed to bootstrap pip in embedded runtime" }
    & $RuntimePy -m pip install --no-cache-dir --no-warn-script-location --disable-pip-version-check setuptools wheel | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Failed to install temporary setuptools/wheel in embedded runtime" }

    # Read exact dependencies + desktop extras directly from pyproject.toml (single source of truth)
    $ReqFile = Join-Path $CacheDir "standalone-requirements-$Version.txt"
    $PyProjectPath = Join-Path $StageDir "pyproject.toml"
    $ExtractCode = "import tomllib, pathlib; d=tomllib.loads(pathlib.Path(r'$PyProjectPath').read_text(encoding='utf8'))['project']; deps=list(d.get('dependencies',[]))+list(d.get('optional-dependencies',{}).get('desktop',[])); pathlib.Path(r'$ReqFile').write_text('\n'.join(deps)+'\n', encoding='utf8')"
    & $RuntimePy -c $ExtractCode
    if ($LASTEXITCODE -ne 0) { throw "Failed to parse dependencies from pyproject.toml" }

    Write-Host "[AetherHub] Installing core + desktop dependencies into embedded runtime..."
    # Embeddable ._pth ignores PYTHONPATH, so use --no-build-isolation with pre-installed setuptools/wheel
    & $RuntimePy -m pip install --no-cache-dir --no-compile --no-build-isolation --no-warn-script-location --disable-pip-version-check -r $ReqFile
    if ($LASTEXITCODE -ne 0) { throw "Failed to install dependencies into embedded runtime" }

    # Strip build-only pip/setuptools/wheel & caches to keep the Standalone ZIP compact
    Write-Host "[AetherHub] Trimming build-only pip files and bytecode caches..."
    $PrevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
      & $RuntimePy -m pip uninstall -y pip setuptools wheel *> $null
    } finally {
      $ErrorActionPreference = $PrevEap
    }
    Remove-Item -Recurse -Force (Join-Path $RuntimeDir "Scripts") -ErrorAction SilentlyContinue
    foreach ($trimPattern in @("pip*", "setuptools*", "wheel*", "_distutils_hack*", "pkg_resources*")) {
      Get-ChildItem -Path $SitePackages -Filter $trimPattern -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    }
    Get-ChildItem -Path $RuntimeDir -Directory -Recurse -Filter "__pycache__" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    Get-ChildItem -Path $RuntimeDir -File -Recurse -Filter "*.pyc" | Remove-Item -Force -ErrorAction SilentlyContinue

    # Mandatory isolated import & CLI smoke test using ONLY the embedded runtime
    Write-Host "[AetherHub] Verifying isolated embedded runtime imports & CLI..."
    Push-Location $StageDir
    try {
      & $RuntimePy -B -X utf8 -c "import desktop, app, mcp_server, webview, pystray, aiohttp, PIL, psutil, requests, websocket, routes.catalog, compute.radeon, compute.modelscope, compute.colab, engines; print('STANDALONE_IMPORT_OK')"
      if ($LASTEXITCODE -ne 0) { throw "Isolated Standalone import smoke test failed" }
      & $RuntimePy -B -X utf8 desktop.py --help | Out-Null
      if ($LASTEXITCODE -ne 0) { throw "Isolated Standalone desktop.py --help failed" }
      & $RuntimePy -B -X utf8 mcp_server.py --help | Out-Null
      if ($LASTEXITCODE -ne 0) { throw "Isolated Standalone mcp_server.py --help failed" }
    } finally {
      Pop-Location
    }
  } finally {
    $env:PYTHONNOUSERSITE = $PrevNoUser
    $env:PYTHONPATH = $PrevPyPath
  }
}

function Assert-CleanStaging {
  param([string]$StageDir)
  foreach ($forbidden in @("private", "logs", "config.json", ".env", ".agents")) {
    if (Test-Path (Join-Path $StageDir $forbidden)) {
      throw "Refusing to package: forbidden path '$forbidden' detected in $StageDir"
    }
  }
}

function Build-Variant {
  param([string]$VariantName, [bool]$IncludeRuntime)
  $StageName = "AetherHub-v$Version-Windows-$VariantName"
  $StageDir = Join-Path $OutRoot $StageName
  $ZipPath = Join-Path $OutRoot "$StageName.zip"

  Write-Host "[AetherHub] Building Windows $VariantName package: $StageName"
  Copy-AetherHubAppFiles -StageDir $StageDir
  if ($IncludeRuntime) {
    Add-EmbeddedPythonRuntime -StageDir $StageDir -PyVer $PythonVersion
  }
  Assert-CleanStaging -StageDir $StageDir

  if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
  Write-Host "[AetherHub] Creating ZIP archive: $ZipPath"
  Compress-Archive -Path $StageDir -DestinationPath $ZipPath -CompressionLevel Optimal
  Remove-Item -Recurse -Force $StageDir

  $SizeMB = [math]::Round((Get-Item $ZipPath).Length / 1MB, 2)
  $Hash = (Get-FileHash -Algorithm SHA256 -Path $ZipPath).Hash.ToLowerInvariant()
  Write-Host "[AetherHub] Done! $StageName.zip ($SizeMB MB) sha256=$Hash"
  return [pscustomobject]@{ File = "$StageName.zip"; Path = $ZipPath; SizeMB = $SizeMB; Sha256 = $Hash }
}

$Artifacts = @()
if ($Mode -eq "Lite" -or $Mode -eq "Both") {
  $Artifacts += Build-Variant -VariantName "Lite" -IncludeRuntime $false
}
if ($Mode -eq "Standalone" -or $Mode -eq "Both") {
  $Artifacts += Build-Variant -VariantName "Standalone" -IncludeRuntime $true
}

$ChecksumPath = Join-Path $OutRoot "SHA256SUMS.txt"
$ChecksumLines = $Artifacts | ForEach-Object { "$($_.Sha256)  $($_.File)" }
Set-Content -Path $ChecksumPath -Value ($ChecksumLines -join "`n") -Encoding ASCII
Write-Host "[AetherHub] Wrote checksums: $ChecksumPath"
