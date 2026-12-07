param(
    [switch]$SkipPip,
    [switch]$LaunchGui
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  ThermoSonar-RC v2.1.0 - Automated Windows Setup" -ForegroundColor Cyan
Write-Host "  Author: Gilbert Aldrich Rumahorbo (Gar2007)" -ForegroundColor DarkGray
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Verify Python 3.10+
$pyCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $pyCmd) {
    Write-Host "[ERROR] Python tidak ditemukan di PATH. Instal Python 3.10+ dari https://www.python.org/downloads/ (centang Add Python to PATH)." -ForegroundColor Red
    exit 1
}
$pyVer = & python --version 2>&1
Write-Host "[1/4] Python terdeteksi: $pyVer" -ForegroundColor Green

# 2. Install Python dependencies
if (-not $SkipPip) {
    Write-Host "[2/4] Menginstal dependensi dari requirements.txt..." -ForegroundColor Yellow
    & python -m pip install --upgrade pip
    & python -m pip install -r (Join-Path $RepoRoot "requirements.txt")
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] Gagal menginstal dependensi Python." -ForegroundColor Red
        exit $LASTEXITCODE
    }
} else {
    Write-Host "[2/4] Melewati instalasi pip (-SkipPip)." -ForegroundColor DarkYellow
}

# 3. Extract and pre-configure bundled LibreHardwareMonitor (Port 8085 auto-enabled)
Write-Host "[3/4] Mengekstrak & mengonfigurasi LibreHardwareMonitor bawaan (Port 8085)..." -ForegroundColor Yellow
& python thermosonar_app.py --mode setup-lhm
if ($LASTEXITCODE -ne 0) {
    Write-Host "[WARN] Setup LHM otomatis tidak lengkap; Anda tetap dapat memakai mode impor CSV HWiNFO64." -ForegroundColor DarkYellow
}

# 4. Run full readiness self-check + multi-worker stress verification
Write-Host "[4/4] Menjalankan self-check sistem & uji spawn worker CPU..." -ForegroundColor Yellow
& python thermosonar_app.py --mode selfcheck --verify-workers
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Self-check gagal. Periksa output JSON di atas." -ForegroundColor Red
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "Setup selesai! Cara menjalankan aplikasi:" -ForegroundColor Green
Write-Host "  - Desktop GUI : Klik ganda ThermoSonar-RC.bat (atau: python thermosonar_app.py)"
Write-Host "  - Web UI      : Klik ganda ThermoSonar-Web-Dashboard.bat (atau: streamlit run app.py)"
Write-Host "  - Di Desktop GUI, klik tombol 'Aktifkan LHM Otomatis (Admin)' di kanan atas sebelum uji 90 detik."

if ($LaunchGui) {
    Start-Process python -ArgumentList "thermosonar_app.py" -WorkingDirectory $RepoRoot
}
exit 0
