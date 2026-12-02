# Build the CSIL upload from the current checkout and the frozen ukeire clone.
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $clone = 'models/ukeire-teacher-bc.npz'
    if (-not (Test-Path -LiteralPath $clone -PathType Leaf)) {
        throw "The course smoke job requires $clone. See docs/EXPERIMENTS.md for the clone recipe."
    }
    New-Item -ItemType Directory -Force results | Out-Null
    $bundle = 'results/mahjong-csil.tar.gz'
    tar.exe -czf $bundle --exclude '__pycache__' --exclude '*.pyc' requirements.txt requirements-gpu.txt configs mahjong_rl scripts cluster/gpu.sbatch cluster/csil.sbatch $clone
    if ($LASTEXITCODE -ne 0) { throw "Could not build $bundle" }
    Get-FileHash -Algorithm SHA256 $bundle
} finally {
    Pop-Location
}
