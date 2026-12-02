# Run from a fresh PowerShell window. Each stage can also be run independently.
param([ValidateSet('Both', 'Lambda', 'Critic')][string]$Stage = 'Both')
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $py = '.\.venv\Scripts\python.exe'
    $env:JAX_PLATFORMS = 'cpu'
    $env:JAX_COMPILATION_CACHE_DIR = Join-Path $PWD 'models/.jax-test-cache'
    if ($Stage -in @('Both', 'Lambda')) {
        Write-Host 'Stage 1: PPO return-estimator comparison'
        & $py -u -m scripts.run_lambda_comparison
        if ($LASTEXITCODE -ne 0) { throw 'Lambda comparison stopped. Rerun to resume.' }
    }
    if ($Stage -in @('Both', 'Critic')) {
        Write-Host 'Stage 2: frozen-clone critic prediction experiment'
        & $py -u -m scripts.run_public_critic_probe
        if ($LASTEXITCODE -ne 0) { throw 'Critic experiment stopped. Rerun to resume.' }
    }
} finally {
    Pop-Location
}
