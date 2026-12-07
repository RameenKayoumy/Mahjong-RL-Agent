# PPO from the distilled clone, seed 6527, gradual teacher-KL schedule.
# Run from a fresh PowerShell window. Rerun the same command after an interruption to resume.
# -Target stops at an earlier milestone (460 or 11300). -EvaluateOnly skips training.
param([ValidateSet(460, 11300)][int]$Target = 11300, [switch]$EvaluateOnly)
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $py = '..\.venv\Scripts\python.exe'
    $env:JAX_PLATFORMS = 'cpu'
    $env:JAX_COMPILATION_CACHE_DIR = Join-Path $PWD '../models/.jax-test-cache'
    $clone = 'models/distillA.epoch12.npz'
    $cloneHash = 'a29392cbf82077d728635d5a0ead37aa42cbd5bd585767d64392d7bdf45e986a'
    $run = 'models/distill-ppo-seed6527'
    $latest = "$run/latest.npz"

    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $clone).Hash.ToLower() -ne $cloneHash) {
        throw "Expected the frozen Stage A distilled clone at $clone"
    }

    # Milestone, fresh evaluation seed, references compared on the same openings.
    $milestones = @(
        @{ Update = 460;   Seed = 38000000; Compare = @($clone, '../models/ukeire-teacher-ppo-seed43-update0460.npz', 'hard') },
        @{ Update = 11300; Seed = 39000000; Compare = @('../models/ukeire-teacher-ppo-seed43-update11300.npz',
                                                        'models/distill-ppo-seed6527-update0460.npz', 'hard') }
    )
    foreach ($m in $milestones | Where-Object { $_.Update -le $Target }) {
        $u = $m.Update
        $frozen = 'models/distill-ppo-seed6527-update{0:D4}.npz' -f $u
        if (-not (Test-Path -LiteralPath $frozen)) {
            if ($EvaluateOnly) { throw "No frozen checkpoint at $frozen" }
            if (-not (Test-Path -LiteralPath $latest)) {
                Write-Host "Starting PPO from $clone (seed 6527)"
                & $py -u -m scripts.train_ppo --config configs/distill_ppo_kl_decay_seed6527.yaml `
                    --bc $clone --run $run --updates $u
            } else {
                & $py -u -m scripts.train_ppo --resume $latest --updates $u
            }
            if ($LASTEXITCODE -ne 0) { throw 'Training stopped. Rerun to resume from the last saved update.' }
            $progress = & $py -m scripts.inspect_checkpoint $latest | ConvertFrom-Json
            if ($progress.update -ne $u) { throw "Expected update $u in $latest, found $($progress.update)" }
            Copy-Item -LiteralPath $latest -Destination $frozen
            Write-Host "Froze update $u at $frozen (SHA-256 $((Get-FileHash -Algorithm SHA256 $frozen).Hash.ToLower()))"
        }
        $out = 'results/distill-ppo-seed6527-u{0:D4}-hard' -f $u
        if (-not (Test-Path -LiteralPath "$out/paired.csv")) {
            Write-Host "Evaluating update $u against three hard bots on 4,096 openings from seed $($m.Seed)"
            & $py -u -m scripts.evaluate_agents $frozen --compare @($m.Compare) --against hard `
                --deals 4096 --seed $m.Seed --workers 4 --output $out
            if ($LASTEXITCODE -ne 0) { throw "Evaluation of update $u stopped. Rerun with -EvaluateOnly." }
        }
        Import-Csv "$out/paired.csv" | Format-Table reference, paired_net_points, ci_low, ci_high
    }
} finally {
    Pop-Location
}
