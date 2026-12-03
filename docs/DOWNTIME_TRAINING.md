# Team downtime training

**Current pick · reviewed December 2, 2026** — Continue the original seed-43 ukeire PPO policy on CPU. Cloning or pulling the repository downloads the full [update-460 starting checkpoint](../models/ukeire-teacher-ppo-seed43-update0460.npz). Each laptop saves progress to its own `models/downtime/ukeire-teacher-ppo-seed43/latest.npz`.

**Why this one?** At update 460, seed 43 gained **52.9 points per hand over the ukeire clone** against three hard bots on 4,096 fresh, seat-rotated deals (paired 95% interval +8.4 to +97.8). The subsequent two-seed comparison found no clear score gain from the enriched critic. Later downtime updates need their own evaluation. [Critic comparison](EXPERIMENTS.md#online-critic-results)

## First time on a laptop

Open PowerShell at the repository root. If you already have the project's virtual environment, skip to **Run or resume training**.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run or resume training

Run this from the repository root each time you step away.

```powershell
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_COMPILATION_CACHE_DIR = Join-Path $PWD 'models/.jax-test-cache'
$checkpoint = 'models/downtime/ukeire-teacher-ppo-seed43/latest.npz'
if (-not (Test-Path -LiteralPath $checkpoint)) {
    $starter = (Resolve-Path -LiteralPath 'models/ukeire-teacher-ppo-seed43-update0460.npz' -ErrorAction Stop).Path
    [System.IO.Directory]::CreateDirectory((Join-Path $PWD (Split-Path $checkpoint))) | Out-Null
    [System.IO.File]::Copy($starter, (Join-Path $PWD $checkpoint), $false)
}
$progress = .\.venv\Scripts\python.exe -m scripts.inspect_checkpoint $checkpoint | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or $progress.kind -ne 'training') { throw 'Could not read the downtime checkpoint.' }
.\.venv\Scripts\python.exe -u -m scripts.train_ppo --resume $checkpoint --updates ($progress.update + 500)
```

On first use, the block copies the bundled checkpoint into the local run directory. On later runs it picks up from the last save. Each session runs **500 more updates**, then exits. Starting at 460 targets 960. Change `500` for a longer or shorter session. Keep the laptop awake and plugged in. Training saves after every completed update and evaluates against hard bots every 10 updates. Press **Ctrl+C** to stop early.

## Hand off to another teammate

For one continuous run, take turns. Once training stops, send the working `latest.npz`, its saved update and its SHA-256 to the next teammate. The file contains the optimizer, random state and frozen opponents as well as the model. Two laptops resuming the same file independently can repeat the same updates. Their checkpoints cannot be combined to add their progress together.

```powershell
$checkpoint = 'models/downtime/ukeire-teacher-ppo-seed43/latest.npz'
.\.venv\Scripts\python.exe -m scripts.inspect_checkpoint $checkpoint
Get-FileHash -Algorithm SHA256 -LiteralPath $checkpoint
```

To continue a teammate's later run, verify their file with `Get-FileHash` and place it at the working-copy path above before running the block. If you already have a local run, stop it and archive its directory under a distinct name first. Git distributes the update-460 starting point. Later handoffs carry the group's progress beyond it.

## When the recommendation changes

The live checkpoint advances automatically. Keep update 460 as the measured baseline until a later policy earns a promotion on fresh, seat-rotated deals against hard bots. When reviewing the public-critic experiment or a later comparison, update the current pick, evidence and command here together. Give a newly promoted policy its own downtime directory so either run can still be resumed.
