# Team downtime training

**Current pick · December 1, 2026** — Continue the seed-43 ukeire PPO policy on CPU. The starting checkpoint is update 460. Each laptop resumes its working copy at `models/downtime/ukeire-teacher-ppo-seed43/latest.npz`.

**Why this one?** At update 460, seed 43 gained **52.9 points per hand over the ukeire clone** against three hard bots on 4,096 fresh, seat-rotated deals (paired 95% interval +8.4 to +97.8). Later updates need their own evaluation.

## First time on a laptop

Open PowerShell in your clone of this repository. If you already have the project's virtual environment and a working downtime checkpoint, skip to **Resume training**.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Get the **full training checkpoint** from the teammate handing off the run. For the original update 460, ask the project owner for `models/ukeire-teacher-ppo-seed43/latest.npz`. Model files are distributed separately from Git. The SHA-256 of that starting file is `C86E938EC2EAB9286D8646D8CD23EC5E19526279E8546EA233A703BB0D2B1068`. For a later handoff, use the hash supplied by the sender.

Use this once to install the received file in an empty run directory. Enter its downloaded path without surrounding quotes.

```powershell
$received = Read-Host 'Path to the received .npz'
$expected = Read-Host 'SHA-256 supplied for this checkpoint'
if ((Get-FileHash -LiteralPath $received -ErrorAction Stop).Hash -ne $expected.Trim()) { throw 'Checkpoint hash mismatch' }
$checkpoint = 'models/downtime/ukeire-teacher-ppo-seed43/latest.npz'
[System.IO.Directory]::CreateDirectory((Join-Path $PWD (Split-Path $checkpoint))) | Out-Null
[System.IO.File]::Copy((Resolve-Path -LiteralPath $received).Path, (Join-Path $PWD $checkpoint), $false)
```

## Resume training

Run this from the repository root each time you step away.

```powershell
$env:JAX_PLATFORMS = 'cpu'
$env:JAX_COMPILATION_CACHE_DIR = Join-Path $PWD 'models/.jax-test-cache'
$checkpoint = 'models/downtime/ukeire-teacher-ppo-seed43/latest.npz'
$progress = .\.venv\Scripts\python.exe -m scripts.inspect_checkpoint $checkpoint | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or $progress.kind -ne 'training') { throw 'Could not read the downtime checkpoint.' }
.\.venv\Scripts\python.exe -u -m scripts.train_ppo --resume $checkpoint --updates ($progress.update + 500)
```

The block reads the saved update and runs **500 more**, then exits. Starting at 460 targets 960. Change `500` for a longer or shorter session. Keep the laptop awake and plugged in. Training saves after every completed update and evaluates against hard bots every 10 updates. Press **Ctrl+C** to stop early.

## Hand off to another teammate

For one continuous run, take turns. Once training stops, send the working `latest.npz`, its saved update and its SHA-256 to the next teammate. The file contains the optimizer, random state and frozen opponents as well as the model. Two laptops resuming the same file independently can repeat the same updates. Their checkpoints cannot be combined to add their progress together.

```powershell
$checkpoint = 'models/downtime/ukeire-teacher-ppo-seed43/latest.npz'
.\.venv\Scripts\python.exe -m scripts.inspect_checkpoint $checkpoint
Get-FileHash -Algorithm SHA256 -LiteralPath $checkpoint
```

On a returning laptop with an older working copy, stop training and archive its run directory under a distinct name before installing the newer handoff. The installer above refuses to overwrite an existing checkpoint.

## When the recommendation changes

The live checkpoint advances automatically. Keep update 460 as the measured baseline until a later policy earns a promotion on fresh, seat-rotated deals against hard bots. When reviewing the public-critic experiment or a later comparison, update the current pick, evidence and command here together. Give a newly promoted policy its own downtime directory so either run can still be resumed.
