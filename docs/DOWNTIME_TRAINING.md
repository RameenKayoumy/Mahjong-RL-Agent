# Team downtime training

**Current pick · December 4, 2026.** Use the [seed-43 update-10,300 checkpoint](../models/ukeire-teacher-ppo-seed43-update10300.npz). It includes the optimizer, training RNG and opponent pool. Keep this archive frozen and train from a working copy.

**Why this one?** Against three original hard bots on 4,096 fresh openings in four seats, it averaged **+368.28 net points per hand**. Update 460 averaged **+304.41**. The paired gain was **+63.87** (95% interval **+12.47 to +115.58**). The league still draws each opponent from 50% original hard, 25% recent snapshots and 25% older snapshots. [Matched results](EXPERIMENTS.md#seed-43-after-10300-ppo-updates)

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
$checkpoint = 'models/downtime/ukeire-teacher-ppo-seed43-from10300/latest.npz'
if (-not (Test-Path -LiteralPath $checkpoint)) {
    $starter = (Resolve-Path -LiteralPath 'models/ukeire-teacher-ppo-seed43-update10300.npz' -ErrorAction Stop).Path
    [System.IO.Directory]::CreateDirectory((Join-Path $PWD (Split-Path $checkpoint))) | Out-Null
    [System.IO.File]::Copy($starter, (Join-Path $PWD $checkpoint), $false)
}
$progress = .\.venv\Scripts\python.exe -m scripts.inspect_checkpoint $checkpoint | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or $progress.kind -ne 'training') { throw 'Could not read the downtime checkpoint.' }
.\.venv\Scripts\python.exe -u -m scripts.train_ppo --resume $checkpoint --updates ($progress.update + 500)
```

On first use, this creates a new working directory. Each session adds **500 updates**. Two sessions from the bundled checkpoint reach **11,300**. Change `500` to `1000` to get there in one session. Training saves after every completed update and monitors the hard bots every 10 updates. Press **Ctrl+C** to stop early.

## Compare the next endpoint

Update 10,300 is the measured result for the paper. If the team uses more downtime, the next proposed endpoint is 11,300. Run the following comparison yourself when the working copy reaches exactly 11,300, before advancing it again. The two frozen policies face three hard bots on a new panel of 4,096 openings starting at seed 30,000,000.

```powershell
.\.venv\Scripts\python.exe -u -m scripts.evaluate_agents models/downtime/ukeire-teacher-ppo-seed43-from10300/latest.npz --compare models/ukeire-teacher-ppo-seed43-update10300.npz --against hard --deals 4096 --seed 30000000 --workers 4 --output results/seed43-u11300-hard
```

Read the paired difference in `paired.csv`. An interval above zero supports promoting the new endpoint. Use a new set of deals for each promotion decision.

## Hand off to another teammate

For one continuous run, take turns. Once training stops, send the working `latest.npz`, its saved update and its SHA-256 to the next teammate. The file contains the optimizer, random state and frozen opponents as well as the model. Two laptops resuming the same file independently can repeat the same updates. Their checkpoints cannot be combined to add their progress together.

```powershell
$checkpoint = 'models/downtime/ukeire-teacher-ppo-seed43-from10300/latest.npz'
.\.venv\Scripts\python.exe -m scripts.inspect_checkpoint $checkpoint
Get-FileHash -Algorithm SHA256 -LiteralPath $checkpoint
```

To continue a teammate’s later run, verify their file with `Get-FileHash` and place it at the working-copy path above. Archive any existing local run first. The team starter has SHA-256 `aaea081655fa5662e09e77a1b16f06d24ddd73b6c5cb27dca7172eeaba520e4e`.

## When the recommendation changes

Keep the update-10,300 archive as the measured baseline. When a later policy earns a promotion, record its score, paired interval, checkpoint and working directory here.
