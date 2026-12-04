# Team downtime training

**Current pick for the original hard-bot goal · reviewed December 3, 2026.** Continue the seed-43 PPO policy with the original critic and ukeire discard features. Cloning or pulling the repository downloads the full [update-460 starting checkpoint](../models/ukeire-teacher-ppo-seed43-update0460.npz). Each laptop saves progress to its own `models/downtime/ukeire-teacher-ppo-seed43/latest.npz`.

**Why this one?** This exact checkpoint earned **+272.20, +332.62 and +332.05 net points per hand** against three original MahJax hard bots on three disjoint panels of 4,096 openings each, with four seat rotations per opening. The first panel’s 95% deal interval for its absolute score was +217.54 to +327.48. Seed 48 led the later five-seed panel at +329.15 on different openings. Those scores do not rank seeds 43 and 48 head-to-head. Seed 43 has repeated evidence on the project’s target and is the team’s established continuation. The scripted ukeire teacher supplied demonstrations. The resumed PPO league samples each opponent independently from 50% original hard, 25% recent snapshots and 25% older snapshots. [Frozen confirmation](EXPERIMENTS.md#frozen-ppo-confirmation-on-4096-new-deals) · [Five-seed results](EXPERIMENTS.md#five-seed-results)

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

## Check whether the continuation earned a place in the paper

The live run’s 32-deal development evaluations reuse the same deals. After the first block ends at update 960, compare that endpoint with both the frozen update-460 policy and a fourth original hard bot replacing the learned player. Every candidate faces three original hard bots on the same 4,096 fresh deals, with four seat rotations per deal. Run this before advancing the working checkpoint again. The example uses a separate output directory and assumes the CPU environment set above.

```powershell
.\.venv\Scripts\python.exe -u -m scripts.evaluate_agents models/downtime/ukeire-teacher-ppo-seed43/latest.npz --compare models/ukeire-teacher-ppo-seed43-update0460.npz hard --against hard --deals 4096 --seed 29000000 --workers 4 --output results/seed43-u960-hard
```

In `paired.csv`, the update-460 reference answers whether continuing PPO helped. The `hard` reference directly measures the learned seat’s advantage over substituting the bundled bot. Both differences are later policy minus reference, in points per hand. For the paper, retain update 460 as the established result unless the later model shows a gain over it on fresh deals. Before continuing past an evaluated endpoint, keep a versioned copy of its full `latest.npz` so you can recover that policy and its optimizer. For another candidate, use a different deal block and output directory.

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
