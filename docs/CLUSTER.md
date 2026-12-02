# From the Inspiron to a UCSB GPU allocation

## CSIL instructional A100 cluster

The CMPSC 291K allocation uses the College of Engineering instructional cluster. CSIL is the login and submission host. Slurm runs the job on an Ubuntu compute node. The course environment is `/cs/class/cs291i/env1` (the final letter is a lowercase **i**). UCSB's instructional example requests partition `a100` and one GPU. Use the CSIL launcher for this allocation. [UCSB Engineering Slurm instructions](https://ucsb-engr.atlassian.net/wiki/spaces/EPK/pages/1176207407/How+to+use+Slurm)

### 1. Check the allocation in the open SSH window

```bash
hostname
sinfo -o '%P %G %l'
conda activate /cs/class/cs291i/env1
/cs/class/cs291i/env1/bin/python -V
quota -s
```

Look for `a100` in the partition column (a trailing asterisk marks the default). If the shell specifically asks for Conda initialization, run `source "$(conda info --base)/etc/profile.d/conda.sh"` and repeat the activation. The batch launcher can also use the course interpreter by its full path. If the partition is absent or submission reports an invalid account association, confirm the course enrollment with the instructor. The GPU device check runs **inside** the submitted job.

If `sbatch` reports `Invalid account or account/partition combination specified`, it rejected the submission before the setup script ran. The launcher requests the partition from UCSB's example and leaves account selection to Slurm. Check your live assignments in the CSIL shell:

```bash
sacctmgr -P show assoc where user="$USER" format=Cluster,Account,Partition
sinfo -o '%P %G'
```

Use the course's assigned Slurm account and GPU partition. A blank association partition means that association has no partition-specific restriction of its own. Partition access rules can still apply. Once you know both names, replace the uppercase placeholders below. These command-line options override the launcher's defaults. Use the same options for subsequent jobs.

```bash
cd "$HOME/mahjong-csil"
sbatch --account=COURSE_ACCOUNT --partition=GPU_PARTITION cluster/csil.sbatch setup-smoke
```

If the association query returns no rows, access is restricted, or the assigned pair is rejected, send the error and query output to the instructor or ECI and ask which account and GPU partition are enabled for your CSIL username. [Slurm associations](https://slurm.schedmd.com/sacctmgr.html) · [UCSB Engineering GPU support](https://eci.ucsb.edu/services/gpu-server-support)

For the fall 2026 course, the account shown in Slurm was `cs291k-f26`. If that account is listed but even a one-minute validation fails, compare your numeric login UID with the controller's live user record:

```bash
id -u
scontrol show assoc_mgr flags=users users="$USER" | grep 'UserName='
sbatch --test-only -A cs291k-f26 -p a100 --gres=gpu:1 -t 00:01:00 --wrap=hostname
```

On CSIL's Slurm 21.08.5, `UserName=...(4294967294)` indicates an unresolved UID. The accounting database can list a valid course membership while the controller lacks a usable UID for that same user. Send both UID results to ECI and ask them to check username resolution on the controller and refresh the association after resolving it. [Slurm association manager source](https://github.com/SchedMD/slurm/blob/slurm-21-08-5-1/src/common/assoc_mgr.c)

### 2. Upload from a second, local Windows PowerShell

```powershell
Set-Location 'C:\Projects\Mahjong RL'
powershell -NoProfile -ExecutionPolicy Bypass -File .\cluster\pack-csil.ps1
$csilUser = Read-Host 'CSIL username'
scp .\results\mahjong-csil.tar.gz "${csilUser}@csil.cs.ucsb.edu:mahjong-csil.tar.gz"
```

The bundle includes the current local training code and the frozen `models/ukeire-teacher-bc.npz` needed for our research policy. It uses an explicit list of runtime directories and files. Training data, private notes, screenshots and earlier run directories stay on the laptop. The packaging command prints a SHA-256 hash for comparison with `sha256sum ~/mahjong-csil.tar.gz` on CSIL.

### 3. Submit the two-update acceptance test in the SSH window

For the first upload, create a fresh directory on shared storage. Run the following from the CSIL shell after the upload finishes:

```bash
mkdir "$HOME/mahjong-csil" && cd "$HOME/mahjong-csil" && tar -xzf "$HOME/mahjong-csil.tar.gz" && sbatch cluster/csil.sbatch setup-smoke
squeue -u "$USER"
```

For later submissions from the same extracted project, run `cd "$HOME/mahjong-csil"` followed by the desired `sbatch` command. The first submission requests one A100, four CPU cores and up to one hour. Replace `12345` below with the job number printed by Slurm. The log appears in the submission directory when the job starts. After it starts, `tail -f slurm-12345.out` follows the output. Ctrl+C ends the log viewer while Slurm continues the job.

```bash
scontrol show job 12345
tail -n 40 slurm-12345.out
```

**First-time installation.** The setup job checks the private installation and the shared course environment against the project pins and exercises CUDA. If necessary it installs `requirements-gpu.txt` into your own `$HOME/.venvs/mahjong-csil-cu12` on the compute node. It uses Python 3.12 if available, a compatible course interpreter with venv support, or Conda to create a Python 3.12 environment. The shared course environment is read-only from the launcher's perspective. The laptop's installed Linux environment occupies about **5.5 GiB**. Allow additional space for setup, compilation caches and checkpoints. If your quota is smaller, select a writable, persistent, compute-visible project directory with `export MAHJONG_ENV_ROOT=/your/allocated/path` before setup **and subsequent submissions**, and unpack the project on storage with space for `models/` and `results/`. If compute nodes cannot download packages, ask the instructor or ECI to make the pinned GPU environment available. A compatible site interpreter can be selected with `export MAHJONG_PYTHON=/path/to/bin/python`.

**Passing result.** The log must name the assigned A100 in `JAX GPU ready`, print two PPO updates and end with `GPU smoke passed`. The job loads the frozen ukeire clone, plays complete hands, fits PPO, saves after update one, restores the optimizer and league, and evaluates against hard. It reads back the final checkpoint and checks finite losses and positive parameter changes. The checkpoint and CSV logs are in `models/csil-smoke-12345/`. Use `sbatch cluster/csil.sbatch smoke` to repeat after setup. Each job has a separate run directory. These two updates check execution. They are too small to estimate playing strength.

### 4. Benchmark or train after the acceptance test passes

Local verification used the upload bundle, the frozen ukeire clone, WSL2 and an RTX 3050. The test played eight training hands, recorded PPO parameter changes of 0.03843 and 0.03002 and restored the update-one checkpoint before update two. A successful Slurm log on CSIL is the remaining hardware check.

First measure the ukeire path at the current four-table setting. Compare with a larger batch on the same number of games and budget the subsequent study using whole-update timings.

```bash
cd "$HOME/mahjong-csil"
sbatch cluster/csil.sbatch scripts.benchmark --config configs/discard_league.yaml --set ukeire=true --set num_envs=4 --games 64
sbatch cluster/csil.sbatch scripts.benchmark --config configs/discard_league.yaml --set ukeire=true --set num_envs=16 --games 64
```

For a new independent PPO replication, this example uses the existing actor and critic, the stronger clone, a mixed historical league and a new seed (45). It preserves the incumbent training recipe. The proposed enriched PPO critic is a separate experiment. Start with 20 updates to measure end-to-end time. After that job finishes, the second command continues to 460 total updates. Submit these **one at a time** and request a longer limit only if permitted by the live partition. A job stopped at the time limit can resume from its latest completed checkpoint.

```bash
sbatch cluster/csil.sbatch scripts.train_ppo --config configs/discard_league.yaml --set ukeire=true --set seed=45 --bc models/ukeire-teacher-bc.npz --updates 20 --run models/csil-incumbent-45
sbatch cluster/csil.sbatch scripts.train_ppo --resume models/csil-incumbent-45/latest.npz --updates 460
```

## What to run where

The Inspiron 16 Plus 7630 used for verification has an i7-13620H, 16 GB of system memory and an RTX 3050 Laptop GPU with 6 GB of VRAM. Native Windows Python 3.14 runs this project on CPU. WSL2 Ubuntu 24.04 with Python 3.12 runs it on the NVIDIA GPU. The trainer uses one accelerator per process. Use additional allocated GPUs for independent training seeds or experimental conditions, with a separate run directory per job.

Start locally with the hard-bot clone and short PPO experiments. Benchmark a complete update and evaluate held-out deals before committing to a longer run. A cluster can buy you more independent hands and replications. Its effect on playing strength has to be measured. In particular, a GPU can be slower at tiny simulation batch sizes. The training guide describes the three bot levels and the score criterion for beating hard. [Training guide](TRAINING_GUIDE.md#train-to-beat-scripted-opponents)

## Use the laptop today

The discard-focused follow-up uses the same launcher and GPU requirements. Transfer the **updated source** with the candidate head and the full `models/discard-league/latest.npz` to a dedicated run directory. With the bootstrap and Slurm setup below, an example cluster continuation from that directory's parent project is:

```bash
sbatch cluster/gpu.sbatch scripts.train_ppo --resume models/discard-league/latest.npz --updates 100
```

For the Windows continuation and the hard-only control, see the [discard-focused experiment](TRAINING_GUIDE.md#discard-focused-experiment).

The completed 100-update, BC-initialized pilot on this machine is ready to continue. From PowerShell at the repository root:

```powershell
.\.venv\Scripts\python.exe -m scripts.train_ppo --resume models/laptop-hard-pilot/latest.npz --updates 500
```

To start a **fresh** run from the same hard-bot clone, activate the existing Windows virtual environment and run:

```powershell
python -m scripts.train_ppo --config configs/heuristic_curriculum.yaml --bc models/laptop-hard-bc.npz --set kl_coef=0.05 --run models/hard-practice
```

For a new checkout, generate the clone first. Use fresh paths when repeating data collection or cloning. To start PPO from scratch, omit both the `--bc` and `--set kl_coef=0.05` arguments.

```powershell
python -m scripts.collect_data --config configs/bc.yaml --games 256 --output data/hard-demo.npz
python -m scripts.train_bc --config configs/bc.yaml --data data/hard-demo.npz --output models/laptop-hard-bc.npz
```

To use the Linux GPU environment installed on this laptop, run the launcher from the same PowerShell directory. It locates Ubuntu's `$HOME/.venvs/mahjong-cu12/bin/python`. On this 6 GB GPU, on-demand allocation leaves room for the desktop.

```powershell
wsl -d Ubuntu --exec env XLA_PYTHON_CLIENT_PREALLOCATE=false bash cluster/gpu.sbatch
wsl -d Ubuntu --exec env XLA_PYTHON_CLIENT_PREALLOCATE=false bash cluster/gpu.sbatch scripts.benchmark --config configs/accelerator.yaml --games 16
wsl -d Ubuntu --exec env XLA_PYTHON_CLIENT_PREALLOCATE=false bash cluster/gpu.sbatch scripts.train_ppo --config configs/heuristic_curriculum.yaml --bc models/laptop-hard-bc.npz --set kl_coef=0.05 --set num_envs=4 --run models/wsl-hard-practice
```

## Transfer the project

Your cluster assignment determines the login host, project storage, account, scheduler, partition, time limits and permitted GPU types. Pod and Braid2 are documented UCSB examples. Use the instructions that apply to your allocation. [UCSB GPU jobs](https://csc.cnsi.ucsb.edu/docs/running-gpu-jobs-pod)

A small source bundle can transfer your current working tree, including uncommitted training code. The following PowerShell commands rebuild it and upload it once you have credentials. Substitute your assigned login for `USER@HOST`. If your checkout is already available on the cluster at the same revision, skip the source transfer.

```powershell
New-Item -ItemType Directory -Force results | Out-Null
tar -czf results/mahjong-cluster-source.tar.gz --exclude __pycache__ --exclude '*.pyc' --exclude PROJECT_RESEARCH_GUIDE.md .gitattributes .gitignore README.md requirements.txt requirements-gpu.txt configs mahjong_rl scripts tests cluster docs
$target = 'USER@HOST'
scp results/mahjong-cluster-source.tar.gz "${target}:mahjong-cluster-source.tar.gz"
scp models/laptop-hard-bc.npz "${target}:laptop-hard-bc.npz"
ssh $target
```

On the cluster, choose a **fresh** project directory on storage shared with compute nodes. The examples use `$HOME/mahjong-rl` for clarity. Datasets, the installation, and compilation caches can occupy several GB, so use project storage if your home quota is small.

```bash
mkdir "$HOME/mahjong-rl"
cd "$HOME/mahjong-rl"
tar -xzf "$HOME/mahjong-cluster-source.tar.gz"
mkdir -p models
cp "$HOME/laptop-hard-bc.npz" models/
```

## Install a Linux NVIDIA environment

Use a 64-bit Linux compute environment with Python 3.12 and the site's NVIDIA driver. On a system providing `python3.12` with venv support, run the following in the extracted project.

```bash
python3.12 -m venv "$HOME/.venvs/mahjong-cu12"
export MAHJONG_PYTHON="$HOME/.venvs/mahjong-cu12/bin/python"
"$MAHJONG_PYTHON" -m pip install --upgrade pip
"$MAHJONG_PYTHON" -m pip install -r requirements-gpu.txt
"$MAHJONG_PYTHON" -m pip check
```

On Pod, the documented system Python 3.9 is too old for the JAX pin. If using the site's Conda module, replace the venv creation line above with the following, then run the same export and pip commands. Use the site-provided module name if different. [UCSB Python and Conda](https://csc.cnsi.ucsb.edu/docs/python-and-conda)

```bash
module load anaconda/3.13
conda create -y --prefix "$HOME/.venvs/mahjong-cu12" python=3.12 pip
```

The GPU requirements install the project's exact JAX and jaxlib versions plus the CUDA 12 plugin and its runtime libraries. CUDA 12 JAX wheels require a compatible Linux NVIDIA driver (525 series or later) and GPU (SM 5.2 or later). cuDNN is pinned to 9.10.2.21, which covers both the Volta V100 listed on Pod and Ampere cards. NVIDIA dropped Volta support in cuDNN 9.11. On Braid2, an A100 or A40 is a suitable request. The listed K80 is too old. Check device execution on the compute node with the launcher below. [JAX installation](https://docs.jax.dev/en/latest/installation.html) · [NVIDIA cuDNN support matrix](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.10.2/reference/support-matrix.html) · [NVIDIA cuDNN release notes](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.11.0/release-notes.html) · [UCSB GPU types](https://csc.cnsi.ucsb.edu/docs/running-gpu-jobs-pod)

## First allocation and two-update test

Run `sbatch` from the project root on the login node. The included script requests one node, one task, four CPU cores, one GPU and a two-hour limit by default. Put scheduler overrides **before** the script name. Set `MAHJONG_PYTHON` to the full path if you installed elsewhere. The launcher respects the scheduler's visible GPU assignment and executes a compiled matrix calculation on the GPU before your training command.

Pod-style generic GPU request:

```bash
sbatch --time=00:20:00 cluster/gpu.sbatch scripts.train_ppo --config configs/smoke.yaml --run models/cluster-smoke
```

Braid2-style typed request, as an alternative:

```bash
sbatch --gres=gpu:a100:1 --time=00:20:00 cluster/gpu.sbatch scripts.train_ppo --config configs/smoke.yaml --run models/cluster-smoke
```

Use the same GPU-type, account or partition overrides on **each** subsequent job as required by your allocation (e.g. `sbatch --account=YOUR_ACCOUNT --partition=YOUR_PARTITION ...`). A bare `sbatch cluster/gpu.sbatch` runs only the device check. For an interactive allocation or a different scheduler, request one GPU using the site's procedure and run `bash cluster/gpu.sbatch scripts.train_ppo ...` inside the allocated node.

```bash
squeue -u "$USER"
# Replace 12345 with the job ID printed by sbatch.
tail -f slurm-12345.out
```

The log should name the allocated GPU, show two finite losses with positive parameter deltas and print `models/cluster-smoke/latest.npz`. A first compilation can take minutes. Slurm provides the job status. [UCSB Slurm guide](https://csc.cnsi.ucsb.edu/docs/slurm-job-scheduler)

## Budget training and start the hard-bot experiment

Time a handful of waves on your actual node before choosing a batch. The benchmark exercises the same batched simulator used in training and times compilation separately. Compare 4, 8 and 16 concurrent games using the same number of deals. Reducing `num_envs` lowers simulator memory use. On a small shared desktop GPU, you can export `XLA_PYTHON_CLIENT_PREALLOCATE=false` before launch.

For scale, the Inspiron's RTX 3050 completed 4,461 table actions in 3.26 seconds (1,370 actions/second) over 64 single hands with 16 concurrent games, after 29.11 seconds of warmup. Other work was running on the laptop during measurement. Use the compute node's measurements to size a cluster job.

```bash
sbatch cluster/gpu.sbatch scripts.benchmark --config configs/accelerator.yaml --games 64 --set num_envs=4
sbatch cluster/gpu.sbatch scripts.benchmark --config configs/accelerator.yaml --games 64 --set num_envs=8
```

Use the measured concurrency in a new run. This example preserves the bot curriculum and the laptop model's width while collecting at least 512 learner decisions per PPO update. Skip the BC and KL arguments to run the matched scratch condition. Set a distinct seed and output directory for each replicate.

```bash
sbatch cluster/gpu.sbatch scripts.train_ppo --config configs/heuristic_curriculum.yaml --bc models/laptop-hard-bc.npz --set kl_coef=0.05 --set num_envs=4 --set rollout_length=512 --set minibatch=128 --updates 500 --run models/cluster-hard-42
```

Watch the completed hands, table actions and fixed-opponent evaluations in the run's CSV files. To estimate a wall-time budget, measure wall-clock time across several complete updates including evaluation and checkpoint writes. A benchmark's games/hour measures simulation alone. PPO updates with different rollout lengths consume different amounts of experience. Match experiments on table actions or hands.

## Resume and evaluate

Each completed update is checkpointed by default. After the previous job exits, continue in the same directory. `--updates` sets the cumulative target.

```bash
sbatch cluster/gpu.sbatch scripts.train_ppo --resume models/cluster-hard-42/latest.npz --updates 1000
```

For an existing Windows PPO run, transfer its `latest.npz` into its own fresh directory on persistent cluster storage. From PowerShell, for example:

```powershell
ssh $target 'mkdir -p ~/mahjong-rl/models/from-laptop'
scp models/laptop-hard-pilot/latest.npz "${target}:mahjong-rl/models/from-laptop/latest.npz"
```

Then on the cluster:

```bash
sbatch cluster/gpu.sbatch scripts.train_ppo --resume models/from-laptop/latest.npz --updates 500
```

Resume restores the optimizer, opponent pool, BC reference, random state, counters and original batch settings. Moving between CPU and GPU can change numerical trajectories. To change the batch or curriculum mid-project, start a fresh run with `--init models/from-laptop/latest.npz` and compatible width and game rules. That starts a new optimizer and league. Use `--bc` with a BC checkpoint to enable frozen-reference KL. Separate run directories also let independent seeds train concurrently.

Evaluate a selected policy against **three hard opponents** with each opening deal repeated from all four seats. The following reserves a fresh seed block for a final comparison. Choose it before inspecting results. The quoted selector addresses the best policy from development evaluation.

```bash
sbatch cluster/gpu.sbatch scripts.evaluate_agents 'models/cluster-hard-42/latest.npz#best' --against hard --deals 256 --workers 4 --seed 9100000 --output results/cluster-hard-exam
```

The single-hand target is positive mean net points per hand with a deal-level 95% interval above zero. Report hand wins and deal-ins alongside that score. A checkpoint chosen from development results needs fresh deals for its final test. Repeat the experiment across training seeds before drawing conclusions about the training method.

## If a job fails

- **Submission rejected.** Read Slurm's message. Verify the account, GPU type, partition and time limit with the allocation details. On a non-Slurm system, use its scheduler to obtain an interactive GPU first.
- **Missing wheel or installation quota.** Check Linux architecture and Python version. Use the site's supported modern Linux userspace and place the environment in shared project storage. `--no-cache-dir` limits pip's download cache.
- **CUDA initialization or cuDNN error.** Run `nvidia-smi` within a GPU allocation. Confirm the driver and device, `MAHJONG_PYTHON`, `pip check`, and whether site modules or `LD_LIBRARY_PATH` are overriding the pip CUDA libraries. Use the site team's supported environment if its driver is older. The GPU launcher exits on a CPU-only installation.
- **Out of memory.** Reduce concurrent games first, then optimization minibatch size. During data collection, the current BC workflow accumulates the demonstration dataset in host memory. Use pilot-sized datasets to measure memory before increasing the number of games.
- **Job timed out.** Submit a resume job after the old one exits. The last completed write is atomic. Work since that checkpoint will be replayed. Save run directories on storage that survives job termination.
