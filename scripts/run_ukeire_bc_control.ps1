# Choose the teacher/input control and score frozen clones on its matched deal block.
param([switch]$EvaluateOnly, [switch]$StrongerTeacherWithoutUkeire)
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $py = '.\.venv\Scripts\python.exe'
    $env:JAX_PLATFORMS = 'cpu'
    $env:JAX_COMPILATION_CACHE_DIR = Join-Path $PWD 'models/.jax-test-cache'
    $control = 'models/hard-teacher-ukeire-input-bc.npz'
    $strong = 'models/ukeire-teacher-bc.npz'
    $original = 'models/discard-bc.npz'
    $data = 'data/discard-hard-1700.npz'
    $references = @($strong, $original)
    $feature = 'ukeire=true'
    $seed = 19000000
    $output = 'results/ukeire-bc-control'
    if ($StrongerTeacherWithoutUkeire) {
        $references += $control
        $control = 'models/ukeire-teacher-no-ukeire-input-bc.npz'
        $data = 'data/ukeire-teacher-1700.npz'
        $feature = 'ukeire=false'
        $seed = 20000000
        $output = 'results/ukeire-bc-fourth-cell'
    }
    foreach ($file in (@($py, $data) + $references)) {
        if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing $file" }
    }
    if (!$EvaluateOnly) {
        if (Test-Path -LiteralPath $control) { throw "Control checkpoint exists. Use -EvaluateOnly to score it." }
        & $py -u -m scripts.train_bc --config configs/discard_bc.yaml --set $feature --data $data --output $control
        if ($LASTEXITCODE -ne 0) { throw "Control training failed." }
    }
    & $py -u -m scripts.evaluate_agents $control --compare @references --against hard --deals 1024 --seed $seed --workers 4 --output $output
    if ($LASTEXITCODE -ne 0) { throw "Held-out evaluation failed." }
} finally {
    Pop-Location
}
