param([switch]$MarketOnly)
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    $pythonExe = (Resolve-Path -LiteralPath '.venv\Scripts\python.exe').Path
    $env:PYTHONUTF8 = '1'
    $env:OPENBLAS_NUM_THREADS = '1'
    $image = 'sha256:23887244ce074c46d7726afeeb00d0882a487520330151ec4c2a0ddd20e83fcf'
    $path = 'dist\rebuild-' + [datetime]::UtcNow.ToString('yyyyMMddTHHmmssfffffffZ')
    docker image inspect $image --format '{{.Id}}'
    if ($LASTEXITCODE) {throw 'Load the archived V14 Linux image first.'}
    & $pythonExe -B report/raw_rebuild.py $path
    if ($LASTEXITCODE) {throw 'Input checks failed.'}
    $out = (Resolve-Path -LiteralPath $path).Path
    $root = "$out\private"
    if (Test-Path -LiteralPath "$root\data\market.npz") {throw 'Expected empty output directory.'}
    $start = Get-Date
    docker run --rm --network none --cpus 8 --mount "type=bind,source=$root\raw,target=/app/raw,readonly" --mount "type=bind,source=$root\data,target=/app/data" $image python -B assemble.py *> "$out\assembly.log"
    if ($LASTEXITCODE) {throw "Assembly failed, see $out\assembly.log"}
    ((Get-Date)-$start).TotalSeconds | Set-Content -LiteralPath "$out\assembly_seconds.txt"
    & $pythonExe -B report/raw_rebuild.py $path --normalize
    if ($LASTEXITCODE) {throw 'Array verification or archive encoding failed.'}
    Get-Content -LiteralPath "$out\array_check.json"
    Write-Output $out
    if (!$MarketOnly) {
        $mounts = foreach ($name in 'raw','trial-curves.csv.gz','v14-results','runs') {
            $mode = if ($name -eq 'runs') {''} else {',readonly'}
            '--mount'
            "type=bind,source=$root\$name,target=/app/$name$mode"
        }
        $start = Get-Date
        docker run --rm --network none --cpus 8 @mounts --mount "type=bind,source=$out\transcoded,target=/app/data,readonly" $image *> "$out\review.log"
        if ($LASTEXITCODE) {throw "Review failed, see $out\review.log"}
        ((Get-Date)-$start).TotalSeconds | Set-Content -LiteralPath "$out\review_seconds.txt"
        $run = Get-Content -LiteralPath "$out\review.log" -First 1
        & $pythonExe -B report/compare_five.py runs/a-v14-five-20261217T104830936330Z "$root\$run" > "$out\compare.json"
        if ($LASTEXITCODE) {throw 'Rebuilt results do not match.'}
        Get-Content -LiteralPath "$out\compare.json"
        & $pythonExe -B report/settlement_review.py $out "$out\sensitivity" > "$out\sensitivity.log"
        if ($LASTEXITCODE) {throw 'Post-history diagnostics failed.'}
        & $pythonExe -B report/provenance_checks.py $out "$out\sensitivity" "$out\checks"
        if ($LASTEXITCODE) {throw 'Source and execution checks failed.'}
        & $pythonExe -B report/reduce_only.py "$out\order-type"
        if ($LASTEXITCODE) {throw 'Order type diagnostics failed.'}
    }
} finally {
    Pop-Location
}
