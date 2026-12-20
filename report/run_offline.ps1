param([string]$Image = 'sx-ch-004-b:v14-five')
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $project
try {
    $pythonExe = if (Test-Path -LiteralPath '.venv\Scripts\python.exe') {'.venv\Scripts\python.exe'} else {'python'}
    $path = 'dist\offline-' + [datetime]::UtcNow.ToString('yyyyMMddTHHmmssfffffffZ')
    & $pythonExe -B -m v14.stage $path
    if ($LASTEXITCODE) {throw 'Private input check failed.'}
    docker image inspect $Image --format '{{.Id}}'
    if ($LASTEXITCODE) {throw 'Load or build the V14 image first.'}
    $root = (Resolve-Path -LiteralPath "$path\private").Path
    $mounts = foreach ($name in 'raw','data','trial-curves.csv.gz','v14-results','runs') {
        $mode = if ($name -eq 'runs') {''} else {',readonly'}
        '--mount'
        "type=bind,source=$root\$name,target=/app/$name$mode"
    }
    $start = Get-Date
    docker run --rm --network none --cpus 8 @mounts $Image > "$path\reproduction.log"
    if ($LASTEXITCODE) {throw "Reproduction failed, inspect $path"}
    $duration = ((Get-Date)-$start).TotalSeconds
    $duration | Set-Content -LiteralPath "$path\duration.txt"
    $run = Get-Content -LiteralPath "$path\reproduction.log" -First 1
    $reference = 'runs/a-v14-five-20261217T104830936330Z'
    & $pythonExe -B report/compare_five.py $reference "$root\$run" > "$path\compare.json"
    if ($LASTEXITCODE) {throw 'Cross-platform comparison failed.'}
    Get-Content -LiteralPath "$path\compare.json"
    Write-Output "$path ($duration seconds)"
} finally {
    Pop-Location
}
