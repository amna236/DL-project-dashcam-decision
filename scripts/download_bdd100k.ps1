# Downloads BDD100K archives from the official Berkeley server into data\downloads.
# Safe to re-run: complete files are skipped and partial files are resumed.
$base = 'http://128.32.162.150/bdd100k'
$dest = Join-Path (Split-Path $PSScriptRoot -Parent) 'data\downloads'
New-Item -ItemType Directory -Force $dest | Out-Null

$files = [ordered]@{
    'LICENSE.txt'               = 1594
    'bdd100k_labels.zip'        = 189638612
    'bdd100k_det_20_labels.zip' = 231196019
    'bdd100k_seg_maps.zip'      = 0   # 0 = size not pinned, ask the server
    'bdd100k_drivable_maps.zip' = 473344244
    'bdd100k_images_10k.zip'    = 1103797977
}
# The 100K images come from Kaggle (faster): see download_images_100k.ps1

$failed = @()
foreach ($name in $files.Keys) {
    $url  = "$base/$name"
    $out  = Join-Path $dest $name
    $size = [int64]$files[$name]
    if ($size -eq 0) {
        $line = curl.exe -sI -m 30 $url | Where-Object { $_ -match '^Content-Length:' }
        $size = [int64](($line -split ':')[1].Trim())
    }
    for ($try = 1; $try -le 200; $try++) {
        $have = if (Test-Path $out) { (Get-Item $out).Length } else { 0 }
        if ($have -ge $size) { break }
        Write-Output "$(Get-Date -Format HH:mm:ss) $name attempt $try, have $have of $size"
        curl.exe -sS -f -C - --connect-timeout 30 --speed-limit 1000 --speed-time 60 -o $out $url
        if ($LASTEXITCODE -ne 0) { Start-Sleep -Seconds 5 }
    }
    $have = if (Test-Path $out) { (Get-Item $out).Length } else { 0 }
    if ($have -eq $size) { Write-Output "OK   $name ($have bytes)" }
    else { Write-Output "FAIL $name ($have of $size bytes)"; $failed += $name }
}
if ($failed.Count) { Write-Output "Failed: $($failed -join ', ')"; exit 1 }
Write-Output 'All downloads complete.'
