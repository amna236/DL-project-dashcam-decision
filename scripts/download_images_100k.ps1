# Downloads the BDD100K "Images 100K" set (train/val/test) from the Kaggle copy
# marquis03/bdd100k into data\downloads. Safe to re-run: partial files are resumed.
$url  = 'https://www.kaggle.com/api/v1/datasets/download/marquis03/bdd100k'
$dest = Join-Path (Split-Path $PSScriptRoot -Parent) 'data\downloads'
$out  = Join-Path $dest 'images_100k_kaggle.zip'
New-Item -ItemType Directory -Force $dest | Out-Null

# Ask for one byte to learn the full size and checksum.
$size = 0; $md5 = ''
for ($i = 1; $i -le 20 -and $size -eq 0; $i++) {
    $head = curl.exe -sL -m 60 -r 0-0 -D - -o NUL $url
    foreach ($line in $head) {
        if ($line -match '^content-range:\s*bytes 0-0/(\d+)') { $size = [int64]$Matches[1] }
        if ($line -match '^x-goog-hash:.*md5=(\S+)')          { $md5 = $Matches[1] }
    }
    if ($size -eq 0) { Start-Sleep -Seconds 5 }
}
if ($size -eq 0) { Write-Output 'FAIL could not reach Kaggle'; exit 1 }
Write-Output "Expected size $size bytes, md5 $md5"

for ($try = 1; $try -le 300; $try++) {
    $have = if (Test-Path $out) { (Get-Item $out).Length } else { 0 }
    if ($have -ge $size) { break }
    Write-Output "$(Get-Date -Format HH:mm:ss) attempt $try, have $have of $size"
    curl.exe -sS -f -L -C - --connect-timeout 30 --speed-limit 1000 --speed-time 60 -o $out $url
    if ($LASTEXITCODE -ne 0) { Start-Sleep -Seconds 5 }
}
$have = if (Test-Path $out) { (Get-Item $out).Length } else { 0 }
if ($have -ne $size) { Write-Output "FAIL $have of $size bytes"; exit 1 }

if ($md5) {
    $hex  = (Get-FileHash $out -Algorithm MD5).Hash
    $want = -join ([Convert]::FromBase64String($md5) | ForEach-Object { $_.ToString('X2') })
    if ($hex -ne $want) { Write-Output "FAIL checksum $hex, expected $want"; exit 1 }
    Write-Output 'Checksum OK'
}
Write-Output 'Images 100K download complete.'
