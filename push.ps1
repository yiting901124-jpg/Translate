$ErrorActionPreference = 'Stop'

$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$tokenFile = 'C:\Users\user\AppData\Local\Temp\opencode\hf_token.txt'

$token = $env:HF_TOKEN
if (-not $token -and (Test-Path $tokenFile)) {
    $token = [System.IO.File]::ReadAllText($tokenFile, [System.Text.Encoding]::UTF8).Trim()
}
if (-not $token) {
    throw 'HF_TOKEN not found. Set env var or create token file.'
}

$names = @('index.html', 'style.css', 'app.js', 'punctuator.js', 'vad.js', 'README.md')
$files = foreach ($name in $names) {
    $path = Join-Path $dir $name
    if (-not (Test-Path $path)) { throw "Missing file: $name" }
    [pscustomobject]@{
        path    = $name
        content = [System.IO.File]::ReadAllText($path, [System.Text.Encoding]::UTF8)
    }
}

$payload = [pscustomobject]@{
    summary = 'Update site from VSCODE workspace'
    files   = @($files)
} | ConvertTo-Json -Depth 10 -Compress

$bodyPath = Join-Path $dir '.payload.json'
[System.IO.File]::WriteAllText($bodyPath, $payload, [System.Text.UTF8Encoding]::new($false))

try {
    $response = & curl.exe -sS -X POST `
        'https://huggingface.co/api/spaces/yiting1124/Demo2/commit/main' `
        -H "Authorization: Bearer $token" `
        -H 'Content-Type: application/json' `
        --data-binary "@$bodyPath"

    Write-Output $response
}
finally {
    Remove-Item $bodyPath -ErrorAction SilentlyContinue
}
