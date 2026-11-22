param(
    [string]$Device = "0"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$python = "C:\Users\jafar\AppData\Local\Programs\Python\Python311\python.exe"
if (-not (Test-Path $python)) {
    $python = "python"
}

$capture = Start-Process -FilePath $python -ArgumentList @(
    "tools\webcam_capture.py", "--device", $Device
) -WorkingDirectory $root -PassThru -NoNewWindow

try {
    $ready = $false
    for ($attempt = 0; $attempt -lt 40; $attempt++) {
        try {
            $health = Invoke-RestMethod -Uri "http://127.0.0.1:8555/health" -TimeoutSec 2
            if ($health.opened) {
                $ready = $true
                break
            }
            if ($health.error) {
                throw $health.error
            }
        } catch {
            if ($capture.HasExited) {
                throw "Webcam capture exited before the camera opened. The Paris video was not started."
            }
        }
        Start-Sleep -Milliseconds 500
    }
    if (-not $ready) {
        throw "Webcam capture did not open the camera. Close any other program using it and run again. The Paris video was not started."
    }
    Write-Host "Webcam $($health.width)x$($health.height) stream $($health.stream_uri)"
    docker compose run --rm -p 127.0.0.1:8766:8766 dev python3 -u -m src.pipeline.run_live_webcam
} finally {
    if ($capture -and -not $capture.HasExited) {
        Stop-Process -Id $capture.Id -Force
        Write-Host "Webcam capture stopped and the camera was released."
    }
}
