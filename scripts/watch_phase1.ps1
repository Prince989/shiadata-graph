param(
    [string]$Book = "bihar-al-anvar",
    [int]$PollSeconds = 60,
    [int]$StallMinutes = 12,
    [int]$CooldownMinutes = 305,
    [string]$ResumeCmd = "",
    [switch]$Once
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = "python"
}

$ArgsList = @(
    "-m", "scripts.phase1_watch_resume",
    "--book", $Book,
    "--poll-seconds", $PollSeconds,
    "--stall-minutes", $StallMinutes,
    "--cooldown-minutes", $CooldownMinutes
)
if ($ResumeCmd) {
    $ArgsList += @("--resume-cmd", $ResumeCmd)
}
if ($Once) {
    $ArgsList += "--once"
}

Push-Location $RepoRoot
try {
    & $Python @ArgsList
} finally {
    Pop-Location
}
