param(
    [string]$EnginePath,
    [string]$Author,
    [string]$Date,
    [switch]$TexOnly,
    [switch]$LocalLinks
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$source = Join-Path $root 'reports/heartbeat_classification.md'
$sourceFolder = Split-Path -Parent $source
$texFolder = $PSScriptRoot
$pdfFolder = Join-Path $sourceFolder 'pdf'
$filename = 'heartbeat_classification'
$tex = Join-Path $texFolder "$filename.tex"
$pdf = Join-Path $pdfFolder "$filename.pdf"

if (-not $TexOnly -and -not $EnginePath) {
    $command = Get-Command xelatex -CommandType Application -ErrorAction SilentlyContinue
    if ($command) {
        $EnginePath = $command.Source
    } elseif ($env:LOCALAPPDATA) {
        $portable = Join-Path $env:LOCALAPPDATA 'ECG-ReportTools/TinyTeX/bin/windows/xelatex.exe'
        if (Test-Path -LiteralPath $portable -PathType Leaf) {
            $EnginePath = $portable
        }
    }
}
if (-not $TexOnly -and (-not $EnginePath -or -not (Test-Path -LiteralPath $EnginePath -PathType Leaf))) {
    throw 'XeLaTeX est requis pour produire le PDF. Indiquer son chemin avec -EnginePath ou utiliser -TexOnly.'
}

New-Item -ItemType Directory -Force -Path $texFolder | Out-Null
$argsPandoc = @(
    $source
    '--from=gfm'
    '--to=latex'
    '--standalone'
    '--number-sections'
    '--wrap=none'
    '--metadata=lang:fr-FR'
    '--variable=documentclass:article'
    '--variable=papersize:a4'
    '--variable=fontsize:11pt'
    '--variable=geometry:margin=22mm'
    '--variable=geometry:includeheadfoot'
    '--variable=colorlinks:true'
    "--metadata-file=$(Join-Path $PSScriptRoot 'cover.yaml')"
    "--include-in-header=$(Join-Path $PSScriptRoot 'header.tex')"
    "--lua-filter=$(Join-Path $PSScriptRoot 'report.lua')"
    "--resource-path=$sourceFolder"
    "--output=$tex"
)
if ($Author) { $argsPandoc += "--metadata=author:$Author" }
if ($Date) { $argsPandoc += "--metadata=date:$Date" }

Push-Location $root
try {
    if (-not $LocalLinks) {
        $remote = git remote get-url origin 2>$null
        if ($LASTEXITCODE -eq 0 -and $remote -match '^(?:https://github\.com/|git@github\.com:)([^/]+/[^/]+)$') {
            $repository = $Matches[1] -replace '\.git$', ''
            $published = git symbolic-ref --quiet refs/remotes/origin/HEAD 2>$null
            if ($LASTEXITCODE -eq 0) {
                $revision = git rev-parse --verify $published 2>$null
                if ($LASTEXITCODE -eq 0) {
                    $argsPandoc += @("--metadata=report-repo:https://github.com/$repository", "--metadata=report-revision:$revision")
                }
            }
        }
    }

    & pandoc @argsPandoc
    if ($LASTEXITCODE -ne 0) { throw "Échec de Pandoc ($LASTEXITCODE)." }
    Write-Output $tex
    if ($TexOnly) { return }

    $engineDirectory = Split-Path -Parent (Resolve-Path -LiteralPath $EnginePath).Path
    $originalPath = $env:Path
    $compiledPdf = Join-Path $texFolder "$filename.pdf"
    try {
        $env:Path = "$engineDirectory$([IO.Path]::PathSeparator)$originalPath"
        $compileArgs = @('-interaction=nonstopmode', '-halt-on-error', '-file-line-error', '-no-shell-escape', "-output-directory=$texFolder", $tex)
        $log = Join-Path $texFolder "$filename.log"
        for ($round = 1; $round -le 4; $round++) {
            & $EnginePath @compileArgs | Out-Null
            if ($LASTEXITCODE -ne 0) { throw "Échec de XeLaTeX. Consulter $log." }
            if (-not (Select-String -Quiet -LiteralPath $log -Pattern 'Rerun to get|Rerun to get outlines|undefined references')) {
                break
            }
        }
        if (Select-String -Quiet -LiteralPath $log -Pattern 'undefined references') {
            throw "Des renvois restent non résolus. Consulter $log."
        }
        New-Item -ItemType Directory -Force -Path $pdfFolder | Out-Null
        try {
            if (Test-Path -LiteralPath $pdf -PathType Leaf) {
                [IO.File]::Replace($compiledPdf, $pdf, [NullString]::Value)
            } else {
                Move-Item -LiteralPath $compiledPdf -Destination $pdf
            }
        } catch {
            throw "Impossible de publier le PDF dans $pdf. Fermer le fichier s'il est ouvert. $($_.Exception.GetBaseException().Message)"
        }
    } finally {
        $env:Path = $originalPath
        if (Test-Path -LiteralPath $compiledPdf -PathType Leaf) {
            Remove-Item -LiteralPath $compiledPdf
        }
    }
    Write-Output $pdf
} finally {
    Pop-Location
}
