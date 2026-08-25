# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string] $Falcor2Root,

    [int] $CudaArchitecture = 120,
    [int] $FullHdSpp = 2,
    [int] $Warmup = 200,
    [int] $Samples = 50,
    [int] $Repetitions = 3,
    [string] $RunRoot = "",
    [switch] $SkipValidation
)

$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)]
        [string] $Program,

        [Parameter(ValueFromRemainingArguments = $true)]
        [string[]] $Arguments
    )

    Write-Host "> $Program $($Arguments -join ' ')"
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $Program"
    }
}

$Falcor2Root = (Resolve-Path $Falcor2Root).Path
$Python = Join-Path $Falcor2Root ".conda/python.exe"
$Benchmark = Join-Path $Falcor2Root "tools/benchmarks/materialx_mdl_control.py"
$ControlTest = Join-Path $Falcor2Root "tests/python/render/test_materialx_mdl_control.py"

foreach ($requiredPath in @($Python, $Benchmark, $ControlTest)) {
    if (-not (Test-Path $requiredPath)) {
        throw "Required Falcor2 path is missing: $requiredPath"
    }
}

if ([string]::IsNullOrWhiteSpace($RunRoot)) {
    $RunRoot = Join-Path $Falcor2Root ".tmp/slang-materialx-compiler-handoff"
}

$revision = (& git -C $Falcor2Root rev-parse HEAD).Trim()
$status = @(& git -C $Falcor2Root status --short --untracked-files=all)
Write-Host "Falcor2 revision: $revision"
Write-Host "Falcor2 working tree: $(if ($status.Count -eq 0) { 'clean' } else { 'dirty' })"
$status | ForEach-Object { Write-Host "  $_" }
Write-Host "CUDA target: compute_$CudaArchitecture"
Write-Host "Material invocations per dispatch: 1920 x 1080 x $FullHdSpp"
Write-Host "Artifacts root: $RunRoot"

Push-Location $Falcor2Root
try {
    if (-not $SkipValidation) {
        Invoke-Checked $Python -m pytest $ControlTest --slow `
            -k "specialized_instance_contract and v10 and cuda" -q
        Invoke-Checked $Python -m pytest $ControlTest --slow `
            -k "generic_specialized_full_output_parity and v10 and cuda and not shared and not static and not handwritten" -q
    }

    Invoke-Checked $Python $Benchmark `
        --backends materialx materialx_v10 `
        --device-types cuda `
        --cuda-architecture $CudaArchitecture `
        --fullhd-spp $FullHdSpp `
        --warmup $Warmup `
        --samples $Samples `
        --repetitions $Repetitions `
        --operations sample eval eval_pdf `
        --all-active `
        --dump-intermediates `
        --run-root $RunRoot
}
finally {
    Pop-Location
}
