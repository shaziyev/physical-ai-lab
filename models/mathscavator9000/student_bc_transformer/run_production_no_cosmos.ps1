param(
    [switch]$DryRun,
    [switch]$StartTraining,
    [switch]$CleanOnly,
    [string]$IsaacLab = $env:ISAACLAB_BAT
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\.."))
if ([string]::IsNullOrWhiteSpace($IsaacLab)) {
    $IsaacLab = "isaaclab.bat"
}
if (-not (Test-Path -LiteralPath $IsaacLab) -and $null -eq (Get-Command $IsaacLab -ErrorAction SilentlyContinue)) {
    throw "Isaac Lab launcher was not found: $IsaacLab. Set ISAACLAB_BAT or pass -IsaacLab."
}
$LogDir = Join-Path $PSScriptRoot "logs\production_no_cosmos"
$EvalDir = Join-Path $PSScriptRoot "eval"
$StatusPath = Join-Path $LogDir "status.json"
$DatasetDir = Join-Path $ProjectRoot "datasets\mathscavator9000\work\multimodal_perception"
$FullMergedDataset = Join-Path $DatasetDir "student_teacher1600_production_no_cosmos_rgb320x192_lidar64x512.hdf5"
$CleanMergedDataset = Join-Path $DatasetDir "student_teacher1600_clean400_rgb320x192_lidar64x512.hdf5"
$MergedDataset = if ($CleanOnly) { $CleanMergedDataset } else { $FullMergedDataset }
$TrainingName = "student_final_proprio_rgb_rgbd_lidar_no_cosmos"

New-Item -ItemType Directory -Force -Path $LogDir, $EvalDir, $DatasetDir | Out-Null

function Write-PipelineStatus {
    param(
        [string]$State,
        [string]$Step,
        [string]$Message
    )
    $payload = [ordered]@{
        state = $State
        step = $Step
        message = $Message
        updated_at = (Get-Date).ToString("o")
        project_root = $ProjectRoot
        merged_dataset = $MergedDataset
        training_name = $TrainingName
        training_scheduled = [bool]$StartTraining
        clean_only = [bool]$CleanOnly
        cosmos_included = $false
    }
    $temporary = "$StatusPath.partial"
    $payload | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $temporary -Encoding UTF8
    Move-Item -LiteralPath $temporary -Destination $StatusPath -Force
}

function Invoke-IsaacLogged {
    param(
        [string]$Name,
        [string[]]$Arguments
    )
    $stdout = Join-Path $LogDir "$Name.stdout.log"
    $stderr = Join-Path $LogDir "$Name.stderr.log"
    Write-PipelineStatus -State "running" -Step $Name -Message ($Arguments -join " ")
    if ($DryRun) {
        Write-Host "[production] DRY $Name`: $IsaacLab $($Arguments -join ' ')"
        return
    }
    # Isaac and Kit emit informational messages on stderr. Invoking the batch
    # file directly while ErrorActionPreference=Stop turns those messages into
    # a PowerShell NativeCommandError even when the process exits successfully.
    # Start-Process preserves stdout/stderr for inspection and gates only on
    # the real process exit code.
    $process = Start-Process `
        -FilePath $IsaacLab `
        -ArgumentList $Arguments `
        -WorkingDirectory $ProjectRoot `
        -WindowStyle Hidden `
        -RedirectStandardOutput $stdout `
        -RedirectStandardError $stderr `
        -Wait `
        -PassThru
    $exitCode = [int]$process.ExitCode
    if ($exitCode -ne 0) {
        throw "$Name failed with exit code $exitCode; see $stdout and $stderr"
    }
}

function Assert-NoPartialDataset {
    param([string]$Dataset)
    $partial = "$Dataset.partial"
    if (Test-Path -LiteralPath $partial) {
        throw "Partial collection exists and requires inspection before retry: $partial"
    }
}

function Wait-ForActiveCollection {
    param(
        [string]$Name,
        [string]$Dataset
    )
    $partial = "$Dataset.partial"
    while (
        -not (Test-Path -LiteralPath $Dataset) -and
        (Test-Path -LiteralPath $partial)
    ) {
        $writer = Get-CimInstance Win32_Process |
            Where-Object {
                $_.Name -eq "python.exe" -and
                $_.CommandLine -like "*models\mathscavator9000\student_bc_transformer\collect.py*" -and
                $_.CommandLine -like "*$Dataset*"
            } |
            Select-Object -First 1
        if ($null -eq $writer) {
            throw "Partial dataset has no active collector: $partial"
        }
        Write-PipelineStatus `
            -State "running" `
            -Step "wait_$Name" `
            -Message "Waiting for active collector PID $($writer.ProcessId) to publish $Dataset"
        Start-Sleep -Seconds 15
    }
    if (-not (Test-Path -LiteralPath $Dataset)) {
        throw "Collector stopped without publishing dataset: $Dataset"
    }
}

function Invoke-DatasetQa {
    param(
        [string]$Name,
        [string]$Dataset
    )
    $report = Join-Path $EvalDir "$Name.json"
    if ((Test-Path -LiteralPath $report) -and -not $DryRun) {
        try {
            $existingQa = Get-Content -LiteralPath $report -Raw | ConvertFrom-Json
            $reportedDataset = [System.IO.Path]::GetFullPath([string]$existingQa.path)
            $requestedDataset = [System.IO.Path]::GetFullPath($Dataset)
            if (
                [bool]$existingQa.passed -and
                $reportedDataset -eq $requestedDataset -and
                @($existingQa.failures).Count -eq 0 -and
                @($existingQa.warnings).Count -eq 0
            ) {
                Write-Host "[production] reuse passed QA report: $report"
                return
            }
        }
        catch {
            Write-Host "[production] existing QA report is unreadable or stale; rerunning: $report"
        }
    }
    Invoke-IsaacLogged -Name "qa_$Name" -Arguments @(
        "-p", "models\mathscavator9000\student_bc_transformer\qa_dataset.py",
        "--dataset", $Dataset,
        "--verify_teacher_hash",
        "--output", $report
    )
    if (-not $DryRun) {
        $qa = Get-Content -LiteralPath $report -Raw | ConvertFrom-Json
        if (-not [bool]$qa.passed) {
            throw "QA did not pass for $Dataset; see $report"
        }
    }
}

function Invoke-CollectionShard {
    param(
        [string]$Name,
        [string]$Output,
        [int]$Seed,
        [int]$TargetDemos,
        [int]$MaxAttempts,
        [string[]]$ExtraArguments
    )
    if (Test-Path -LiteralPath $Output) {
        Write-Host "[production] reuse completed shard: $Output"
    }
    elseif (Test-Path -LiteralPath "$Output.partial") {
        Write-Host "[production] wait for active shard: $Output"
        Wait-ForActiveCollection -Name $Name -Dataset $Output
    }
    else {
        $arguments = @(
            "-p", "models\mathscavator9000\student_bc_transformer\collect.py",
            "--viz", "none",
            "--device", "cuda:0",
            "--seed", "$Seed",
            "--target_demos", "$TargetDemos",
            "--max_attempts", "$MaxAttempts",
            "--rgb_width", "320",
            "--rgb_height", "192",
            "--lidar_channels", "64",
            "--lidar_azimuth_bins", "512"
        ) + $ExtraArguments + @("--output", $Output)
        Invoke-IsaacLogged -Name "collect_$Name" -Arguments $arguments
    }
    Invoke-DatasetQa -Name "production_$Name`_qa" -Dataset $Output
}

$shards = @(
    [ordered]@{
        Name = "clean01"
        Output = Join-Path $DatasetDir "student_clean01_rgb320x192_lidar64x512.hdf5"
        Seed = 401
        Target = 100
        MaxAttempts = 250
        Extra = @()
    },
    [ordered]@{
        Name = "clean02"
        Output = Join-Path $DatasetDir "student_clean02_rgb320x192_lidar64x512.hdf5"
        Seed = 651
        Target = 100
        MaxAttempts = 250
        Extra = @()
    },
    [ordered]@{
        Name = "clean03"
        Output = Join-Path $DatasetDir "student_clean03_rgb320x192_lidar64x512.hdf5"
        Seed = 901
        Target = 100
        MaxAttempts = 250
        Extra = @()
    },
    [ordered]@{
        Name = "clean04"
        Output = Join-Path $DatasetDir "student_clean04_rgb320x192_lidar64x512.hdf5"
        Seed = 1151
        Target = 100
        MaxAttempts = 250
        Extra = @()
    },
    [ordered]@{
        Name = "recovery01"
        Output = Join-Path $DatasetDir "student_recovery01_rgb320x192_lidar64x512.hdf5"
        Seed = 1401
        Target = 100
        MaxAttempts = 300
        Extra = @(
            "--action_noise_probability", "0.25",
            "--action_noise_std", "0.04"
        )
    },
    [ordered]@{
        Name = "replicator_overcast01"
        Output = Join-Path $DatasetDir "student_replicator_overcast01_rgb320x192_lidar64x512.hdf5"
        Seed = 1701
        Target = 16
        MaxAttempts = 50
        Extra = @(
            "--visual_preset", "construction_overcast",
            "--visual_seed", "2701"
        )
    },
    [ordered]@{
        Name = "replicator_golden01"
        Output = Join-Path $DatasetDir "student_replicator_golden01_rgb320x192_lidar64x512.hdf5"
        Seed = 1801
        Target = 16
        MaxAttempts = 50
        Extra = @(
            "--visual_preset", "construction_golden_hour",
            "--visual_seed", "2801"
        )
    },
    [ordered]@{
        Name = "replicator_noon01"
        Output = Join-Path $DatasetDir "student_replicator_noon01_rgb320x192_lidar64x512.hdf5"
        Seed = 1901
        Target = 16
        MaxAttempts = 50
        Extra = @(
            "--visual_preset", "construction_bright_noon",
            "--visual_seed", "2901"
        )
    }
)

$selectedShards = if ($CleanOnly) {
    @($shards | Where-Object { $_.Name -like "clean*" })
}
else {
    $shards
}

try {
    $planDescription = if ($CleanOnly) {
        "Clean-only 400-demo collection"
    }
    else {
        "Production no-Cosmos collection"
    }
    Write-PipelineStatus -State "running" -Step "startup" -Message "$planDescription started."
    foreach ($shard in $selectedShards) {
        Invoke-CollectionShard `
            -Name $shard.Name `
            -Output $shard.Output `
            -Seed $shard.Seed `
            -TargetDemos $shard.Target `
            -MaxAttempts $shard.MaxAttempts `
            -ExtraArguments $shard.Extra
    }

    Assert-NoPartialDataset -Dataset $MergedDataset
    if (-not (Test-Path -LiteralPath $MergedDataset)) {
        $mergeArguments = @("-p", "models\mathscavator9000\student_bc_transformer\merge_datasets.py")
        foreach ($shard in $selectedShards) {
            $mergeArguments += @("--input", $shard.Output)
        }
        $mergeArguments += @("--output", $MergedDataset)
        $mergeName = if ($CleanOnly) { "merge_clean400" } else { "merge_production_no_cosmos" }
        Invoke-IsaacLogged -Name $mergeName -Arguments $mergeArguments
    }
    else {
        Write-Host "[production] reuse completed merged dataset: $MergedDataset"
    }
    $mergedQaName = if ($CleanOnly) { "production_clean400_merged_qa" } else { "production_no_cosmos_merged_qa" }
    Invoke-DatasetQa -Name $mergedQaName -Dataset $MergedDataset

    if ($StartTraining) {
        $trainingRoot = Join-Path $PSScriptRoot "runs\$TrainingName"
        $completedCheckpoint = Get-ChildItem `
            -LiteralPath $trainingRoot `
            -Recurse `
            -Filter "model_epoch_1800.pth" `
            -File `
            -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($null -eq $completedCheckpoint) {
            Invoke-IsaacLogged -Name "train_production_no_cosmos" -Arguments @(
                "-p", "models\mathscavator9000\student_bc_transformer\train.py",
                "--dataset", $MergedDataset,
                "--name", $TrainingName,
                "--modalities", "proprio,rgb,depth,scan",
                "--rgb_augmentation", "color_crop",
                "--range_augmentation",
                "--epochs", "1800",
                "--steps_per_epoch", "100",
                "--validation_steps", "20",
                "--batch_size", "32",
                "--num_workers", "4",
                "--return_sample_weight", "1.5",
                "--save_every", "50",
                "--device", "cuda:0"
            )
        }
        else {
            Write-Host "[production] reuse completed training checkpoint: $($completedCheckpoint.FullName)"
        }

        Write-PipelineStatus `
            -State "complete" `
            -Step "complete" `
            -Message "Collection, merge, QA, and 1800-epoch no-Cosmos training completed."
    }
    else {
        Write-PipelineStatus `
            -State "complete" `
            -Step "dataset_ready" `
            -Message "$planDescription, merge, and QA completed. Training was not scheduled."
    }
}
catch {
    Write-PipelineStatus -State "failed" -Step "failed" -Message $_.Exception.Message
    throw
}
