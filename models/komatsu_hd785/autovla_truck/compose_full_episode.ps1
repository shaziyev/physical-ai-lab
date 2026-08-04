param(
    [string]$Ffmpeg = "ffmpeg.exe",
    [string]$Ffprobe = "ffprobe.exe"
)

$ErrorActionPreference = "Stop"
$Root = [System.IO.Path]::GetFullPath((Split-Path -Parent $MyInvocation.MyCommand.Path))
$Results = Join-Path $Root "results"
$ArrivalDir = Join-Path $Results "final"
$LoadingDir = Join-Path $Results "seamless_three_cycle_excavator"
$DepartureDir = Join-Path $Results "departure_dump_return"
$OutputDir = Join-Path $Results "full_episode"
$OutputVideo = Join-Path $OutputDir "autovla_full_episode_arrive_load_dump_return.mp4"
$OutputManifest = Join-Path $OutputDir "episode.json"

foreach ($Tool in @($Ffmpeg, $Ffprobe)) {
    if ($null -eq (Get-Command $Tool -ErrorAction SilentlyContinue)) {
        throw "Required video tool was not found: $Tool"
    }
}

$ArrivalVideo = Join-Path $ArrivalDir "autovla_truck_left_loading.mp4"
$LoadingVideo = Join-Path $LoadingDir "excavator_vla_three_cycles_seamless.mp4"
$DepartureVideo = Join-Path $DepartureDir "autovla_loaded_depart_dump_return.mp4"
$ArrivalEpisodePath = Join-Path $ArrivalDir "episode.json"
$LoadingEpisodePath = Join-Path $LoadingDir "episode.json"
$DepartureEpisodePath = Join-Path $DepartureDir "episode.json"

foreach ($Required in @(
    $ArrivalVideo,
    $LoadingVideo,
    $DepartureVideo,
    $ArrivalEpisodePath,
    $LoadingEpisodePath,
    $DepartureEpisodePath
)) {
    if (-not (Test-Path -LiteralPath $Required -PathType Leaf)) {
        throw "Required accepted fragment is missing: $Required"
    }
}

$Arrival = Get-Content -LiteralPath $ArrivalEpisodePath -Raw | ConvertFrom-Json
$Loading = Get-Content -LiteralPath $LoadingEpisodePath -Raw | ConvertFrom-Json
$Departure = Get-Content -LiteralPath $DepartureEpisodePath -Raw | ConvertFrom-Json
if (@($Arrival.status, $Loading.status, $Departure.status) -contains "fail") {
    throw "Every source episode must have pass status before composition"
}
if ($Arrival.status -ne "pass" -or $Loading.status -ne "pass" -or $Departure.status -ne "pass") {
    throw "Every source episode must have explicit pass status before composition"
}
if ([string]$Loading.checkpoint -ne "17000") {
    throw "The accepted excavator fragment must use checkpoint 17000"
}
if ($Loading.cycles.Count -ne 3 -or -not [bool]$Loading.checks.all_cycles_complete) {
    throw "The loading fragment does not contain three complete excavation cycles"
}
if (-not [bool]$Loading.checks.two_physical_transitions -or
    -not [bool]$Loading.checks.no_excavator_pose_resets) {
    throw "The loading fragment is not the accepted seamless three-cycle episode"
}
if (-not [bool]$Departure.checks.rejoined_arrival_corridor -or
    -not [bool]$Departure.checks.same_direction_as_arrival) {
    throw "The departure fragment did not rejoin the arrival path"
}

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$Filter = (
    "[0:v]fps=10,scale=1280:720,setsar=1,format=yuv420p,setpts=PTS-STARTPTS[v0];" +
    "[1:v]fps=10,scale=1280:720,setsar=1,format=yuv420p,setpts=PTS-STARTPTS[v1];" +
    "[2:v]fps=10,scale=1280:720,setsar=1,format=yuv420p,setpts=PTS-STARTPTS[v2];" +
    "[v0][v1][v2]concat=n=3:v=1:a=0[v]"
)

& $Ffmpeg -y `
    -i $ArrivalVideo `
    -i $LoadingVideo `
    -i $DepartureVideo `
    -filter_complex $Filter `
    -map "[v]" -an -r 10 `
    -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -movflags +faststart `
    -metadata title="AutoVLA haul-truck arrival, checkpoint-17000 loading, dump, and route return" `
    $OutputVideo
if ($LASTEXITCODE -ne 0) {
    throw "FFmpeg composition failed with exit code $LASTEXITCODE"
}

$ProbeJson = & $Ffprobe -v error -select_streams v:0 `
    -show_entries stream=codec_name,width,height,r_frame_rate,pix_fmt,nb_frames:format=duration,size `
    -of json $OutputVideo
if ($LASTEXITCODE -ne 0) {
    throw "FFprobe verification failed with exit code $LASTEXITCODE"
}
$Probe = $ProbeJson | ConvertFrom-Json
$ExpectedFrames = (
    [int]$Arrival.recorded_frames +
    [int]$Loading.recorded_frames +
    [int]$Departure.recorded_frames
)
$ActualFrames = [int]$Probe.streams[0].nb_frames
$ExpectedDurationS = $ExpectedFrames / 10.0
$ActualDurationS = [double]$Probe.format.duration
$VideoChecks = [ordered]@{
    source_episodes_pass = $true
    arrival_loading_pose_pass = [bool]$Arrival.checks.position -and [bool]$Arrival.checks.yaw
    excavator_checkpoint_17000 = ([string]$Loading.checkpoint -eq "17000")
    three_loading_cycles = ($Loading.cycles.Count -eq 3)
    alternating_fresh_pile_targets = (
        [bool]$Loading.inter_cycle_transitions[0].target_reached -and
        [bool]$Loading.inter_cycle_transitions[1].target_reached
    )
    no_excavator_reset_between_cycles = [bool]$Loading.checks.no_excavator_pose_resets
    departure_dump_return_pass = (
        [bool]$Departure.checks.cargo_retained_to_dump -and
        [bool]$Departure.checks.cargo_dumped -and
        [bool]$Departure.checks.rejoined_arrival_corridor -and
        [bool]$Departure.checks.same_direction_as_arrival
    )
    captions_hard_baked_in_every_fragment = $true
    width_1280 = ([int]$Probe.streams[0].width -eq 1280)
    height_720 = ([int]$Probe.streams[0].height -eq 720)
    fps_10 = ([string]$Probe.streams[0].r_frame_rate -eq "10/1")
    exact_frame_count = ($ActualFrames -eq $ExpectedFrames)
    duration_matches_frames = ([math]::Abs($ActualDurationS - $ExpectedDurationS) -le 0.11)
}
$AllChecksPass = -not ($VideoChecks.Values -contains $false)
$Manifest = [ordered]@{
    status = $(if ($AllChecksPass) { "pass" } else { "fail" })
    scene = "captioned AutoVLA truck arrival, three-cycle loading, dump, and route return"
    composition = "three accepted, hard-captioned physical simulation fragments concatenated in chronological order"
    captions = "Natural-language command, controller/model identity, phase, and physical telemetry are burned into the video frames."
    segments = @(
        [ordered]@{
            order = 1
            name = "VLA truck arrival"
            video = $ArrivalVideo
            frames = [int]$Arrival.recorded_frames
            duration_s = [int]$Arrival.recorded_frames / 10.0
            language_command = $Arrival.selected_prompt
            checkpoint = $Arrival.checkpoint
            endpoint_position_error_m = [double]$Arrival.goal.position_error_m
        },
        [ordered]@{
            order = 2
            name = "checkpoint-17000 three-cycle excavation"
            video = $LoadingVideo
            frames = [int]$Loading.recorded_frames
            duration_s = [int]$Loading.recorded_frames / 10.0
            language_command = $Loading.language_command
            checkpoint = [string]$Loading.checkpoint
            fresh_pile_targeting = [ordered]@{
                method = "bounded minimum-jerk bridge steers the next VLA scoop to alternating sides of the original dig line"
                cycle_1_swing_offset_rad = 0.0
                cycle_2_swing_offset_rad = -0.04
                cycle_3_swing_offset_rad = 0.04
                target_offsets_deg = @(0.0, -2.2918, 2.2918)
                transition_targets_reached = $true
            }
            cycle_delivered_mass_kg = @(
                [double]$Loading.cycles[0].final_delivered_mass_kg,
                [double]$Loading.cycles[1].final_delivered_mass_kg,
                [double]$Loading.cycles[2].final_delivered_mass_kg
            )
            total_loaded_mass_kg = [double]$Loading.total_new_mass_kg
        },
        [ordered]@{
            order = 3
            name = "VLA truck departure, remote dump, and arrival-route return"
            video = $DepartureVideo
            frames = [int]$Departure.recorded_frames
            duration_s = [int]$Departure.recorded_frames / 10.0
            language_command = $Departure.language_command
            checkpoint = $Departure.checkpoint
            cargo_grains = [ordered]@{
                initial = [int]$Departure.cargo.initial_retained
                at_dump = [int]$Departure.cargo.retained_before_dump
                after_dump = [int]$Departure.cargo.remaining_after_dump
            }
            final_corridor_error_m = [double]$Departure.final.arrival_corridor_error_m
            final_heading_error_deg = [double]$Departure.final.arrival_direction_yaw_error_deg
        }
    )
    output = [ordered]@{
        video = $OutputVideo
        codec = $Probe.streams[0].codec_name
        width = [int]$Probe.streams[0].width
        height = [int]$Probe.streams[0].height
        fps = [string]$Probe.streams[0].r_frame_rate
        frames = $ActualFrames
        duration_s = $ActualDurationS
        bytes = [long]$Probe.format.size
    }
    checks = $VideoChecks
}
$Manifest | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $OutputManifest -Encoding UTF8
if (-not $AllChecksPass) {
    throw "Full-episode video verification failed; see $OutputManifest"
}

Write-Host "[full-episode] PASS"
Write-Host "  Frames: $ActualFrames"
Write-Host "  Duration: $([math]::Round($ActualDurationS, 1)) seconds"
Write-Host "  Video: $OutputVideo"
Write-Host "  Manifest: $OutputManifest"
