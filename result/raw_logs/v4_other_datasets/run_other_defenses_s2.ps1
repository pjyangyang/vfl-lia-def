$py = "D:\work\anaconda3\envs\vfl-lia-def\python.exe"
$logdir = "d:\code\antigravity\vfl-lia-def\result\raw_logs\v4_other_datasets"
New-Item -ItemType Directory -Force $logdir | Out-Null
Set-Location "d:\code\antigravity\vfl-lia-def\label-inference-attacks\Code"

function Run-Step($label, $logfile, $cmdArgs) {
    Write-Output "=== [$label] $(Get-Date -Format 'HH:mm:ss') ==="
    & $py -u @cmdArgs *> "$logdir\$logfile"
    if ($LASTEXITCODE -ne 0) {
        Write-Output "[ERROR] $label failed with exit code $LASTEXITCODE (see $logfile)"
        exit $LASTEXITCODE
    }
}

# Wait until Stream 1 finishes training & caching TinyImageNet ResNet-50 Teacher (zero race!)
$tinyTeacher = "./saved_experiment_results/teacher_models/TinyImageNet_teacher_half=32_pre_ep=20_seed=42.pth"
Write-Output "=== [D2-0 Waiting for TinyImageNet Teacher cache] $(Get-Date -Format 'HH:mm:ss') ==="
while (-not (Test-Path $tinyTeacher)) {
    Start-Sleep -Seconds 20
}
Start-Sleep -Seconds 5

$lv2Tag = "lv2dh-k=3-6-eta=0.96-1.0-b=0.6-gd=0.4-gn=0.25-aa=0.5-cp=0.2"

# --- TinyImageNet L-v2 (Final Unified) ---
Run-Step "D2-1 TinyImageNet L-v2 DLI" "tinyimagenet_lv2_dli.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v2",
    "--lv2-k-min", "3", "--lv2-k-max", "6", "--lv2-eta-min", "0.96", "--lv2-eta-max", "1.00",
    "--lv-temp", "3.0", "--lv-alpha", "0.8", "--lv2-beta", "0.6",
    "--lv2-grad-damp", "0.40", "--lv2-grad-noise", "0.25", "--lv2-active-anchor", "0.5",
    "--lv2-cond-priv", "True", "--lv2-priv-eb-drop", "0.2",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "TinyImageNet", "--path-dataset", "../../data/tiny-imagenet-200",
    "--k", "5", "--epochs", "1", "--half", "32", "-b", "128",
    "--use-top-model", "False", "--if-cluster-outputsA", "False"
)
Run-Step "D2-2 TinyImageNet L-v2 VFL normal" "tinyimagenet_lv2_vfl_normal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v2",
    "--lv2-k-min", "3", "--lv2-k-max", "6", "--lv2-eta-min", "0.96", "--lv2-eta-max", "1.00",
    "--lv-temp", "3.0", "--lv-alpha", "0.8", "--lv2-beta", "0.6",
    "--lv2-grad-damp", "0.40", "--lv2-grad-noise", "0.25", "--lv2-active-anchor", "0.5",
    "--lv2-cond-priv", "True", "--lv2-priv-eb-drop", "0.2",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "TinyImageNet", "--path-dataset", "../../data/tiny-imagenet-200",
    "--k", "5", "--epochs", "110", "--half", "32", "-b", "128",
    "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "D2-3 TinyImageNet L-v2 PMC" "tinyimagenet_lv2_pmc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "TinyImageNet",
    "--dataset-path", "../../data/tiny-imagenet-200",
    "--n-labeled", "800", "--party-num", "2", "--half", "32", "--k", "5",
    "--epochs", "25", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "TinyImageNet_saved_framework_lr=0.1_normal_${lv2Tag}_half=32.pth"
)
Run-Step "D2-4 TinyImageNet L-v2 VFL mal" "tinyimagenet_lv2_vfl_mal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v2",
    "--lv2-k-min", "3", "--lv2-k-max", "6", "--lv2-eta-min", "0.96", "--lv2-eta-max", "1.00",
    "--lv-temp", "3.0", "--lv-alpha", "0.8", "--lv2-beta", "0.6",
    "--lv2-grad-damp", "0.40", "--lv2-grad-noise", "0.25", "--lv2-active-anchor", "0.5",
    "--lv2-cond-priv", "True", "--lv2-priv-eb-drop", "0.2",
    "--use-mal-optim", "True", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "--mal-gamma", "1.0", "--mal-max-ratio", "5.0",
    "-d", "TinyImageNet", "--path-dataset", "../../data/tiny-imagenet-200",
    "--k", "5", "--epochs", "110", "--half", "32", "-b", "128",
    "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "D2-5 TinyImageNet L-v2 AMC" "tinyimagenet_lv2_amc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "TinyImageNet",
    "--dataset-path", "../../data/tiny-imagenet-200",
    "--n-labeled", "800", "--party-num", "2", "--half", "32", "--k", "5",
    "--epochs", "25", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "TinyImageNet_saved_framework_lr=0.1_mal_${lv2Tag}_half=32.pth"
)

Write-Output "=== [OTHER DATASETS STREAM 2 ALL DONE] $(Get-Date -Format 'HH:mm:ss') ==="
