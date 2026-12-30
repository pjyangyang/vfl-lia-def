$py = "D:\work\anaconda3\envs\vfl-lia-def\python.exe"
$logdir = "d:\code\antigravity\vfl-lia-def\result\raw_logs\v4_dualhead"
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

# --- Part 1: CIFAR-10 Dual-Head L-v2 (PMC + AMC; DLI 24.75% already verified) ---
Run-Step "S1-1 CIFAR10 L-v2 DualHead VFL normal" "cifar10_lv2dh_vfl_normal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v2",
    "--lv2-k-min", "3", "--lv2-k-max", "6", "--lv2-eta-min", "0.90", "--lv2-eta-max", "1.00",
    "--lv-temp", "3.0", "--lv-alpha", "0.8", "--lv2-beta", "0.6", "--lv2-grad-damp", "0.30", "--lv2-grad-noise", "0.15",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "CIFAR10", "--path-dataset", "../../data/CIFAR10", "--k", "4", "--epochs", "100", "--half", "16", "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "S1-2 CIFAR10 L-v2 DualHead PMC" "cifar10_lv2dh_pmc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "CIFAR10", "--dataset-path", "../../data/CIFAR10",
    "--n-labeled", "40", "--party-num", "2", "--half", "16", "--k", "4",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "CIFAR10_saved_framework_lr=0.1_normal_lv2dh-k=3-6-eta=0.9-1.0-b=0.6-gd=0.3-gn=0.15_half=16.pth",
    "--print-to-txt", "0", "--epochs", "25"
)
Run-Step "S1-3 CIFAR10 L-v2 DualHead VFL mal" "cifar10_lv2dh_vfl_mal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v2",
    "--lv2-k-min", "3", "--lv2-k-max", "6", "--lv2-eta-min", "0.90", "--lv2-eta-max", "1.00",
    "--lv-temp", "3.0", "--lv-alpha", "0.8", "--lv2-beta", "0.6", "--lv2-grad-damp", "0.30", "--lv2-grad-noise", "0.15",
    "--use-mal-optim", "True", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "--mal-gamma", "1.0", "--mal-max-ratio", "5.0",
    "-d", "CIFAR10", "--path-dataset", "../../data/CIFAR10", "--k", "4", "--epochs", "100", "--half", "16", "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "S1-4 CIFAR10 L-v2 DualHead AMC" "cifar10_lv2dh_amc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "CIFAR10", "--dataset-path", "../../data/CIFAR10",
    "--n-labeled", "40", "--party-num", "2", "--half", "16", "--k", "4",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "CIFAR10_saved_framework_lr=0.1_mal_lv2dh-k=3-6-eta=0.9-1.0-b=0.6-gd=0.3-gn=0.15_half=16.pth",
    "--print-to-txt", "0", "--epochs", "25"
)

# --- Part 2: CIFAR-10 Refined L-v1 (k=3..4, eps=0.42..0.58; DLI 30.31% already verified) ---
Run-Step "S1-5 CIFAR10 L-v1 k34 VFL normal" "cifar10_lv1_k34_vfl_normal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v1", "--lv1-mode", "anchored",
    "--lv-k-min", "3", "--lv-k-max", "4", "--lv-eps-min", "0.42", "--lv-eps-max", "0.58", "--lv-temp", "3.0", "--lv-alpha", "0.8",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "CIFAR10", "--path-dataset", "../../data/CIFAR10", "--k", "4", "--epochs", "100", "--half", "16", "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "S1-6 CIFAR10 L-v1 k34 PMC" "cifar10_lv1_k34_pmc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "CIFAR10", "--dataset-path", "../../data/CIFAR10",
    "--n-labeled", "40", "--party-num", "2", "--half", "16", "--k", "4",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "CIFAR10_saved_framework_lr=0.1_normal_lv1-anchored-k=3-4-eps=0.42-0.58-t=3.0_half=16.pth",
    "--print-to-txt", "0", "--epochs", "25"
)
Run-Step "S1-7 CIFAR10 L-v1 k34 VFL mal" "cifar10_lv1_k34_vfl_mal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v1", "--lv1-mode", "anchored",
    "--lv-k-min", "3", "--lv-k-max", "4", "--lv-eps-min", "0.42", "--lv-eps-max", "0.58", "--lv-temp", "3.0", "--lv-alpha", "0.8",
    "--use-mal-optim", "True", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "--mal-gamma", "1.0", "--mal-max-ratio", "5.0",
    "-d", "CIFAR10", "--path-dataset", "../../data/CIFAR10", "--k", "4", "--epochs", "100", "--half", "16", "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "S1-8 CIFAR10 L-v1 k34 AMC" "cifar10_lv1_k34_amc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "CIFAR10", "--dataset-path", "../../data/CIFAR10",
    "--n-labeled", "40", "--party-num", "2", "--half", "16", "--k", "4",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "CIFAR10_saved_framework_lr=0.1_mal_lv1-anchored-k=3-4-eps=0.42-0.58-t=3.0_half=16.pth",
    "--print-to-txt", "0", "--epochs", "25"
)

# Wait for Stream 2 to finish caching CINIC10L Teacher (safety guard against concurrent teacher training)
$cinicTeacher = "./saved_experiment_results/teacher_models/CINIC10L_teacher_half=16_pre_ep=20_seed=42.pth"
while (-not (Test-Path $cinicTeacher)) {
    Write-Output "Waiting for CINIC10L Teacher cache from Stream 2..."
    Start-Sleep -Seconds 30
}

# --- Part 3: CINIC10L Dual-Head L-v2 (DLI + PMC + AMC, n_labeled=140) ---
Run-Step "S1-9 CINIC10L L-v2 DualHead DLI" "cinic10l_lv2dh_dli.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v2",
    "--lv2-k-min", "3", "--lv2-k-max", "6", "--lv2-eta-min", "0.90", "--lv2-eta-max", "1.00",
    "--lv-temp", "3.0", "--lv-alpha", "0.8", "--lv2-beta", "0.6", "--lv2-grad-damp", "0.30", "--lv2-grad-noise", "0.15",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "CINIC10L", "--path-dataset", "../../data/CINIC10-L", "--k", "4", "--epochs", "1", "--half", "16", "--use-top-model", "False", "--if-cluster-outputsA", "False"
)
Run-Step "S1-10 CINIC10L L-v2 DualHead VFL normal" "cinic10l_lv2dh_vfl_normal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v2",
    "--lv2-k-min", "3", "--lv2-k-max", "6", "--lv2-eta-min", "0.90", "--lv2-eta-max", "1.00",
    "--lv-temp", "3.0", "--lv-alpha", "0.8", "--lv2-beta", "0.6", "--lv2-grad-damp", "0.30", "--lv2-grad-noise", "0.15",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "CINIC10L", "--path-dataset", "../../data/CINIC10-L", "--k", "4", "--epochs", "100", "--half", "16", "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "S1-11 CINIC10L L-v2 DualHead PMC" "cinic10l_lv2dh_pmc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "CINIC10L", "--dataset-path", "../../data/CINIC10-L",
    "--n-labeled", "140", "--party-num", "2", "--half", "16", "--k", "4",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "CINIC10L_saved_framework_lr=0.1_normal_lv2dh-k=3-6-eta=0.9-1.0-b=0.6-gd=0.3-gn=0.15_half=16.pth",
    "--print-to-txt", "0", "--epochs", "25"
)
Run-Step "S1-12 CINIC10L L-v2 DualHead VFL mal" "cinic10l_lv2dh_vfl_mal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v2",
    "--lv2-k-min", "3", "--lv2-k-max", "6", "--lv2-eta-min", "0.90", "--lv2-eta-max", "1.00",
    "--lv-temp", "3.0", "--lv-alpha", "0.8", "--lv2-beta", "0.6", "--lv2-grad-damp", "0.30", "--lv2-grad-noise", "0.15",
    "--use-mal-optim", "True", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "--mal-gamma", "1.0", "--mal-max-ratio", "5.0",
    "-d", "CINIC10L", "--path-dataset", "../../data/CINIC10-L", "--k", "4", "--epochs", "100", "--half", "16", "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "S1-13 CINIC10L L-v2 DualHead AMC" "cinic10l_lv2dh_amc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "CINIC10L", "--dataset-path", "../../data/CINIC10-L",
    "--n-labeled", "140", "--party-num", "2", "--half", "16", "--k", "4",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "CINIC10L_saved_framework_lr=0.1_mal_lv2dh-k=3-6-eta=0.9-1.0-b=0.6-gd=0.3-gn=0.15_half=16.pth",
    "--print-to-txt", "0", "--epochs", "25"
)

# --- Part 4: CINIC10L Refined L-v1 (DLI + PMC + AMC, n_labeled=140) ---
Run-Step "S1-14 CINIC10L L-v1 k34 DLI" "cinic10l_lv1_k34_dli.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v1", "--lv1-mode", "anchored",
    "--lv-k-min", "3", "--lv-k-max", "4", "--lv-eps-min", "0.42", "--lv-eps-max", "0.58", "--lv-temp", "3.0", "--lv-alpha", "0.8",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "CINIC10L", "--path-dataset", "../../data/CINIC10-L", "--k", "4", "--epochs", "1", "--half", "16", "--use-top-model", "False", "--if-cluster-outputsA", "False"
)
Run-Step "S1-15 CINIC10L L-v1 k34 VFL normal" "cinic10l_lv1_k34_vfl_normal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v1", "--lv1-mode", "anchored",
    "--lv-k-min", "3", "--lv-k-max", "4", "--lv-eps-min", "0.42", "--lv-eps-max", "0.58", "--lv-temp", "3.0", "--lv-alpha", "0.8",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "CINIC10L", "--path-dataset", "../../data/CINIC10-L", "--k", "4", "--epochs", "100", "--half", "16", "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "S1-16 CINIC10L L-v1 k34 PMC" "cinic10l_lv1_k34_pmc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "CINIC10L", "--dataset-path", "../../data/CINIC10-L",
    "--n-labeled", "140", "--party-num", "2", "--half", "16", "--k", "4",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "CINIC10L_saved_framework_lr=0.1_normal_lv1-anchored-k=3-4-eps=0.42-0.58-t=3.0_half=16.pth",
    "--print-to-txt", "0", "--epochs", "25"
)
Run-Step "S1-17 CINIC10L L-v1 k34 VFL mal" "cinic10l_lv1_k34_vfl_mal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v1", "--lv1-mode", "anchored",
    "--lv-k-min", "3", "--lv-k-max", "4", "--lv-eps-min", "0.42", "--lv-eps-max", "0.58", "--lv-temp", "3.0", "--lv-alpha", "0.8",
    "--use-mal-optim", "True", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "--mal-gamma", "1.0", "--mal-max-ratio", "5.0",
    "-d", "CINIC10L", "--path-dataset", "../../data/CINIC10-L", "--k", "4", "--epochs", "100", "--half", "16", "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "S1-18 CINIC10L L-v1 k34 AMC" "cinic10l_lv1_k34_amc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "CINIC10L", "--dataset-path", "../../data/CINIC10-L",
    "--n-labeled", "140", "--party-num", "2", "--half", "16", "--k", "4",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "CINIC10L_saved_framework_lr=0.1_mal_lv1-anchored-k=3-4-eps=0.42-0.58-t=3.0_half=16.pth",
    "--print-to-txt", "0", "--epochs", "25"
)

Write-Output "=== [STREAM 1 ALL DONE] $(Get-Date -Format 'HH:mm:ss') ==="
