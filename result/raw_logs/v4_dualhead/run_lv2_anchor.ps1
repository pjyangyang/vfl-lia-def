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

$tag = "lv2dh-k=3-6-eta=0.96-1.0-b=0.6-gd=0.4-gn=0.25-aa=0.5"

# --- Part 1: CINIC10-L Unified Dual-Head L-v2 (with Active-Branch Anti-Starvation Anchor) ---
Run-Step "A-1 CINIC10L L-v2-aa DLI" "cinic10l_lv2aa_dli.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v2",
    "--lv2-k-min", "3", "--lv2-k-max", "6", "--lv2-eta-min", "0.96", "--lv2-eta-max", "1.00",
    "--lv-temp", "3.0", "--lv-alpha", "0.8", "--lv2-beta", "0.6",
    "--lv2-grad-damp", "0.40", "--lv2-grad-noise", "0.25", "--lv2-active-anchor", "0.5",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "CINIC10L", "--path-dataset", "../../data/CINIC10-L", "--k", "4", "--epochs", "1", "--half", "16",
    "--use-top-model", "False", "--if-cluster-outputsA", "False"
)
Run-Step "A-2 CINIC10L L-v2-aa VFL normal" "cinic10l_lv2aa_vfl_normal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v2",
    "--lv2-k-min", "3", "--lv2-k-max", "6", "--lv2-eta-min", "0.96", "--lv2-eta-max", "1.00",
    "--lv-temp", "3.0", "--lv-alpha", "0.8", "--lv2-beta", "0.6",
    "--lv2-grad-damp", "0.40", "--lv2-grad-noise", "0.25", "--lv2-active-anchor", "0.5",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "CINIC10L", "--path-dataset", "../../data/CINIC10-L", "--k", "4", "--epochs", "100", "--half", "16",
    "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "A-3 CINIC10L L-v2-aa PMC" "cinic10l_lv2aa_pmc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "CINIC10L", "--dataset-path", "../../data/CINIC10-L",
    "--n-labeled", "140", "--party-num", "2", "--half", "16", "--k", "4",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "CINIC10L_saved_framework_lr=0.1_normal_${tag}_half=16.pth",
    "--print-to-txt", "0", "--epochs", "25"
)
Run-Step "A-4 CINIC10L L-v2-aa VFL mal" "cinic10l_lv2aa_vfl_mal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v2",
    "--lv2-k-min", "3", "--lv2-k-max", "6", "--lv2-eta-min", "0.96", "--lv2-eta-max", "1.00",
    "--lv-temp", "3.0", "--lv-alpha", "0.8", "--lv2-beta", "0.6",
    "--lv2-grad-damp", "0.40", "--lv2-grad-noise", "0.25", "--lv2-active-anchor", "0.5",
    "--use-mal-optim", "True", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "--mal-gamma", "1.0", "--mal-max-ratio", "5.0",
    "-d", "CINIC10L", "--path-dataset", "../../data/CINIC10-L", "--k", "4", "--epochs", "100", "--half", "16",
    "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "A-5 CINIC10L L-v2-aa AMC" "cinic10l_lv2aa_amc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "CINIC10L", "--dataset-path", "../../data/CINIC10-L",
    "--n-labeled", "140", "--party-num", "2", "--half", "16", "--k", "4",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "CINIC10L_saved_framework_lr=0.1_mal_${tag}_half=16.pth",
    "--print-to-txt", "0", "--epochs", "25"
)

# --- Part 2: CIFAR-10 Unified Dual-Head L-v2 (same unified hyperparams across datasets) ---
Run-Step "A-6 CIFAR10 L-v2-aa DLI" "cifar10_lv2aa_dli.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v2",
    "--lv2-k-min", "3", "--lv2-k-max", "6", "--lv2-eta-min", "0.96", "--lv2-eta-max", "1.00",
    "--lv-temp", "3.0", "--lv-alpha", "0.8", "--lv2-beta", "0.6",
    "--lv2-grad-damp", "0.40", "--lv2-grad-noise", "0.25", "--lv2-active-anchor", "0.5",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "CIFAR10", "--path-dataset", "../../data/CIFAR10", "--k", "4", "--epochs", "1", "--half", "16",
    "--use-top-model", "False", "--if-cluster-outputsA", "False"
)
Run-Step "A-7 CIFAR10 L-v2-aa VFL normal" "cifar10_lv2aa_vfl_normal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v2",
    "--lv2-k-min", "3", "--lv2-k-max", "6", "--lv2-eta-min", "0.96", "--lv2-eta-max", "1.00",
    "--lv-temp", "3.0", "--lv-alpha", "0.8", "--lv2-beta", "0.6",
    "--lv2-grad-damp", "0.40", "--lv2-grad-noise", "0.25", "--lv2-active-anchor", "0.5",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "CIFAR10", "--path-dataset", "../../data/CIFAR10", "--k", "4", "--epochs", "100", "--half", "16",
    "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "A-8 CIFAR10 L-v2-aa PMC" "cifar10_lv2aa_pmc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "CIFAR10", "--dataset-path", "../../data/CIFAR10",
    "--n-labeled", "40", "--party-num", "2", "--half", "16", "--k", "4",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "CIFAR10_saved_framework_lr=0.1_normal_${tag}_half=16.pth",
    "--print-to-txt", "0", "--epochs", "25"
)
Run-Step "A-9 CIFAR10 L-v2-aa VFL mal" "cifar10_lv2aa_vfl_mal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v2",
    "--lv2-k-min", "3", "--lv2-k-max", "6", "--lv2-eta-min", "0.96", "--lv2-eta-max", "1.00",
    "--lv-temp", "3.0", "--lv-alpha", "0.8", "--lv2-beta", "0.6",
    "--lv2-grad-damp", "0.40", "--lv2-grad-noise", "0.25", "--lv2-active-anchor", "0.5",
    "--use-mal-optim", "True", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "--mal-gamma", "1.0", "--mal-max-ratio", "5.0",
    "-d", "CIFAR10", "--path-dataset", "../../data/CIFAR10", "--k", "4", "--epochs", "100", "--half", "16",
    "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "A-10 CIFAR10 L-v2-aa AMC" "cifar10_lv2aa_amc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "CIFAR10", "--dataset-path", "../../data/CIFAR10",
    "--n-labeled", "40", "--party-num", "2", "--half", "16", "--k", "4",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "CIFAR10_saved_framework_lr=0.1_mal_${tag}_half=16.pth",
    "--print-to-txt", "0", "--epochs", "25"
)

Write-Output "=== [UNIFIED L-V2-AA ALL DONE] $(Get-Date -Format 'HH:mm:ss') ==="
