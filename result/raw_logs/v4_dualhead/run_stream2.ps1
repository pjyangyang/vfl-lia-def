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

# --- Step 1 FIRST: CINIC10L KDk DLI (trains & caches CINIC10L Teacher once for KDk/L-v1/L-v2!) ---
Run-Step "S2-1 CINIC10L KDk (k=3, eps=0.45) DLI + Teacher" "cinic10l_kdk_dli.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "kdk", "--kdk-k", "3", "--kdk-epsilon", "0.45",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "CINIC10L", "--path-dataset", "../../data/CINIC10-L", "--k", "4", "--epochs", "1", "--half", "16", "--use-top-model", "False", "--if-cluster-outputsA", "False"
)

# --- Step 2: CINIC10L No-Defense AMC (fixed MaliciousSGD gamma=1.0 max=5.0, n_labeled=140) ---
Run-Step "S2-2 CINIC10L NoDef VFL mal" "cinic10l_none_vfl_mal_v4.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "none",
    "--use-mal-optim", "True", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "--mal-gamma", "1.0", "--mal-max-ratio", "5.0",
    "-d", "CINIC10L", "--path-dataset", "../../data/CINIC10-L", "--k", "4", "--epochs", "100", "--half", "16", "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "S2-3 CINIC10L NoDef AMC (n=140)" "cinic10l_none_amc_v4.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "CINIC10L", "--dataset-path", "../../data/CINIC10-L",
    "--n-labeled", "140", "--party-num", "2", "--half", "16", "--k", "4",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "CINIC10L_saved_framework_lr=0.1_mal_half=16.pth",
    "--print-to-txt", "0", "--epochs", "25"
)

# --- Step 3: CINIC10L KDk PMC (k=3, eps=0.45, n_labeled=140) ---
Run-Step "S2-4 CINIC10L KDk VFL normal" "cinic10l_kdk_vfl_normal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "kdk", "--kdk-k", "3", "--kdk-epsilon", "0.45",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "CINIC10L", "--path-dataset", "../../data/CINIC10-L", "--k", "4", "--epochs", "100", "--half", "16", "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "S2-5 CINIC10L KDk PMC (n=140)" "cinic10l_kdk_pmc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "CINIC10L", "--dataset-path", "../../data/CINIC10-L",
    "--n-labeled", "140", "--party-num", "2", "--half", "16", "--k", "4",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "CINIC10L_saved_framework_lr=0.1_normal_kdk-k=3-eps=0.45_half=16.pth",
    "--print-to-txt", "0", "--epochs", "25"
)

# --- Step 4: CINIC10L KDk AMC (k=3, eps=0.50, gamma=1.0 max=5.0, n_labeled=140) ---
Run-Step "S2-6 CINIC10L KDk VFL mal" "cinic10l_kdk_vfl_mal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "kdk", "--kdk-k", "3", "--kdk-epsilon", "0.50",
    "--use-mal-optim", "True", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "--mal-gamma", "1.0", "--mal-max-ratio", "5.0",
    "-d", "CINIC10L", "--path-dataset", "../../data/CINIC10-L", "--k", "4", "--epochs", "100", "--half", "16", "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "S2-7 CINIC10L KDk AMC (n=140)" "cinic10l_kdk_amc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "CINIC10L", "--dataset-path", "../../data/CINIC10-L",
    "--n-labeled", "140", "--party-num", "2", "--half", "16", "--k", "4",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "CINIC10L_saved_framework_lr=0.1_mal_kdk-k=3-eps=0.5_half=16.pth",
    "--print-to-txt", "0", "--epochs", "25"
)

Write-Output "=== [STREAM 2 ALL DONE] $(Get-Date -Format 'HH:mm:ss') ==="
