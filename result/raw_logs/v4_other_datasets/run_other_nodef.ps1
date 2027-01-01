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

# --- 1. BCW (NoDef: DLI + PMC + AMC) ---
Run-Step "O-1 BCW NoDef DLI" "bcw_none_dli.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "none",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "BCW", "--path-dataset", "../../data/BreastCancerWisconsin/wisconsin.csv",
    "--k", "2", "--epochs", "1", "--lr", "1e-2", "-b", "16", "--half", "14",
    "--use-top-model", "False", "--if-cluster-outputsA", "False"
)
Run-Step "O-2 BCW NoDef VFL normal" "bcw_none_vfl_normal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "none",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "BCW", "--path-dataset", "../../data/BreastCancerWisconsin/wisconsin.csv",
    "--k", "2", "--epochs", "30", "--lr", "1e-2", "-b", "16", "--half", "14",
    "--eval-freq", "5", "--if-cluster-outputsA", "False"
)
Run-Step "O-3 BCW NoDef PMC" "bcw_none_pmc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "BCW",
    "--dataset-path", "../../data/BreastCancerWisconsin/wisconsin.csv",
    "--n-labeled", "20", "--party-num", "2", "--half", "14", "--k", "2",
    "--batch-size", "16", "--epochs", "5", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "BCW_saved_framework_lr=0.01_normal_half=14.pth"
)
Run-Step "O-4 BCW NoDef VFL mal" "bcw_none_vfl_mal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "none",
    "--use-mal-optim", "True", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "--mal-gamma", "1.0", "--mal-max-ratio", "5.0",
    "-d", "BCW", "--path-dataset", "../../data/BreastCancerWisconsin/wisconsin.csv",
    "--k", "2", "--epochs", "30", "--lr", "1e-2", "-b", "16", "--half", "14",
    "--eval-freq", "5", "--if-cluster-outputsA", "False"
)
Run-Step "O-5 BCW NoDef AMC" "bcw_none_amc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "BCW",
    "--dataset-path", "../../data/BreastCancerWisconsin/wisconsin.csv",
    "--n-labeled", "20", "--party-num", "2", "--half", "14", "--k", "2",
    "--batch-size", "16", "--epochs", "5", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "BCW_saved_framework_lr=0.01_mal_half=14.pth"
)

# --- 2. Criteo (NoDef: DLI + PMC + AMC) ---
Run-Step "O-6 Criteo NoDef DLI" "criteo_none_dli.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "none",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "Criteo", "--path-dataset", "../../data/Criteo/criteo.csv",
    "--k", "2", "--epochs", "1", "--half", "4096", "--momentum", "0.5", "--lr", "5e-2",
    "--use-top-model", "False", "--if-cluster-outputsA", "False"
)
Run-Step "O-7 Criteo NoDef VFL normal" "criteo_none_vfl_normal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "none",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "Criteo", "--path-dataset", "../../data/Criteo/criteo.csv",
    "--k", "2", "--epochs", "7", "--half", "4096", "--momentum", "0.5", "--lr", "5e-2",
    "--eval-freq", "1", "--if-cluster-outputsA", "False"
)
Run-Step "O-8 Criteo NoDef PMC" "criteo_none_pmc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "Criteo",
    "--dataset-path", "../../data/Criteo/criteo.csv",
    "--n-labeled", "100", "--party-num", "2", "--half", "4096", "--k", "2",
    "--epochs", "5", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "Criteo_saved_framework_lr=0.05_normal_half=4096.pth"
)
Run-Step "O-9 Criteo NoDef VFL mal" "criteo_none_vfl_mal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "none",
    "--use-mal-optim", "True", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "--mal-gamma", "1.0", "--mal-max-ratio", "5.0",
    "-d", "Criteo", "--path-dataset", "../../data/Criteo/criteo.csv",
    "--k", "2", "--epochs", "7", "--half", "4096", "--momentum", "0.5", "--lr", "5e-2",
    "--eval-freq", "1", "--if-cluster-outputsA", "False"
)
Run-Step "O-10 Criteo NoDef AMC" "criteo_none_amc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "Criteo",
    "--dataset-path", "../../data/Criteo/criteo.csv",
    "--n-labeled", "100", "--party-num", "2", "--half", "4096", "--k", "2",
    "--epochs", "5", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "Criteo_saved_framework_lr=0.05_mal_half=4096.pth"
)

# --- 3. TinyImageNet (NoDef: DLI + PMC + AMC) ---
Run-Step "O-11 TinyImageNet NoDef DLI" "tinyimagenet_none_dli.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "none",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "TinyImageNet", "--path-dataset", "../../data/tiny-imagenet-200",
    "--k", "5", "--epochs", "1", "--half", "32", "-b", "128",
    "--use-top-model", "False", "--if-cluster-outputsA", "False"
)
Run-Step "O-12 TinyImageNet NoDef VFL normal" "tinyimagenet_none_vfl_normal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "none",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "TinyImageNet", "--path-dataset", "../../data/tiny-imagenet-200",
    "--k", "5", "--epochs", "110", "--half", "32", "-b", "128",
    "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "O-13 TinyImageNet NoDef PMC" "tinyimagenet_none_pmc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "TinyImageNet",
    "--dataset-path", "../../data/tiny-imagenet-200",
    "--n-labeled", "800", "--party-num", "2", "--half", "32", "--k", "5",
    "--epochs", "25", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "TinyImageNet_saved_framework_lr=0.1_normal_half=32.pth"
)
Run-Step "O-14 TinyImageNet NoDef VFL mal" "tinyimagenet_none_vfl_mal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "none",
    "--use-mal-optim", "True", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "--mal-gamma", "1.0", "--mal-max-ratio", "5.0",
    "-d", "TinyImageNet", "--path-dataset", "../../data/tiny-imagenet-200",
    "--k", "5", "--epochs", "110", "--half", "32", "-b", "128",
    "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "O-15 TinyImageNet NoDef AMC" "tinyimagenet_none_amc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "TinyImageNet",
    "--dataset-path", "../../data/tiny-imagenet-200",
    "--n-labeled", "800", "--party-num", "2", "--half", "32", "--k", "5",
    "--epochs", "25", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "TinyImageNet_saved_framework_lr=0.1_mal_half=32.pth"
)

Write-Output "=== [OTHER DATASETS NODEF ALL DONE] $(Get-Date -Format 'HH:mm:ss') ==="
