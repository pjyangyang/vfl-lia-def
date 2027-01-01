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

$lv2Tag2 = "lv2dh-k=2-2-eta=0.96-1.0-b=0.6-gd=0.4-gn=0.25-aa=0.5-cp=0.2"

# ==============================================================================
# 1. BCW (KDk + L-v1 + L-v2: DLI / PMC / AMC) — ~5 min total
# ==============================================================================
# --- BCW KDk (k=2, eps=0.40) ---
Run-Step "D1-1 BCW KDk DLI" "bcw_kdk_dli.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "kdk", "--kdk-k", "2", "--kdk-epsilon", "0.40",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "BCW", "--path-dataset", "../../data/BreastCancerWisconsin/wisconsin.csv",
    "--k", "2", "--epochs", "1", "--lr", "1e-2", "-b", "16", "--half", "14",
    "--use-top-model", "False", "--if-cluster-outputsA", "False"
)
Run-Step "D1-2 BCW KDk VFL normal" "bcw_kdk_vfl_normal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "kdk", "--kdk-k", "2", "--kdk-epsilon", "0.40",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "BCW", "--path-dataset", "../../data/BreastCancerWisconsin/wisconsin.csv",
    "--k", "2", "--epochs", "30", "--lr", "1e-2", "-b", "16", "--half", "14",
    "--eval-freq", "5", "--if-cluster-outputsA", "False"
)
Run-Step "D1-3 BCW KDk PMC" "bcw_kdk_pmc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "BCW",
    "--dataset-path", "../../data/BreastCancerWisconsin/wisconsin.csv",
    "--n-labeled", "20", "--party-num", "2", "--half", "14", "--k", "2",
    "--batch-size", "16", "--epochs", "5", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "BCW_saved_framework_lr=0.01_normal_kdk-k=2-eps=0.4_half=14.pth"
)
Run-Step "D1-4 BCW KDk VFL mal" "bcw_kdk_vfl_mal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "kdk", "--kdk-k", "2", "--kdk-epsilon", "0.40",
    "--use-mal-optim", "True", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "--mal-gamma", "1.0", "--mal-max-ratio", "5.0",
    "-d", "BCW", "--path-dataset", "../../data/BreastCancerWisconsin/wisconsin.csv",
    "--k", "2", "--epochs", "30", "--lr", "1e-2", "-b", "16", "--half", "14",
    "--eval-freq", "5", "--if-cluster-outputsA", "False"
)
Run-Step "D1-5 BCW KDk AMC" "bcw_kdk_amc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "BCW",
    "--dataset-path", "../../data/BreastCancerWisconsin/wisconsin.csv",
    "--n-labeled", "20", "--party-num", "2", "--half", "14", "--k", "2",
    "--batch-size", "16", "--epochs", "5", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "BCW_saved_framework_lr=0.01_mal_kdk-k=2-eps=0.4_half=14.pth"
)

# --- BCW L-v1 (k=2, eps=0.35..0.48) ---
Run-Step "D1-6 BCW L-v1 DLI" "bcw_lv1_dli.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v1", "--lv1-mode", "anchored",
    "--lv-k-min", "2", "--lv-k-max", "2", "--lv-eps-min", "0.35", "--lv-eps-max", "0.48", "--lv-temp", "3.0", "--lv-alpha", "0.8",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "BCW", "--path-dataset", "../../data/BreastCancerWisconsin/wisconsin.csv",
    "--k", "2", "--epochs", "1", "--lr", "1e-2", "-b", "16", "--half", "14",
    "--use-top-model", "False", "--if-cluster-outputsA", "False"
)
Run-Step "D1-7 BCW L-v1 VFL normal" "bcw_lv1_vfl_normal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v1", "--lv1-mode", "anchored",
    "--lv-k-min", "2", "--lv-k-max", "2", "--lv-eps-min", "0.35", "--lv-eps-max", "0.48", "--lv-temp", "3.0", "--lv-alpha", "0.8",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "BCW", "--path-dataset", "../../data/BreastCancerWisconsin/wisconsin.csv",
    "--k", "2", "--epochs", "30", "--lr", "1e-2", "-b", "16", "--half", "14",
    "--eval-freq", "5", "--if-cluster-outputsA", "False"
)
Run-Step "D1-8 BCW L-v1 PMC" "bcw_lv1_pmc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "BCW",
    "--dataset-path", "../../data/BreastCancerWisconsin/wisconsin.csv",
    "--n-labeled", "20", "--party-num", "2", "--half", "14", "--k", "2",
    "--batch-size", "16", "--epochs", "5", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "BCW_saved_framework_lr=0.01_normal_lv1-anchored-k=2-2-eps=0.35-0.48-t=3.0_half=14.pth"
)
Run-Step "D1-9 BCW L-v1 VFL mal" "bcw_lv1_vfl_mal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v1", "--lv1-mode", "anchored",
    "--lv-k-min", "2", "--lv-k-max", "2", "--lv-eps-min", "0.35", "--lv-eps-max", "0.48", "--lv-temp", "3.0", "--lv-alpha", "0.8",
    "--use-mal-optim", "True", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "--mal-gamma", "1.0", "--mal-max-ratio", "5.0",
    "-d", "BCW", "--path-dataset", "../../data/BreastCancerWisconsin/wisconsin.csv",
    "--k", "2", "--epochs", "30", "--lr", "1e-2", "-b", "16", "--half", "14",
    "--eval-freq", "5", "--if-cluster-outputsA", "False"
)
Run-Step "D1-10 BCW L-v1 AMC" "bcw_lv1_amc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "BCW",
    "--dataset-path", "../../data/BreastCancerWisconsin/wisconsin.csv",
    "--n-labeled", "20", "--party-num", "2", "--half", "14", "--k", "2",
    "--batch-size", "16", "--epochs", "5", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "BCW_saved_framework_lr=0.01_mal_lv1-anchored-k=2-2-eps=0.35-0.48-t=3.0_half=14.pth"
)

# --- BCW L-v2 (Final Unified) ---
Run-Step "D1-11 BCW L-v2 DLI" "bcw_lv2_dli.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v2",
    "--lv2-k-min", "3", "--lv2-k-max", "6", "--lv2-eta-min", "0.96", "--lv2-eta-max", "1.00",
    "--lv-temp", "3.0", "--lv-alpha", "0.8", "--lv2-beta", "0.6",
    "--lv2-grad-damp", "0.40", "--lv2-grad-noise", "0.25", "--lv2-active-anchor", "0.5",
    "--lv2-cond-priv", "True", "--lv2-priv-eb-drop", "0.2",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "BCW", "--path-dataset", "../../data/BreastCancerWisconsin/wisconsin.csv",
    "--k", "2", "--epochs", "1", "--lr", "1e-2", "-b", "16", "--half", "14",
    "--use-top-model", "False", "--if-cluster-outputsA", "False"
)
Run-Step "D1-12 BCW L-v2 VFL normal" "bcw_lv2_vfl_normal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v2",
    "--lv2-k-min", "3", "--lv2-k-max", "6", "--lv2-eta-min", "0.96", "--lv2-eta-max", "1.00",
    "--lv-temp", "3.0", "--lv-alpha", "0.8", "--lv2-beta", "0.6",
    "--lv2-grad-damp", "0.40", "--lv2-grad-noise", "0.25", "--lv2-active-anchor", "0.5",
    "--lv2-cond-priv", "True", "--lv2-priv-eb-drop", "0.2",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "BCW", "--path-dataset", "../../data/BreastCancerWisconsin/wisconsin.csv",
    "--k", "2", "--epochs", "30", "--lr", "1e-2", "-b", "16", "--half", "14",
    "--eval-freq", "5", "--if-cluster-outputsA", "False"
)
Run-Step "D1-13 BCW L-v2 PMC" "bcw_lv2_pmc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "BCW",
    "--dataset-path", "../../data/BreastCancerWisconsin/wisconsin.csv",
    "--n-labeled", "20", "--party-num", "2", "--half", "14", "--k", "2",
    "--batch-size", "16", "--epochs", "5", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "BCW_saved_framework_lr=0.01_normal_${lv2Tag2}_half=14.pth"
)
Run-Step "D1-14 BCW L-v2 VFL mal" "bcw_lv2_vfl_mal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v2",
    "--lv2-k-min", "3", "--lv2-k-max", "6", "--lv2-eta-min", "0.96", "--lv2-eta-max", "1.00",
    "--lv-temp", "3.0", "--lv-alpha", "0.8", "--lv2-beta", "0.6",
    "--lv2-grad-damp", "0.40", "--lv2-grad-noise", "0.25", "--lv2-active-anchor", "0.5",
    "--lv2-cond-priv", "True", "--lv2-priv-eb-drop", "0.2",
    "--use-mal-optim", "True", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "--mal-gamma", "1.0", "--mal-max-ratio", "5.0",
    "-d", "BCW", "--path-dataset", "../../data/BreastCancerWisconsin/wisconsin.csv",
    "--k", "2", "--epochs", "30", "--lr", "1e-2", "-b", "16", "--half", "14",
    "--eval-freq", "5", "--if-cluster-outputsA", "False"
)
Run-Step "D1-15 BCW L-v2 AMC" "bcw_lv2_amc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "BCW",
    "--dataset-path", "../../data/BreastCancerWisconsin/wisconsin.csv",
    "--n-labeled", "20", "--party-num", "2", "--half", "14", "--k", "2",
    "--batch-size", "16", "--epochs", "5", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "BCW_saved_framework_lr=0.01_mal_${lv2Tag2}_half=14.pth"
)

# ==============================================================================
# 2. Criteo (KDk + L-v1 + L-v2: DLI / PMC / AMC) — ~12 min total
# ==============================================================================
# --- Criteo KDk (KDk paper Table 4/5/7: k=2, eps=0.40) ---
Run-Step "D1-16 Criteo KDk DLI" "criteo_kdk_dli.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "kdk", "--kdk-k", "2", "--kdk-epsilon", "0.40",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "Criteo", "--path-dataset", "../../data/Criteo/criteo.csv",
    "--k", "2", "--epochs", "1", "--half", "4096", "--momentum", "0.5", "--lr", "5e-2",
    "--use-top-model", "False", "--if-cluster-outputsA", "False"
)
Run-Step "D1-17 Criteo KDk VFL normal" "criteo_kdk_vfl_normal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "kdk", "--kdk-k", "2", "--kdk-epsilon", "0.40",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "Criteo", "--path-dataset", "../../data/Criteo/criteo.csv",
    "--k", "2", "--epochs", "7", "--half", "4096", "--momentum", "0.5", "--lr", "5e-2",
    "--eval-freq", "1", "--if-cluster-outputsA", "False"
)
Run-Step "D1-18 Criteo KDk PMC" "criteo_kdk_pmc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "Criteo",
    "--dataset-path", "../../data/Criteo/criteo.csv",
    "--n-labeled", "100", "--party-num", "2", "--half", "4096", "--k", "2",
    "--epochs", "5", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "Criteo_saved_framework_lr=0.05_normal_kdk-k=2-eps=0.4_half=4096.pth"
)
Run-Step "D1-19 Criteo KDk VFL mal" "criteo_kdk_vfl_mal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "kdk", "--kdk-k", "2", "--kdk-epsilon", "0.40",
    "--use-mal-optim", "True", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "--mal-gamma", "1.0", "--mal-max-ratio", "5.0",
    "-d", "Criteo", "--path-dataset", "../../data/Criteo/criteo.csv",
    "--k", "2", "--epochs", "7", "--half", "4096", "--momentum", "0.5", "--lr", "5e-2",
    "--eval-freq", "1", "--if-cluster-outputsA", "False"
)
Run-Step "D1-20 Criteo KDk AMC" "criteo_kdk_amc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "Criteo",
    "--dataset-path", "../../data/Criteo/criteo.csv",
    "--n-labeled", "100", "--party-num", "2", "--half", "4096", "--k", "2",
    "--epochs", "5", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "Criteo_saved_framework_lr=0.05_mal_kdk-k=2-eps=0.4_half=4096.pth"
)

# --- Criteo L-v1 (k=2, eps=0.35..0.48) ---
Run-Step "D1-21 Criteo L-v1 DLI" "criteo_lv1_dli.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v1", "--lv1-mode", "anchored",
    "--lv-k-min", "2", "--lv-k-max", "2", "--lv-eps-min", "0.35", "--lv-eps-max", "0.48", "--lv-temp", "3.0", "--lv-alpha", "0.8",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "Criteo", "--path-dataset", "../../data/Criteo/criteo.csv",
    "--k", "2", "--epochs", "1", "--half", "4096", "--momentum", "0.5", "--lr", "5e-2",
    "--use-top-model", "False", "--if-cluster-outputsA", "False"
)
Run-Step "D1-22 Criteo L-v1 VFL normal" "criteo_lv1_vfl_normal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v1", "--lv1-mode", "anchored",
    "--lv-k-min", "2", "--lv-k-max", "2", "--lv-eps-min", "0.35", "--lv-eps-max", "0.48", "--lv-temp", "3.0", "--lv-alpha", "0.8",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "Criteo", "--path-dataset", "../../data/Criteo/criteo.csv",
    "--k", "2", "--epochs", "7", "--half", "4096", "--momentum", "0.5", "--lr", "5e-2",
    "--eval-freq", "1", "--if-cluster-outputsA", "False"
)
Run-Step "D1-23 Criteo L-v1 PMC" "criteo_lv1_pmc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "Criteo",
    "--dataset-path", "../../data/Criteo/criteo.csv",
    "--n-labeled", "100", "--party-num", "2", "--half", "4096", "--k", "2",
    "--epochs", "5", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "Criteo_saved_framework_lr=0.05_normal_lv1-anchored-k=2-2-eps=0.35-0.48-t=3.0_half=4096.pth"
)
Run-Step "D1-24 Criteo L-v1 VFL mal" "criteo_lv1_vfl_mal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v1", "--lv1-mode", "anchored",
    "--lv-k-min", "2", "--lv-k-max", "2", "--lv-eps-min", "0.35", "--lv-eps-max", "0.48", "--lv-temp", "3.0", "--lv-alpha", "0.8",
    "--use-mal-optim", "True", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "--mal-gamma", "1.0", "--mal-max-ratio", "5.0",
    "-d", "Criteo", "--path-dataset", "../../data/Criteo/criteo.csv",
    "--k", "2", "--epochs", "7", "--half", "4096", "--momentum", "0.5", "--lr", "5e-2",
    "--eval-freq", "1", "--if-cluster-outputsA", "False"
)
Run-Step "D1-25 Criteo L-v1 AMC" "criteo_lv1_amc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "Criteo",
    "--dataset-path", "../../data/Criteo/criteo.csv",
    "--n-labeled", "100", "--party-num", "2", "--half", "4096", "--k", "2",
    "--epochs", "5", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "Criteo_saved_framework_lr=0.05_mal_lv1-anchored-k=2-2-eps=0.35-0.48-t=3.0_half=4096.pth"
)

# --- Criteo L-v2 (Final Unified) ---
Run-Step "D1-26 Criteo L-v2 DLI" "criteo_lv2_dli.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v2",
    "--lv2-k-min", "3", "--lv2-k-max", "6", "--lv2-eta-min", "0.96", "--lv2-eta-max", "1.00",
    "--lv-temp", "3.0", "--lv-alpha", "0.8", "--lv2-beta", "0.6",
    "--lv2-grad-damp", "0.40", "--lv2-grad-noise", "0.25", "--lv2-active-anchor", "0.5",
    "--lv2-cond-priv", "True", "--lv2-priv-eb-drop", "0.2",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "Criteo", "--path-dataset", "../../data/Criteo/criteo.csv",
    "--k", "2", "--epochs", "1", "--half", "4096", "--momentum", "0.5", "--lr", "5e-2",
    "--use-top-model", "False", "--if-cluster-outputsA", "False"
)
Run-Step "D1-27 Criteo L-v2 VFL normal" "criteo_lv2_vfl_normal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v2",
    "--lv2-k-min", "3", "--lv2-k-max", "6", "--lv2-eta-min", "0.96", "--lv2-eta-max", "1.00",
    "--lv-temp", "3.0", "--lv-alpha", "0.8", "--lv2-beta", "0.6",
    "--lv2-grad-damp", "0.40", "--lv2-grad-noise", "0.25", "--lv2-active-anchor", "0.5",
    "--lv2-cond-priv", "True", "--lv2-priv-eb-drop", "0.2",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "Criteo", "--path-dataset", "../../data/Criteo/criteo.csv",
    "--k", "2", "--epochs", "7", "--half", "4096", "--momentum", "0.5", "--lr", "5e-2",
    "--eval-freq", "1", "--if-cluster-outputsA", "False"
)
Run-Step "D1-28 Criteo L-v2 PMC" "criteo_lv2_pmc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "Criteo",
    "--dataset-path", "../../data/Criteo/criteo.csv",
    "--n-labeled", "100", "--party-num", "2", "--half", "4096", "--k", "2",
    "--epochs", "5", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "Criteo_saved_framework_lr=0.05_normal_${lv2Tag2}_half=4096.pth"
)
Run-Step "D1-29 Criteo L-v2 VFL mal" "criteo_lv2_vfl_mal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v2",
    "--lv2-k-min", "3", "--lv2-k-max", "6", "--lv2-eta-min", "0.96", "--lv2-eta-max", "1.00",
    "--lv-temp", "3.0", "--lv-alpha", "0.8", "--lv2-beta", "0.6",
    "--lv2-grad-damp", "0.40", "--lv2-grad-noise", "0.25", "--lv2-active-anchor", "0.5",
    "--lv2-cond-priv", "True", "--lv2-priv-eb-drop", "0.2",
    "--use-mal-optim", "True", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "--mal-gamma", "1.0", "--mal-max-ratio", "5.0",
    "-d", "Criteo", "--path-dataset", "../../data/Criteo/criteo.csv",
    "--k", "2", "--epochs", "7", "--half", "4096", "--momentum", "0.5", "--lr", "5e-2",
    "--eval-freq", "1", "--if-cluster-outputsA", "False"
)
Run-Step "D1-30 Criteo L-v2 AMC" "criteo_lv2_amc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "Criteo",
    "--dataset-path", "../../data/Criteo/criteo.csv",
    "--n-labeled", "100", "--party-num", "2", "--half", "4096", "--k", "2",
    "--epochs", "5", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "Criteo_saved_framework_lr=0.05_mal_${lv2Tag2}_half=4096.pth"
)

# ==============================================================================
# 3. TinyImageNet (KDk + L-v1: trains & caches ResNet-50 Teacher once in D1-31)
# ==============================================================================
Run-Step "D1-31 TinyImageNet KDk DLI + Teacher" "tinyimagenet_kdk_dli.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "kdk", "--kdk-k", "3", "--kdk-epsilon", "0.50",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "TinyImageNet", "--path-dataset", "../../data/tiny-imagenet-200",
    "--k", "5", "--epochs", "1", "--half", "32", "-b", "128",
    "--use-top-model", "False", "--if-cluster-outputsA", "False"
)
Run-Step "D1-32 TinyImageNet KDk VFL normal" "tinyimagenet_kdk_vfl_normal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "kdk", "--kdk-k", "3", "--kdk-epsilon", "0.50",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "TinyImageNet", "--path-dataset", "../../data/tiny-imagenet-200",
    "--k", "5", "--epochs", "110", "--half", "32", "-b", "128",
    "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "D1-33 TinyImageNet KDk PMC" "tinyimagenet_kdk_pmc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "TinyImageNet",
    "--dataset-path", "../../data/tiny-imagenet-200",
    "--n-labeled", "800", "--party-num", "2", "--half", "32", "--k", "5",
    "--epochs", "25", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "TinyImageNet_saved_framework_lr=0.1_normal_kdk-k=3-eps=0.5_half=32.pth"
)
Run-Step "D1-34 TinyImageNet KDk VFL mal" "tinyimagenet_kdk_vfl_mal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "kdk", "--kdk-k", "3", "--kdk-epsilon", "0.60",
    "--use-mal-optim", "True", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "--mal-gamma", "1.0", "--mal-max-ratio", "5.0",
    "-d", "TinyImageNet", "--path-dataset", "../../data/tiny-imagenet-200",
    "--k", "5", "--epochs", "110", "--half", "32", "-b", "128",
    "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "D1-35 TinyImageNet KDk AMC" "tinyimagenet_kdk_amc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "TinyImageNet",
    "--dataset-path", "../../data/tiny-imagenet-200",
    "--n-labeled", "800", "--party-num", "2", "--half", "32", "--k", "5",
    "--epochs", "25", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "TinyImageNet_saved_framework_lr=0.1_mal_kdk-k=3-eps=0.6_half=32.pth"
)

# --- TinyImageNet L-v1 (k=3..5, eps=0.45..0.65) ---
Run-Step "D1-36 TinyImageNet L-v1 DLI" "tinyimagenet_lv1_dli.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v1", "--lv1-mode", "anchored",
    "--lv-k-min", "3", "--lv-k-max", "5", "--lv-eps-min", "0.45", "--lv-eps-max", "0.65", "--lv-temp", "3.0", "--lv-alpha", "0.8",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "TinyImageNet", "--path-dataset", "../../data/tiny-imagenet-200",
    "--k", "5", "--epochs", "1", "--half", "32", "-b", "128",
    "--use-top-model", "False", "--if-cluster-outputsA", "False"
)
Run-Step "D1-37 TinyImageNet L-v1 VFL normal" "tinyimagenet_lv1_vfl_normal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v1", "--lv1-mode", "anchored",
    "--lv-k-min", "3", "--lv-k-max", "5", "--lv-eps-min", "0.45", "--lv-eps-max", "0.65", "--lv-temp", "3.0", "--lv-alpha", "0.8",
    "--use-mal-optim", "False", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "-d", "TinyImageNet", "--path-dataset", "../../data/tiny-imagenet-200",
    "--k", "5", "--epochs", "110", "--half", "32", "-b", "128",
    "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "D1-38 TinyImageNet L-v1 PMC" "tinyimagenet_lv1_pmc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "TinyImageNet",
    "--dataset-path", "../../data/tiny-imagenet-200",
    "--n-labeled", "800", "--party-num", "2", "--half", "32", "--k", "5",
    "--epochs", "25", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "TinyImageNet_saved_framework_lr=0.1_normal_lv1-anchored-k=3-5-eps=0.45-0.65-t=3.0_half=32.pth"
)
Run-Step "D1-39 TinyImageNet L-v1 VFL mal" "tinyimagenet_lv1_vfl_mal.log" @(
    "vfl_framework.py", "--seed", "42", "--defense", "l-v1", "--lv1-mode", "anchored",
    "--lv-k-min", "3", "--lv-k-max", "5", "--lv-eps-min", "0.45", "--lv-eps-max", "0.65", "--lv-temp", "3.0", "--lv-alpha", "0.8",
    "--use-mal-optim", "True", "--use-mal-optim-all", "False", "--use-mal-optim-top", "False",
    "--mal-gamma", "1.0", "--mal-max-ratio", "5.0",
    "-d", "TinyImageNet", "--path-dataset", "../../data/tiny-imagenet-200",
    "--k", "5", "--epochs", "110", "--half", "32", "-b", "128",
    "--eval-freq", "10", "--if-cluster-outputsA", "False"
)
Run-Step "D1-40 TinyImageNet L-v1 AMC" "tinyimagenet_lv1_amc.log" @(
    "model_completion.py", "--manualSeed", "42", "--dataset-name", "TinyImageNet",
    "--dataset-path", "../../data/tiny-imagenet-200",
    "--n-labeled", "800", "--party-num", "2", "--half", "32", "--k", "5",
    "--epochs", "25", "--print-to-txt", "0",
    "--resume-dir", "./saved_experiment_results/saved_models/",
    "--resume-name", "TinyImageNet_saved_framework_lr=0.1_mal_lv1-anchored-k=3-5-eps=0.45-0.65-t=3.0_half=32.pth"
)

Write-Output "=== [OTHER DATASETS STREAM 1 ALL DONE] $(Get-Date -Format 'HH:mm:ss') ==="
