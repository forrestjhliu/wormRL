Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RepoRoot

pixi run python scripts/analyze_rl_data_agent.py `
  --h5-paths data/Raw_Data/20260311/data_loader_saved.h5 data/Raw_Data/20260311/data_loader_saved_w6.h5 `
  --labels saved saved_w6 `
  --agent-out-dir outputs/runs_discrete_sac `
  --output-dir scripts/rl_analysis_outputs
