# Put Lemonade back on its own llama.cpp build. The registered entry user.Inkling-2-Mini-Draft stays but is not loaded.
# It points to files on disk; do not remove it with "lemonade delete", which could delete the GGUF files.
# Do not load that entry while Lemonade is on its own build: its saved args need the patched build.
#   powershell -ExecutionPolicy Bypass -File lemonade-disable.ps1
param([string]$Lemonade = "$env:LOCALAPPDATA\lemonade_server\bin\lemonade.exe")
$ErrorActionPreference = 'Stop'
& $Lemonade unload
& $Lemonade config set "llamacpp.vulkan_bin=latest"
Write-Host "Lemonade uses its own llama.cpp build again (vulkan_bin=latest)."
