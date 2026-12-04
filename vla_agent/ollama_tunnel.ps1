# Windows PowerShell: Ollama(11434) 를 Jetson 의 127.0.0.1:11435 로 묶는 SSH 역터널을 유지한다.
# Jetson 주소는 mDNS 이름(ubuntu-desktop.local)으로 찾으므로 집 공유기·핫스팟 등 네트워크가 바뀌어도 그대로 쓴다.
# 끊기면 10초마다 다시 연결한다. 창을 닫으면 터널도 끊긴다. 사용법:
#   powershell -ExecutionPolicy Bypass -File X:\src\vla_agent\ollama_tunnel.ps1
#   (이름이 안 풀리는 망이면)  ... ollama_tunnel.ps1 -Hosts ubuntu-desktop.local,192.168.0.70,192.168.219.103
param(
    [string[]]$Hosts = @("ubuntu-desktop.local", "jetson"),   # 차례로 시도. "jetson" 은 ~/.ssh/config 의 별칭
    [string]$User = "ubuntu",
    [int]$RemotePort = 11435,
    [int]$LocalPort = 11434,
    [int]$RetrySec = 10
)
Write-Host "Ollama 터널: Jetson 127.0.0.1:$RemotePort -> 이 PC 127.0.0.1:$LocalPort   (Ctrl+C 로 끝)"
while ($true) {
    $connected = $false
    foreach ($h in $Hosts) {
        $target = if ($h -eq "jetson") { "jetson" } else { "$User@$h" }
        Write-Host ("[{0}] {1} 에 연결 시도" -f (Get-Date -Format "HH:mm:ss"), $target)
        # -o 옵션: 포워딩 실패 시 종료, 연결 시도 5초 제한, 30초마다 생존 확인(3번 실패면 끊긴 것으로 봄)
        ssh -NT -o ExitOnForwardFailure=yes -o ConnectTimeout=5 -o ServerAliveInterval=30 -o ServerAliveCountMax=3 `
            -R "127.0.0.1:${RemotePort}:127.0.0.1:${LocalPort}" $target
        if ($LASTEXITCODE -eq 0) { $connected = $true }
        # ssh 가 돌아왔다 = 끊겼거나 실패. 다음 후보로.
    }
    Write-Host ("[{0}] 연결 없음. {1}초 뒤 다시" -f (Get-Date -Format "HH:mm:ss"), $RetrySec)
    Start-Sleep -Seconds $RetrySec
}
