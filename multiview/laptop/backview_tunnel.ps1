# Windows PowerShell: 노트북의 뒷면 측정 서버(laptop/server.py, 8765)를 Jetson 의 127.0.0.1:11436 으로 묶는 SSH 역터널을 유지한다.
# vla_agent/ollama_tunnel.ps1 과 같은 방식(Jetson 을 mDNS 이름으로 찾고, 끊기면 10초마다 다시 연결). 창을 닫으면 터널도 끊긴다. 사용법:
#   powershell -ExecutionPolicy Bypass -File X:\src\multiview\laptop\backview_tunnel.ps1
#   (이름이 안 풀리는 망이면)  ... backview_tunnel.ps1 -Hosts 192.168.219.102
param(
    [string[]]$Hosts = @("ubuntu-desktop.local", "jetson"),   # 차례로 시도. "jetson" 은 ~/.ssh/config 의 별칭
    [string]$User = "ubuntu",
    [int]$RemotePort = 11436,
    [int]$LocalPort = 8765,
    [int]$RetrySec = 10
)
Write-Host "뒷면 측정 터널: Jetson 127.0.0.1:$RemotePort -> 이 PC 127.0.0.1:$LocalPort   (Ctrl+C 로 끝)"
while ($true) {
    $connected = $false
    foreach ($h in $Hosts) {
        $target = if ($h -eq "jetson") { "jetson" } else { "$User@$h" }
        Write-Host ("[{0}] {1} 에 연결 시도" -f (Get-Date -Format "HH:mm:ss"), $target)
        # 앞서 끊긴 세션이 Jetson 쪽 포트를 아직 쥐고 있으면(sshd 가 끊김을 못 알아챈 경우) -R 바인드가 실패해 영영 못 붙는다.
        # 그 포트를 듣는 프로세스(끊긴 세션의 sshd, ubuntu 권한)만 정리한다. 다른 ssh 세션·VS Code 는 건드리지 않는다.
        ssh -o ConnectTimeout=5 -o AddressFamily=inet $target "fuser -k ${RemotePort}/tcp >/dev/null 2>&1; true"
        if ($LASTEXITCODE -ne 0) { Write-Host "  접속 실패"; continue }
        # -o 옵션: 포워딩 실패 시 종료, IPv4 만(mDNS 의 IPv6 주소로 헤매지 않게), 30초마다 생존 확인(3번 실패면 끊긴 것으로 봄)
        ssh -NT -o ExitOnForwardFailure=yes -o ConnectTimeout=5 -o AddressFamily=inet -o ServerAliveInterval=30 -o ServerAliveCountMax=3 `
            -R "127.0.0.1:${RemotePort}:127.0.0.1:${LocalPort}" $target
        if ($LASTEXITCODE -eq 0) { $connected = $true }
        # ssh 가 돌아왔다 = 끊겼거나 실패. 다음 후보로.
    }
    Write-Host ("[{0}] 연결 없음. {1}초 뒤 다시" -f (Get-Date -Format "HH:mm:ss"), $RetrySec)
    Start-Sleep -Seconds $RetrySec
}
