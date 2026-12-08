# Windows PowerShell 5.1 (-STA): Jetson 의 '마이크' 단추가 노트북 받아쓰기(Win + H)를 깨우게 하는 다리 (2026-12-08).
#   Jetson agent_ui 의 마이크 단추(voice.remote=true) → ~/src/vla_agent/runs/voice_request.txt 에 "<시각> start" 한 줄
#   → 이 스크립트가 SSH `tail -F` 로 그 줄을 받아 입력칸에 초점을 두고 Win + H 를 누른다 → 받아쓴 글이 입력칸에 쌓인다
#   → 글이 SilenceMs 동안 바뀌지 않으면(말이 끝남) Win + H 로 닫고 SSH 로 Jetson 받은편지함(voice_inbox.txt)에 보낸다
#   → agent_ui 가 1초마다 받은편지함을 읽어 대화 칸에 넣는다 (voice.auto_send 면 바로 보냄).
# 음성 인식은 Windows 가 하므로 Jetson 에 마이크·STT 가 없어도 된다. 입력칸에서 손으로 치고 '보내기' 를 눌러도 된다(voice_send.ps1 과 같음).
# 사용법:  powershell -STA -ExecutionPolicy Bypass -File X:\src\vla_agent\voice_bridge.ps1   (또는 Start_VoiceBridge.cmd)
#   -Target jetson      ~/.ssh/config 의 별칭 (기본)
#   -SilenceMs 1800     글이 이만큼 안 바뀌면 끝난 것으로 보고 보낸다
#   -TimeoutS 15        받아쓰기를 켠 뒤 이만큼 글이 없으면 Win + H 를 한 번 더 누른다(패널이 닫혀 있었을 때), 그래도 없으면 포기
# 주의: Windows 받아쓰기는 설정 > 개인 정보 > 음성 에서 '온라인 음성 인식' 이 켜져 있어야 하고, 한국어 음성 팩이 있어야 한다.
#       이 창이 화면 앞에 떠서 초점을 가져가므로, 켜 둔 채 다른 일을 하면 Win + H 가 그 창에 들어갈 수 있다.
param(
    [string]$Target = $(if ($env:DOFBOT_VOICE_TARGET) { $env:DOFBOT_VOICE_TARGET } else { "jetson" }),
    [string]$Inbox = $(if ($env:DOFBOT_VOICE_INBOX) { $env:DOFBOT_VOICE_INBOX } else { "~/src/vla_agent/runs/voice_inbox.txt" }),
    [string]$Request = $(if ($env:DOFBOT_VOICE_REQUEST) { $env:DOFBOT_VOICE_REQUEST } else { "~/src/vla_agent/runs/voice_request.txt" }),
    [int]$SilenceMs = 1800,
    [int]$TimeoutS = 15
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()
Add-Type -Namespace DofbotWin -Name Key -MemberDefinition @'
[DllImport("user32.dll")] public static extern void keybd_event(byte vk, byte scan, uint flags, UIntPtr extra);
'@

function Press-WinH {
    # Win + H: 받아쓰기 패널 열기/닫기 (SendKeys 는 Windows 키를 못 보내므로 keybd_event)
    [DofbotWin.Key]::keybd_event(0x5B, 0, 0, [UIntPtr]::Zero)
    [DofbotWin.Key]::keybd_event(0x48, 0, 0, [UIntPtr]::Zero)
    Start-Sleep -Milliseconds 60
    [DofbotWin.Key]::keybd_event(0x48, 0, 2, [UIntPtr]::Zero)
    [DofbotWin.Key]::keybd_event(0x5B, 0, 2, [UIntPtr]::Zero)
}

function Send-Line([string]$text) {
    $b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($text.Trim()))
    $cmd = "mkdir -p `$(dirname $Inbox) && printf '%s\n' $b64 >> $Inbox"
    & ssh -T -o ConnectTimeout=6 -o ConnectionAttempts=1 -o AddressFamily=inet $Target $cmd
    return ($LASTEXITCODE -eq 0)
}

Write-Host "[1/2] SSH $Target 확인"
& ssh -T -o ConnectTimeout=6 -o ConnectionAttempts=1 -o AddressFamily=inet $Target hostname
if ($LASTEXITCODE -ne 0) { Write-Host "SSH 연결 실패. Wi-Fi(DOFBOT 접속점)와 ~/.ssh/config 의 Host $Target 을 확인하세요."; exit 1 }

# Jetson 의 요청 파일을 tail -F 로 계속 읽는 별도 runspace. 끊기면 3초 뒤 다시 붙는다. 받은 줄은 큐로 넘긴다.
$queue = [System.Collections.Concurrent.ConcurrentQueue[string]]::new()
$reader = [powershell]::Create()
[void]$reader.AddScript({
    param($q, $target, $req)
    while ($true) {
        try {
            $psi = New-Object System.Diagnostics.ProcessStartInfo
            $psi.FileName = 'ssh'
            $psi.Arguments = "-T -o ConnectTimeout=6 -o ConnectionAttempts=1 -o AddressFamily=inet -o ServerAliveInterval=5 -o ServerAliveCountMax=2 $target `"mkdir -p `$(dirname $req); touch $req; tail -n 0 -F $req`""
            $psi.UseShellExecute = $false
            $psi.RedirectStandardOutput = $true
            $psi.RedirectStandardError = $true
            $psi.CreateNoWindow = $true
            $p = [System.Diagnostics.Process]::Start($psi)
            $q.Enqueue('#connected')
            while (-not $p.HasExited) {
                $line = $p.StandardOutput.ReadLine()
                if ($null -eq $line) { break }
                $q.Enqueue($line)
            }
            $q.Enqueue('#disconnected')
        } catch {
            $q.Enqueue('#error ' + $_.Exception.Message)
        }
        Start-Sleep -Seconds 3
    }
}).AddArgument($queue).AddArgument($Target).AddArgument($Request)
$readerHandle = $reader.BeginInvoke()
Write-Host "[2/2] 준비됨. Jetson 화면의 '마이크' 를 누르면 이 창에서 받아쓰기가 켜집니다. 창을 닫으면 끝납니다."

$form = [System.Windows.Forms.Form]::new()
$form.Text = 'DOFBOT · 음성 다리 (Jetson 마이크 단추 → 받아쓰기)'
$form.Font = [System.Drawing.Font]::new('Malgun Gothic', 11)
$form.ClientSize = [System.Drawing.Size]::new(640, 170)
$form.StartPosition = 'CenterScreen'
$form.FormBorderStyle = 'FixedDialog'
$form.MaximizeBox = $false
$form.TopMost = $true

$how = [System.Windows.Forms.Label]::new()
$how.SetBounds(16, 12, 608, 24)
$how.Text = 'Jetson 의 [마이크] 를 누르면 여기에 받아쓰기가 켜집니다. 말이 끝나면 자동으로 보냅니다.'
$field = [System.Windows.Forms.TextBox]::new()
$field.SetBounds(16, 44, 608, 32)
$status = [System.Windows.Forms.Label]::new()
$status.SetBounds(16, 84, 608, 44)
$status.Text = "Jetson 요청 기다리는 중… ($Target)"
$send = [System.Windows.Forms.Button]::new()
$send.Text = '보내기'
$send.SetBounds(16, 130, 120, 32)
$listen = [System.Windows.Forms.Button]::new()
$listen.Text = '받아쓰기 (Win+H)'
$listen.SetBounds(150, 130, 170, 32)
$close = [System.Windows.Forms.Button]::new()
$close.Text = '닫기'
$close.SetBounds(504, 130, 120, 32)
$close.Add_Click({ $form.Close() })

$state = @{ listening = $false; t0 = [DateTime]::Now; last = ''; changed = [DateTime]::Now; retried = $false; link = '' }

function Set-Status([string]$t) { $status.Text = $t; Write-Host ((Get-Date -Format 'HH:mm:ss') + ' ' + $t) }

function Begin-Listen([string]$why) {
    $field.Clear()
    $form.Activate()
    $field.Focus()
    Start-Sleep -Milliseconds 150
    Press-WinH
    $state.listening = $true
    $state.t0 = [DateTime]::Now
    $state.changed = [DateTime]::Now
    $state.last = ''
    $state.retried = $false
    Set-Status ("듣는 중… 말하세요 (" + $why + ")")
}

function Finish-Listen([bool]$sendIt) {
    $state.listening = $false
    $text = $field.Text
    if ($sendIt -and -not [string]::IsNullOrWhiteSpace($text)) {
        Press-WinH                                   # 패널 닫기 (받아쓰기는 닫기 전까지 계속 듣는다)
        Set-Status '보내는 중…'
        $form.Refresh()
        if (Send-Line $text) {
            Set-Status ('보냄 | ' + $text.Trim())
            $field.Clear()
        } else {
            Set-Status 'SSH 로 보내지 못했습니다. 검은 창의 메시지를 확인하세요.'
        }
    } elseif (-not $sendIt) {
        Press-WinH
        Set-Status '글이 없어 보내지 않았습니다.'
    }
}

$send.Add_Click({
    $text = $field.Text
    if ([string]::IsNullOrWhiteSpace($text)) { Set-Status '문장이 비어 있습니다.'; return }
    $state.listening = $false
    Set-Status '보내는 중…'
    $form.Refresh()
    if (Send-Line $text) { Set-Status ('보냄 | ' + $text.Trim()); $field.Clear() } else { Set-Status 'SSH 로 보내지 못했습니다.' }
    $field.Focus()
})
$listen.Add_Click({ Begin-Listen '손으로 켬' })

$timer = [System.Windows.Forms.Timer]::new()
$timer.Interval = 200
$timer.Add_Tick({
    $line = $null
    while ($queue.TryDequeue([ref]$line)) {
        if ($line -eq '#connected') { $state.link = 'on'; if (-not $state.listening) { Set-Status "Jetson 과 연결됨. [마이크] 를 기다리는 중 ($Target)" } }
        elseif ($line -eq '#disconnected') { $state.link = 'off'; Set-Status 'Jetson 연결이 끊겼습니다. 3초 뒤 다시 붙습니다.' }
        elseif ($line.StartsWith('#error')) { Set-Status ('SSH 오류: ' + $line.Substring(7)) }
        elseif ($line -match '^\d+\s+start') { Begin-Listen 'Jetson 마이크 단추' }
        elseif ($line -match '^\d+\s+stop') { if ($state.listening) { Finish-Listen $true } }
    }
    if (-not $state.listening) { return }
    $now = [DateTime]::Now
    $t = $field.Text
    if ($t -ne $state.last) { $state.last = $t; $state.changed = $now; return }
    if (-not [string]::IsNullOrWhiteSpace($t)) {
        if (($now - $state.changed).TotalMilliseconds -ge $SilenceMs) { Finish-Listen $true }
        return
    }
    if (($now - $state.t0).TotalSeconds -ge $TimeoutS) {
        if (-not $state.retried) {                       # 패널이 이미 떠 있어서 Win + H 가 닫아 버렸을 수 있다 → 한 번 더
            $state.retried = $true
            $state.t0 = $now
            $field.Focus()
            Press-WinH
            Set-Status '들리지 않아 받아쓰기를 다시 엽니다… 말하세요'
        } else {
            $state.listening = $false
            Set-Status '들리지 않았습니다. Jetson 의 [마이크] 를 다시 누르세요.'
        }
    }
})
$form.Add_Shown({ $timer.Start() })
$form.Add_FormClosed({ $timer.Stop(); try { $reader.Stop() } catch { } })
$form.AcceptButton = $send
$form.Controls.AddRange(@($how, $field, $status, $send, $listen, $close))
$form.ActiveControl = $field
[void]$form.ShowDialog()
$form.Dispose()
try { $reader.Dispose() } catch { }
exit 0
