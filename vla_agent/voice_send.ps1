# Windows PowerShell 5.1: 받아쓰기(Win + H)로 만든 글을 SSH 로 Jetson 의 받은편지함(~/src/vla_agent/runs/voice_inbox.txt)에 넣는다.
# Jetson 에서 agent_ui 가 1초마다 그 파일을 읽어 대화 칸에 넣는다 (agent_config.json voice.auto_send 가 true 면 바로 보냄).
# 음성 인식은 Windows 가 하므로 Jetson 에 STT 가 필요 없다. 팔은 agent_ui 의 확인 창을 거쳐야 움직인다.
# 사용법:  powershell -ExecutionPolicy Bypass -File X:\src\vla_agent\voice_send.ps1   (또는 Start_VoiceSend.cmd)
#   -Target jetson           ~/.ssh/config 의 별칭 (기본). 이름이 안 풀리면 -Target ubuntu@192.168.0.70
#   -Inbox  ~/src/vla_agent/runs/voice_inbox.txt   Jetson 쪽 파일 (기본)
param(
    [string]$Target = $(if ($env:DOFBOT_VOICE_TARGET) { $env:DOFBOT_VOICE_TARGET } else { "jetson" }),
    [string]$Inbox = $(if ($env:DOFBOT_VOICE_INBOX) { $env:DOFBOT_VOICE_INBOX } else { "~/src/vla_agent/runs/voice_inbox.txt" })
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

function Send-Line([string]$text) {
    $b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($text.Trim()))
    # base64 만 보내므로 따옴표·공백·한글 인코딩 문제가 없다. 파일이 없으면 만든다.
    $cmd = "mkdir -p `$(dirname $Inbox) && printf '%s\n' $b64 >> $Inbox"
    & ssh -T -o ConnectTimeout=6 -o ConnectionAttempts=1 -o AddressFamily=inet $Target $cmd
    return ($LASTEXITCODE -eq 0)
}

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()

Write-Host "[1/2] SSH $Target 확인"
& ssh -T -o ConnectTimeout=6 -o ConnectionAttempts=1 -o AddressFamily=inet $Target hostname
if ($LASTEXITCODE -ne 0) { Write-Host "SSH 연결 실패. Wi-Fi 와 ~/.ssh/config 의 Host $Target 을 확인하세요."; exit 1 }
Write-Host "[2/2] 준비됨. 입력칸에서 Win + H 로 말하고 '보내기' 를 누르세요. Jetson 의 agent_ui 가 떠 있어야 합니다."

$form = [System.Windows.Forms.Form]::new()
$form.Text = 'DOFBOT · 음성 명령 보내기'
$form.Font = [System.Drawing.Font]::new('Malgun Gothic', 11)
$form.ClientSize = [System.Drawing.Size]::new(600, 150)
$form.StartPosition = 'CenterScreen'
$form.FormBorderStyle = 'FixedDialog'
$form.MaximizeBox = $false
$form.TopMost = $true

$how = [System.Windows.Forms.Label]::new()
$how.SetBounds(16, 12, 568, 24)
$how.Text = '입력칸을 누르고 Win + H 로 한 문장을 말한 뒤 Enter 또는 [보내기]'
$field = [System.Windows.Forms.TextBox]::new()
$field.SetBounds(16, 44, 568, 32)
$status = [System.Windows.Forms.Label]::new()
$status.SetBounds(16, 84, 568, 22)
$status.Text = "보내는 곳: $Target $Inbox"
$send = [System.Windows.Forms.Button]::new()
$send.Text = '보내기'
$send.SetBounds(16, 110, 120, 32)
$close = [System.Windows.Forms.Button]::new()
$close.Text = '닫기'
$close.SetBounds(464, 110, 120, 32)
$close.Add_Click({ $form.Close() })
$send.Add_Click({
    $text = $field.Text
    if ([string]::IsNullOrWhiteSpace($text)) { $status.Text = '문장이 비어 있습니다. 다시 말해 주세요.'; return }
    $send.Enabled = $false
    $status.Text = '보내는 중…'
    $form.Refresh()
    $ok = Send-Line $text
    if ($ok) {
        $status.Text = ('보냄 ' + (Get-Date -Format 'HH:mm:ss') + ' | ' + $text)
        Write-Host ('보냄 | ' + $text)
        $field.Clear()
    } else {
        $status.Text = 'SSH 로 보내지 못했습니다. 검은 창의 메시지를 확인하세요.'
    }
    $send.Enabled = $true
    $field.Focus()
})
$form.AcceptButton = $send
$form.Controls.AddRange(@($how, $field, $status, $send, $close))
$form.ActiveControl = $field
[void]$form.ShowDialog()
$form.Dispose()
exit 0
