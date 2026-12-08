# Windows PowerShell 5.1 (-STA): Jetson 의 '마이크' 단추가 노트북 받아쓰기(Win + H)를 깨우게 하는 다리 (2026-12-08).
#   Jetson agent_ui 의 마이크 단추(voice.remote=true) → ~/src/vla_agent/runs/voice_request.txt 에 "<시각> start" 한 줄
#   → 이 스크립트가 SSH `tail -F` 로 그 줄을 받아 입력칸에 초점을 두고 Win + H 를 누른다 → 받아쓴 글이 입력칸에 쌓인다
#   → 글이 SilenceMs 동안 바뀌지 않으면(말이 끝남) Win + H 로 닫고 Jetson 받은편지함(voice_inbox.txt)에 보낸다
#   → agent_ui 가 1초마다 받은편지함을 읽어 대화 칸에 넣는다 (voice.auto_send 면 바로 보냄).
# 음성 인식은 Windows 가 하므로 Jetson 에 마이크·STT 가 없어도 된다. 입력칸에서 손으로 치고 '보내기' 를 눌러도 된다.
# SSH 는 두 줄을 상시로 연다(둘 다 별도 runspace, 끊기면 3초 뒤 다시 붙음): 요청 읽기(tail -F)와 보내기(원격 read 루프 + ok 응답).
# 창 스레드는 SSH 를 직접 부르지 않으므로 네트워크가 멈춰도 창은 움직이고 닫힌다 (처음 판은 보낼 때마다 ssh 를 새로 띄워 창이 멈췄다).
# 사용법:  powershell -STA -ExecutionPolicy Bypass -File X:\src\vla_agent\voice_bridge.ps1
#   (X: 의 .cmd 는 네트워크 경로라 더블클릭이 막히므로, 바탕화면 바로가기에 위 명령을 넣는다)
#   -Target jetson      ~/.ssh/config 의 별칭 (기본)
#   -SilenceMs 1800     글이 이만큼 안 바뀌면 끝난 것으로 보고 보낸다
#   -TimeoutS 15        받아쓰기를 켠 뒤 이만큼 글이 없으면 Win + H 를 한 번 더 누른다(패널이 닫혀 있었을 때), 그래도 없으면 포기
# 주의: Windows 받아쓰기는 설정 > 개인 정보 > 음성 에서 '온라인 음성 인식' 이 켜져 있어야 하고, 한국어 음성 팩이 있어야 한다.
#       이 창이 받아쓰기 초점을 가져가므로, 켜 둔 채 다른 창에서 일하는 동안 Jetson 의 마이크를 누르면 이 창이 앞으로 나온다.
param(
    [string]$Target = $(if ($env:DOFBOT_VOICE_TARGET) { $env:DOFBOT_VOICE_TARGET } else { "jetson" }),
    [string]$Inbox = $(if ($env:DOFBOT_VOICE_INBOX) { $env:DOFBOT_VOICE_INBOX } else { "~/src/vla_agent/runs/voice_inbox.txt" }),
    [string]$Request = $(if ($env:DOFBOT_VOICE_REQUEST) { $env:DOFBOT_VOICE_REQUEST } else { "~/src/vla_agent/runs/voice_request.txt" }),
    [int]$SilenceMs = 1800,
    [int]$TimeoutS = 15,
    [string]$Engine = 'auto'     # auto: Windows 음성 인식 API(WinRT, 패널 없이 직접 인식)가 되면 그것, 아니면 winh(Win+H 받아쓰기 패널). winrt / winh 로 못 박을 수 있다
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
trap {                                                        # 시작 중 오류(Add-Type 컴파일 등)로 창이 바로 닫히지 않게: 내용을 보여 주고 Enter 를 기다린다
    Write-Host ('오류: ' + $_.Exception.Message)
    Write-Host ($_.InvocationInfo.PositionMessage)
    Read-Host 'Enter 를 누르면 닫힙니다'
    exit 1
}

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()
Add-Type -Namespace DofbotWin -Name Key -MemberDefinition @'
[StructLayout(LayoutKind.Sequential)]
public struct INPUT { public uint type; public uint pad; public ushort wVk; public ushort wScan; public uint dwFlags; public uint time; public IntPtr dwExtraInfo; public long pad2; }
[DllImport("user32.dll", SetLastError = true)] public static extern uint SendInput(uint n, INPUT[] inputs, int size);
[DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
[DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
[DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr h, IntPtr pid);
[DllImport("user32.dll")] public static extern bool AttachThreadInput(uint a, uint b, bool attach);
[DllImport("kernel32.dll")] public static extern uint GetCurrentThreadId();
[DllImport("user32.dll")] public static extern void keybd_event(byte vk, byte scan, uint flags, UIntPtr extra);
public static uint Tap(ushort scan, bool ext, bool up) {
    INPUT[] a = new INPUT[1];
    a[0].type = 1; a[0].wScan = scan;
    a[0].dwFlags = (uint)(0x0008 | (ext ? 0x0001 : 0) | (up ? 0x0002 : 0));
    return SendInput(1, a, Marshal.SizeOf(typeof(INPUT)));
}
public static bool Foreground(IntPtr h) {
    IntPtr fg = GetForegroundWindow(); if (fg == h) return true;
    uint me = GetCurrentThreadId(); uint other = GetWindowThreadProcessId(fg, IntPtr.Zero);
    AttachThreadInput(me, other, true); bool ok = SetForegroundWindow(h); AttachThreadInput(me, other, false);
    return ok;
}
'@

function Press-WinH {
    # Win + H: 받아쓰기 패널 열기/닫기. 14:11 에 실제로 받아쓰기가 됐던 방식(keybd_event)을 기본으로 쓰고, 안 들리면 SendInput 스캔코드로 한 번 더 (2026-12-08)
    [DofbotWin.Key]::keybd_event(0x5B, 0, 0, [UIntPtr]::Zero)
    [DofbotWin.Key]::keybd_event(0x48, 0, 0, [UIntPtr]::Zero)
    Start-Sleep -Milliseconds 60
    [DofbotWin.Key]::keybd_event(0x48, 0, 2, [UIntPtr]::Zero)
    [DofbotWin.Key]::keybd_event(0x5B, 0, 2, [UIntPtr]::Zero)
}

function Press-WinH2 {
    [DofbotWin.Key]::Tap(0x5B, $true, $false)
    Start-Sleep -Milliseconds 40
    [DofbotWin.Key]::Tap(0x23, $false, $false)
    Start-Sleep -Milliseconds 60
    [DofbotWin.Key]::Tap(0x23, $false, $true)
    Start-Sleep -Milliseconds 40
    [DofbotWin.Key]::Tap(0x5B, $true, $true)
}

$sshOpts = "-T -o ConnectTimeout=6 -o ConnectionAttempts=1 -o AddressFamily=inet -o ServerAliveInterval=5 -o ServerAliveCountMax=2"

Write-Host "[1/2] SSH $Target 확인"
& ssh -T -o ConnectTimeout=6 -o ConnectionAttempts=1 -o AddressFamily=inet $Target hostname
if ($LASTEXITCODE -ne 0) { Write-Host "SSH 연결 실패. Wi-Fi(DOFBOT 접속점)와 ~/.ssh/config 의 Host $Target 을 확인하세요."; exit 1 }

# ---- 1) 요청 읽기: Jetson 의 요청 파일을 tail -F 로 계속 읽는 runspace. 받은 줄은 $inQ 로.
$inQ = [System.Collections.Concurrent.ConcurrentQueue[string]]::new()
$reader = [powershell]::Create()
[void]$reader.AddScript({
    param($q, $target, $req, $opts)
    while ($true) {
        try {
            $psi = New-Object System.Diagnostics.ProcessStartInfo
            $psi.FileName = 'ssh'
            $psi.Arguments = "$opts $target `"mkdir -p `$(dirname $req); touch $req; tail -n 0 -F $req`""
            $psi.UseShellExecute = $false; $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true; $psi.CreateNoWindow = $true
            $p = [System.Diagnostics.Process]::Start($psi)
            $q.Enqueue('#pid ' + $p.Id)
            $q.Enqueue('#connected')
            while (-not $p.HasExited) {
                $line = $p.StandardOutput.ReadLine()
                if ($null -eq $line) { break }
                $q.Enqueue($line)
            }
            $q.Enqueue('#disconnected')
        } catch { $q.Enqueue('#error ' + $_.Exception.Message) }
        Start-Sleep -Seconds 3
    }
}).AddArgument($inQ).AddArgument($Target).AddArgument($Request).AddArgument($sshOpts)
[void]$reader.BeginInvoke()

# ---- 2) 보내기: 별도 runspace 가 $outQ 의 글(base64)마다 ssh 를 한 번 띄워(printf >> 받은편지함) 10초 안에 끝나기를 기다린다. 결과는 $inQ 로 ('#sent' / '#sendfail').
#      (처음 판의 '원격 read 루프 상시 세션' 은 실물에서 원격 명령이 뜨지 않아(세션만 열림) 글이 전달되지 않았다 → 보낼 때마다 새 ssh, 2026-12-08)
$outQ = [System.Collections.Concurrent.ConcurrentQueue[string]]::new()
$sender = [powershell]::Create()
[void]$sender.AddScript({
    param($oq, $iq, $target, $inbox, $opts)
    while ($true) {
        $b64 = $null
        if (-not $oq.TryDequeue([ref]$b64)) { Start-Sleep -Milliseconds 100; continue }
        $ok = $false
        for ($try = 0; $try -lt 2 -and -not $ok; $try++) {
            try {
                $psi = New-Object System.Diagnostics.ProcessStartInfo
                $psi.FileName = 'ssh'
                $psi.Arguments = "$opts $target `"mkdir -p `$(dirname $inbox); printf '%s\n' $b64 >> $inbox && echo ok`""
                $psi.UseShellExecute = $false; $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true; $psi.CreateNoWindow = $true
                $p = [System.Diagnostics.Process]::Start($psi)
                $iq.Enqueue('#pid ' + $p.Id)
                if ($p.WaitForExit(10000)) {
                    $out = $p.StandardOutput.ReadToEnd()
                    if ($p.ExitCode -eq 0 -and $out.Trim() -eq 'ok') { $ok = $true } else { $iq.Enqueue('#error 보내기 ssh 종료코드 ' + $p.ExitCode + ' ' + $p.StandardError.ReadToEnd().Trim()) }
                } else {
                    try { $p.Kill() } catch { }
                    $iq.Enqueue('#error 보내기 ssh 10초 응답 없음')
                }
            } catch { $iq.Enqueue('#error 보내기 실패 ' + $_.Exception.Message) }
        }
        if ($ok) { $iq.Enqueue('#sent ' + $b64) } else { $iq.Enqueue('#sendfail ' + $b64) }
    }
}).AddArgument($outQ).AddArgument($inQ).AddArgument($Target).AddArgument($Inbox).AddArgument($sshOpts)
[void]$sender.BeginInvoke()

# ---- 3) Windows 음성 인식(WinRT SpeechRecognizer, ko-KR, 받아쓰기 주제): 별도 runspace. $jobs 에 'listen' 이 오면 한 문장을 듣고 $inQ 로 '#heard <base64>'.
#      Win+H 패널처럼 초점·창 앞뒤에 좌우되지 않는다. 설정 > 개인 정보 > 음성 의 '온라인 음성 인식' 과 마이크 접근(데스크톱 앱)이 켜져 있어야 한다.
#      초기화에 실패하면 '#engine winrt fail <이유>' 를 보내고, -Engine auto 면 Win+H 방식으로 넘어간다 (2026-12-08, 미시험).
$jobs = [System.Collections.Concurrent.ConcurrentQueue[string]]::new()
$listener = [powershell]::Create()
[void]$listener.AddScript({
    param($jobs, $iq)
    function AwaitOp($op, $type) {
        $m = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
        $t = $m.MakeGenericMethod($type).Invoke($null, @($op))
        [void]$t.Wait(-1)
        return $t.Result
    }
    $rec = $null
    try {
        $null = [Windows.Media.SpeechRecognition.SpeechRecognizer, Windows.Media.SpeechRecognition, ContentType=WindowsRuntime]
        $null = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]
        $lang = New-Object Windows.Globalization.Language -ArgumentList 'ko-KR'
        $rec = New-Object Windows.Media.SpeechRecognition.SpeechRecognizer -ArgumentList $lang
        $topic = New-Object Windows.Media.SpeechRecognition.SpeechRecognitionTopicConstraint -ArgumentList ([Windows.Media.SpeechRecognition.SpeechRecognitionScenario]::Dictation), 'dictation'
        $rec.Constraints.Add($topic)
        $r = AwaitOp $rec.CompileConstraintsAsync() ([Windows.Media.SpeechRecognition.SpeechRecognitionCompilationResult])
        if ("$($r.Status)" -ne 'Success') { throw ('제약 컴파일 ' + $r.Status) }
        $rec.Timeouts.InitialSilenceTimeout = [TimeSpan]::FromSeconds(8)
        $rec.Timeouts.EndSilenceTimeout = [TimeSpan]::FromSeconds(1.2)
        $iq.Enqueue('#engine winrt ok')
    } catch {
        $msg = $_.Exception.Message
        try {
            $langs = @([Windows.Media.SpeechRecognition.SpeechRecognizer]::SupportedTopicLanguages | ForEach-Object { $_.LanguageTag })
            $msg += ' | 설치된 음성 인식 언어: ' + $(if ($langs.Count) { $langs -join ', ' } else { '없음' })
            if (-not ($langs -match '^ko')) { $msg += ' → 한국어 음성 팩 필요: 설정 > 시간 및 언어 > 언어 및 지역 > 한국어 > 언어 옵션 > 음성 인식 설치' }
        } catch { }
        $iq.Enqueue('#engine winrt fail ' + $msg)
        $rec = $null
    }
    while ($true) {
        $job = $null
        if (-not $jobs.TryDequeue([ref]$job)) { Start-Sleep -Milliseconds 100; continue }
        if ($null -eq $rec) { $iq.Enqueue('#hearfail 인식기 없음'); continue }
        try {
            $res = AwaitOp $rec.RecognizeAsync() ([Windows.Media.SpeechRecognition.SpeechRecognitionResult])
            if ("$($res.Status)" -eq 'Success' -and $res.Text) { $iq.Enqueue('#heard ' + [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($res.Text))) }
            else { $iq.Enqueue('#hearfail ' + $res.Status) }
        } catch { $iq.Enqueue('#hearfail ' + $_.Exception.Message) }
    }
}).AddArgument($jobs).AddArgument($inQ)
[void]$listener.BeginInvoke()
Write-Host "[2/2] 준비됨. Jetson 화면의 '마이크' 를 누르면 이 창에서 받아쓰기가 켜집니다. 창을 닫으면 끝납니다."

function To-B64([string]$text) { return [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($text.Trim())) }
function From-B64([string]$b64) { try { return [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($b64)) } catch { return $b64 } }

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

$state = @{ listening = $false; t0 = [DateTime]::Now; last = ''; changed = [DateTime]::Now; retried = $false; pending = 0; pids = @(); engine = $(if ($Engine -eq 'auto') { 'winh' } else { $Engine }); auto = ($Engine -eq 'auto') }

function Set-Status([string]$t) { $status.Text = $t; Write-Host ((Get-Date -Format 'HH:mm:ss') + ' ' + $t) }

function Queue-Send([string]$text) {
    if ([string]::IsNullOrWhiteSpace($text)) { Set-Status '문장이 비어 있습니다.'; return }
    $outQ.Enqueue((To-B64 $text))
    $state.pending++
    Set-Status ('보내는 중… | ' + $text.Trim())
    $field.Clear()
}

function Begin-Listen([string]$why) {
    $field.Clear()
    if ($state.engine -eq 'winrt') {
        $jobs.Enqueue('listen')
        $state.listening = $true
        $state.t0 = [DateTime]::Now
        Set-Status ("듣는 중… 말하세요 (Windows 음성 인식, " + $why + ")")
        return
    }
    $form.TopMost = $true
    $form.Activate()
    $fgOk = ([DofbotWin.Key]::GetForegroundWindow() -eq $form.Handle)
    if (-not $fgOk) { $fgOk = [DofbotWin.Key]::Foreground($form.Handle) }   # 다른 창이 앞에 있을 때만 강제로 앞으로 (AttachThreadInput)
    $field.Focus()
    $field.Select($field.Text.Length, 0)
    for ($i = 0; $i -lt 10 -and -not $form.ContainsFocus; $i++) { Start-Sleep -Milliseconds 50; [System.Windows.Forms.Application]::DoEvents() }
    Write-Host ('초점: 창 앞 ' + $fgOk + ', 입력칸 초점 ' + $field.Focused)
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
    Press-WinH                                       # 패널 닫기 (받아쓰기는 닫기 전까지 계속 듣는다)
    if ($sendIt -and -not [string]::IsNullOrWhiteSpace($text)) { Queue-Send $text }
    else { Set-Status '글이 없어 보내지 않았습니다.' }
}

$send.Add_Click({ $state.listening = $false; Queue-Send $field.Text; $field.Focus() })
$listen.Add_Click({ Begin-Listen '손으로 켬' })

$timer = [System.Windows.Forms.Timer]::new()
$timer.Interval = 200
$timer.Add_Tick({
    $line = $null
    while ($inQ.TryDequeue([ref]$line)) {
        if ($line.StartsWith('#pid ')) { $state.pids += [int]$line.Substring(5) }
        elseif ($line -eq '#connected') { if (-not $state.listening -and $state.pending -eq 0) { Set-Status "Jetson 과 연결됨. [마이크] 를 기다리는 중 ($Target)" } }
        elseif ($line -eq '#disconnected') { Set-Status 'Jetson 연결이 끊겼습니다. 3초 뒤 다시 붙습니다.' }
        elseif ($line.StartsWith('#error ')) { Set-Status ('SSH 오류: ' + $line.Substring(7)) }
        elseif ($line -eq '#engine winrt ok') { if ($state.auto -or $state.engine -eq 'winrt') { $state.engine = 'winrt'; Set-Status 'Windows 음성 인식(WinRT) 준비됨. [마이크] 를 누르면 패널 없이 바로 듣습니다.' } }
        elseif ($line.StartsWith('#engine winrt fail')) { if ($state.engine -eq 'winrt') { $state.engine = 'winh' }; Set-Status ('Windows 음성 인식을 못 써 Win+H 방식으로: ' + $line.Substring(19)) }
        elseif ($line.StartsWith('#heard ')) { $t = From-B64 $line.Substring(7); $field.Text = $t; $state.listening = $false; Set-Status ('들림 | ' + $t); Queue-Send $t }
        elseif ($line.StartsWith('#hearfail ')) { $state.listening = $false; Set-Status ('듣지 못함: ' + $line.Substring(10) + ' - [마이크] 를 다시 누르세요') }
        elseif ($line.StartsWith('#sent ')) { $state.pending = [Math]::Max(0, $state.pending - 1); Set-Status ('보냄 ' + (Get-Date -Format 'HH:mm:ss') + ' | ' + (From-B64 $line.Substring(6))) }
        elseif ($line.StartsWith('#sendfail ')) { $state.pending = [Math]::Max(0, $state.pending - 1); $t = From-B64 $line.Substring(10); $field.Text = $t; Set-Status ('보내지 못했습니다 (SSH 응답 없음). 글을 되돌려 놓았습니다 - [보내기] 로 다시') }
        elseif ($line -match '^\d+\s+start') { Write-Host ('요청 수신: ' + $line); Begin-Listen 'Jetson 마이크 단추' }
        elseif ($line -match '^\d+\s+stop') { if ($state.listening -and $state.engine -ne 'winrt') { Finish-Listen $true } }
    }
    if (-not $state.listening -or $state.engine -eq 'winrt') { return }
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
            Press-WinH2
            Set-Status '들리지 않아 받아쓰기를 다른 방식(SendInput)으로 다시 엽니다… 말하세요'
        } else {
            $state.listening = $false
            Set-Status '들리지 않았습니다. Jetson 의 [마이크] 를 다시 누르세요.'
        }
    }
})
$form.Add_Shown({ $timer.Start() })
$form.Add_FormClosed({
    $timer.Stop()
    try { $reader.Stop() } catch { }
    try { $sender.Stop() } catch { }
    try { $listener.Stop() } catch { }
    foreach ($id in $state.pids) { try { Stop-Process -Id $id -Force -ErrorAction SilentlyContinue } catch { } }   # 상시 ssh 두 개 정리
})
$form.AcceptButton = $send
$form.Controls.AddRange(@($how, $field, $status, $send, $listen, $close))
$form.ActiveControl = $field
[void]$form.ShowDialog()
$form.Dispose()
try { $reader.Dispose() } catch { }
try { $sender.Dispose() } catch { }
exit 0
