# wifi自动重连 脚本

## win11

借助win11提供的定时任务能力，将下面网络自动重连脚本设置一个每1分钟，自动执行的任务

直接执行，使用：`.\wifi_monitor.ps1 -WifiName "Huawei-Guest" -Interval 10`

```powershell
# Network check and auto-connect script (single-run for Task Scheduler)
$wifiName = "Huawei-Guest"
$pingTarget = "8.8.8.8"
$logPath = "D:\shell\autowifi\NetworkMonitor.log"

try {
    if (Test-Connection -ComputerName $pingTarget -Count 2 -Quiet) {
        "$(Get-Date): Network OK." | Out-File -Append $logPath
        exit 0
    }

    "$(Get-Date): Network down. Connecting to $wifiName..." | Out-File -Append $logPath
    $result = netsh wlan connect name="$wifiName" 2>&1
    
    if ($LASTEXITCODE -eq 0) {
        "$(Get-Date): Connection initiated. $result" | Out-File -Append $logPath
    } else {
        "$(Get-Date): Connect failed: $result" | Out-File -Append $logPath
    }
} catch {
    "$(Get-Date): Error: $_" | Out-File -Append $logPath
}
```

