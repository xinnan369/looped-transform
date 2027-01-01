# Read-only host telemetry for the paired local GPU job. No hardware setting is modified.
param([Parameter(Mandatory=$true)][string]$Since)
$ErrorActionPreference='Stop'
$t=[DateTimeOffset]::Parse($Since).LocalDateTime
$now=Get-Date
function Events($filter) {
  try { @(Get-WinEvent -FilterHashtable $filter -ErrorAction Stop) }
  catch { if ($_.FullyQualifiedErrorId -notlike 'NoMatchingEventsFound*') { throw } }
}
$w=@(Events @{LogName='System';ProviderName='Microsoft-Windows-WHEA-Logger';StartTime=$t})
$peg=@($w | Where-Object { $_.Id -eq 17 -and $_.ToXml() -match '(?i)(DEV_460D|0x460D)' })
$serious=@($w | Where-Object { $_.Level -in @(1,2) })
$display=@(Events @{LogName='System';Id=4101;ProviderName='Display';StartTime=$t})
$nv=@(Events @{LogName='System';Id=@(13,14,153);ProviderName='nvlddmkm';StartTime=$t} | Where-Object { $_.Level -in @(1,2,3) })
[PSCustomObject]@{at=$now.ToString('o');since=$t.ToString('o');port17=$peg.Count;port17_in_60s=@($peg|Where-Object TimeCreated -gt $now.AddSeconds(-60)).Count;serious=$serious.Count;display_reset=$display.Count;gpu_driver=$nv.Count;other_corrected=@($w|Where-Object Id -eq 17).Count-$peg.Count} | ConvertTo-Json -Compress
