param(
    [Parameter(Mandatory)][string]$CsvPath,
    [Parameter(Mandatory)][string]$MetadataPath,
    [Parameter(Mandatory)][Microsoft.PowerShell.Commands.WebRequestSession]$WebSession
)
$ErrorActionPreference = 'Stop'
# Metadata uses the CsvIngestRequest fields except csv_text. Supply actual rights for each file.
$payload = Get-Content -LiteralPath $MetadataPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ((Get-Item -LiteralPath $CsvPath).Length -gt 1800000) { throw 'CSV exceeds 1.8 MB.' }
$csv = Get-Content -LiteralPath $CsvPath -Raw -Encoding UTF8
$payload | Add-Member -NotePropertyName csv_text -NotePropertyValue $csv
$json = $payload | ConvertTo-Json -Depth 5
Invoke-RestMethod -WebSession $WebSession -Method Post -Uri 'http://127.0.0.1:8000/api/v1/market-data/csv' -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($json))
