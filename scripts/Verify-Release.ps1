[CmdletBinding()]
param(
    [string]$Root
)

$ErrorActionPreference = 'Stop'
if (-not $Root) {
    $Root = Split-Path -Parent $PSScriptRoot
}
$rootPath = (Resolve-Path -LiteralPath $Root).Path
$manifestName = 'RELEASE_MANIFEST.json'
$manifestPath = Join-Path $rootPath $manifestName
$manifest = Get-Content -LiteralPath $manifestPath -Encoding UTF8 -Raw | ConvertFrom-Json
$entries = @($manifest.files.PSObject.Properties)
if ($manifest.package -ne 'BioAI-RF public source snapshot' -or $entries.Count -eq 0) {
    throw 'Invalid public release manifest.'
}

foreach ($entry in $entries) {
    $name = $entry.Name
    if ($name -match '(^|/)\.\.?(/|$)|[\\:]|^/' -or $name -eq $manifestName) {
        throw "Unsafe release path: $name"
    }
    $filePath = Join-Path $rootPath $name
    if ((Get-FileHash -LiteralPath $filePath -Algorithm SHA256).Hash -ne $entry.Value) {
        throw "SHA-256 mismatch: $name"
    }
}

$expected = @($entries.Name) + @($manifestName)
$actual = @(Get-ChildItem -LiteralPath $rootPath -Force -File -Recurse | ForEach-Object {
    $_.FullName.Substring($rootPath.Length + 1).Replace('\', '/')
})
if (Compare-Object -ReferenceObject $expected -DifferenceObject $actual) {
    throw 'The folder file set differs from the manifest.'
}
Write-Output "Verified $($entries.Count) file hashes for source revision $($manifest.source_revision)."
