param([string]$CacheDir = "$HOME\Downloads", [switch]$CheckOnly, [string]$Destination, [int]$Port = 22)
$ErrorActionPreference = 'Stop'
$files = @(
    (Join-Path $PSScriptRoot 'tame-fusion-1.0.0.zip')
    (Join-Path $PSScriptRoot 'fusion-inputs-private-v1.zip')
    (Join-Path $CacheDir 'm5_layers_L0_L12.npz')
    (Join-Path $CacheDir 'm7_layers_L0_L12.npz')
)
$hashes = @('CODEHASH','INPUTHASH','4b549d4a3269dcf11b566612d355ca036e1b7ae43a79aefea446fbc47062cb2b','658f6dda88a6e9693a2809713934d9977b60b4ef0e979a9f2b5288d872e01f69')
for ($i=0; $i -lt 4; $i++) {
    $p=$files[$i]
    if (!(Test-Path -LiteralPath $p -PathType Leaf)) {throw "Missing $p. Get NPZ files from MyDrive/TAME_SSL/resume-layers-v100/features/formal/."}
    if ((Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash -ne $hashes[$i]) {throw "SHA256 mismatch: $p"}
    Write-Output "Verified $p"
}
if ($CheckOnly) {return}
if (!$Destination) {throw 'Specify -Destination user@host:/absolute/project/path/'}
& scp.exe -P $Port @files $Destination
if ($LASTEXITCODE -ne 0) {throw 'Transfer failed'}
Write-Output 'Uploaded. Log in manually.'
