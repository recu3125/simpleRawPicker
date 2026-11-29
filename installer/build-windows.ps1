param(
    [string] $Python = 'py',
    [string] $Inno = 'C:\Program Files (x86)\Inno Setup 6\ISCC.exe',
    [string] $OutputDirectory = (Join-Path $PSScriptRoot '..\dist\windows')
)

$ErrorActionPreference = 'Stop'
$project = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$output = (New-Item -ItemType Directory -Force -Path $OutputDirectory).FullName
$font = Join-Path $project 'Gantari-Regular.ttf'
$icon = Join-Path $PSScriptRoot 'SimpleRawPicker.ico'
$payload = Join-Path $output 'app\Simple Raw Picker'
$setup = Join-Path $output 'simple-raw-picker-setup.exe'
$entryPoint = Join-Path $project 'main.py'
$versionInfo = Join-Path $output 'app-version-info.txt'

# Use the bundled decoder from the build environment rather than user-level packages.
$previousPythonPath = $env:PYTHONPATH
$env:PYTHONPATH = ''
try {
    & $Python -c "from importlib.metadata import version; assert version('flashraw') == '0.5.3+quarter.1'"
    if ($LASTEXITCODE) { throw 'Install the bundled FlashRaw wheel from requirements.txt first.' }
    & $Python -c "from PySide6.QtCore import qVersion; assert qVersion() == '6.12.0'"
    if ($LASTEXITCODE) { throw 'Install PySide6 6.12.0 to match the bundled Qt source notice.' }

    $version = & $Python $entryPoint --version
    if ($LASTEXITCODE -or $version -notmatch '^\d+\.\d+\.\d+$') { throw 'Could not read the application version.' }
    $numericVersion = ($version.Split('.') + '0') -join ', '
    @"
VSVersionInfo(
    ffi=FixedFileInfo(filevers=($numericVersion), prodvers=($numericVersion),
        mask=0x3f, flags=0, OS=0x40004, fileType=1, subtype=0, date=(0, 0)),
    kids=[StringFileInfo([StringTable('040904b0', [
        StringStruct('CompanyName', 'recu3125'),
        StringStruct('FileDescription', 'Simple Raw Picker'),
        StringStruct('FileVersion', '$version'),
        StringStruct('OriginalFilename', 'Simple Raw Picker.exe'),
        StringStruct('ProductName', 'Simple Raw Picker'),
        StringStruct('ProductVersion', '$version'),
    ])]), VarFileInfo([VarStruct('Translation', [1033, 1200])])],
)
"@ | Set-Content -LiteralPath $versionInfo -Encoding ascii

    & $Python -m PyInstaller --noconfirm --onedir --windowed --debug noarchive --noupx `
        --name 'Simple Raw Picker' --icon $icon --add-data "$($font):." `
        --version-file $versionInfo `
        --copy-metadata flashraw --distpath "$output\app" --workpath "$output\work" `
        --specpath $output $entryPoint
    if ($LASTEXITCODE) { throw 'PyInstaller failed.' }

    & $Python (Join-Path $PSScriptRoot 'collect-notices.py') $payload $Inno
    if ($LASTEXITCODE) { throw 'Could not collect installer notices.' }

    & $Inno "/DPayloadDir=$payload" "/DAppVersion=$Version" "/O$output" (Join-Path $PSScriptRoot 'setup.iss')
    if ($LASTEXITCODE) { throw 'Inno Setup failed.' }

    Compress-Archive -LiteralPath $setup -DestinationPath "$output\simple-raw-picker-setup.zip" -Force
} finally {
    $env:PYTHONPATH = $previousPythonPath
}
