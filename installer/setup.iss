#ifndef AppVersion
#error Specify the app version with /DAppVersion
#endif
#ifndef AppId
#define AppId "simple raw picker"
#endif
#ifndef PayloadDir
#error Specify the PyInstaller application directory with /DPayloadDir
#endif

[Setup]
AppId={#AppId}
AppName=simple raw picker
AppVersion={#AppVersion}
VersionInfoVersion={#AppVersion}
VersionInfoProductVersion={#AppVersion}
DefaultDirName={localappdata}\{#AppId}
DefaultGroupName=(Default)
UninstallDisplayIcon={app}\Simple Raw Picker.exe
OutputBaseFilename=simple-raw-picker-setup
SetupIconFile=Setup.ico
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
UsePreviousAppDir=yes
WizardStyle=classic
ShowLanguageDialog=yes
Compression=lzma2/fast
SolidCompression=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional tasks:"

[Files]
Source: "{#PayloadDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "legacy-v1-files.txt"; Flags: dontcopy

[Icons]
Name: "{group}\simple raw picker"; Filename: "{app}\Simple Raw Picker.exe"
Name: "{autodesktop}\simple raw picker"; Filename: "{app}\Simple Raw Picker.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Simple Raw Picker.exe"; Description: "Launch after installation"; Flags: postinstall skipifsilent runasoriginaluser nowait

[Code]
const
  UninstallKey = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{#AppId}_is1';

var
  ReplacingLegacyPayload: Boolean;

function IsLegacyInstall(): Boolean;
var
  PreviousDirectory, PreviousVersion: String;
begin
  Result := RegQueryStringValue(HKCU, UninstallKey, 'DisplayVersion', PreviousVersion)
    and (PreviousVersion = '1.0.0')
    and RegQueryStringValue(HKCU, UninstallKey, 'InstallLocation', PreviousDirectory)
    and (CompareText(RemoveBackslashUnlessRoot(PreviousDirectory), ExpandConstant('{app}')) = 0);
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  AppDirectory, LegacyFile, Directory: String;
  Files: TArrayOfString;
  I: Integer;
begin
  if CurStep = ssInstall then
    ReplacingLegacyPayload := IsLegacyInstall();
  if (CurStep <> ssPostInstall) or not ReplacingLegacyPayload then
    Exit;

  { Remove only files shipped by v1.0 after the replacement payload is in place. }
  ExtractTemporaryFile('legacy-v1-files.txt');
  if not LoadStringsFromFile(ExpandConstant('{tmp}\legacy-v1-files.txt'), Files) then
    RaiseException('Could not read the v1.0 migration file list.');
  AppDirectory := ExpandConstant('{app}');
  for I := 0 to GetArrayLength(Files) - 1 do begin
    LegacyFile := AddBackslash(AppDirectory) + Files[I];
    if FileExists(LegacyFile) and not DeleteFile(LegacyFile) then begin
      Log('Could not remove old application file: ' + LegacyFile);
      RestartReplace(LegacyFile, '');
    end;
    Directory := ExtractFileDir(LegacyFile);
    while (CompareText(Directory, AppDirectory) <> 0) and RemoveDir(Directory) do
      Directory := ExtractFileDir(Directory);
  end;
end;
