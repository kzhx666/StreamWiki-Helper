#define MyAppName "观赛百科助手"
#ifndef MyAppVersion
  #define MyAppVersion "1.0.0"
#endif
#ifndef OutputBaseName
  #define OutputBaseName "观赛百科助手_v1.0_安装版"
#endif
#define MyAppPublisher "观赛百科助手"
#define MyAppExeName "观赛百科助手.exe"

[Setup]
AppId={{8D6E4A21-7C9B-4B52-9E15-3A8C61B4D709}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} v{#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
; Per-user install: no UAC admin prompt needed, and app data\ folder stays 100% writable for auto-updates!
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\release
OutputBaseFilename={#OutputBaseName}
SetupIconFile=..\assets\app_icon.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
Compression=lzma2/normal
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Messages]
SetupWindowTitle=安装 - {#MyAppName} v{#MyAppVersion}
WelcomeLabel1=欢迎使用 {#MyAppName} 安装向导
WelcomeLabel2=本向导将在您的电脑上安装 {#MyAppName} v{#MyAppVersion}。%n%n支持 DOTA 2、英雄联盟（含大乱斗）、云顶之弈、金铲铲之战、黎明杀机、无畏契约、炉石传说（酒馆战棋）7款热门游戏实时观赛悬浮百科。%n%n点击“下一步”继续安装。
ClickNext=点击“下一步”继续，或点击“取消”退出安装程序。
ButtonNext=下一步(&N) >
ButtonBack=< 上一步(&B)
ButtonCancel=取消
ButtonInstall=立即安装(&I)
ButtonFinish=完成(&F)
SelectDirLabel3=安装程序将把 {#MyAppName} 安装到以下文件夹中：
SelectDirBrowseLabel=若需更改目录，请点击“浏览”。点击“下一步”继续。
ButtonBrowse=浏览(&R)...
SelectTasksLabel2=选择安装 {#MyAppName} 时需要执行的附加任务：
ReadyLabel1=安装程序已准备好在您的电脑上安装 {#MyAppName}。
ReadyLabel2a=点击“安装”继续，或点击“上一步”更改设置。
InstallingLabel=正在解压游戏百科图鉴与程序文件，请稍候...
FinishedHeadingLabel={#MyAppName} 安装完成
FinishedLabelNoIcons={#MyAppName} 已成功安装到您的电脑。
FinishedLabel={#MyAppName} 已成功安装到您的电脑。您可以通过桌面快捷方式随时启动。
ClickFinish=点击“完成”退出安装向导。
ExitSetupMessage=安装尚未完成。确定要退出安装程序吗？

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式(&D)"; GroupDescription: "附加选项:"

[Files]
Source: "..\build\release_stage\观赛百科助手\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\使用说明"; Filename: "{app}\使用说明.txt"
Name: "{group}\卸载 {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "立即启动 {#MyAppName}"; Flags: nowait postinstall skipifsilent
