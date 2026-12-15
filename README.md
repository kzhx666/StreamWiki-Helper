<div align="center">

<img src="assets/cover_banner.png" alt="观赛百科助手" width="760" />

# 🎮 观赛百科助手（StreamWiki Helper）

**看直播 / 看赛事回放时，鼠标悬停 / 轻点即查技能、装备、羁绊、海克斯与卡牌中文百科！**

[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Android-0078D6?style=flat-square)](#一键下载安装)
[![Games](https://img.shields.io/badge/Games-7%20款热门电竞-34C759?style=flat-square)](#支持游戏一览)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-F5A623?style=flat-square)](LICENSE)

> ⭐ **如果这个工具帮你看懂了比赛和直播，请点击右上角 `Star` 支持一下！你的 Star 是持续跟进游戏新版本与接入新游戏的最大动力！**

</div>

---

## ✨ 核心亮点

- **⚡ 7 款热门游戏 1 秒自动识别切换**：打开斗鱼 / 虎牙 / B站 / 抖音直播间或比赛视频，无需手动切模式，自动识别正在观看的游戏并锁定 HUD 锚点。
- **🎯 毫秒级视觉定位 + 抗遮挡/抗冷却**：不依赖固定分辨率，自适应全屏、16:10 播放器黑边与窗口播放；支持冷却倒计时、技能充能、死亡灰屏、炫光特效与多皮肤识别。
- **🔄 7 款游戏版本监测 & 一键拉取翻译**：内置版本更新中心，游戏更新新赛季、新英雄、新装备或新技能后，自动拉取最新官方图鉴并离线缓存翻译为中文，永不过时。
- **📱 Windows PC + Android 手机双端支持**：
  - **Windows PC 端**：鼠标悬停直播画面技能/装备/羁绊/卡牌即刻弹出高清半透明中文悬浮窗。
  - **Android 手机端**：类 iOS 明亮简洁悬浮球 + 识别框点击弹窗，看手机直播横屏全屏同样丝滑查技能。
- **🔒 纯本地视觉识别**：仅分析屏幕直播画面，**不读取任何游戏内存、不注入进程、零账号风险**。

---

## 🎮 支持游戏一览

| 游戏 | 支持识别内容 |
|---|---|
| **DOTA 2** | 英雄技能（含动态偷取/吃兵/祈求技能）、天赋树、先天技能、A杖/魔晶、6格装备/3格背包/中立/回城、顶部10人头像 |
| **英雄联盟 (LoL / 大乱斗 / 职业赛事)** | 英雄被动与 QWER 技能、召唤师技能、装备栏、状态栏 Buff 图标、队友头像、**海克斯大乱斗海克斯强化**、**LPL/LCK/全球总决赛职业赛事观赛模式（底部10英雄+全员装备+左下焦点技能）** |
| **云顶之弈 (TFT)** | 左侧羁绊详情、装备合成与属性、海克斯强化符文 |
| **金铲铲之战** | 羁绊详情、装备合成与属性、海克斯强化符文（支持多赛季与返场赛季切换） |
| **黎明杀机 (DBD)** | 杀手力量与配件、逃生者物品与配件、右下角 4 个菱形技能（Perk）、逃生者角色详情（全中文翻译） |
| **无畏契约 (VALORANT)** | 特工 C/Q/E/X 技能、顶部 5v5 10 位特工头像（含死亡记忆）、右侧武器/近战枪械伤害详情 |
| **炉石传说（酒馆战棋 / 传统对战）** | 左侧 8 位英雄（含全皮肤与星际联动皮肤）、英雄技能、酒馆与己方随从、手牌识别 |

---

## 📥 一键下载安装

前往本仓库右侧 **[Releases 页面](../../releases/latest)** 直接下载成品安装包（已内置全部 7 款游戏离线高清中文图鉴，开箱即用）：

| 平台 / 版本 | 文件名 | 适用人群 |
|---|---|---|
| **Windows 安装版（推荐）** | `观赛百科助手_v1.0_安装版.exe` | 双击向导一键安装，免管理员弹窗，自动创建桌面快捷方式与卸载程序 |
| **Windows 绿色便携版** | `观赛百科助手_v1.0_绿色便携版.zip` | 解压到任意文件夹后双击 `观赛百科助手.exe` 即用，适合 U 盘携带 |
| **Android 手机版** | `观赛百科助手_v1.0_安卓版.apk` | 安装到安卓手机，授予悬浮窗与录屏权限即可边看直播边点查 |

### 使用步骤（30 秒上手）
1. 启动「观赛百科助手」，保持在后台运行。
2. 打开任意直播平台（斗鱼 / 虎牙 / B站 / 抖音 / Twitch 等）或赛事视频回放，建议全屏播放。
3. 助手自动识别当前游戏后，将鼠标悬停在画面里的技能、装备、羁绊、海克斯或卡牌上即可弹出详细中文百科（手机端直接点击识别框查看）。
4. 如需观看非全屏小窗直播，在主面板点击 **「手动框选播放区域 (`Ctrl+Shift+A`)」** 框住视频画面即可。

---

## 🛠️ 开发者源码运行与构建

### 环境要求
- Python `3.12+`（Windows 10/11 64-bit）
- Android 端构建：JDK 21 + Android SDK + Gradle 8.14+（Chaquopy）

### 1. 本地开发运行（Windows）
```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python main.py
```
> 首次从源码运行且本地无 `data/` 图鉴时，主面板会自动触发同步拉取官方中文数据与图标。

### 2. 打包 Windows 独立 EXE 与安装向导
```powershell
# 生成 dist\观赛百科助手.exe
.\.venv\Scripts\pyinstaller.exe --noconfirm "观赛百科助手.spec"

# 使用 Inno Setup 6 编译安装包（输出至 release\观赛百科助手_v1.0_安装版.exe）
ISCC.exe packaging\setup_installer.iss
```

### 3. 构建 Android APK
```powershell
cd android_app
gradle assembleRelease --no-daemon
```

---

## 📂 项目结构

```text
├── main.py                      # Windows PC 端入口
├── src/
│   ├── core/                    # 截屏、7游戏极速自动切换、版本监测更新、翻译引擎、控制中心
│   ├── games/                   # 7 款游戏模块化适配器（dota2 / lol / tft / dbd / valorant / hearthstone）
│   └── ui/                      # PySide6 控制面板、高清百科悬浮窗、识别框覆盖层
├── android_app/                 # Android Kotlin + Chaquopy + ML Kit OCR 客户端
├── packaging/                   # Inno Setup 安装向导脚本与使用说明
├── tests/                       # 端到端识别精度与性能回归测试
└── assets/                      # 应用图标与宣传封面
```

---

## 🤝 反馈与交流

- 遇到某款游戏更新后出现新图标漏识别、或希望新增支持的游戏（如 CS2、永劫无间、Apex、守望先锋等），欢迎直接提交 **[Issue](../../issues)** 并附上截图！
- 再次感谢你的 **Star ⭐** 与分享！
