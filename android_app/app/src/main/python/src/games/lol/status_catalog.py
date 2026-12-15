"""Official League of Legends Buff & Debuff Status Icon Catalog & Stack-Immune Descriptors.

Covers ALL Summoner's Rift + ARAM (极地大乱斗 / 海克斯大乱斗) status bar icons above the ability bar:
  1. Jungle & Epic Objectives (Red/Blue Buff, Baron, Elder Dragon, 6 Elemental Drakes & Souls,
     Voidgrubs Touch/Hunger, Rift Herald, Atakhan Roses & Rewards, Jungle Pets, Homeguard)
  2. ARAM / Howling Abyss & ARAM: Mayhem Statuses (Howling Abyss Aura, Poro King, Revive)
  3. Universal Combat Debuffs & Crowd Control (Grievous Wounds, Burn, Stun, Taunt, Blind,
     Drowsy, Fear, Slow, Root, Stealth, Invulnerability, Tower Shield, Jungle Gold Penalty)
  4. Combined in LoLDataStore with all 63 Runes (color + grayscale CD), all 294 Items (passives/CD),
     all 11 Summoner Spells, and the active champion's own Passive/Q/W/E/R!
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

CDRAGON_GAME_BASE = "https://raw.communitydragon.org/latest/game"

# (status_id, zh_name, category_zh, description_zh, cdragon_rel_paths_priority_list)
LOL_STATUS_CATALOG: list[tuple[str, str, str, str, list[str]]] = [
    # --- 1. 红蓝 Buff 与野区 ---
    (
        "buffcampred",
        "绯红印记树怪的祝福（红Buff）",
        "野怪增益",
        "普通攻击会减速目标（近战 10%–20% / 远程 5%–10%），并在 3 秒内造成持续真实伤害；脱战时每秒回复 1%–5% 最大生命值。",
        ["data/spells/icons2d/buffcampred.png", "assets/characters/sru_red/hud/brambleback_square.png"],
    ),
    (
        "buffcampblue",
        "苍蓝雕纹魔像的祝福（蓝Buff）",
        "野怪增益",
        "提供 10 技能急速，并大幅提升法力值或能量值回复速度（每秒回复 5 + 1% 最大法力值 / 5 能量值）。",
        ["data/spells/icons2d/buffcampblue.png", "assets/characters/sru_blue/hud/bluesentinel_square.png"],
    ),
    (
        "touchofthevoid",
        "虚空之触（虚空巢虫）",
        "史诗野怪增益",
        "每层使你对防御塔和建筑物的攻击附加持续 4 秒的真实伤害（每层每 0.5 秒造成额外真实伤害，远程效能减半）。层数越多拆塔越快。",
        ["assets/shared/spells/icons2d/touchofthevoid.png"],
    ),
    (
        "hungerofthevoid",
        "虚空之饥（虚空螨虫）",
        "史诗野怪增益",
        "拥有 3 层及以上虚空之触时触发：攻击防御塔会周期性召唤 1–2 只虚空螨虫协助攻塔，大幅加快推进速度。",
        ["assets/shared/spells/icons2d/hungerofthevoid.png"],
    ),
    (
        "exaltedwithbaron",
        "男爵之手（纳什男爵Buff）",
        "史诗野怪增益",
        "获得高额攻击力与法术强度加成，强化回城（仅需 4 秒），并大幅强化周围己方小兵的射程、抗性与推塔伤害。",
        ["assets/shared/spells/icons2d/exaltedwithbaron.png", "data/spells/icons2d/exaltedwithbaronnashor.png"],
    ),
    (
        "exaltedwithbaronnashor",
        "男爵之手（纳什男爵Buff）",
        "史诗野怪增益",
        "获得高额攻击力与法术强度加成，强化回城（仅需 4 秒），并大幅强化周围己方小兵的射程、抗性与推塔伤害。",
        ["data/spells/icons2d/exaltedwithbaronnashor.png", "assets/characters/sru_baron/hud/baron_square.png"],
    ),
    (
        "baron_debuff1",
        "男爵腐化（纳什男爵减益）",
        "野怪减益",
        "受到纳什男爵攻击影响：护甲与魔法抗性持续降低（可叠加），且对纳什男爵造成的伤害降低。",
        ["assets/shared/spells/icons2d/baron_debuff1.png"],
    ),
    (
        "baron_debuff2",
        "男爵凝视（纳什男爵减益）",
        "野怪减益",
        "被纳什男爵锁定为主要攻击目标，对男爵造成的伤害降低 50%，并承受更高腐蚀伤害。",
        ["assets/shared/spells/icons2d/baron_debuff2.png"],
    ),
    (
        "riftheraldbuff",
        "峡谷先锋之眼",
        "史诗野怪增益",
        "获得强化回城（4 秒），并可在饰品栏召唤峡谷先锋冲撞敌方防御塔造成巨额真实伤害；驾驭先锋可控制冲锋方向。",
        ["data/shared/spells/icons2d/riftheraldbuff.png", "assets/spells/icons2d/riftheraldbuff.png"],
    ),
    (
        "sru_riftherald_controlbattlesled",
        "驾驭峡谷先锋",
        "史诗野怪增益",
        "正在驾驶峡谷先锋进行冲锋：可操控冲撞方向，撞击防御塔会造成巨额伤害，撞击敌方英雄会造成伤害并击飞。",
        ["assets/shared/spells/icons2d/sru_riftherald_controlbattlesled.png"],
    ),
    (
        "sru_riftherald_gaze",
        "峡谷先锋凝视",
        "野怪减益",
        "被峡谷先锋攻击标记，短时间内承受的峡谷先锋伤害提升。",
        ["assets/shared/spells/icons2d/sru_riftherald_gaze.png"],
    ),
    # --- 2. 远古巨龙 & 六大元素亚龙 / 龙魂 ---
    (
        "dragonbuff_final",
        "巨龙之威（远古巨龙Buff）",
        "史诗野怪增益",
        "攻击或技能对敌方造成持续真实灼烧伤害；当敌方英雄生命值低于 20% 时，会直接召唤远古巨龙吐息将其斩杀！",
        ["assets/spells/icons2d/dragonbuff_final.png", "assets/characters/sru_dragon_elder/hud/dragon_square_elder.png"],
    ),
    (
        "dragonbuff_stack",
        "巨龙猎手（元素亚龙层数）",
        "史诗野怪增益",
        "记录本队击杀的元素亚龙累计增益层数，击杀 4 条元素亚龙后即可获得永久强力龙魂。",
        ["assets/spells/icons2d/dragonbuff_stack.png"],
    ),
    (
        "dragonsouliconinfernal",
        "炼狱亚龙 / 炼狱龙魂（火龙）",
        "元素龙增益",
        "每层火龙提供 3% 攻击力与法术强度加成；炼狱龙魂使你的攻击或技能每 3 秒在目标周围触发一次火焰爆炸伤害。",
        ["data/shared/spells/icons2d/dragonsouliconinfernal.png", "data/shared/spells/icons2d/dragon_square_fire.png"],
    ),
    (
        "dragonsouliconocean",
        "海洋亚龙 / 海洋龙魂（水龙）",
        "元素龙增益",
        "每层水龙每 5 秒回复 2% 已损失生命值；海洋龙魂使你对敌人造成伤害后，在 4 秒内持续回复生命值与法力值。",
        ["data/shared/spells/icons2d/dragonsouliconocean.png", "assets/characters/sru_dragon_water/hud/dragon_square_water.png"],
    ),
    (
        "dragonsouliconmountain",
        "山脉亚龙 / 山脉龙魂（土龙）",
        "元素龙增益",
        "每层土龙提供 5% 额外护甲与魔法抗性；山脉龙魂在你 5 秒未受到伤害后提供一个可吸收大量伤害的永久护盾。",
        ["data/shared/spells/icons2d/dragonsouliconmountain.png", "assets/characters/sru_dragon_earth/hud/dragon_square_earth.png"],
    ),
    (
        "dragonsouliconcloud",
        "云端亚龙 / 云端龙魂（风龙）",
        "元素龙增益",
        "每层风龙提供 5% 减速抗性与脱战移动速度；云端龙魂提供 20% 永久移动速度，且施放终极技能后额外获得 60% 移速爆发（6 秒）。",
        ["data/shared/spells/icons2d/dragonsouliconcloud.png", "assets/characters/sru_dragon_air/hud/dragon_air_square.png"],
    ),
    (
        "cloud_zone_buff",
        "风龙气流加速",
        "地图增益",
        "身处云端亚龙制造的疾风气流区域内，获得额外移动速度加成。",
        ["data/shared/spells/icons2d/cloud_zone_buff.png"],
    ),
    (
        "dragonsouliconhextech",
        "海克斯科技亚龙 / 海克斯龙魂",
        "元素龙增益",
        "每层海克斯龙提供 5 技能急速与 5% 攻击速度；海克斯龙魂使攻击或技能每 8 秒释放连锁闪电，造成真实伤害并减速目标。",
        ["data/shared/spells/icons2d/dragonsouliconhextech.png", "assets/characters/sru_dragon_hextech/hud/icons2d/dragon_square_hextech.png"],
    ),
    (
        "dragonsouliconchemtech",
        "炼金科技亚龙 / 炼金龙魂",
        "元素龙增益",
        "每层炼金龙提供 6% 韧性与治疗护盾强度；炼金龙魂在你生命值低于 50% 时提供 13% 伤害减免与 13% 伤害提升。",
        ["data/shared/spells/icons2d/dragonsouliconchemtech.png", "assets/characters/sru_dragon_chemtech/hud/icons2d/dragon_square_chemtech.png"],
    ),
    (
        "dragonbuff_chemtech_camo",
        "炼金迷雾伪装",
        "地图增益",
        "身处炼金科技亚龙制造的迷雾区域内，进入伪装隐身状态。",
        ["data/shared/spells/icons2d/dragonbuff_chemtech_camo.png"],
    ),
    # --- 3. 厄塔汗 & 赛季新地图机制 ---
    (
        "srt_2025_atakhan_rosebuff",
        "血色花瓣（厄塔汗增益）",
        "地图增益",
        "拾取血玫瑰或击杀厄塔汗获得：每层永久提供适应之力（攻击力/法术强度）并获得额外经验值。",
        ["assets/shared/spells/icons2d/srt_2025_atakhan_rosebuff.png"],
    ),
    (
        "srt_2025_atakhan_bloodyreward_persistent",
        "渴血厄塔汗的祝福",
        "史诗野怪增益",
        "全队永久强化所有史诗野怪增益效果（元素亚龙等属性提升 25%），并立即获得大量血色花瓣层数。",
        ["assets/shared/spells/icons2d/srt_2025_atakhan_bloodyreward_persistent.png"],
    ),
    (
        "srt_2025_atakhan_peacefulreward_persistent",
        "灭世虚幻（贪婪厄塔汗复活）",
        "史诗野怪增益",
        "受到致命伤害时不会阵亡，而是免疫死亡并在 2 秒后安全传送回泉水，避免被敌方击杀拿取赏金。",
        ["assets/shared/spells/icons2d/srt_2025_atakhan_peacefulreward_persistent.png", "assets/shared/spells/icons2d/srt_2025_atakhan_peacefulreward.png"],
    ),
    (
        "srt_2025_atakhan_thornboundreward",
        "厄塔汗荆棘祝福 / 印记",
        "史诗野怪增益",
        "厄塔汗赋予的特殊战斗印记，影响目标的吸血、减伤与花瓣层数效果。",
        ["assets/shared/spells/icons2d/srt_2025_atakhan_thornboundreward.png"],
    ),
    (
        "srt_2025_atakhan_shred",
        "厄塔汗护甲撕裂",
        "野怪减益",
        "受到厄塔汗攻击影响，护甲与魔法抗性暂时降低。",
        ["assets/shared/spells/icons2d/srt_2025_atakhan_shred.png"],
    ),
    (
        "srt_faelight_wardbuff",
        "精灵灯火视野增益",
        "地图增益",
        "强化守卫视野范围与侦测效果的地图状态增益。",
        ["assets/shared/spells/icons2d/srt_faelight_wardbuff.png"],
    ),
    # --- 4. 打野伙伴 & 通用地图增益 ---
    (
        "1101_buff",
        "焰爪猫祝福（红惩打野宠）",
        "打野伙伴增益",
        "满层时，对敌方英雄的下次攻击或技能会造成额外百分比最大生命值燃烧伤害，并减速目标 30%（2 秒）。",
        ["data/spells/icons2d/1101_buff.png"],
    ),
    (
        "1102_buff",
        "风行狐祝福（蓝惩打野宠）",
        "打野伙伴增益",
        "进入草丛时获得 30% 爆发移动速度（离开草丛后持续衰减 2 秒），击杀大型野怪后移速加成更高。",
        ["data/spells/icons2d/1102_buff.png"],
    ),
    (
        "1103_buff",
        "踏苔蜥祝福（绿惩打野宠）",
        "打野伙伴增益",
        "脱战或击杀野怪后获得一个永久生命护盾；护盾存在期间及破裂后短时间内提供额外韧性与减速抗性。",
        ["data/spells/icons2d/1103_buff.png"],
    ),
    (
        "1103_buffcd",
        "踏苔蜥护盾冷却中",
        "打野伙伴状态",
        "踏苔蜥的护盾正在重新充能中，充能完毕后将再次提供护盾与韧性加成。",
        ["data/spells/icons2d/1103_buffcd.png"],
    ),
    (
        "buff_homefieldadvantage",
        "家园卫士（泉水加速）",
        "地图增益",
        "离开己方泉水时获得巨额移动速度爆发加成，帮助你快速返回线上或支援战场（进入战斗时提前结束）。",
        ["data/spells/icons2d/buff_homefieldadvantage.png"],
    ),
    (
        "homeguard_lockout",
        "家园卫士冷却 / 战斗锁定",
        "地图状态",
        "处于战斗状态中，家园卫士泉水加速暂时无法触发。",
        ["data/spells/icons2d/homeguard_lockout.png"],
    ),
    (
        "itemjunglegoldpenalty",
        "野怪猎人（兵线经济限制）",
        "野区状态",
        "装备打野道具期间，若击杀小兵获得的金币占比过高，小兵金币收益会暂时大幅减少以防蹭线。",
        ["data/spells/icons2d/itemjunglegoldpenalty.png"],
    ),
    (
        "035_tower_shield",
        "防御塔护盾 / 塔下保护",
        "地图增益",
        "处于防御塔保护或塔盾效果下，提供额外护盾或伤害减免。",
        ["data/spells/icons2d/035_tower_shield.png"],
    ),
    # --- 5. 极地大乱斗 (ARAM) & 海克斯大乱斗专属状态 ---
    (
        "murderbridgeaura",
        "嚎哭深渊光环（大乱斗专属）",
        "大乱斗光环",
        "极地大乱斗专属常驻光环：提供额外法力回复、技能急速、远程技能减伤、召唤师技能急速，以及该英雄专属的增伤/承伤平衡调整。",
        ["assets/spells/icons2d/murderbridgeaura.png", "data/spells/icons2d/murderbridgeaura.png"],
    ),
    (
        "kiwi_poroking",
        "魄罗之王的祝福",
        "海克斯大乱斗",
        "海克斯大乱斗 / 魄罗王模式专属增益状态。",
        ["assets/spells/icons2d/kiwi_poroking.png"],
    ),
    (
        "kiwi_revive",
        "海克斯大乱斗·复活状态",
        "海克斯大乱斗",
        "海克斯大乱斗复活机制激活或冷却计时状态。",
        ["assets/spells/icons2d/kiwi_revive.png", "assets/spells/icons2d/arcade_revive.png"],
    ),
    (
        "kiwi_augment_shrinkengine_counterbuff",
        "海克斯强化·层数计数",
        "海克斯大乱斗",
        "记录当前海克斯大乱斗强化符文的叠加层数与增益进度。",
        ["assets/spells/icons2d/kiwi_augment_shrinkengine_counterbuff.png"],
    ),
    (
        "crepe_zaun_raidboss",
        "突袭首领（海克斯强化状态）",
        "海克斯大乱斗",
        "强化符文【突袭首领】增益状态：体型增大并获得高额生命值、攻击力与法术强度加成。",
        ["assets/spells/icons2d/crepe_zaun_raidboss.png"],
    ),
    # --- 6. 通用战斗减益与控制状态（右侧红框 Debuff 栏） ---
    (
        "gw_debuff",
        "重伤（治疗效果降低 40%）",
        "战斗减益",
        "受到重伤效果影响：所有来源的治疗效果和生命回复量降低 40%！",
        ["assets/spells/icons2d/gw_debuff.png", "data/spells/icons2d/gw_debuff.png"],
    ),
    (
        "burning",
        "灼烧（持续火焰伤害）",
        "战斗减益",
        "正在承受来自技能、红Buff或装备（如兰德里的折磨/璀璨虚空）的持续灼烧伤害。",
        ["assets/spells/icons2d/burning.png"],
    ),
    (
        "gsb_stun",
        "眩晕（硬控）",
        "控制减益",
        "处于眩晕状态：无法移动、普通攻击或施放技能（可被水银饰带或净化解除）。",
        ["assets/spells/icons2d/gsb_stun.png", "data/spells/icons2d/gsb_stun.png"],
    ),
    (
        "gsb_taunt",
        "嘲讽（硬控）",
        "控制减益",
        "处于嘲讽状态：失去操控权并被强制向施法者移动且进行普通攻击。",
        ["assets/spells/icons2d/gsb_taunt.png", "data/spells/icons2d/gsb_taunt.png"],
    ),
    (
        "gsb_blind",
        "致盲",
        "控制减益",
        "处于致盲状态：你的所有普通攻击都会落空（无法造成普攻伤害与攻击特效）。",
        ["data/spells/icons2d/gsb_blind.png"],
    ),
    (
        "gsb_drowsy",
        "昏睡（即将睡眠）",
        "控制减益",
        "移动速度持续降低，短时间后将陷入【睡眠】状态（无法行动，受到英雄伤害后会惊醒并承受额外伤害）。",
        ["data/shared/spells/icons2d/gsb_drowsy.png"],
    ),
    (
        "terrify",
        "恐惧（硬控）",
        "控制减益",
        "处于恐惧状态：移动速度降低并被迫背离恐惧来源逃跑，无法攻击或施法。",
        ["assets/spells/icons2d/terrify.png"],
    ),
    (
        "chronokeeper_slow",
        "减速",
        "控制减益",
        "移动速度被敌方技能或装备效果大幅降低。",
        ["assets/spells/icons2d/chronokeeper_slow.png", "data/spells/icons2d/chronokeeper_slow.png"],
    ),
    (
        "lissandra_root",
        "禁锢",
        "控制减益",
        "无法移动或使用位移技能，但仍可进行普通攻击与施放非位移技能。",
        ["assets/spells/icons2d/lissandra_root.png"],
    ),
    (
        "gsb_stealth",
        "隐形 / 伪装",
        "特殊状态",
        "处于隐身或伪装状态，难以被敌方直接选中或发现。",
        ["assets/spells/icons2d/gsb_stealth.png"],
    ),
    (
        "gsb_invulnerability",
        "无敌 / 免疫伤害",
        "特殊状态",
        "短时间内免疫所有来源的伤害（如凯尔大招、宝石大招等效果）。",
        ["data/spells/icons2d/gsb_invulnerability.png"],
    ),
    (
        "3072_the_bloodthirster_shield",
        "饮血剑过量护盾",
        "装备增益",
        "生命偷取溢出转化而来的护盾，可为你吸收敌方伤害。",
        ["data/spells/icons2d/3072_the_bloodthirster_shield.png"],
    ),
]


# Precomputed 32x32 mask: trims 3px outer blue/red square border AND masks compact bottom-right stack-digit corner!
_ST_MASK = np.zeros((32, 32), dtype=bool)
_ST_MASK[3:29, 3:29] = True
_ST_MASK[21:29, 13:29] = False
_ST_IDX = np.flatnonzero(_ST_MASK)


def compute_lol_status_color_desc(patch_bgr: np.ndarray) -> np.ndarray:
    """Stack-digit-immune & border-trimmed RGB (72%) + Sobel (28%) descriptor for LoL color status buffs."""
    dim = len(_ST_IDX) * 4
    if patch_bgr is None or patch_bgr.size == 0:
        return np.zeros(dim, dtype=np.float32)
    r32 = cv2.resize(patch_bgr, (32, 32), interpolation=cv2.INTER_AREA)
    g32 = cv2.cvtColor(r32, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g32, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy).ravel()[_ST_IDX]
    mag = mag - float(mag.mean())
    mag = mag / (float(np.linalg.norm(mag)) + 1e-6)

    rgb = r32.astype(np.float32).reshape(-1, 3)[_ST_IDX].ravel()
    rgb = rgb - float(rgb.mean())
    rgb = rgb / (float(np.linalg.norm(rgb)) + 1e-6)

    vec = np.concatenate([rgb * 0.85, mag * 0.52]).astype(np.float32)
    n = float(np.linalg.norm(vec))
    return (vec / n) if n > 1e-6 else vec


def compute_lol_status_gray_desc(patch_bgr: np.ndarray) -> np.ndarray:
    """Stack-digit-immune Grayscale (68%) + Sobel (32%) descriptor for desaturated/cooldown LoL debuffs."""
    dim = len(_ST_IDX) * 2
    if patch_bgr is None or patch_bgr.size == 0:
        return np.zeros(dim, dtype=np.float32)
    r32 = cv2.resize(patch_bgr, (32, 32), interpolation=cv2.INTER_AREA)
    g32 = cv2.cvtColor(r32, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g32, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy).ravel()[_ST_IDX]
    mag = mag - float(mag.mean())
    mag = mag / (float(np.linalg.norm(mag)) + 1e-6)

    gv = g32.ravel()[_ST_IDX]
    gv = gv - float(gv.mean())
    gv = gv / (float(np.linalg.norm(gv)) + 1e-6)

    vec = np.concatenate([gv * 0.92, mag * 0.39]).astype(np.float32)
    n = float(np.linalg.norm(vec))
    return (vec / n) if n > 1e-6 else vec


def sync_lol_status_icons(icons_dir: Path, force: bool = False) -> tuple[list[dict[str, Any]], int]:
    """Download all official LoL map/objective/CC status buff PNGs from CommunityDragon into `icons/status/`."""
    status_dir = icons_dir / "status"
    status_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    tasks: list[tuple[Path, list[str]]] = []
    entries_out: list[dict[str, Any]] = []
    for sid, name_zh, cat_zh, desc_zh, rel_urls in LOL_STATUS_CATALOG:
        fname = f"{sid}.png"
        target = status_dir / fname
        entries_out.append(
            {
                "id": sid,
                "name": name_zh,
                "category": cat_zh,
                "description": desc_zh,
                "icon_file": fname,
            }
        )
        if force or (not target.exists()) or target.stat().st_size < 120:
            tasks.append((target, [f"{CDRAGON_GAME_BASE}/{u.lstrip('/')}" for u in rel_urls]))

    downloaded = 0
    if tasks:
        def _dl(item: tuple[Path, list[str]]) -> bool:
            target, urls = item
            with httpx.Client(headers=headers, timeout=15.0, follow_redirects=True) as client:
                for u in urls:
                    try:
                        r = client.get(u)
                        if r.status_code == 200 and len(r.content) > 120:
                            arr = np.frombuffer(r.content, dtype=np.uint8)
                            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                            if img is not None and img.size > 0:
                                small = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
                                ok, buf = cv2.imencode(".png", small)
                                if ok:
                                    target.write_bytes(buf.tobytes())
                                    return True
                    except Exception:
                        continue
            return False

        with ThreadPoolExecutor(max_workers=16) as pool:
            for ok in pool.map(_dl, tasks):
                if ok:
                    downloaded += 1

    return entries_out, downloaded
