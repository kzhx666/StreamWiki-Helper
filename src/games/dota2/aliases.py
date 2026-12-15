"""Comprehensive Dota 2 hero aliases (Chinese nicknames, Pinyin initials, English abbreviations)."""

from __future__ import annotations

from src.core.models import HeroInfo

# Keyed by Valve hero short_name (e.g. "antimage", "phantom_assassin", "earthshaker")
HERO_ALIASES: dict[str, list[str]] = {
    "antimage": ["df", "dfs", "am", "敌法", "敌法师"],
    "axe": ["fw", "axe", "斧王"],
    "bane": ["hl", "hlzy", "bane", "痛苦之源", "祸乱"],
    "bloodseeker": ["xm", "bs", "血魔", "嗜血"],
    "crystal_maiden": ["bn", "cm", "冰女", "冰室", "水晶"],
    "drow_ranger": ["xh", "dr", "小黑", "黑弓", "卓尔"],
    "earthshaker": ["xn", "nt", "es", "hdz", "小牛", "牛头", "神牛", "撼地"],
    "juggernaut": ["js", "jugg", "剑圣", "主宰"],
    "mirana": ["bh", "pom", "白虎", "月女", "米拉娜"],
    "morphling": ["sr", "morph", "水人", "波浪", "变体"],
    "nevermore": ["ym", "sf", "影魔", "奈文摩尔"],
    "phantom_lancer": ["hz", "pl", "猴子", "猴王", "幻影长矛"],
    "puck": ["pk", "puck", "帕克", "精灵龙"],
    "pudge": ["tf", "pz", "pudge", "屠夫", "胖子", "帕吉"],
    "razor": ["dh", "dg", "razor", "电魂", "电棍", "剃刀", "雷泽"],
    "sand_king": ["sw", "sk", "沙王", "蝎子"],
    "storm_spirit": ["lm", "ss", "storm", "蓝猫", "风暴"],
    "sven": ["sw", "sven", "斯温", "流浪", "流浪剑客"],
    "tiny": ["xx", "tiny", "小小", "山岭", "山岭巨人"],
    "vengefulspirit": ["vs", "fc", "复仇", "复仇之魂"],
    "windrunner": ["fx", "wr", "风行", "风行者"],
    "zuus": ["zs", "zeus", "zuus", "宙斯"],
    "kunkka": ["cz", "kk", "coco", "船长", "昆卡"],
    "lina": ["hn", "lina", "火女", "秀逗", "莉娜"],
    "lion": ["le", "lion", "莱恩", "恶魔巫师"],
    "shadow_shaman": ["xw", "ss", "小歪", "小Y", "暗影萨满"],
    "slardar": ["dy", "dyr", "slardar", "大鱼", "大鱼人", "鱼人守卫"],
    "tidehunter": ["cx", "th", "tide", "潮汐", "西瓜皮"],
    "witch_doctor": ["wy", "wd", "巫医"],
    "lich": ["wl", "lich", "巫妖"],
    "riki": ["lw", "yc", "sa", "riki", "力丸", "隐刺", "隐形刺客"],
    "enigma": ["mt", "enigma", "谜团"],
    "tinker": ["tk", "xbj", "修补", "修补匠"],
    "sniper": ["hq", "csg", "sniper", "火枪", "狙击", "传说哥"],
    "necrolyte": ["nec", "slf", "wyfs", "死灵法", "瘟疫", "瘟疫法师"],
    "warlock": ["ss", "wl", "术士", "地狱火"],
    "beastmaster": ["sw", "bm", "兽王"],
    "queenofpain": ["nw", "qop", "女王", "痛苦女王"],
    "venomancer": ["jd", "veno", "剧毒", "剧毒术士"],
    "faceless_void": ["xk", "fv", "jbl", "虚空", "假面", "JB脸"],
    "skeleton_king": ["klw", "wk", "snk", "mhd", "骷髅王", "冥魂", "冥魂大帝"],
    "death_prophet": ["dp", "swxz", "先知", "死亡先知"],
    "phantom_assassin": ["pa", "hc", "幻刺", "幻影刺客"],
    "pugna": ["gf", "pugna", "骨法", "帕格纳"],
    "templar_assassin": ["ta", "st", "圣堂", "圣堂刺客"],
    "viper": ["dl", "viper", "毒龙", "冥界亚龙"],
    "luna": ["yq", "luna", "月骑", "露娜"],
    "dragon_knight": ["lq", "dk", "龙骑", "龙骑士"],
    "dazzle": ["dz", "dazzle", "戴泽", "暗牧"],
    "rattletrap": ["ft", "cg", "clock", "发条", "发条技师"],
    "leshrac": ["ll", "ts", "lesh", "老鹿", "受折磨的灵魂", "拉席克"],
    "furion": ["xz", "np", "furion", "先知", "自然先知"],
    "life_stealer": ["xg", "ls", "naix", "小狗", "噬魂鬼"],
    "dark_seer": ["hx", "ds", "黑贤", "黑暗贤者", "兔子"],
    "clinkz": ["xkl", "bone", "clinkz", "小骷髅", "骨弓", "克林克兹"],
    "omniknight": ["qn", "omni", "全能", "全能骑士"],
    "enchantress": ["xl", "ench", "小鹿", "魅惑魔女"],
    "huskar": ["sl", "hsk", "huskar", "神灵", "神灵武士", "哈斯卡"],
    "night_stalker": ["ym", "ns", "夜魔", "暗夜魔王"],
    "broodmother": ["zz", "bm", "brood", "蜘蛛", "育母蜘蛛"],
    "bounty_hunter": ["sj", "bh", "赏金", "赏金猎人"],
    "weaver": ["my", "weaver", "蚂蚁", "编织者"],
    "jakiro": ["stl", "thd", "jakiro", "双头龙", "杰奇洛"],
    "batrider": ["bf", "bat", "蝙蝠", "蝙蝠骑士"],
    "chen": ["chen", "陈", "圣骑士"],
    "spectre": ["yg", "ug", "spe", "幽鬼"],
    "ancient_apparition": ["bh", "aa", "冰魂", "远古冰魄"],
    "doom_bringer": ["mr", "doom", "末日", "末日使者", "爸爸"],
    "ursa": ["pp", "ppx", "ursa", "拍拍", "拍拍熊", "熊战士"],
    "spirit_breaker": ["bn", "sb", "白牛", "裂魂", "裂魂人"],
    "gyrocopter": ["fj", "gyro", "飞机", "矮人直升机"],
    "alchemist": ["lj", "ga", "alch", "炼金", "炼金术士"],
    "invoker": ["ke", "qqz", "inv", "kael", "卡尔", "祈求者", "火卡", "冰雷卡"],
    "silencer": ["cm", "sil", "沉默", "沉默术士"],
    "obsidian_destroyer": ["hn", "od", "黑鸟", "殁境神蚀者"],
    "lycan": ["lr", "lycan", "狼人"],
    "brewmaster": ["xm", "jx", "panda", "brew", "熊猫", "酒仙"],
    "shadow_demon": ["dg", "sd", "毒狗", "暗影恶魔"],
    "lone_druid": ["dly", "xd", "ld", "德鲁伊", "熊德", "独行德鲁伊"],
    "chaos_knight": ["hd", "ck", "混沌", "混沌骑士"],
    "meepo": ["mb", "gt", "meepo", "米波", "狗头", "地卜师"],
    "treant": ["ds", "tp", "treant", "大树", "树精", "树精卫士"],
    "ogre_magi": ["lp", "om", "蓝胖", "食人魔", "食人魔魔法师"],
    "undying": ["sw", "ud", "尸王", "不朽尸王"],
    "rubick": ["lbk", "rubick", "拉比克", "大魔导师"],
    "disruptor": ["se", "grz", "dis", "萨尔", "干扰者"],
    "nyx_assassin": ["xq", "na", "nyx", "小强", "司夜刺客"],
    "naga_siren": ["xnj", "naga", "小娜迦", "娜迦", "娜迦海妖"],
    "keeper_of_the_light": ["gf", "kotl", "光法", "光之守卫"],
    "wisp": ["jl", "io", "wisp", "小精灵", "精灵", "艾欧"],
    "visage": ["sll", "vis", "死灵龙", "维萨吉"],
    "slark": ["xy", "xyr", "slark", "小鱼", "小鱼人", "斯拉克"],
    "medusa": ["mds", "yj", "med", "美杜莎", "一姐"],
    "troll_warlord": ["jm", "troll", "巨魔", "巨魔战将"],
    "centaur": ["rm", "cent", "人马", "半人马", "半人马战行者"],
    "magnataur": ["mm", "mag", "猛犸", "马格纳斯"],
    "shredder": ["fmj", "timber", "伐木机"],
    "bristleback": ["gb", "bb", "钢背", "钢背兽"],
    "tusk": ["hm", "tusk", "海民", "巨牙海民"],
    "skywrath_mage": ["tn", "sm", "sky", "天怒", "天怒法师"],
    "abaddon": ["ybd", "loa", "ab", "aba", "亚巴顿", "死骑"],
    "elder_titan": ["dn", "et", "tc", "大牛", "上古巨神"],
    "legion_commander": ["jt", "lc", "军团", "军团指挥官"],
    "techies": ["zd", "zdr", "techies", "炸弹", "炸弹人", "工程师"],
    "ember_spirit": ["hm", "es", "ember", "火猫", "灰烬", "灰烬之灵"],
    "earth_spirit": ["tm", "es", "earth", "土猫", "大地之灵"],
    "abyssal_underlord": ["dpg", "nz", "ul", "pit", "大屁股", "孽主", "深渊领主"],
    "terrorblade": ["tb", "hs", "魂守", "灵魂守卫", "恐怖利刃"],
    "phoenix": ["fh", "phoenix", "凤凰"],
    "oracle": ["sy", "oracle", "神谕", "神谕者"],
    "winter_wyvern": ["bl", "ww", "冰龙", "寒冬飞龙"],
    "arc_warden": ["dg", "aw", "arc", "电狗", "天穹守望者"],
    "monkey_king": ["ds", "mk", "大圣", "猴子", "齐天大圣"],
    "dark_willow": ["hxz", "xxn", "dw", "花仙子", "小仙女", "邪影芳灵"],
    "pangolier": ["gg", "pango", "滚滚", "穿山甲", "石鳞剑士"],
    "grimstroke": ["mk", "gs", "墨客", "天涯墨客"],
    "hoodwink": ["xss", "hw", "小松鼠", "松鼠", "森海飞霞"],
    "void_spirit": ["zm", "vs", "void", "紫猫", "虚无之灵"],
    "snapfire": ["lnn", "snap", "老奶奶", "奶奶", "电炎绝手"],
    "mars": ["mes", "mars", "马尔斯", "玛尔斯"],
    "dawnbreaker": ["cm", "db", "锤妹", "大锤", "破晓", "破晓辰星"],
    "marci": ["mx", "marci", "玛西"],
    "primal_beast": ["s", "pb", "兽", "獸", "大怪兽"],
    "muerta": ["nl", "muerta", "奶绿", "琼英碧灵"],
    "ringmaster": ["bx", "xc", "rm", "百戏", "百戏大王", "小丑"],
    "kez": ["k", "kez", "凯", "鸟人"],
    "largo": ["lg", "largo", "朗戈"],
    "bex": ["bg", "bex", "贝格", "贝格至友"],
}


def get_hero_aliases(hero: HeroInfo) -> list[str]:
    """Return all lowercase search aliases for a hero (nicknames, initials, English, short_name)."""
    out: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        t = tok.strip().lower()
        if t and t not in seen:
            seen.add(t)
            out.append(t)

    _add(hero.name)
    _add(hero.english_name)
    _add(hero.short_name)
    # English word initials (e.g. "Phantom Assassin" -> "pa", "Dragon Knight" -> "dk")
    parts = [p for p in hero.english_name.replace("-", " ").split() if p]
    if len(parts) >= 2:
        _add("".join(p[0] for p in parts))
    for alias in HERO_ALIASES.get(hero.short_name, []):
        _add(alias)
    return out


def format_hero_search_label(hero: HeroInfo) -> str:
    """Format a display string that embeds top short aliases so QCompleter matches PA/DF/etc."""
    aliases = HERO_ALIASES.get(hero.short_name, [])
    # Show up to 3 most recognizable short aliases (prefer uppercase abbreviations + nicknames)
    tags: list[str] = []
    for a in aliases:
        if a.lower() == hero.name.lower():
            continue
        disp = a.upper() if a.isascii() and len(a) <= 4 else a
        if disp not in tags:
            tags.append(disp)
        if len(tags) >= 3:
            break
    if tags:
        return f"{hero.name} ({'/'.join(tags)})"
    return f"{hero.name} ({hero.english_name})"


def hero_matches_query(hero: HeroInfo, query: str) -> bool:
    q = query.strip().lower()
    if not q:
        return True
    for tok in get_hero_aliases(hero):
        if q in tok:
            return True
    return False


def resolve_hero_from_query(heroes: list[HeroInfo], query: str) -> HeroInfo | None:
    """Find best matching hero for a typed query (exact alias match prioritized over substring)."""
    q = query.strip().lower()
    if not q:
        return None
    # Strip trailing parenthetical label if user picked from completer e.g. "幻影刺客 (PA/HC/幻刺)"
    head = q.split("(", 1)[0].strip()
    head = head.lstrip("★").strip()

    # Pass 1: exact match on name or any alias (e.g. "pa" -> Phantom Assassin, "df" -> Anti-Mage)
    for h in heroes:
        aliases = get_hero_aliases(h)
        if q in aliases or (head and head in aliases):
            return h

    # Pass 2: prefix match
    for h in heroes:
        aliases = get_hero_aliases(h)
        if any(a.startswith(q) or (head and a.startswith(head)) for a in aliases):
            return h

    # Pass 3: substring match
    for h in heroes:
        if hero_matches_query(h, q) or (head and hero_matches_query(h, head)):
            return h
    return None
