"""Universal domain models shared across game adapters and UI overlays."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional


@dataclass(frozen=True)
class Rect:
    """Screen-space rectangle in physical pixels."""
    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    def contains(self, px: int, py: int, pad: int = 0) -> bool:
        return (self.x - pad) <= px <= (self.x2 + pad) and (self.y - pad) <= py <= (self.y2 + pad)

    def as_list(self) -> list[int]:
        return [self.x, self.y, self.w, self.h]


@dataclass
class SpecialValue:
    label: str
    values: str
    is_percentage: bool = False


@dataclass
class AbilityInfo:
    id: int
    internal_name: str
    name: str
    hero_id: int
    hero_name: str
    description: str
    lore: str = ""
    notes: list[str] = field(default_factory=list)
    cooldowns: str = ""
    mana_costs: str = ""
    damage_type: str = ""
    pierces_immunity: str = ""
    dispellable: str = ""
    behavior: str = ""
    special_values: list[SpecialValue] = field(default_factory=list)
    scepter_desc: str = ""
    shard_desc: str = ""
    is_innate: bool = False
    is_granted_by_scepter: bool = False
    is_granted_by_shard: bool = False
    icon_path: str = ""


@dataclass
class ItemInfo:
    id: int
    internal_name: str
    short_name: str
    name: str
    english_name: str
    cost: int = 0
    neutral_tier: int = -1
    description: str = ""
    lore: str = ""
    notes: list[str] = field(default_factory=list)
    cooldowns: str = ""
    mana_costs: str = ""
    stats: list[str] = field(default_factory=list)
    icon_path: str = ""


@dataclass
class FacetInfo:
    name: str
    title: str
    description: str


@dataclass
class HeroInfo:
    id: int
    internal_name: str
    short_name: str
    name: str
    english_name: str
    primary_attr: str  # 力量 / 敏捷 / 智力 / 全才
    attack_type: str  # 近战 / 远程
    base_health: int = 0
    base_mana: int = 0
    damage_min: int = 0
    damage_max: int = 0
    armor: float = 0.0
    move_speed: int = 0
    attack_range: int = 0
    str_base: int = 0
    str_gain: float = 0.0
    agi_base: int = 0
    agi_gain: float = 0.0
    int_base: int = 0
    int_gain: float = 0.0
    portrait_path: str = ""
    icon_path: str = ""
    abilities: list[AbilityInfo] = field(default_factory=list)
    talents: list[str] = field(default_factory=list)
    facets: list[FacetInfo] = field(default_factory=list)


@dataclass
class TraitInfo:
    """Autochess (TFT / JCC) synergy trait details & champion roster."""
    id: str
    internal_name: str
    name: str
    kind: str = "羁绊"  # 特质 / 职业
    description: str = ""
    levels: list[tuple[str, str]] = field(default_factory=list)  # [(tier_count, effect_text), ...]
    icon_path: str = ""
    champions: list[dict[str, str]] = field(default_factory=list)  # [{"name", "cost", "skill", "role"}]


@dataclass
class AugmentInfo:
    """TFT / JCC Hexcore Augment (海克斯强化符文)."""
    id: str
    name: str
    tier: str = "黄金"  # 白银 / 黄金 / 棱彩
    description: str = ""
    icon_path: str = ""


@dataclass
class AnchoredSlot:
    """A concrete screen-space HUD slot anchored by the low-frequency recognizer."""
    kind: Literal["ability", "hero", "item", "aghanims", "talents", "trait", "augment"]
    rect: Rect
    label: str  # e.g. "Q", "W", "E", "R", "先天", "天赋树", "神杖/魔晶", "天辉1", "物品1", "羁绊1", "海克斯1"
    confidence: float
    ability: Optional[AbilityInfo] = None
    hero: Optional[HeroInfo] = None
    item: Optional[ItemInfo] = None
    trait: Optional[TraitInfo] = None
    augment: Optional[AugmentInfo] = None
    shape: Literal["rect", "diamond"] = "rect"

    def contains(self, px: int, py: int, pad: int = 2) -> bool:
        if self.shape == "diamond":
            rx = self.rect.w * 0.5 + pad
            ry = self.rect.h * 0.5 + pad
            if rx <= 0.0 or ry <= 0.0:
                return False
            cx = self.rect.x + self.rect.w * 0.5
            cy = self.rect.y + self.rect.h * 0.5
            return (abs(px - cx) / rx + abs(py - cy) / ry) <= 1.0
        return self.rect.contains(px, py, pad=pad)


@dataclass
class AnchorSnapshot:
    """Result of one low-frequency HUD anchor pass."""
    viewport: Optional[Rect] = None
    active_hero: Optional[HeroInfo] = None
    active_hero_confidence: float = 0.0
    ability_slots: list[AnchoredSlot] = field(default_factory=list)
    item_slots: list[AnchoredSlot] = field(default_factory=list)
    topbar_slots: list[AnchoredSlot] = field(default_factory=list)
    inventory_slot_rects: list[tuple[str, Rect]] = field(default_factory=list)
    detected_match_hero_ids: list[int] = field(default_factory=list)
    source: str = ""
    timestamp: float = 0.0

    def all_slots(self) -> list[AnchoredSlot]:
        return self.ability_slots + self.item_slots + self.topbar_slots


@dataclass
class HoverResult:
    """Payload rendered in the floating tooltip card."""
    kind: Literal["ability", "hero", "item", "aghanims", "talents", "trait", "augment"]
    confidence: float
    source: str  # "anchored_slot", "talents_slot", "aghanims_slot", "item_slot", "topbar_slot", "trait_slot", "augment_slot", "roi_fallback"
    anchor_rect: Optional[Rect] = None
    ability: Optional[AbilityInfo] = None
    hero: Optional[HeroInfo] = None
    item: Optional[ItemInfo] = None
    trait: Optional[TraitInfo] = None
    augment: Optional[AugmentInfo] = None
    slot_label: str = ""
