"""侦察层方向表：每条 = 底座(S09) + 只改一处（D 组为两处组合，明确标注）。

底座：variants.DEFAULT + w_cluster=10, w_open=20（第一轮唯一复测不跌的 S09）。
新结构特征 xy 在 variants._score 中实现，权重为 0 时不计算、不影响旧结果。
"""

from __future__ import annotations

from muse_ember_test.variants import DEFAULT

BASE = dict(DEFAULT)
BASE.update(w_cluster=10.0, w_open=20.0)

DIRECTIONS: dict[str, dict] = {}


def _add(name, family, desc, **kw):
    p = dict(BASE)
    p.update(kw)
    DIRECTIONS[name] = dict(family=family, desc=desc, params=p)


_add("BASE_S09", "对照", "S09 基线（聚集优先），不改任何参数")

# A 组：参数单旋钮（8）
_add("A01_空格重", "A参数", "空格权重 40→60", w_empty=60.0)
_add("A02_空格轻", "A参数", "空格权重 40→24", w_empty=24.0)
_add("A03_覆盖重", "A参数", "听牌覆盖权重 25→50", w_coverage=50.0)
_add("A04_覆盖轻", "A参数", "听牌覆盖权重 25→7.5", w_coverage=7.5)
_add("A05_即时分重", "A参数", "即时分/星爆/清除奖励整束×2", w_delta=22.0, w_blast=260.0, w_clear=30.0)
_add("A06_孤高块重罚", "A参数", "孤立高块惩罚 15→45", w_iso_high=45.0)
_add("A07_死口袋重罚", "A参数", "死空格口袋惩罚 18→54", w_dead_pocket=54.0)
_add("A08_中心重", "A参数", "中心引力 2→6", w_center=6.0)

# B 组：新结构特征（12）
_add("B01_连通最大块", "B结构", "奖励最大连通空地块（8/格）", w_conn_largest=8.0)
_add("B02_连通碎片罚", "B结构", "惩罚空地碎片数（25/块）", w_conn_comp_pen=25.0)
_add("B03_单格孤岛罚", "B结构", "惩罚单格孤岛空格（30/个）", w_iso_empty_pen=30.0)
_add("B04_连通归一", "B结构", "最大块4 + 碎片罚10 + 孤岛罚15（归一组合）",
     w_conn_largest=4.0, w_conn_comp_pen=10.0, w_iso_empty_pen=15.0)
_add("B05_燃料外圈", "B结构", "奖励爆炸圈外的 5/6（14/块）", w_fuel_outside=14.0)
_add("B06_圈内清杂", "B结构", "惩罚爆炸圈内的 1-4 杂块（14/块）", w_clutter_inside_pen=14.0)
_add("B07_燃料+清杂", "B结构", "B05+B06", w_fuel_outside=14.0, w_clutter_inside_pen=14.0)
_add("B08_星簇潜力", "B结构", "奖励有近邻（≤2格）的星（30/颗）", w_star_cluster_pot=30.0)
_add("B09_星旁落点强", "B结构", "双块可达落点 15→35、孤立落点罚 10→25",
     w_landing=35.0, w_iso_landing=25.0)
_add("B10_六贴星强", "B结构", "6 靠星奖励 18→45", w_six_near_star=45.0)
_add("B11_连通+燃料", "B结构", "B04 + B05", w_conn_largest=4.0, w_conn_comp_pen=10.0,
     w_iso_empty_pen=15.0, w_fuel_outside=14.0)
_add("B12_星簇+燃料+清杂", "B结构", "B08+B07", w_star_cluster_pot=30.0,
     w_fuel_outside=14.0, w_clutter_inside_pen=14.0)

# C 组：重抽规则（8）
_add("C01_换牌保守", "C重抽", "开10格才考虑、紧阈值4、致死后2格", reroll_open=10, reroll_tight=4, reroll_lethal_after=1)
_add("C02_换牌激进", "C重抽", "开16格就考虑、紧9、致死后3格", reroll_open=16, reroll_tight=9, reroll_lethal_after=3)
_add("C03_换牌偏早", "C重抽", "开13、紧8、致死后2", reroll_open=13, reroll_tight=8, reroll_lethal_after=2)
_add("C04_几乎不用", "C重抽", "仅必死（及双块健康暴跌的硬规则）触发", reroll_open=99, reroll_tight=0, reroll_lethal_after=0)
_add("C05_换牌中档", "C重抽", "开11、紧7、致死后2", reroll_open=11, reroll_tight=7, reroll_lethal_after=2)
_add("C06_晚期激进", "C重抽", "开10、紧9、致死后3", reroll_open=10, reroll_tight=9, reroll_lethal_after=3)
_add("C07_早期不抽晚期松", "C重抽", "开9、紧8、致死后2", reroll_open=9, reroll_tight=8, reroll_lethal_after=2)
_add("C08_贴边救命", "C重抽", "开12、紧6、致死后4格", reroll_open=12, reroll_tight=6, reroll_lethal_after=4)

# D 组：双改组合（6，明确两处）
_add("D01_覆盖+连通", "D组合", "覆盖权重50 + 连通归一组合", w_coverage=50.0,
     w_conn_largest=4.0, w_conn_comp_pen=10.0, w_iso_empty_pen=15.0)
_add("D02_燃料+覆盖", "D组合", "燃料外圈14 + 覆盖权重50", w_fuel_outside=14.0, w_coverage=50.0)
_add("D03_星簇+六贴星", "D组合", "星簇潜力30 + 六贴星45", w_star_cluster_pot=30.0, w_six_near_star=45.0)
_add("D04_连通+孤岛重罚", "D组合", "连通归一但孤岛罚加倍(30)", w_conn_largest=4.0,
     w_conn_comp_pen=10.0, w_iso_empty_pen=30.0)
_add("D05_孤高+死口袋", "D组合", "孤高块45 + 死口袋54", w_iso_high=45.0, w_dead_pocket=54.0)
_add("D06_空格轻+燃料", "D组合", "空格权重24 + 燃料外圈14", w_empty=24.0, w_fuel_outside=14.0)

# ---- 第二轮大筛（ex3）：细剂量 / 修正版结构 / 智能重抽 / 随机组合 ----
# F 组：关键旋钮细剂量（每个旋钮两档，找局部最优是否在基线附近）
for _i, (_nm, _desc, _kw) in enumerate([
    ("覆盖15", "覆盖权重 25→15", dict(w_coverage=15.0)),
    ("覆盖20", "覆盖权重 25→20", dict(w_coverage=20.0)),
    ("覆盖32", "覆盖权重 25→32", dict(w_coverage=32.0)),
    ("覆盖40", "覆盖权重 25→40", dict(w_coverage=40.0)),
    ("空格32", "空格权重 40→32", dict(w_empty=32.0)),
    ("空格48", "空格权重 40→48", dict(w_empty=48.0)),
    ("聚集5", "聚集权重 10→5", dict(w_cluster=5.0)),
    ("聚集16", "聚集权重 10→16", dict(w_cluster=16.0)),
    ("聚集24", "聚集权重 10→24", dict(w_cluster=24.0)),
    ("对子14", "对子权重 20→14", dict(w_open=14.0)),
    ("对子28", "对子权重 20→28", dict(w_open=28.0)),
    ("孤高8", "孤高块罚 15→8", dict(w_iso_high=8.0)),
    ("孤高25", "孤高块罚 15→25", dict(w_iso_high=25.0)),
    ("方块潜力0.6", "方块潜力 1.0→0.6", dict(w_tile=0.6)),
    ("方块潜力1.6", "方块潜力 1.0→1.6", dict(w_tile=1.6)),
    ("中心1", "中心引力 2→1", dict(w_center=1.0)),
    ("中心3.5", "中心引力 2→3.5", dict(w_center=3.5)),
    ("星邻接对30", "双星贴合奖 60→30", dict(w_star_adj_pair=30.0)),
    ("星邻接对100", "双星贴合奖 60→100", dict(w_star_adj_pair=100.0)),
    ("即时分7", "即时分权重 10→7", dict(w_delta=7.0)),
    ("即时分14", "即时分权重 10→14", dict(w_delta=14.0)),
], 1):
    _add(f"F{_i:02d}_{_nm}", "F细剂量", _desc, **_kw)

# G 组：修正版结构（归一化连通 / 武装燃料 / 双星桥格 / 阶梯链）
_add("G01_连通份额40", "G修正结构", "最大连通块占比奖40（归一化）", w_conn_share=40.0)
_add("G02_连通份额80", "G修正结构", "最大连通块占比奖80", w_conn_share=80.0)
_add("G03_晚期孤岛罚20", "G修正结构", "仅空格≤9时罚单格孤岛20/个", w_iso_late_pen=20.0)
_add("G04_晚期孤岛罚40", "G修正结构", "仅空格≤9时罚单格孤岛40/个", w_iso_late_pen=40.0)
_add("G05_份额+晚期孤岛", "G修正结构", "份额奖40 + 晚期孤岛罚20", w_conn_share=40.0, w_iso_late_pen=20.0)
_add("G06_武装燃料", "G修正结构", "双星以上才奖圈外5/6（14/块）", w_fuel_armed=14.0)
_add("G07_武装清杂", "G修正结构", "双星以上才罚圈内杂块（14/块）", w_clutter_armed_pen=14.0)
_add("G08_武装燃料+清杂", "G修正结构", "G06+G07", w_fuel_armed=14.0, w_clutter_armed_pen=14.0)
_add("G09_双星桥格20", "G修正结构", "奖励同时邻接≥2星的空桥格（20/格）", w_bridge_star=20.0)
_add("G10_双星桥格40", "G修正结构", "双星桥格奖40/格", w_bridge_star=40.0)
_add("G11_阶梯链15", "G修正结构", "奖励同时邻接v+1与v+2的阶梯格（15/个）", w_ladder2=15.0)
_add("G12_阶梯链30", "G修正结构", "阶梯链奖30/个", w_ladder2=30.0)
_add("G13_份额+桥格", "G修正结构", "份额40 + 桥格20", w_conn_share=40.0, w_bridge_star=20.0)
_add("G14_武装燃料+桥格", "G修正结构", "武装燃料14 + 桥格20", w_fuel_armed=14.0, w_bridge_star=20.0)

# H 组：智能重抽（废牌/错失窗口）
_add("H01_废牌换12", "H智能重抽", "手牌数字盘上不存在且空格≤12时换牌（当步0分）",
     reroll_open=13, reroll_useless_empty=12)
_add("H02_废牌换9", "H智能重抽", "废牌规则，空格≤9", reroll_open=13, reroll_useless_empty=9)
_add("H03_错失窗口换12", "H智能重抽", "双星在场且手牌无5/6、空格≤12时换牌",
     reroll_open=13, reroll_star_miss_empty=12)
_add("H04_错失窗口换9", "H智能重抽", "错失窗口规则，空格≤9", reroll_open=13, reroll_star_miss_empty=9)
_add("H05_废牌+错失", "H智能重抽", "两条智能规则同时开（12）",
     reroll_open=13, reroll_useless_empty=12, reroll_star_miss_empty=12)
_add("H06_废牌+保守", "H智能重抽", "废牌规则开12，其余阈值保守档",
     reroll_open=13, reroll_tight=4, reroll_lethal_after=1, reroll_useless_empty=12)
_add("H07_废牌9+错失9", "H智能重抽", "两条智能规则（9）", reroll_open=13,
     reroll_useless_empty=9, reroll_star_miss_empty=9)
_add("H08_废牌+贴边", "H智能重抽", "废牌开12 + 致死后4格", reroll_open=13,
     reroll_lethal_after=4, reroll_useless_empty=12)

# X 组：随机组合（24 个，种子固定可复现；多样性彩票，靠复测拦假冠军）
import random as _random
_rng = _random.Random(7)
for _i in range(1, 25):
    _p = dict(BASE)
    _changes = []
    for _k in ("w_empty", "w_coverage", "w_cluster", "w_open", "w_iso_high", "w_dead_pocket",
               "w_center", "w_tile", "w_delta", "w_six_near_star", "w_landing", "w_star_adj_pair"):
        if _rng.random() < 0.45:
            _m = _rng.choice([0.5, 0.7, 1.4, 1.8, 2.4])
            _p[_k] = round(BASE[_k] * _m, 2)
            _changes.append(f"{_k}×{_m}")
    if _rng.random() < 0.5:
        _p["w_conn_share"] = _rng.choice([20.0, 40.0, 60.0])
        _changes.append("连通份额")
    if _rng.random() < 0.4:
        _p["w_ladder2"] = _rng.choice([10.0, 20.0])
        _changes.append("阶梯链")
    if _rng.random() < 0.4:
        _p["w_fuel_armed"] = _rng.choice([10.0, 18.0])
        _changes.append("武装燃料")
    if _rng.random() < 0.3:
        _p["reroll_useless_empty"] = 12
        _p["reroll_open"] = 13
        _changes.append("废牌重抽")
    DIRECTIONS[f"X{_i:02d}_随机组合"] = dict(
        family="X随机组合", desc="随机组合：" + "，".join(_changes[:5]), params=_p)

# ---- 第三层拆解（ex5）：X23 五改动逐个去掉 + F11 剂量邻居 ----
_X23 = dict(w_coverage=12.5, w_iso_high=27.0, w_cluster=14.0, w_landing=7.5,
            reroll_useless_empty=12, reroll_open=13)
_add("Y00_X23原样", "Y拆解", "X23 五改动原样", **_X23)
_add("Y01_去覆盖", "Y拆解", "X23 去掉覆盖12.5（回25）", w_iso_high=27.0, w_cluster=14.0,
     w_landing=7.5, reroll_useless_empty=12, reroll_open=13)
_add("Y02_去孤高", "Y拆解", "X23 去掉孤高27（回15）", w_coverage=12.5, w_cluster=14.0,
     w_landing=7.5, reroll_useless_empty=12, reroll_open=13)
_add("Y03_去聚集", "Y拆解", "X23 去掉聚集14（回10）", w_coverage=12.5, w_iso_high=27.0,
     w_landing=7.5, reroll_useless_empty=12, reroll_open=13)
_add("Y04_去落点降权", "Y拆解", "X23 去掉落点7.5（回15）", w_coverage=12.5, w_iso_high=27.0,
     w_cluster=14.0, reroll_useless_empty=12, reroll_open=13)
_add("Y05_去废牌重抽", "Y拆解", "X23 去掉废牌重抽", w_coverage=12.5, w_iso_high=27.0,
     w_cluster=14.0, w_landing=7.5)
_add("F11a_对子24", "F细剂量", "对子权重 20→24", w_open=24.0)
_add("F11b_对子36", "F细剂量", "对子权重 20→36", w_open=36.0)

# ---- 更深一层验证专用（拆解确认后的精简组合）----
_add("V1_X23精简", "V深层", "X23 只留两项真驱动：覆盖12.5 + 落点7.5", w_coverage=12.5, w_landing=7.5)
_add("V6_覆盖12.5", "V深层", "只改覆盖权重 25→12.5", w_coverage=12.5)
_add("V7_全家桶", "V深层", "覆盖12.5+落点7.5+对子28+空格48+中心3.5", w_coverage=12.5,
     w_landing=7.5, w_open=28.0, w_empty=48.0, w_center=3.5)
