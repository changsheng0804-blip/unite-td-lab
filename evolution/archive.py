"""MAP-Elites archive and shared EVOLUTION_LEDGER.md pheromone ledger."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


NICHES = {
    "overall_champion": ("mean_score", "总分冠军（Train MeanScore）"),
    "star_blast_champion": ("star_blast_game_pct", "星爆冠军（Train 星爆局占比）"),
    "chain_champion": ("chain_rate", "连消冠军（Train Chain%）"),
    "longevity_champion": ("mean_turns", "长寿冠军（Train MeanTurns）"),
}


class EvolutionArchive:
    """Maintains evaluated genomes, MAP-Elites niches, and shared pheromone lessons."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)
        self.archive_json = self.root_dir / "archive.json"
        self.ledger_md = self.root_dir / "EVOLUTION_LEDGER.md"
        self.data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.archive_json.exists():
            with self.archive_json.open("r", encoding="utf-8") as f:
                return json.load(f)
        return {
            "entries": [],
            "niches": {},
            "lessons": [],
        }

    def save(self) -> None:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        with self.archive_json.open("w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
        self._write_ledger_md()

    def register(self, eval_result: dict[str, Any], lesson_note: str = "") -> list[str]:
        """Register an evaluated genome, update MAP-Elites niches, and return niches won."""
        gid = eval_result["id"]
        # Replace if re-evaluating same id
        self.data["entries"] = [e for e in self.data["entries"] if e["id"] != gid]

        compact_entry = {
            "id": gid,
            "path": eval_result["path"],
            "meta": eval_result["meta"],
            "train": eval_result["train"],
            "holdout": eval_result["holdout"],
        }
        self.data["entries"].append(compact_entry)

        won_niches: list[str] = []
        tr = eval_result["train"]
        for niche_key, (metric_key, _) in NICHES.items():
            prev_id = self.data["niches"].get(niche_key)
            prev_entry = self.get_entry(prev_id) if prev_id else None
            if prev_entry is None:
                self.data["niches"][niche_key] = gid
                won_niches.append(niche_key)
            else:
                cur_pair = (tr[metric_key], tr["mean_score"])
                prev_pair = (prev_entry["train"][metric_key], prev_entry["train"]["mean_score"])
                if cur_pair > prev_pair:
                    self.data["niches"][niche_key] = gid
                    won_niches.append(niche_key)

        compact_entry["won_niches"] = won_niches
        if lesson_note:
            self.data["lessons"].append(
                {
                    "genome_id": gid,
                    "generation": eval_result["meta"].get("generation", 0),
                    "note": lesson_note,
                }
            )
        self.save()
        return won_niches

    def get_entry(self, genome_id: str | None) -> dict[str, Any] | None:
        if not genome_id:
            return None
        for e in self.data["entries"]:
            if e["id"] == genome_id:
                return e
        return None

    def _write_ledger_md(self) -> None:
        lines = [
            "# UNITE! 群体进化信息素账本（EVOLUTION_LEDGER）",
            "",
            "> 本账本记录所有已评测 1-ply 策略基因在 **训练集 (Seeds 1..30)** 与 **盲测验证集 (Seeds 101..130)** 上的客观表现，供下一代探索者读取，避免重复踩坑并沿高收益方向进化。",
            "",
            "## 一、当前 MAP-Elites 多流派精英槽位",
            "",
        ]
        for niche_key, (metric_key, title) in NICHES.items():
            gid = self.data["niches"].get(niche_key)
            entry = self.get_entry(gid)
            if entry:
                tr = entry["train"]
                ho = entry["holdout"]
                lines.append(
                    f"- **{title}**: `{gid}` — Train `{metric_key}={tr[metric_key]}` "
                    f"(Mean={tr['mean_score']}, 星爆={tr['star_blast_game_pct']}%) | "
                    f"Holdout Mean=**{ho['mean_score']}** (星爆={ho['star_blast_game_pct']}%)"
                )

        lines.extend(
            [
                "",
                "## 二、历代策略基因评测总表",
                "",
                "| Gen | Genome ID | 角色 | Train Mean | Train Med | Train 星爆% | Train Turns | Holdout Mean | Holdout 星爆% | 核心假说 |",
                "| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :--- |",
            ]
        )

        sorted_entries = sorted(
            self.data["entries"],
            key=lambda e: (e["meta"].get("generation", 0), -e["train"]["mean_score"]),
        )
        for e in sorted_entries:
            m = e["meta"]
            tr = e["train"]
            ho = e["holdout"]
            lines.append(
                f"| {m.get('generation', 0)} | `{e['id']}` | {m.get('role', '-')} | "
                f"**{tr['mean_score']}** | {tr['median_score']} | {tr['star_blast_game_pct']}% | "
                f"{tr['mean_turns']} | **{ho['mean_score']}** | {ho['star_blast_game_pct']}% | "
                f"{m.get('hypothesis', '')} |"
            )

        if self.data["lessons"]:
            lines.extend(["", "## 三、群体信息素（已验证有效 / 证伪的规律）", ""])
            for item in self.data["lessons"]:
                lines.append(f"- **[Gen {item['generation']} `{item['genome_id']}`]** {item['note']}")

        self.ledger_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
