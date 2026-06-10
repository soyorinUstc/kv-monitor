"""Export heat calculation results in multiple formats: JSON, Rich table, CSV."""

from __future__ import annotations

import csv
import io
import json
import sys
from typing import TextIO

from .models import HeatSnapshot


class Exporter:
    """Writes HeatSnapshot data to various output formats."""

    def __init__(self, format: str = "json", top_n: int = 20) -> None:
        self.format = format
        self.top_n = top_n

    def export(
        self,
        snapshots: list[HeatSnapshot],
        output: TextIO | None = None,
    ) -> str | None:
        """Export snapshots. If output is None, writes to stdout and returns None.
        If output is a file path string, writes to file and returns the path.
        If output is a file-like object, writes to it and returns None.
        """
        if self.format == "json":
            return self._export_json(snapshots, output)
        elif self.format == "table":
            return self._export_table(snapshots, output)
        elif self.format == "csv":
            return self._export_csv(snapshots, output)
        else:
            raise ValueError(f"Unknown format: {self.format}")

    def _export_json(
        self,
        snapshots: list[HeatSnapshot],
        output: TextIO | None,
    ) -> str | None:
        data = {
            "snapshot_count": len(snapshots),
            "snapshots": [s.to_dict() for s in snapshots],
        }
        text = json.dumps(data, indent=2, ensure_ascii=False)
        if output is not None:
            output.write(text)
            output.write("\n")
            return None
        return text

    def _export_table(
        self,
        snapshots: list[HeatSnapshot],
        output: TextIO | None,
    ) -> str | None:
        try:
            from rich.console import Console
            from rich.table import Table
            from rich.text import Text
        except ImportError:
            return self._export_plain_table(snapshots, output)

        console = Console(file=output or sys.stdout, width=160)
        final = snapshots[-1] if snapshots else None
        if final is None:
            return None

        console.print(f"\n[bold]Step {final.step}  —  {final.summary.total_blocks} blocks[/bold]")
        console.print(
            f"[red]Hot: {final.summary.hot_count}[/red]  "
            f"[yellow]Warm: {final.summary.warm_count}[/yellow]  "
            f"[blue]Cold: {final.summary.cold_count}[/blue]  "
            f"Avg Heat: {final.summary.avg_heat_score:.4f}  "
            f"Pressure: {final.summary.kv_cache_pressure:.2%}  "
            f"Theta: hot={final.summary.theta_hot:.2f} warm={final.summary.theta_warm:.2f}"
        )

        table = Table(title=f"Heat Score Breakdown (top {self.top_n})")
        table.add_column("block_id", style="cyan", width=10)
        table.add_column("H", style="bold", width=8)
        table.add_column("tier", width=6)
        table.add_column("A (attn)", width=10)
        table.add_column("R (recency)", width=12)
        table.add_column("S (share)", width=10)
        table.add_column("P (pos)", width=10)
        table.add_column("L (layer)", width=10)

        display = final.blocks[:self.top_n]
        for b in display:
            comp = {c.label: c for c in b.components}
            table.add_row(
                str(b.block_id),
                f"{b.heat_score:.4f}",
                {"hot": "[red]HOT[/red]", "warm": "[yellow]WARM[/yellow]", "cold": "[blue]COLD[/blue]"}[b.tier.value],
                f"{comp['attention_salience'].raw:.3f}→{comp['attention_salience'].weighted:.4f}",
                f"{comp['recency'].raw:.3f}→{comp['recency'].weighted:.4f}",
                f"{comp['sharing_degree'].raw:.3f}→{comp['sharing_degree'].weighted:.4f}",
                f"{comp['position_bias'].raw:.3f}→{comp['position_bias'].weighted:.4f}",
                f"{comp['layer_significance'].raw:.3f}→{comp['layer_significance'].weighted:.4f}",
            )

        console.print(table)
        console.print("\nFormat: raw→weighted  (raw is normalized [0,1], weighted = raw × coefficient)")
        return None

    def _export_plain_table(
        self,
        snapshots: list[HeatSnapshot],
        output: TextIO | None,
    ) -> str | None:
        final = snapshots[-1] if snapshots else None
        if final is None:
            return None

        out = output or sys.stdout
        header = f"{'block_id':>8} {'H':>8} {'tier':>6} {'A_attn':>8} {'R_recency':>10} {'S_share':>8} {'P_pos':>8} {'L_layer':>8}"
        sep = "-" * len(header)
        out.write(f"\nStep {final.step} — {final.summary.total_blocks} blocks\n")
        out.write(
            f"Hot: {final.summary.hot_count}  Warm: {final.summary.warm_count}  Cold: {final.summary.cold_count}  "
            f"Avg: {final.summary.avg_heat_score:.4f}  Pressure: {final.summary.kv_cache_pressure:.2%}\n\n"
        )
        out.write(header + "\n")
        out.write(sep + "\n")

        for b in final.blocks[:self.top_n]:
            comp = {c.label: c for c in b.components}
            out.write(
                f"{b.block_id:>8} {b.heat_score:>8.4f} {b.tier.value:>6} "
                f"{comp['attention_salience'].weighted:>8.4f} "
                f"{comp['recency'].weighted:>10.4f} "
                f"{comp['sharing_degree'].weighted:>8.4f} "
                f"{comp['position_bias'].weighted:>8.4f} "
                f"{comp['layer_significance'].weighted:>8.4f}\n"
            )
        return None

    def _export_csv(
        self,
        snapshots: list[HeatSnapshot],
        output: TextIO | None,
    ) -> str | None:
        buf = io.StringIO() if output is None else output
        writer = csv.writer(buf)
        writer.writerow([
            "step", "block_id", "heat_score", "tier",
            "A_weight", "A_raw", "A_weighted",
            "R_weight", "R_raw", "R_weighted",
            "S_weight", "S_raw", "S_weighted",
            "P_weight", "P_raw", "P_weighted",
            "L_weight", "L_raw", "L_weighted",
        ])
        for s in snapshots:
            for b in s.blocks:
                comp = {c.label: c for c in b.components}
                writer.writerow([
                    s.step, b.block_id, f"{b.heat_score:.4f}", b.tier.value,
                    comp["attention_salience"].weight, comp["attention_salience"].raw, comp["attention_salience"].weighted,
                    comp["recency"].weight, comp["recency"].raw, comp["recency"].weighted,
                    comp["sharing_degree"].weight, comp["sharing_degree"].raw, comp["sharing_degree"].weighted,
                    comp["position_bias"].weight, comp["position_bias"].raw, comp["position_bias"].weighted,
                    comp["layer_significance"].weight, comp["layer_significance"].raw, comp["layer_significance"].weighted,
                ])
        if output is None:
            return buf.getvalue()
        return None
