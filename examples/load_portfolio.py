from __future__ import annotations

from pathlib import Path
from typing import Literal

from market_analysis.data import iter_asset_slices
from market_analysis.universe import UniverseSpec, load_universe


def show_slices(
    universe: UniverseSpec,
    calendar_mode: Literal["union", "intersection"],
) -> None:
    print(f"Mode {calendar_mode}")
    count = 0
    for market_slice in iter_asset_slices(universe.assets, calendar_mode):
        count += 1
        symbols = ", ".join(sorted(market_slice.bars))
        print(f"{market_slice.timestamp.isoformat()} : {symbols}")
    print(f"{count} tranches\n")


def main() -> None:
    manifest_path = Path(__file__).resolve().with_name("portfolio.toml")
    universe = load_universe(manifest_path)
    print(f"{len(universe.assets)} actifs synthétiques chargés\n")
    show_slices(universe, "union")
    show_slices(universe, "intersection")


if __name__ == "__main__":
    main()
