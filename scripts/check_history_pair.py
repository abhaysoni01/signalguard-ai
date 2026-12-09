"""Inspect two local licensed CSVs before importing either series. No network calls."""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.data.csv_provider import CsvMarketDataProvider


def inspect(path):
    if path.stat().st_size > 1_800_000:
        raise ValueError(f"{path.name} exceeds the CSV import size limit")
    bars = CsvMarketDataProvider._parse_csv(path.read_text(encoding="utf-8-sig"))
    return {bar.timestamp.date() for bar in bars}, bars[0].adjusted_close is not None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--cutoff", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    stock, adjusted_stock = inspect(args.stock)
    benchmark, adjusted_benchmark = inspect(args.benchmark)
    common = stock & benchmark
    if max(stock | benchmark) > args.cutoff:
        parser.error("history extends beyond the supplied cutoff")
    if not common or adjusted_stock != adjusted_benchmark:
        parser.error("series need common sessions and matching adjustment basis")
    print(json.dumps({"common_sessions": len(common), "first_common": str(min(common)),
                      "last_common": str(max(common)), "days_behind_cutoff": (args.cutoff - max(common)).days,
                      "stock_only_dates": sorted(map(str, stock - benchmark)),
                      "benchmark_only_dates": sorted(map(str, benchmark - stock)),
                      "basis": "adjusted_close" if adjusted_stock else "close"}))


if __name__ == "__main__":
    main()
