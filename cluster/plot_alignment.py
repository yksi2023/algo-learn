"""Plot deep linear baselines and summarize same-layer alignment with SGD."""

import argparse
import csv
from pathlib import Path

import plot_deep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    root = Path("records") / parser.parse_args().run_id
    records = ["--records", str(root)]
    rows = []
    for step in ("200000000", "300000000", "400000000"):
        for group in ("raw", "mix01"):
            plot_deep.main([*records, "--run-id", group, "--sgd-run-id", "baselines", "--step", step])
            with (root / group / "figures" / step / "comparisons.csv").open() as table:
                # Only the learning rule changes within each of the 14 pairs.
                rows.extend(dict(step=step, group=group, **row)
                            for row in csv.DictReader(table) if row["varied"] == "rule")

    with (root / "summary.csv").open("w", newline="") as table:
        writer = csv.DictWriter(table, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    if (root / "baselines/L2H64/dense").is_dir():
        plot_deep.main([*records, "--run-id", "baselines", "--step", "200000000"])


if __name__ == "__main__":
    main()
