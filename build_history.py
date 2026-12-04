"""Build customer_history.csv (customer_id,completed_trips) for policy.py.
python build_history.py <your_CairoGo_pack_folder>
completed_trips = number of requests of that customer with request_failed == 0 in trips.csv + recent_labelled.csv."""
import os
import sys
import pandas as pd


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python build_history.py <your_CairoGo_pack_folder>")
    pack = sys.argv[1]
    trips = pd.read_csv(os.path.join(pack, "trips.csv"), usecols=["customer_id", "request_failed"])
    recent = pd.read_csv(os.path.join(pack, "recent_labelled.csv"), usecols=["customer_id", "request_failed"])
    combined = pd.concat([trips, recent], ignore_index=True)
    completed = combined[combined["request_failed"] == 0]
    counts = (
        completed.groupby("customer_id")
        .size()
        .rename("completed_trips")
        .reset_index()
        .sort_values("customer_id")
    )
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "customer_history.csv")
    counts.to_csv(out_path, index=False)
    print(f"wrote customer_history.csv ({len(counts)} customers)")


if __name__ == "__main__":
    main()
