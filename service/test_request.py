"""Usage: python service/test_request.py http://127.0.0.1:8000 [holdout_inputs.csv]
Checks GET /health, then (if a CSV is given) sends sample rows to POST /predict and POST /decide."""
import csv
import json
import sys
import urllib.request

base = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
print("health:", urllib.request.urlopen(base + "/health", timeout=10).read().decode())
if len(sys.argv) < 3:
    print("To test /predict and /decide, pass your pack's holdout_inputs.csv as the second argument.")
    raise SystemExit(0)

rows = []
with open(sys.argv[2], encoding="utf-8-sig") as f:
    for i, r in enumerate(csv.DictReader(f)):
        if i == 20:
            break
        rows.append({k: (None if v == "" else v) for k, v in r.items()})

for endpoint, payload in [("/predict", rows[:5]), ("/decide", rows)]:
    req = urllib.request.Request(
        base + endpoint,
        data=json.dumps({"records": payload}).encode(),
        headers={"Content-Type": "application/json"},
    )
    resp = urllib.request.urlopen(req, timeout=120).read().decode()
    print(f"{endpoint}:", resp[:600] + ("..." if len(resp) > 600 else ""))
