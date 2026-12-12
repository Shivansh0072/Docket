import calendar
import os
import random
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"
COLS = (
    "unique_key,created_date,closed_date,agency,agency_name,complaint_type,"
    "descriptor,status,borough,incident_zip,location_type,latitude,longitude"
)
TOKEN = os.getenv("NYC_APP_TOKEN")
ROWS_PER_DAY = 560
SEED = 42


def get_rows(params):
    headers = {"X-App-Token": TOKEN} if TOKEN else {}
    for attempt in range(1, 6):
        try:
            r = requests.get(URL, params=params, headers=headers, timeout=120)
            r.raise_for_status()
            return r.json()
        except (requests.exceptions.RequestException, ValueError) as e:
            wait = 10 * attempt
            print(f"  Attempt {attempt} failed ({type(e).__name__}). "
                  f"Retrying in {wait}s...")
            time.sleep(wait)
    raise RuntimeError(f"Request failed: {params['$where']}")


def fetch_day(year, month, day, rng):
    where = (
        f"created_date between '{year}-{month:02d}-{day:02d}T00:00:00' "
        f"and '{year}-{month:02d}-{day:02d}T23:59:59'"
    )
    # Start at a random point in the day so we don't only get early-morning rows
    for offset in (rng.randint(0, 4500), 0):
        params = {
            "$select": COLS,
            "$where": where,
            "$order": "unique_key",
            "$limit": ROWS_PER_DAY,
            "$offset": offset,
        }
        rows = get_rows(params)
        if rows:
            return pd.DataFrame(rows)
    return pd.DataFrame()


def main(year=2024):
    raw = Path("data/raw")
    raw.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    frames = []
    for month in range(1, 13):
        part = raw / f"_month_{month:02d}.parquet"
        if part.exists():
            print(f"Month {month:02d}: already downloaded, skipping")
            frames.append(pd.read_parquet(part))
            continue

        print(f"Month {month:02d}: downloading day by day...")
        days = calendar.monthrange(year, month)[1]
        daily = [fetch_day(year, month, d, rng) for d in range(1, days + 1)]
        df = pd.concat(daily, ignore_index=True)
        df.to_parquet(part, index=False)
        print(f"  Saved {len(df):,} rows")
        frames.append(df)

    full = pd.concat(frames, ignore_index=True)
    full.to_parquet(raw / f"nyc311_{year}.parquet", index=False)
    print(f"Final dataset: {len(full):,} rows")


if __name__ == "__main__":
    main()