import calendar
import os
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


def fetch_month(year, month, max_rows=17_000):
    last_day = calendar.monthrange(year, month)[1]
    where = (
        f"created_date between '{year}-{month:02d}-01T00:00:00' "
        f"and '{year}-{month:02d}-{last_day}T23:59:59'"
    )
    params = {
        "$select": COLS,
        "$where": where,
        "$order": "unique_key",
        "$limit": max_rows,
    }
    headers = {"X-App-Token": TOKEN} if TOKEN else {}

    for attempt in range(1, 6):
        try:
            r = requests.get(URL, params=params, headers=headers, timeout=300)
            r.raise_for_status()
            return pd.DataFrame(r.json())
        except (requests.exceptions.RequestException, ValueError) as e:
            wait = 10 * attempt
            print(f"  Attempt {attempt} failed ({type(e).__name__}). "
                  f"Retrying in {wait}s...")
            time.sleep(wait)
    raise RuntimeError(f"Could not download {year}-{month:02d}")


def main(year=2024):
    raw = Path("data/raw")
    raw.mkdir(parents=True, exist_ok=True)

    frames = []
    for month in range(1, 13):
        part = raw / f"_tmp_{month:02d}.parquet"
        if part.exists():
            print(f"Month {month:02d}: already downloaded, skipping")
            frames.append(pd.read_parquet(part))
            continue
        print(f"Month {month:02d}: downloading...")
        df = fetch_month(year, month)
        df.to_parquet(part, index=False)
        print(f"  Saved {len(df):,} rows")
        frames.append(df)
        time.sleep(1)

    full = pd.concat(frames, ignore_index=True)
    full.to_parquet(raw / f"nyc311_{year}.parquet", index=False)
    print(f"Final dataset: {len(full):,} rows")


if __name__ == "__main__":
    main()