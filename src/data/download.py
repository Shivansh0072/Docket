import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"
COLS = (
    "unique_key,created_date,closed_date,agency,agency_name,complaint_type,"
    "descriptor,status,borough,incident_zip,location_type,latitude,longitude"
)


def download(start, end, max_rows=200_000, page=50_000,
             out="data/raw/nyc311_2024.parquet"):
    rows, offset = [], 0
    where = f"created_date between '{start}T00:00:00' and '{end}T23:59:59'"

    while offset < max_rows:
        params = {
            "$select": COLS,
            "$where": where,
            "$order": "unique_key",
            "$limit": page,
            "$offset": offset,
        }
        r = requests.get(URL, params=params, timeout=120)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        offset += page
        print(f"{len(rows):,} rows downloaded")
        time.sleep(1)

    df = pd.DataFrame(rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Saved {len(df):,} rows to {out}")
    return df


if __name__ == "__main__":
    import calendar

    frames = []
    for month in range(1, 13):
        last = calendar.monthrange(2024, month)[1]
        df_m = download(
            f"2024-{month:02d}-01",
            f"2024-{month:02d}-{last}",
            max_rows=17_000,
            page=17_000,
            out=f"data/raw/_tmp_{month:02d}.parquet",
        )
        frames.append(df_m)

    full = pd.concat(frames, ignore_index=True)
    full.to_parquet("data/raw/nyc311_2024.parquet", index=False)
    print(f"Final dataset: {len(full):,} rows")