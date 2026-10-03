"""Step 1: the GroupLens MovieLens 1M data set: 1,000,209 ratings of 3,706 movies by 6,040 users who joined MovieLens in 2000.

    ./venv/bin/python download.py   -> data/ratings.dat  movies.dat  users.dat  README, results/pull.json

GroupLens Research, University of Minnesota (grouplens.org/datasets/movielens/1m/). Licence, from the data set's README: it may be used for any research purposes, without stating or implying an endorsement by the University of Minnesota
or GroupLens, with the data set acknowledged (F. Maxwell Harper and Joseph A. Konstan, 2015, "The MovieLens Datasets: History and Context", ACM TiiS 5(4), Article 19, doi 10.1145/2827872); it may not be redistributed without separate
permission and may not be used for commercial or revenue-bearing purposes without permission. So none of it is committed, this project is a non-commercial portfolio piece, and only counts and rankings are published.
ratings.dat: UserID::MovieID::Rating::Timestamp; movies.dat: MovieID::Title::Genres (latin-1 text); users.dat: UserID::Gender::Age::Occupation::Zip-code. About 6 MB zipped.
"""
import hashlib
import io
import json
import ssl
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

import certifi

HERE = Path(__file__).parent
URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
CTX = ssl.create_default_context(cafile=certifi.where())


def main():
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "results").mkdir(exist_ok=True)
    blob = urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "research-portfolio (Rishit Raj Mathur)"}), context=CTX, timeout=300).read()
    z = zipfile.ZipFile(io.BytesIO(blob)); info = {"pulled": date.today().isoformat(), "url": URL, "zip_bytes": len(blob), "zip_sha256": hashlib.sha256(blob).hexdigest(), "files": {}}
    for name in ("ratings.dat", "movies.dat", "users.dat", "README"):
        raw = z.read(f"ml-1m/{name}"); (HERE / "data" / name).write_bytes(raw); info["files"][name] = {"bytes": len(raw), "rows": len(raw.splitlines()), "sha256": hashlib.sha256(raw).hexdigest()}
    (HERE / "results" / "pull.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({k: v["rows"] for k, v in info["files"].items()}))


if __name__ == "__main__":
    main()
