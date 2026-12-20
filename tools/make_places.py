"""Build photo_organizer/data/places.tsv.gz from Natural Earth (public domain).

Download these three files from https://github.com/nvkelso/natural-earth-vector (geojson folder) and run:
    python tools/make_places.py ne_10m_populated_places.geojson ne_10m_admin_1_states_provinces.geojson \
        ne_10m_admin_0_countries.geojson

The output has one line per place: kind (P = city or town, A = province or state), country code (ISO 3166-1
alpha-3), latitude, longitude and the Korean name, plus one C line per country with its Korean name. The
program only looks up the nearest name for a photo's location on this PC; nothing is sent anywhere.
"""
import gzip
import json
import os
import sys

# Shorter everyday names where Natural Earth uses the formal one.
COUNTRY_NAMES = {
    "KOR": "한국", "PRK": "북한", "CHN": "중국", "TWN": "대만", "USA": "미국", "GBR": "영국", "RUS": "러시아",
    "HKG": "홍콩", "MAC": "마카오", "VNM": "베트남", "LAO": "라오스", "CZE": "체코", "NLD": "네덜란드",
}


def short(name: str) -> str:
    for suffix in ("특별자치시", "특별자치도", "특별시", "광역시"):
        if name.endswith(suffix) and len(name) > len(suffix) + 1:
            return name[:-len(suffix)]
    if name.endswith("시") and len(name) >= 3 and not name.endswith("시시"):
        return name[:-1]
    return name


def main(pp, a1, a0, out):
    rows = []
    for f in json.load(open(pp, encoding="utf-8"))["features"]:
        p = f["properties"]
        name = (p.get("NAME_KO") or "").strip()
        if name:
            rows.append(("P", p["ADM0_A3"], round(p["LATITUDE"], 4), round(p["LONGITUDE"], 4), short(name)))
    for f in json.load(open(a1, encoding="utf-8"))["features"]:
        p = f["properties"]
        name = (p.get("name_ko") or "").strip()
        if name and p.get("latitude") is not None:
            rows.append(("A", p["adm0_a3"], round(p["latitude"], 4), round(p["longitude"], 4), name))
    countries = {}
    for f in json.load(open(a0, encoding="utf-8"))["features"]:
        p = f["properties"]
        code, name = p.get("ADM0_A3"), (p.get("NAME_KO") or "").strip()
        if code and name:
            countries[code] = COUNTRY_NAMES.get(code, name)
    for code, name in COUNTRY_NAMES.items():
        countries.setdefault(code, name)
    lines = ["\t".join(map(str, r)) for r in rows]
    lines += [f"C\t{code}\t\t\t{name}" for code, name in sorted(countries.items())]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8", compresslevel=9) as fh:
        fh.write("# Made with Natural Earth. Free vector and raster map data @ naturalearthdata.com\n")
        fh.write("\n".join(lines) + "\n")
    print(len(rows), "places,", len(countries), "countries ->", out)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    main(*sys.argv[1:4], os.path.join(here, "..", "photo_organizer", "data", "places.tsv.gz"))
