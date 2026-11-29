#!/usr/bin/env python3
"""Download the public network datasets used in the reproduction.

Everything is stored under 1/data/raw/ (git-ignored).  Sources:
  * SNAP (https://snap.stanford.edu/data)        - Internet AS maps, WWW, p2p, roads, social ...
  * Netzschleuder (https://networks.skewed.de)   - 9/11 network, power grid, food webs, ...
Run:  python scripts/fetch_data.py [--small]     (--small skips files > ~20 MB)
"""
import argparse
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data", "raw")

SNAP = "https://snap.stanford.edu/data/"
NS = "https://networks.skewed.de/net/{name}/files/{net}.csv.zip"

# (file on SNAP, is_large)
SNAP_FILES = [
    ("as-733.tar.gz", False),            # daily AS graphs Nov 1997 - Jan 2000 (Albert et al. Internet map)
    ("as20000102.txt.gz", False),
    ("web-NotreDame.txt.gz", False),     # nd.edu WWW sample, 325,729 nodes
    ("web-Stanford.txt.gz", False),
    ("oregon1_010331.txt.gz", False), ("oregon1_010526.txt.gz", False),
    ("oregon2_010331.txt.gz", False), ("oregon2_010526.txt.gz", False),
    ("p2p-Gnutella04.txt.gz", False), ("p2p-Gnutella05.txt.gz", False),
    ("p2p-Gnutella06.txt.gz", False), ("p2p-Gnutella08.txt.gz", False),
    ("p2p-Gnutella09.txt.gz", False), ("p2p-Gnutella24.txt.gz", False),
    ("p2p-Gnutella25.txt.gz", False), ("p2p-Gnutella30.txt.gz", False),
    ("p2p-Gnutella31.txt.gz", False),
    ("roadNet-CA.txt.gz", True), ("roadNet-PA.txt.gz", True), ("roadNet-TX.txt.gz", True),
    ("email-Enron.txt.gz", False), ("email-EuAll.txt.gz", False),
    ("wiki-Talk.txt.gz", True),
    ("soc-Epinions1.txt.gz", False),
    ("soc-Slashdot0811.txt.gz", False), ("soc-Slashdot0902.txt.gz", False),
    ("twitter_combined.txt.gz", False),
    ("wiki-Vote.txt.gz", False),
    ("bigdata/communities/com-youtube.ungraph.txt.gz", True),
]

# (dataset name on Netzschleuder, network name inside the dataset)
NS_FILES = [
    ("terrorists_911", "terrorists_911"),
    ("power", "power"),
    ("celegansneural", "celegansneural"),
    ("openflights", "openflights"),
    ("us_airports", "top500_2002"), ("us_airports", "bts_2010"),
    ("foodweb_little_rock", "foodweb_little_rock"),
    ("ecoli_transcription", "v1.0"),
    ("yeast_transcription", "yeast_transcription"),
    ("iscas89_circuits", "s420.1"), ("iscas89_circuits", "s838.1"),
] + [("foodweb_ulanowicz", n) for n in (
    "chesapeake ches_lower ches_middle ches_upper crystal_control crystal_delta everglades "
    "maspalomas michigan mondego narragansett rhode stmarks baydry baywet cypdry cypwet "
    "gramdry gramwet mangdry mangwet").split()]


def fetch(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return "cached"
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (homework reproduction)"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dest)
    return "%.1f MB" % (os.path.getsize(dest) / 1e6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", action="store_true", help="skip the large files")
    args = ap.parse_args()
    os.makedirs(os.path.join(RAW, "snap"), exist_ok=True)
    os.makedirs(os.path.join(RAW, "ns"), exist_ok=True)
    failed = []
    for name, net in NS_FILES:
        dest = os.path.join(RAW, "ns", f"{name}__{net}.csv.zip")
        try:
            print(f"{name}/{net}: {fetch(NS.format(name=name, net=net), dest)}", flush=True)
        except Exception as e:  # keep going, report at the end
            failed.append((name, net, repr(e)))
    for name, large in SNAP_FILES:
        if large and args.small:
            continue
        dest = os.path.join(RAW, "snap", os.path.basename(name))
        try:
            print(f"{name}: {fetch(SNAP + name, dest)}", flush=True)
        except Exception as e:
            failed.append((name, "", repr(e)))
    if failed:
        print("FAILED downloads:", file=sys.stderr)
        for f in failed:
            print("  ", f, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
