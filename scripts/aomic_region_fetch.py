"""T1w scans (run 1) of 40 subjects of OpenNeuro ds003097 (AOMIC ID1000, CC0), chosen by the SHA-256 of their names.

    python aomic_region_fetch.py DIR
"""
import hashlib
import re
import sys
import urllib.request
from pathlib import Path

S = "https://s3.amazonaws.com/openneuro.org"
out = Path(sys.argv[1])
(out / "t1w").mkdir(parents=True, exist_ok=True)

def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "anyzoom-fetch"}), timeout=120).read()

subs, token = [], ""
while True:
    x = get(f"{S}?list-type=2&delimiter=/&prefix=ds003097/&max-keys=1000{token}").decode()
    subs += re.findall(r"<Prefix>ds003097/(sub-\d+)/</Prefix>", x)
    more = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", x)
    if not more:
        break
    token = "&continuation-token=" + urllib.request.quote(more.group(1))
(out / "dataset_description.json").write_bytes(get(f"{S}/ds003097/dataset_description.json"))
chosen, sums = [], []
for sub in sorted(subs, key=lambda s: hashlib.sha256(("anyzoom-region/" + s).encode()).hexdigest()):
    if len(chosen) == 40:
        break
    name = f"{sub}_run-1_T1w.nii.gz"
    try:
        data = get(f"{S}/ds003097/{sub}/anat/{name}")
    except urllib.error.HTTPError:
        continue
    (out / "t1w" / name).write_bytes(data)
    chosen.append(sub)
    sums.append(f"{hashlib.sha256(data).hexdigest()}  t1w/{name}")
(out / "subjects.txt").write_text("\n".join(chosen) + "\n")
(out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
print(len(subs), "subjects in the dataset;", len(chosen), "fetched")
