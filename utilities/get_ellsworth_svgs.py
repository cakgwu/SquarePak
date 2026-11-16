"""Download the Squares-in-Squares packing SVGs (Ellsworth catalog) that beat the grid.
Source page: https://kingbird.myphotos.cc/packing/squares.html
Run from your SquarePak folder:  python get_svgs.py
"""
import pathlib, time, urllib.request, urllib.error


BASE = "https://kingbird.myphotos.cc/packing/"
FILES = [
 "square-5.svg",
 "square-10.svg",
 "square-11.svg",
 "square-17.svg",
 "square-18b.svg",
 "square-19.svg",
 "square-26b.svg",
 "square-27.svg",
 "square-28.svg",
 "square-29.svg",
 "square-37.svg",
 "square-38.svg",
 "square-39.svg",
 "square-40.svg",
 "square-41.svg",
 "square-50.svg",
 "square-51.svg",
 "square-52.svg",
 "square-53.svg",
 "square-54.svg",
 "square-55.svg",
 "square-65.svg",
 "square-66.svg",
 "square-67.svg",
 "square-68.svg",
 "square-69.svg",
 "square-70.svg",
 "square-71.svg",
 "square-82.svg",
 "square-83.svg",
 "square-84.svg",
 "square-85b.svg",
 "square-86.svg",
 "square-87.svg",
 "square-88.svg",
 "square-89.svg",
 "square-101.svg",
 "square-102.svg",
 "square-103.svg",
 "square-104.svg",
 "square-105.svg",
 "square-106.svg",
 "square-107.svg",
 "square-108.svg",
 "square-109.svg",
 "square-110.svg",
 "square-122.svg",
 "square-123.svg",
 "square-124.svg",
 "square-125.svg",
 "square-126.svg",
 "square-127.svg",
 "square-128.svg",
 "square-129.svg",
 "square-130.svg",
 "square-131.svg",
 "square-132.svg",
 "square-145.svg",
 "square-146.svg",
 "square-149.svg",
 "square-150.svg",
 "square-151.svg",
 "square-152.svg",
 "square-153.svg",
 "square-154.svg",
 "square-155.svg",
 "square-156.svg",
 "square-170b.svg",
 "square-171.svg",
 "square-172.svg",
 "square-173.svg",
 "square-174.svg",
 "square-175.svg",
 "square-176.svg",
 "square-177.svg",
 "square-178.svg",
 "square-179.svg",
 "square-180.svg",
 "square-181.svg",
 "square-182.svg",
 "square-197.svg",
 "square-198.svg",
 "square-199.svg",
 "square-200.svg",
 "square-201.svg",
 "square-202.svg",
 "square-203a.svg",
 "square-204.svg",
 "square-205.svg",
 "square-206.svg",
 "square-207.svg",
 "square-208.svg",
 "square-209.svg",
 "square-210.svg",
 "square-226.svg",
 "square-227.svg",
 "square-228.svg",
 "square-229.svg",
 "square-230.svg",
 "square-231.svg",
 "square-234.svg",
 "square-235.svg",
 "square-236.svg",
 "square-237.svg",
 "square-238.svg",
 "square-239.svg",
 "square-240.svg",
 "square-241.svg",
 "square-257a.svg",
 "square-258.svg",
 "square-259.svg",
 "square-260b.svg",
 "square-261.svg",
 "square-262.svg",
 "square-263.svg",
 "square-266.svg",
 "square-267.svg",
 "square-268.svg",
 "square-269.svg",
 "square-270.svg",
 "square-271.svg",
 "square-272.svg",
 "square-273.svg",
 "square-292.svg",
 "square-293.svg",
 "square-294.svg",
 "square-297.svg",
 "square-298.svg",
 "square-299.svg",
 "square-300.svg",
 "square-301.svg",
 "square-302.svg",
 "square-303.svg",
 "square-304.svg",
 "square-305.svg",
 "square-306.svg",
 "square-307.svg",
 "square-626.svg"
]

def fetch(name, dest, tries=4):
    req = urllib.request.Request(BASE + name, headers={"User-Agent": "SquarePak-research-downloader"})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                dest.write_bytes(r.read())
            return True
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = int(e.headers.get("Retry-After", 60 * (attempt + 1)))
                print(f"  429 on {name}, waiting {wait}s")
                time.sleep(wait)
            else:
                print("missing", name, e); return False
    return False

out = pathlib.Path(r"E:\PycharmProjects\SquarePak\utilities\ellsworth"); out.mkdir(parents=True, exist_ok=True)
for name in FILES:
    dest = out / name
    if dest.exists() and dest.stat().st_size > 0:
        continue
    print("ok     " if fetch(name, dest) else "gave up", name)
    time.sleep(5)