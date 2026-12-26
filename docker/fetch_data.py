#!/usr/bin/env python3
"""Fetch complete EuRoC MAV rosbags and the HPatches sequences.

EuRoC (doi 10.3929/ethz-b-000690084) is published by the ETH Research Collection as large
zip files, one per environment (6 to 13 GB). This script downloads only the compressed
bytes of the requested bags with HTTP range requests, from a Hugging Face mirror of the
same zip files (the ETH server allows about 25 kB/s per connection), and inflates them.
Offsets, sizes and CRC-32 values below were read from the index of the ETH originals, so
the check at the end proves that each bag is the original one.
HPatches comes from the authors' own Hugging Face repository.
Standard library only.

usage: python3 fetch_data.py <data_dir> [name ...]     (safe to interrupt and run again)
names: the sequences in BAGS below, or hpatches; default: the four bags of the demo
"""
import concurrent.futures
import pathlib
import sys
import time
import urllib.request
import zipfile
import zlib

HUB = "https://huggingface.co/datasets/"
EUROC = HUB + "GlowBond/EuRoC_MAV_Dataset/resolve/main/{}.zip"
HPATCHES = HUB + "vbalnt/hpatches/resolve/main/hpatches-sequences-release.zip"
HPATCHES_SIZE = 1279545572
# name: (zip file, offset of the local header, compressed size, size, CRC-32)
BAGS = {
    "MH_01_easy": ("machine_hall", 6533473553, 2038963597, 2673818914, 0xa4de9033),
    "MH_05_difficult": ("machine_hall", 1685, 1062182474, 1650601827, 0xacb545ae),
    "V1_02_medium": ("vicon_room1", 161, 872423011, 1251654819, 0x540b042f),
    "V1_03_difficult": ("vicon_room1", 4199518130, 1041536762, 1572354176, 0xf7d11cdc),
    "V2_02_medium": ("vicon_room2", 898305866, 1190645389, 1707681870, 0x100002d3),
}
DEFAULT = ("V1_03_difficult", "MH_05_difficult", "V2_02_medium", "MH_01_easy")
BLOCK = 16 << 20
THREADS = 4


def read_range(url, first, last):
    """Return the bytes first..last of url."""
    for attempt in range(12):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"})
            with urllib.request.urlopen(req, timeout=60) as res:  # nosec B310 (https URL)
                body = res.read()
            if len(body) == last - first + 1:
                return body
            print("  short answer, retrying", flush=True)
        except OSError as err:
            print(f"  {err}, retrying", flush=True)
        time.sleep(3 * (attempt + 1))
    raise SystemExit("[fetch] the server kept failing; run the script again to resume")


def download(url, start, size, folder):
    """Download size bytes from start in blocks; return the block files in order."""
    folder.mkdir(parents=True, exist_ok=True)
    spans = [(i, min(i + BLOCK, size)) for i in range(0, size, BLOCK)]
    paths = [folder / f"{i:012d}" for i, _ in spans]

    def job(number):
        first, end = spans[number]
        path = paths[number]
        if path.exists() and path.stat().st_size == end - first:
            return
        temp = path.with_suffix(".tmp")
        temp.write_bytes(read_range(url, start + first, start + end - 1))
        temp.rename(path)

    with concurrent.futures.ThreadPoolExecutor(THREADS) as pool:
        for done, _ in enumerate(pool.map(job, range(len(spans))), 1):
            if done % 16 == 0:
                print(f"[fetch] {folder.name}: {done}/{len(spans)} blocks", flush=True)
    return paths


def clean(folder, paths):
    """Remove the block files."""
    for path in paths:
        path.unlink()
    folder.rmdir()


def fetch_bag(name, out):
    """Download and check one bag."""
    target = out / f"{name}.bag"
    if target.exists():
        print(f"[fetch] {target} is already there")
        return
    archive, offset, packed, size, crc = BAGS[name]
    url = EUROC.format(archive)
    head = read_range(url, offset, offset + 29)
    start = offset + 30 + int.from_bytes(head[26:28], "little") \
        + int.from_bytes(head[28:30], "little")
    folder = out / f"{name}.parts"
    paths = download(url, start, packed, folder)
    temp, got_crc, got_size = out / f"{name}.tmp", 0, 0
    inflater = zlib.decompressobj(-15)
    with open(temp, "wb") as bag:
        for path in paths:
            data = inflater.decompress(path.read_bytes())
            got_crc, got_size = zlib.crc32(data, got_crc), got_size + len(data)
            bag.write(data)
        data = inflater.flush()
        got_crc, got_size = zlib.crc32(data, got_crc), got_size + len(data)
        bag.write(data)
    if (got_size, got_crc) != (size, crc):
        raise SystemExit(f"[fetch] {name}: wrong size or CRC; delete {folder} and try again")
    temp.rename(target)
    clean(folder, paths)
    print(f"[fetch] {target}: {size / 1e9:.2f} GB, CRC-32 equal to the ETH original", flush=True)


def fetch_hpatches(out):
    """Download HPatches and unpack it (zipfile checks every CRC)."""
    target = out / "hpatches-sequences-release"
    if target.exists():
        print(f"[fetch] {target} is already there")
        return
    folder = out / "hpatches.parts"
    paths = download(HPATCHES, 0, HPATCHES_SIZE, folder)
    archive = out / "hpatches.zip"
    with open(archive, "wb") as stream:
        for path in paths:
            stream.write(path.read_bytes())
    temp = out / "hpatches.tmp"
    with zipfile.ZipFile(archive) as packed:
        packed.extractall(temp)
    found = next(p for p in temp.rglob("v_adam") if p.is_dir() and "__MACOSX" not in p.parts)
    found.parent.rename(target)
    archive.unlink()
    temp.rmdir()
    clean(folder, paths)
    print(f"[fetch] {target}: {sum(1 for p in target.iterdir() if p.is_dir())} sequences")


def main():
    """Fetch what the command line names."""
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[2:] or DEFAULT:
        if name == "hpatches":
            fetch_hpatches(out)
        else:
            fetch_bag(name, out)


if __name__ == "__main__":
    main()
