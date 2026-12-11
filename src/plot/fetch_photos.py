"""Fetch the HDC2021 photographs shown in Figures 1 and 5 without downloading the whole test set.

The test set is four zip files of about 3 GB each on Zenodo (record 5713637, CC BY 4.0). HTTP range
requests read only each zip's central directory and the wanted members (about 60 MB in total): sample 1
at steps 0, 6, 7, 12 and 19, CAM01 and CAM02, saved as cache/photos/step<SS>_<CAM01|CAM02>.tif.
Photographs already present are skipped. fig01_teaser.py and fig05_dataset.py call fetch() when one is missing.

Run: python src/plot/fetch_photos.py   (from the repository root; Python standard library only)
"""
import http.client
import io
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/api/records/5713637/files/{}/content"
GROUPS = {0: "steps_0_to_4", 6: "steps_5_to_9", 7: "steps_5_to_9", 12: "steps_10_to_14", 19: "steps_15_to_19"}
SAMPLE = 1
CAMERAS = {"CAM01": "CAM01_focused", "CAM02": "CAM02_blurred"}
PHOTOS = Path(__file__).resolve().parents[2] / "cache" / "photos"
HEADERS = {"User-Agent": "python-urllib"}
CHUNK = 4 << 20      # bytes per range request
RETRIES = 5          # attempts per request


class HTTPRangeFile(io.RawIOBase):
    """Read-only, seekable file over HTTP that downloads only the byte ranges it is asked for."""

    def __init__(self, url):
        """Resolve the file's final address and size with one HEAD request.

        Args:
            url: address of the file; redirects are resolved here.
        """
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=HEADERS), timeout=60) as r:
            self.url = r.geturl()
            self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def readable(self):
        """Return True: the file is readable."""
        return True

    def seekable(self):
        """Return True: the file is seekable."""
        return True

    def tell(self):
        """Return the current position in bytes."""
        return self.pos

    def seek(self, offset, whence=0):
        """Move the position as io.IOBase.seek does and return it.

        Args:
            offset: byte offset.
            whence: 0 from the start, 1 from the current position, 2 from the end.

        Returns:
            New position in bytes.
        """
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buffer):
        """Fill the buffer from the current position with one range request of at most CHUNK bytes.

        Args:
            buffer: writable buffer.

        Returns:
            Number of bytes read, 0 at the end of the file.

        Raises:
            URLError, IncompleteRead, ConnectionError or TimeoutError after RETRIES failed attempts.
        """
        # small requests, so a dropped connection costs little
        n = min(len(buffer), self.size - self.pos, CHUNK)
        if n <= 0:
            return 0
        headers = {**HEADERS, "Range": f"bytes={self.pos}-{self.pos + n - 1}"}
        # Zenodo connections sometimes close early, so retry with a growing pause
        for attempt in range(RETRIES):
            try:
                with urllib.request.urlopen(urllib.request.Request(self.url, headers=headers), timeout=120) as r:
                    data = r.read()
                break
            except (http.client.IncompleteRead, urllib.error.URLError, ConnectionError, TimeoutError):
                if attempt == RETRIES - 1:
                    raise
                time.sleep(2 * (attempt + 1))
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def photo_path(step, camera):
    """Return the cache path of the photograph of one step and camera.

    Args:
        step: defocus step, 0 to 19.
        camera: "CAM01" (in focus) or "CAM02" (defocused).

    Returns:
        Path under cache/photos/.
    """
    return PHOTOS / f"step{step:02d}_{camera}.tif"


def fetch(steps=tuple(GROUPS)):
    """Download the photographs of the given steps that are not cached yet, both cameras.

    Args:
        steps: defocus steps to fetch, keys of GROUPS.
    """
    PHOTOS.mkdir(parents=True, exist_ok=True)
    for group in sorted({GROUPS[s] for s in steps}):
        wanted = [s for s in steps if GROUPS[s] == group
                  and not all(photo_path(s, c).exists() for c in CAMERAS)]
        if not wanted:
            continue
        # one zip of the test set, read through range requests
        archive = zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(URL.format(group + ".zip")), buffer_size=1 << 20))
        for step in wanted:
            name = f"focusStep_{step}_timesR_size_30_sample_{SAMPLE:04d}.tif"
            for camera, folder in CAMERAS.items():
                member = f"{group}/{folder}/{name}"
                photo_path(step, camera).write_bytes(archive.read(member))
                print("fetched", member)


if __name__ == "__main__":
    fetch()
