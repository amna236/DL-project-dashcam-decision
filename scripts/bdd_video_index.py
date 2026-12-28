"""List the videos inside the official BDD100K video archive without downloading it.

The archive is 1.97 TB, but the server allows partial downloads, so only its
file list (at the end of the zip) is read here.
"""
import io, sys, zipfile, urllib.request, json
from pathlib import Path

URL = "http://128.32.162.150/bdd100k/bdd100k_videos.zip"

class RemoteFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60).headers["Content-Length"])
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]; return self.pos
    def readinto(self, b):
        if self.pos >= self.size: return 0
        end = min(self.pos + len(b), self.size) - 1
        for attempt in range(8):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
                data = urllib.request.urlopen(req, timeout=120).read(); break
            except Exception:
                if attempt == 7: raise
        b[:len(data)] = data; self.pos += len(data); return len(data)

if __name__ == "__main__":
    out = Path(sys.argv[1])
    z = zipfile.ZipFile(io.BufferedReader(RemoteFile(URL), buffer_size=1 << 20))
    rows = [{"name": i.filename, "size": i.file_size, "compress": i.compress_type, "offset": i.header_offset} for i in z.infolist()]
    out.write_text(json.dumps(rows))
    print(len(rows), "entries"); print(rows[:3]); print(rows[-3:])
