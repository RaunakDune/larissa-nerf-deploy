"""List or extract members of a remote zip using HTTP range requests.

    python remote_zip.py URL list [prefix]
    python remote_zip.py URL get OUTDIR member [member ...]   (or @file with one member per line)

The central directory is read once; each member is then fetched with one range request.
"""
import io, os, struct, sys, zipfile, zlib, urllib.request, concurrent.futures as cf


def http_range(url, a, b):
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception:
            if attempt == 5:
                raise


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos
    def read(self, n=-1):
        if n is None or n < 0: n = self.size - self.pos
        if n == 0 or self.pos >= self.size: return b""
        data = http_range(self.url, self.pos, min(self.size, self.pos + n) - 1)
        self.pos += len(data)
        return data
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)


def fetch(url, info, out):
    dest = os.path.join(out, info.filename)
    if os.path.exists(dest):
        return info.filename
    head = http_range(url, info.header_offset, info.header_offset + 29)
    sig, *_, nlen, xlen = struct.unpack("<IHHHHHIIIHH", head)
    assert sig == 0x04034B50, info.filename
    start = info.header_offset + 30 + nlen + xlen
    raw = http_range(url, start, start + info.compress_size - 1)
    if info.compress_type == zipfile.ZIP_DEFLATED:
        raw = zlib.decompress(raw, -15)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"unsupported compression {info.compress_type}")
    assert len(raw) == info.file_size and zlib.crc32(raw) == info.CRC, info.filename
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest + ".part", "wb") as f:
        f.write(raw)
    os.replace(dest + ".part", dest)
    return info.filename


if __name__ == "__main__":
    url, cmd = sys.argv[1], sys.argv[2]
    z = zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(url), buffer_size=1 << 22))
    if cmd == "list":
        pre = sys.argv[3] if len(sys.argv) > 3 else ""
        for i in z.infolist():
            if i.filename.startswith(pre):
                print(i.filename, i.file_size, i.compress_size)
        sys.exit()
    out = sys.argv[3]
    names = []
    for a in sys.argv[4:]:
        names += open(a[1:]).read().split() if a.startswith("@") else [a]
    idx = {i.filename: i for i in z.infolist()}
    with cf.ThreadPoolExecutor(int(os.environ.get("THREADS", "8"))) as ex:
        for k, n in enumerate(ex.map(lambda n: fetch(url, idx[n], out), names)):
            if k % 200 == 0:
                print("got", k + 1, "of", len(names), n, flush=True)
    print("done", len(names), flush=True)
