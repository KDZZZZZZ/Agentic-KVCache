import gzip
import json


class Recorder:
    def __init__(self, path=None):
        self.rows = []
        self.sequence = 0
        self.file = gzip.open(path, "xt", encoding="utf8", compresslevel=2) if path else None

    def emit(self, kind, at, version, **kw):
        e = dict(kind=kind, at=at, version=version, seq=self.sequence, **kw)
        self.sequence += 1
        if self.file:
            self.file.write(json.dumps(e, separators=(",", ":"), allow_nan=False) + "\n")
        else:
            self.rows.append(e)
        return e

    def close(self):
        if self.file:
            self.file.close()


def events(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        for seq, line in enumerate(stream):
            e = json.loads(line)
            if seq != e["seq"]:
                raise ValueError("missing receipt")
            yield e
