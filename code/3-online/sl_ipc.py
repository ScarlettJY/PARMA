"""Messages between the controller and a model worker, over a pair of pipes.

One message = 4 bytes (length of the header) + a JSON header + the raw bytes of the arrays the header lists. Arrays travel as
dtype / shape / bytes, so the two sides may run different numpy versions (the workers live in the tracking environment, the
controller in the selector's). Needs numpy only.
"""
from __future__ import annotations

import json, os, select, struct

import numpy as np


class Closed(Exception):
    """the other side closed its end of the pipe"""


class Channel:
    def __init__(self, fd_in, fd_out):
        self.fd_in, self.fd_out = int(fd_in), int(fd_out)

    def send(self, msg, arrays=None):
        arrays = {k: np.ascontiguousarray(v) for k, v in (arrays or {}).items()}
        head = json.dumps({'msg': msg, 'arrays': [[k, v.dtype.str, list(v.shape), v.nbytes] for k, v in arrays.items()]}).encode()
        data = struct.pack('<I', len(head)) + head + b''.join(v.tobytes() for v in arrays.values())
        view = memoryview(data)
        while view:
            view = view[os.write(self.fd_out, view):]

    def _read(self, n):
        parts = []
        while n:
            b = os.read(self.fd_in, min(n, 1 << 20))
            if not b:
                raise Closed()
            parts.append(b); n -= len(b)
        return b''.join(parts)

    def poll(self, seconds):
        return bool(select.select([self.fd_in], [], [], seconds)[0])

    def recv(self):
        """(message, {name: array}); raises Closed when the other side is gone"""
        head = json.loads(self._read(struct.unpack('<I', self._read(4))[0]))
        arrays = {}
        for name, dtype, shape, nbytes in head['arrays']:
            arrays[name] = np.frombuffer(self._read(nbytes), dtype=np.dtype(dtype)).reshape(shape).copy()
        return head['msg'], arrays
