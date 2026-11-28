"""
io/trajectory.py — trajectory frames for PFF runs (P6-0): DCD + PDB topology.

DCD in the CHARMM/NAMD layout that VMD and MDAnalysis read (little-endian
Fortran records):
    header  84-byte record 'CORD' + 20 int32 (ICNTRL): [0] frames, [1] first
            step, [2] steps between frames, [3] last step, [9] the time step
            as float32 in AKMA units (48.88821 fs), [10] = 1 (a unit cell per
            frame), [19] = 24 (CHARMM version)
            title record (2 x 80 characters), atom-count record
    frame   unit cell (6 float64: A, cos gamma, B, cos beta, cos alpha, C),
            then X, Y, Z records (natom float32 each)
The frame count in the header is rewritten after every write, so a run that
stops early leaves a readable file.

write_pdb(path, x, box, names, resnames, resids, elements): the matching
topology (CRYST1 + ATOM lines; serials and residue numbers wrap at 99999 /
9999 as PDB requires).
"""
from __future__ import annotations
import struct
import numpy as np

AKMA_FS = 48.88821


class DCDWriter:
    def __init__(self, path, natom, dt_fs, nsavc, istart=0, title='GOMD trajectory'):
        self.path = path
        self.natom = int(natom)
        self.nsavc = int(nsavc)
        self.istart = int(istart)
        self.nframes = 0
        self.f = open(path, 'wb')
        icntrl = [0] * 20
        icntrl[1] = self.istart
        icntrl[2] = self.nsavc
        icntrl[10] = 1
        icntrl[19] = 24
        hdr = bytearray(b'CORD' + struct.pack('<20i', *icntrl))
        struct.pack_into('<f', hdr, 4 + 9 * 4, float(dt_fs) / AKMA_FS)
        self._rec(bytes(hdr))
        t1 = f"{title}"[:80].ljust(80).encode('ascii', 'replace')
        t2 = f"natom {self.natom}, dt {dt_fs:g} fs, every {self.nsavc} steps".ljust(80).encode('ascii')
        self._rec(struct.pack('<i', 2) + t1 + t2)
        self._rec(struct.pack('<i', self.natom))
        self.f.flush()

    def _rec(self, payload):
        n = len(payload)
        self.f.write(struct.pack('<i', n)); self.f.write(payload); self.f.write(struct.pack('<i', n))

    def write(self, x, box):
        x = np.asarray(x, np.float32)
        if x.shape != (self.natom, 3):
            raise ValueError(f"frame shape {x.shape}, expected ({self.natom}, 3)")
        A, B, C = (float(v) for v in np.asarray(box).reshape(3))
        self._rec(struct.pack('<6d', A, 0.0, B, 0.0, 0.0, C))
        for k in range(3):
            self._rec(np.ascontiguousarray(x[:, k]).astype('<f4').tobytes())
        self.nframes += 1
        pos = self.f.tell()
        self.f.seek(8); self.f.write(struct.pack('<i', self.nframes))
        self.f.seek(20); self.f.write(struct.pack('<i', self.istart + (self.nframes - 1) * self.nsavc))
        self.f.seek(pos)
        self.f.flush()

    def close(self):
        if self.f is not None:
            self.f.close(); self.f = None


def read_dcd(path):
    """(frames (n, natom, 3) float32, cells (n, 6) float64, header dict)."""
    with open(path, 'rb') as f:
        data = f.read()
    off = 0

    def rec():
        nonlocal off
        n = struct.unpack_from('<i', data, off)[0]
        p = data[off + 4: off + 4 + n]
        if struct.unpack_from('<i', data, off + 4 + n)[0] != n:
            raise ValueError(f"{path}: corrupt record at byte {off}")
        off += n + 8
        return p
    h = rec()
    if h[:4] != b'CORD':
        raise ValueError(f"{path}: not a DCD file")
    icntrl = struct.unpack('<20i', h[4:84])
    dt = round(struct.unpack_from('<f', h, 4 + 36)[0] * AKMA_FS, 6)     # float32 in the header
    rec()                                           # title
    natom = struct.unpack('<i', rec())[0]
    frames, cells = [], []
    fb = 56 + 3 * (8 + 4 * natom)                   # one frame: cell record + x, y, z records
    while off + fb <= len(data):                    # a file still being written: complete frames only
        cells.append(struct.unpack('<6d', rec()))
        xyz = [np.frombuffer(rec(), '<f4') for _ in range(3)]
        frames.append(np.stack(xyz, axis=1))
    return (np.asarray(frames, np.float32).reshape(-1, natom, 3), np.asarray(cells),
            {'nframes_header': icntrl[0], 'istart': icntrl[1], 'nsavc': icntrl[2],
             'dt_fs': dt, 'natom': natom, 'unitcell': icntrl[10], 'charmm': icntrl[19]})


def write_pdb(path, x, box, names, resnames, resids, elements, title='GOMD topology'):
    x = np.asarray(x, float)
    with open(path, 'w') as fh:
        fh.write(f"REMARK   {title}\n")
        a, b, c = (float(v) for v in np.asarray(box).reshape(3))
        fh.write(f"CRYST1{a:9.3f}{b:9.3f}{c:9.3f}{90.0:7.2f}{90.0:7.2f}{90.0:7.2f} P 1           1\n")
        for i in range(len(x)):
            nm = str(names[i])[:4]
            nm = f" {nm:<3s}" if len(nm) < 4 else nm
            el = str(elements[i])[:2]
            # columns: serial 7-11, name 13-16, resName 18-21, chain 22, resSeq 23-26,
            # x/y/z 31-54, occupancy 55-60, B 61-66, element 77-78
            fh.write(f"ATOM  {(i + 1) % 100000:5d} {nm:4s} {str(resnames[i])[:4]:<4s} "
                     f"{int(resids[i]) % 10000:4d}    {x[i, 0]:8.3f}{x[i, 1]:8.3f}{x[i, 2]:8.3f}"
                     f"{1.0:6.2f}{0.0:6.2f}          {el:>2s}\n")
        fh.write("END\n")
