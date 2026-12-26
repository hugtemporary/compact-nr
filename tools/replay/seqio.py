"""Read and write frame sequences in the in-game capture format (shared by make_seq.py and replay.py).

    <folder>/seq-<first frame number, 6 digits>/
      meta.json       {"width","height","mv_width","mv_height","mv_format":"rg16f"|"rg32f","frames","motion_sign",
                       "split","notes"}
      frames.jsonl    one object per line: {"i","frame","reset","motion","motion_scale_x","motion_scale_y"}
                      or {"i":k,"skipped":true}
      f0000.in.rgba   width*height*4 bytes, RGBA, top to bottom
      f0000.out.rgba  same: what the network gave back in game (optional)
      f0000.mv        mv_width*mv_height*2 values (x, y per texel), absent when motion is false

value * motion_scale = current-to-previous UV offset (native/nr.h). As the capture writes it (swarm/r3/seqdump/
REPORT.md): mv_width/mv_height are the used region of the vector texture and .mv holds that region only, raw title
values; motion_scale_x/y are exactly the two floats handed to the engine (sign and division by the render size
included: meta's motion_sign is informative and is NOT applied again), their bits are in motion_scale_x_bits/_y_bits;
"given" is the count of frames given to the network; meta has "lines" and "complete"; the folder may be named
seq-<frame>-2. Frame 0 normally has reset false: the engine already had history when the capture started.
"""
import json
import struct
from pathlib import Path

import numpy as np

MV_TYPES = {"rg16f": np.float16, "rg32f": np.float32}


class Sequence:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / "meta.json").read_text())
        self.width, self.height = self.meta["width"], self.meta["height"]
        self.mv_width, self.mv_height = self.meta.get("mv_width", 0), self.meta.get("mv_height", 0)
        self.mv_type = MV_TYPES[self.meta.get("mv_format", "rg32f")]
        lines = (self.folder / "frames.jsonl").read_text().splitlines()
        self.frames = [json.loads(line) for line in lines if line.strip()]

    def __len__(self):
        return len(self.frames)

    def scale(self, i):
        """The two float32 handed to the engine, from their recorded bits when present."""
        entry = self.frames[i]
        out = []
        for axis in "xy":
            bits = entry.get(f"motion_scale_{axis}_bits")
            value = struct.unpack("<f", struct.pack("<I", int(bits)))[0] if bits is not None else float(entry.get(f"motion_scale_{axis}", 0.0))
            out.append(value)
        return tuple(out)

    def check(self, limit=8):
        """Sanity of the files: sizes, finite vectors, plausible offsets, no shear (a wrong row pitch shows as each
        row matching the row above better when shifted sideways). Returns a list of warnings."""
        warnings = []
        if self.meta.get("complete") is False:
            warnings.append(f"meta.json says the sequence is not complete: {self.meta.get('notes', '')}")
        live = [i for i, e in enumerate(self.frames) if not e.get("skipped")]
        if len(live) < len(self.frames):
            warnings.append(f"{len(self.frames) - len(live)} skipped presents (history is reset after each)")
        picture_bytes = self.width * self.height * 4
        mv_bytes = self.mv_width * self.mv_height * 2 * np.dtype(self.mv_type).itemsize
        step = max(1, len(live) // limit)
        for i in live:
            for which in ("in", "out"):
                path = self.name(i, f"{which}.rgba")
                if path.exists() and path.stat().st_size != picture_bytes:
                    warnings.append(f"{path.name}: {path.stat().st_size} bytes, expected {picture_bytes} (row padding?)")
                elif which == "in" and not path.exists():
                    warnings.append(f"{path.name}: missing")
            path = self.name(i, "mv")
            if not self.frames[i].get("motion"):
                continue
            if not path.exists():
                warnings.append(f"{path.name}: missing although motion is true")
                continue
            if path.stat().st_size != mv_bytes:
                warnings.append(f"{path.name}: {path.stat().st_size} bytes, expected {mv_bytes} (row pitch or format?)")
                continue
            if live.index(i) % step:
                continue
            field = self.motion(i)
            if not np.isfinite(field).all():
                warnings.append(f"{path.name}: {np.count_nonzero(~np.isfinite(field))} nonfinite values")
                continue
            sx, sy = self.scale(i)
            pixels = np.abs(field * np.array([sx * self.width, sy * self.height], np.float32))
            if pixels.max() > 0.5 * max(self.width, self.height):
                warnings.append(f"{path.name}: offsets up to {pixels.max():.0f} output pixels (median {np.median(pixels):.2f}): wrong format or scale?")
            if sx == 0 or sy == 0:
                warnings.append(f"{path.name}: motion scale is zero ({sx}, {sy})")
            if self.mv_width < 64 or self.mv_height < 2:
                continue
            a, b = field[:-1, 16:-16], field[1:]
            straight = np.abs(b[:, 16:-16] - a).mean()
            shifted = min((np.abs(b[:, 16 + s:b.shape[1] - 16 + s] - a).mean(), s) for s in range(-16, 17) if s)
            if straight > 1e-12 and shifted[0] < 0.6 * straight:
                warnings.append(f"{path.name}: rows match the row above better shifted by {shifted[1]} texels "
                                f"({shifted[0]:.3g} against {straight:.3g}): sheared, wrong row pitch?")
        return warnings

    def name(self, i, suffix):
        return self.folder / f"f{self.frames[i].get('i', i):04d}.{suffix}"

    def picture(self, i, which="in"):
        """RGBA uint8 [height][width][4], or None when the file does not exist."""
        path = self.name(i, f"{which}.rgba")
        if not path.exists():
            return None
        return np.fromfile(path, np.uint8).reshape(self.height, self.width, 4)

    def motion(self, i):
        """float32 [mv_height][mv_width][2], or None."""
        entry = self.frames[i]
        path = self.name(i, "mv")
        if entry.get("skipped") or not entry.get("motion") or not path.exists():
            return None
        return np.fromfile(path, self.mv_type).reshape(self.mv_height, self.mv_width, 2).astype(np.float32)


class Writer:
    def __init__(self, folder, width, height, mv_width, mv_height, mv_format="rg16f", first_frame=0, notes="",
                 motion_sign=1.0, split=False):
        self.folder = Path(folder) / f"seq-{first_frame:06d}"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.meta = {"width": width, "height": height, "mv_width": mv_width, "mv_height": mv_height,
                     "mv_format": mv_format, "frames": 0, "motion_sign": motion_sign, "split": split, "notes": notes}
        self.first_frame = first_frame
        self.lines = []

    def add(self, rgb, motion=None, scale=(0.0, 0.0), reset=False, out=None):
        """rgb: uint8 [h][w][3 or 4]; motion: [mv_h][mv_w][2] in the unit that `scale` turns into UV, or None."""
        i = len(self.lines)
        h, w = self.meta["height"], self.meta["width"]
        assert rgb.shape[:2] == (h, w)
        for picture, suffix in ((rgb, "in"), (out, "out")):
            if picture is None:
                continue
            if picture.shape[2] == 3:
                picture = np.dstack((picture, np.full((h, w), 255, np.uint8)))
            np.ascontiguousarray(picture, np.uint8).tofile(self.folder / f"f{i:04d}.{suffix}.rgba")
        if motion is not None:
            assert motion.shape == (self.meta["mv_height"], self.meta["mv_width"], 2)
            motion.astype(MV_TYPES[self.meta["mv_format"]]).tofile(self.folder / f"f{i:04d}.mv")
        self.lines.append({"i": i, "frame": self.first_frame + i, "reset": bool(reset), "motion": motion is not None,
                           "motion_scale_x": float(scale[0]), "motion_scale_y": float(scale[1])})

    def skip(self):
        self.lines.append({"i": len(self.lines), "skipped": True})

    def close(self):
        self.meta["frames"] = len(self.lines)
        (self.folder / "meta.json").write_text(json.dumps(self.meta, indent=1))
        (self.folder / "frames.jsonl").write_text("".join(json.dumps(line) + "\n" for line in self.lines))
        return self.folder
