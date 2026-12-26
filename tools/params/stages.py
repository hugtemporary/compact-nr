"""The stages of the parameter study (tools/params/sweep.py runs them)."""
import json

import numpy as np

import sweep as S

# Stage 1: one parameter at a time. {sheet: (parameter label, [(column title, change)])}; {} is the model as it ships.
ONE = {
    "01_style": [("style 0", dict(style=0)), ("style 1", dict(style=1)), ("style 2 (actuel)", {}), ("style 3 *", dict(style=3)), ("style 4 *", dict(style=4)),
                 ("style 6 *", dict(style=6)), ("style 10 *", dict(style=10))],
    "02_tone": [("tone -0.5 *", dict(tone=-0.5)), ("tone 0", dict(tone=0)), ("tone 0.25", dict(tone=0.25)), ("tone 0.5", dict(tone=0.5)), ("tone 0.75", dict(tone=0.75)),
                ("tone 1 (actuel)", {}), ("tone 1.5", dict(tone=1.5)), ("tone 2", dict(tone=2))],
    "03_structure": [("struct 0", dict(structure=0)), ("struct 0.5", dict(structure=0.5)), ("struct 0.75", dict(structure=0.75)), ("struct 1 (actuel)", {}),
                     ("struct 1.25", dict(structure=1.25)), ("struct 1.5", dict(structure=1.5)), ("struct 2", dict(structure=2))],
    "04_structure_sans_peau": [("struct 0 / peau 1", dict(structure=0, skin=1)), ("struct 0.5 / peau 1", dict(structure=0.5, skin=1)), ("actuel", {}),
                               ("struct 1.25 / peau 1", dict(structure=1.25, skin=1)), ("struct 1.5 / peau 1", dict(structure=1.5, skin=1)), ("struct 2 / peau 1", dict(structure=2, skin=1))],
    "05_peau": [("peau 0", dict(skin=0)), ("peau 0.5", dict(skin=0.5)), ("peau 1 (actuel)", {}), ("peau 1.5", dict(skin=1.5)), ("peau 2", dict(skin=2))],
    "06_masque_auto_off": [("actuel (masque on)", {}), ("off, struct 0", dict(mask=0, structure=0)), ("off, struct 0.5", dict(mask=0, structure=0.5)),
                           ("off, struct 1", dict(mask=0)), ("off, struct 1.5", dict(mask=0, structure=1.5)), ("off, tone 0", dict(mask=0, tone=0))],
    "07_intensite": [("int 0.25", dict(intensity=0.25)), ("int 0.5", dict(intensity=0.5)), ("int 0.75", dict(intensity=0.75)), ("int 1 (actuel)", {}),
                     ("int 1.25", dict(intensity=1.25)), ("int 1.5", dict(intensity=1.5)), ("int 2", dict(intensity=2))],
    "08_bruit": [("bruit 0", dict(noise=0)), ("bruit 0.5", dict(noise=0.5)), ("bruit 1 (actuel)", {}), ("autre tirage", dict(seed=7)), ("bruit 1.5", dict(noise=1.5)), ("bruit 2", dict(noise=2))],
    "09_melange_temporel": [("blend 0", dict(blend=0)), ("blend 0.5", dict(blend=0.5)), ("blend 1 (actuel)", {}), ("blend 1.3", dict(blend=1.3))],
    "10_skip_pleine_res": [("skip 0.7", dict(full_skip=0.7)), ("skip 0.85", dict(full_skip=0.85)), ("skip 0.95", dict(full_skip=0.95)), ("actuel", {}),
                           ("skip 1.05", dict(full_skip=1.05)), ("skip 1.15", dict(full_skip=1.15)), ("skip 1.3", dict(full_skip=1.3))],
    "11_gain_principal": [("main 0.7", dict(main=0.7)), ("main 0.85", dict(main=0.85)), ("main 0.95", dict(main=0.95)), ("actuel", {}),
                          ("main 1.05", dict(main=1.05)), ("main 1.15", dict(main=1.15)), ("main 1.3", dict(main=1.3))],
    "12_skips_fins": [("fins 0.7", dict(skip_fine=0.7)), ("fins 0.85", dict(skip_fine=0.85)), ("actuel", {}), ("fins 1.15", dict(skip_fine=1.15)), ("fins 1.3", dict(skip_fine=1.3))],
    "13_skips_profonds": [("prof. 0.7", dict(skip_deep=0.7)), ("prof. 0.85", dict(skip_deep=0.85)), ("actuel", {}), ("prof. 1.15", dict(skip_deep=1.15)), ("prof. 1.3", dict(skip_deep=1.3))],
}


def draw(args, name, columns, stack, inputs, results, index):
    pictures = [("entree", inputs)] + [(t, [stack[index[t], s] for s in range(len(inputs))]) for t in columns]
    numbers = [None] + [[f"lum {r['lift']:+.1f}  det {r['detail']:.2f}" for r in results[index[t]]] for t in columns]
    S.sheet(args.out / f"{name}_detail.jpg", pictures, numbers=numbers)
    S.sheet(args.out / f"{name}_plein.jpg", pictures, full=True, numbers=numbers)


def run(args, scratch, variants, base="actuel"):
    stack = S.run_engine(variants, scratch)
    with S.ThreadPoolExecutor(5) as pool:
        inputs = [p[1][..., :3] for p in pool.map(S.load_scene, S.SCENES)]
    results = S.measure_all(stack, inputs, stack[list(variants).index(base)])
    return stack, inputs, results


def save(args, name, variants, results):
    (args.out / f"{name}.json").write_text(json.dumps([dict(name=n, settings=S.settings(c), mean=S.mean_row(r), scenes=dict(zip([v[0] for v in S.SCENES.values()], r)))
                                                       for (n, c), r in zip(variants.items(), results)], indent=1))
    text = S.table(variants, results)
    (args.out / f"{name}.md").write_text(text)
    print(text)


def one(args, scratch):
    variants, index = {"actuel": {}}, {}
    for columns in ONE.values():
        for title, change in columns:
            if change:
                variants[title] = change
    order = list(variants)
    for columns in ONE.values():
        for title, change in columns:
            index[title] = order.index(title) if change else 0
    stack, inputs, results = run(args, scratch, variants)
    save(args, "balayage", variants, results)
    if args.no_sheets:
        return
    with S.ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda item: draw(args, item[0], [t for t, _ in item[1]], stack, inputs, results, index), ONE.items()))


# Stage 2: two factorial designs over what stage 1 found to act. Measured, not drawn: the finalists come from here.
def design_levels():
    """Level against detail: tone x main x full_skip x intensity."""
    out = {"actuel": {}}
    for t in (0, 0.5, 1):
        for m in (0.7, 0.85, 1):
            for k in (1, 1.3):
                for i in (0.75, 1, 1.25, 1.5):
                    out[f"t{t} m{m} k{k} i{i}"] = dict(tone=t, main=m, full_skip=k, intensity=i)
    return out


def design_controls():
    """The model's own controls against each other: style x structure x tone, and the mask."""
    out = {"actuel": {}}
    for t in (0, 0.5, 1):
        for y in (0, 1, 2, 4):
            for s in (0.5, 0.75, 1, 1.25):
                out[f"t{t} y{y} s{s}"] = dict(tone=t, style=y, structure=s)
        out[f"t{t} masque off s0.5"] = dict(tone=t, mask=0, structure=0.5)
        out[f"t{t} masque off s1"] = dict(tone=t, mask=0)
    return out


def levels(args, scratch):
    variants = design_levels()
    save(args, "plan_niveaux", variants, run(args, scratch, variants)[2])


def controls(args, scratch):
    variants = design_controls()
    save(args, "plan_controles", variants, run(args, scratch, variants)[2])


def design_refine():
    """Around the best region of `levels`: gains, fine skips, structure and noise together."""
    out = {"actuel": {}}
    for m, k in ((0.7, 1.3), (0.85, 1.3), (0.85, 1.15), (1, 1)):
        for f in (0.7, 0.85, 1):
            for s in (0.5, 1):
                for n in (0, 0.5, 1):
                    out[f"m{m} k{k} f{f} s{s} n{n}"] = dict(main=m, full_skip=k, skip_fine=f, structure=s, noise=n)
    return out


def refine(args, scratch):
    variants = design_refine()
    save(args, "plan_affinage", variants, run(args, scratch, variants)[2])


# Stage 3: eight settings with distinct looks, picked from the non-dominated ones of stage 2 (A, B, C: one knob only).
GAINS = dict(main=0.85, full_skip=1.3, skip_fine=0.7)
FINAL = {
    "A actuel": {},
    "B intensite 0.5": dict(intensity=0.5),
    "C tone 0.5": dict(tone=0.5),
    "D struct 0.5 bruit 0.5": dict(structure=0.5, noise=0.5),
    "E equilibre": dict(GAINS, structure=0.5, noise=0.5),
    "F doux": dict(GAINS, main=0.7, structure=0.5, noise=0.5),
    "G detail fort": dict(GAINS, structure=0.5, noise=0.5, intensity=1.25),
    "H fidele": dict(GAINS, main=0.7, structure=0.5, noise=0.5, tone=0.5),
}


def heldout():
    """Ten more pairs, one in fifteen of the folder, menus and the tuned scenes left out: nothing was chosen on them."""
    pairs = sorted(int(p.name[5:]) for p in (S.ROOT / "pair_000000001950").iterdir() if p.is_dir())
    return [p for p in pairs[7::14] if p not in S.SCENES and p not in (16650, 58050, 91800)][:10]


def grid(path, tiles, across=3):
    while len(tiles) % across:
        tiles.append(np.zeros_like(tiles[0]))
    S.Image.fromarray(np.concatenate([np.concatenate(tiles[i:i + across], 1) for i in range(0, len(tiles), across)])).save(path, quality=94, subsampling=0)


def final(args, scratch):
    """The finalists on the ten scenes: overview sheets, one 3x3 card per scene (1:1 crop, whole frame), whole frames."""
    stack, inputs, results = run(args, scratch, FINAL, "A actuel")
    save(args, "finalistes", FINAL, results)
    draw(args, "00_ensemble", list(FINAL), stack, inputs, results, {t: i for i, t in enumerate(FINAL)})
    pictures = args.out / "images"
    pictures.mkdir(exist_ok=True)

    def card(s):
        scene = list(S.SCENES.values())[s]
        columns = [("entree", inputs[s], "")] + [(t, np.asarray(stack[i, s]), "lum {lift:+.1f}  tex {texture:.2f}  grain {grain:.2f}".format(**results[i][s])) for i, t in enumerate(FINAL)]
        for full in (False, True):
            grid(args.out / f"{s + 1:02d}_{scene[0]}_{'plein' if full else 'detail'}.jpg",
                 [S.tag(S.crop(p, scene, (640, 480), full), [t] + ([n] if n else []), 20) for t, p, n in columns])
        for t, p, _ in columns:
            S.Image.fromarray(p).save(pictures / f"{scene[0]}_{t[0] if t != 'entree' else 'entree'}.jpg", quality=95, subsampling=0)
    with S.ThreadPoolExecutor(8) as pool:
        list(pool.map(card, range(len(inputs))))


def unseen(args, scratch):
    """The finalists on pairs that no choice was made on."""
    pairs = heldout()
    stack = S.run_engine(FINAL, scratch, scenes=pairs)
    with S.ThreadPoolExecutor(5) as pool:
        inputs = [p[1][..., :3] for p in pool.map(S.load_scene, pairs)]
    results = S.measure_all(stack, inputs, stack[0])
    text = S.table(FINAL, results)
    (args.out / "scenes_neuves.md").write_text(f"Pairs {pairs}\n\n{text}")
    print(pairs, text, sep="\n")
    S.sheet(args.out / "00_scenes_neuves_plein.jpg", [("entree", inputs)] + [(t, stack[i]) for i, t in enumerate(FINAL)], full=True,
            numbers=[None] + [["lum {lift:+.1f}  tex {texture:.2f}".format(**r) for r in rows] for rows in results], scenes=[(str(p), 720, 360) for p in pairs])


def fp8(args, scratch):
    """Each finalist's FP8 output against its own FP16 output, on the ten scenes: does the calibration still hold?"""
    a = S.run_engine(FINAL, scratch)
    b = S.run_engine(FINAL, scratch, fp8=True)

    def compare(job):
        d = np.asarray(b[job]).astype(np.float32) - np.asarray(a[job])
        return float((d * d).mean() / 65025), float(d.mean())
    with S.ThreadPoolExecutor(8) as pool:
        flat = list(pool.map(compare, [(i, s) for i in range(len(FINAL)) for s in range(len(S.SCENES))]))
    lines = ["| variant | MSE FP8/FP16 mean | worst scene | signed, codes |", "|---|---|---|---|"]
    for i, name in enumerate(FINAL):
        rows = flat[i * len(S.SCENES):(i + 1) * len(S.SCENES)]
        lines.append(f"| {name} | {np.mean([r[0] for r in rows]):.2e} | {max(r[0] for r in rows):.2e} | {np.mean([r[1] for r in rows]):+.2f} |")
    (args.out / "fp8.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def sequences(args, scratch):
    """The finalists on the two in-game sequences, thirty frames of history: level over time, flicker, last frames."""
    import seqio
    names = ["seq-003135", "seq-004102"]
    stack = S.run_engine(FINAL, scratch, parts=2, sequences=names)
    lines = ["| variant | sequence | lift frame 5 | lift frame 29 | flicker / input |", "|---|---|---|---|---|"]
    for q, name in enumerate(names):
        seq = seqio.Sequence(S.ROOT / "native/out/seq" / name)
        inputs = np.stack([seq.picture(i, "in")[..., :3] for i in range(30)])
        flick = lambda a: float(np.mean([np.abs(a[k].astype(np.int16) - a[k - 1]).mean() for k in range(10, 30)]))
        moved = flick(inputs)
        with S.ThreadPoolExecutor(8) as pool:
            f = list(pool.map(lambda i: flick(stack[i, q]), range(len(FINAL))))
        for i, t in enumerate(FINAL):
            lift = [float(stack[i, q, k].astype(np.int16).mean() - inputs[k].mean()) for k in (5, 29)]
            lines.append(f"| {t} | {name} | {lift[0]:+.2f} | {lift[1]:+.2f} | {f[i] / moved:.3f} |")
        scene = (name, 720, 400)
        for full in (False, True):
            grid(args.out / f"{11 + q}_{name}_{'plein' if full else 'detail'}.jpg",
                 [S.tag(S.crop(p, scene, (640, 480), full), [t], 20) for t, p in [("entree", inputs[29])] + [(t, stack[i, q, 29]) for i, t in enumerate(FINAL)]])
        for t, p in [("entree", inputs[29])] + [(t[0], np.asarray(stack[i, q, 29])) for i, t in enumerate(FINAL)]:
            S.Image.fromarray(p).save(args.out / "images" / f"{name}_{t}.jpg", quality=95, subsampling=0)
    (args.out / "sequences.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
