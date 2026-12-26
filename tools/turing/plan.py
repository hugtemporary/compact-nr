"""Load of the fullest SM for the FP16 launches whose geometry a switch can change, per RTX 20 SM count (host only, nothing runs on a card):
    python tools/turing/plan.py [<SMs> ...]
The arithmetic behind the table of native/builtin_plan.cuh. The card deals CTA i of a launch to SM i % SMs (NATIVE N12) and nothing moves
afterwards, so a launch whose CTAs are all resident lasts as long as its fullest SM. Per launch and setting: J, the CTAs of that SM (each reads
its weights once), R, its row tiles (16 tokens each, the MMAs), and R over the mean of the card. "<-": neither J nor R of the fullest SM grows against
today's launch and R falls, so it cannot be longer by either count. The table keeps those that also gained on the stand-in (docs/measurements/2026-12-27.md):
a single two-warp CTA on an SM did not (contract and project in one CTA an SM), nor did expand and QKV. Computed, not measured."""
import sys

SMS = [30, 34, 36, 40, 46, 48, 68, 72]
SIZES = [(1280, 720), (1920, 1080), (2560, 1440)]
up = lambda a, b: -(-a // b)


def padded(w, h):                                   # Engine::initialize
    aw, ah = 64 * (1 + (w + 7) // 8 % 2), 64 * (1 + (h + 7) // 8 % 2)
    pw, ph = max(320, up(w, aw) * aw), max(320, up(h, ah) * ah)
    if ph % (4 * ah) == 0 and pw % (4 * aw) == 0: pw += aw
    return pw, ph


def grid(units, tiles, mt, sms):                    # a plain grid, x = unit first: (J, R) of the fullest SM
    load, count = [0] * sms, [0] * sms
    for y in range(up(tiles, mt)):
        for x in range(units):
            s = (y * units + x) % sms
            load[s] += min(mt, tiles - y * mt); count[s] += 1
    return max(count), max(load)


def cut(units, tiles, mt, sms, per_sm, seats):      # g16_cut and global_jobs: equal jobs, the largest to the emptiest SM
    total = sms * per_sm
    if total < units * up(tiles, mt) or total > units * tiles or per_sm > seats: return None
    jobs = []
    for g in range(units):
        n = total // units + (g + 1) * (total % units) // units - g * (total % units) // units
        jobs += [(r + 1) * tiles // n - r * tiles // n for r in range(n)]
    if max(jobs) > mt or min(jobs) < 1: return None
    load, used = [0] * sms, [0] * sms
    for job in sorted(jobs, reverse=True):
        s = min((s for s in range(sms) if used[s] < per_sm), key=lambda s: load[s])
        load[s] += job; used[s] += 1
    return per_sm, max(load)


def dense(units, tiles, mt, sms, seats, jobs):      # today's launch of a dense layer; `jobs`: global_jobs looks for a table
    base = units * up(tiles, mt); ctas = up(base, sms) * sms
    if jobs and 10 * ctas <= 13 * base and ctas // units + 1 <= tiles:
        t = cut(units, tiles, mt, sms, ctas // sms, seats)
        if t: return t, "table"
    return grid(units, tiles, mt, sms), "grid"


def rows(tiles, ctas, sms):                         # window_front16 / _back16: CTA i owns tiles [i * tiles / ctas, (i + 1) * tiles / ctas)
    load, count = [0] * sms, [0] * sms
    for i in range(ctas): load[i % sms] += (i + 1) * tiles // ctas - i * tiles // ctas; count[i % sms] += 1
    return max(count), max(load)


def show(name, now, how, mean, options):
    line = f"  {name:9s} today {how:5s} J {now[0]:2d} R {now[1]:3d} ({now[1] / mean:4.2f})"
    best = None
    for label, t in options:
        if not t: continue
        better = t[0] <= now[0] and t[1] < now[1]
        if better and (best is None or t[1] < best[1][1]): best = (label, t)
        line += f" | {label} {t[0]:2d} {t[1]:3d} ({t[1] / mean:4.2f})"
    print(line + (f"   <- {best[0]}, row tiles x{best[1][1] / now[1]:.2f}" if best else ""))


for w, h in SIZES:
    pw, ph = padded(w, h); tokens = pw // 64 * (ph // 64); T = up(tokens, 16)
    print(f"== {w}x{h}, padded {pw}x{ph}: {tokens} tokens in the global stage, {T} row tiles")
    for sms in [int(a) for a in sys.argv[1:]] or SMS:
        print(f" {sms} SMs")
        # contract and project: 16 groups of 64 columns, 6 row tiles, two warps, 191 registers and 12 KB: 5 an SM of 64 KB
        now, how = dense(16, T, 6, sms, 5, True)
        show("contr+pro", now, how, 16 * T / sms, [(f"cut {p}", cut(16, T, 6, sms, p, 5)) for p in range(1, 6)])
        # expand (128 groups) and QKV (96): 32 columns, 5 row tiles, one warp, 16 an SM; more CTAs than that wait and go where one ends
        for name, units in (("expand", 128), ("QKV", 96)):
            now, how = dense(units, T, 5, sms, 16, False)
            if now[0] > 16: print(f"  {name:9s} today {units * up(T, 5)} CTAs, not all resident: dealt as others end, nothing to balance"); continue
            show(name, now, how, units * T / sms, [(f"cut {p}", cut(units, T, 5, sms, p, 16)) for p in range(max(1, now[0] - 1), now[0] + 1)])
        # attention: 32 heads, `warps` x `mt` query tiles a CTA; J in warps, which each read a head's keys and values
        now = grid(32, T, 6, sms); per = [(f"{a}:{m}", grid(32, T, a * m, sms)) for a, m in ((1, 1), (1, 2), (1, 3), (2, 2))]
        show("attention", (now[0] * 2, now[1]), "2:3", 32 * T / sms, [(k, (t[0] * int(k[0]), t[1])) for k, t in per])
        # window blocks: one CTA a window of four row tiles, or CTAs of row tiles (rows16_ctas with 0)
        for c, div in ((512, 32), (256, 16)):
            for shift in (0, 4):
                n = up(pw // div + shift, 8) * up(ph // div + shift, 8); ctas = min(4 * n, max(n, up(n, sms) * sms))
                now = up(n, sms), 4 * up(n, sms)
                show(f"{c}{'s' if shift else ''} {n}", now, "win", 4 * n / sms, [(f"rows ({ctas})", rows(4 * n, ctas, sms))])
