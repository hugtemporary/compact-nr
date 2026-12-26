"""Pack a comparison page and its images into one HTML file that works on its own.

    python tools/params/embed.py native/out/params/3_finalistes        writes comparer_partage.html there

The JPEGs go in unchanged (base64), each decoded only when it is shown.
"""
import base64
import sys
from pathlib import Path

folder = Path(sys.argv[1])
page = (Path(__file__).resolve().parent / "compare.html").read_text(encoding="utf-8")
old = 'const u=k=>`url("images/${$("s").value}_${k}.jpg")`;'
new = 'const u=k=>`url("${picture($("s").value+"_"+k)}")`;'
loader = '''const urls={};
function picture(n){if(!urls[n]){const t=atob(document.getElementById("i_"+n).textContent),b=new Uint8Array(t.length);
 for(let i=0;i<t.length;i++)b[i]=t.charCodeAt(i);urls[n]=URL.createObjectURL(new Blob([b],{type:"image/jpeg"}))}return urls[n]}
'''
if page.count(old) != 1 or page.count("<script>\n") != 1:
    raise SystemExit("compare.html has changed: update embed.py")
head, tail = page.replace(old, new).split("<script>\n")
target = folder / "comparer_partage.html"
with open(target, "w", encoding="utf-8", newline="\n") as f:
    f.write(head)
    images = sorted((folder / "images").glob("*.jpg"))
    for path in images:
        f.write(f'<script type="text/plain" id="i_{path.stem}">{base64.b64encode(path.read_bytes()).decode()}</script>\n')
    f.write("<script>\n" + loader + tail)
print(f"{target}: {len(images)} images, {target.stat().st_size / 1e6:.0f} MB")
