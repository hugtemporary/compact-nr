# creation of an engine as the game does it: lowest free memory (NVML, 1 ms) during nr_create, and what it holds afterwards
import os,sys,threading,time,ctypes as C
os.environ.setdefault('CUDA_PATH',r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5'); os.environ['NR_LOG']='0'
sys.path.insert(0,'native'); import smoke
from pathlib import Path
nr,cu=smoke.native(Path(sys.argv[1])),smoke.cuda(); W,H=map(int,(sys.argv[3] if len(sys.argv)>3 else '1920x1080').split('x'))
d,c,e=C.c_int(),C.c_void_p(),C.c_void_p()
n=C.WinDLL('nvml.dll'); n.nvmlInit_v2(); h=C.c_void_p(); n.nvmlDeviceGetHandleByIndex_v2(0,C.byref(h))
class M(C.Structure): _fields_=[('t',C.c_ulonglong),('f',C.c_ulonglong),('u',C.c_ulonglong)]
def used(): m=M(); n.nvmlDeviceGetMemoryInfo(h,C.byref(m)); return m.u/2**20
u0=used(); cu.cuInit(0);cu.cuDeviceGet(C.byref(d),0);cu.cuDevicePrimaryCtxRetain(C.byref(c),d);cu.cuCtxSetCurrent(c); u1=used()
top=[u1]; stop=[0]
def look():
    while not stop[0]: top[0]=max(top[0],used()); time.sleep(.001)
t=threading.Thread(target=look); t.start()
r=nr.nr_create(sys.argv[2],0,W,H,C.byref(e)); stop[0]=1; t.join()
print(f'{W}x{H} rc {r} {nr.nr_error().decode() if r else ""} context {u1-u0:.0f}  engine {used()-u1:.0f}  peak of engine {top[0]-u1:.0f}  all, peak {top[0]-u0:.0f} MB'); nr.nr_destroy(e)
