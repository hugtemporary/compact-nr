"""Proves that the ptx_v2_k8 path gate in build_ptx.ps1 rejects every forbidden case.
Usage: python test_path_gate.py <repo root> <empty temp dir with dll/src and b>; then run <temp dir>/run.ps1. Expect 1 ACCEPTED (clean), 9 REJECTED."""
import re,sys
root,g=sys.argv[1],sys.argv[2]
s=open(root+"/tools/ptx_gen/build_ptx.ps1",encoding="utf-8").read().replace("\r\n","\n")
i=s.index("function Test-KernelSet"); j=s.index('Test-KernelSet "ptx_v2_k8_old" @(')
ptxas=open(root+"/tools_local/ptxas.txt",encoding="utf-8").read().strip()
bad={"clean":"","m16n8k16":"// x\n    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%a,%b}, {%a,%b,%a,%b}, {%a,%b}, {%a,%b};","f32acc":"    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%f},{%a},{%a},{%f};",
"min f16x2":"    min.f16x2 %a, %a, %b;","abs f16x2":"    abs.f16x2 %a, %b;","cp.async":"    cp.async.cg.shared.global [%rd1], [%rd2], 16;","bf16":"    cvt.rn.bf16.f32 %h, %f;","e4m3":"    cvt.rn.satfinite.e4m3x2.f16x2 %h, %a;","target":None,"asm":"    bogus.instr %a;"}
src=open(root+"/tools/ptx_gen/build/dwconv3x3_f16x2_ptx.ptx",encoding="utf-8").read()
ps='$changed=0..9 | ForEach-Object { "k$_" }\n$ErrorActionPreference="Stop"\n$PtxasPath="%s"\n'%ptxas
for n,(k,v) in enumerate(bad.items()):
    t=src.replace(".target sm_75",".target sm_80") if v is None else re.sub(r"\n[ \t]*ret;(?=[^;]*$)",lambda m:"\n"+v+m.group(0),src) if v else src
    import os; os.makedirs(f"{g}/b/{n}",exist_ok=True)
    for q in range(10): open(f"{g}/b/{n}/k{q}.ptx","w",newline="\n").write(t if q==3 else src)
    ps+=f'$repoRoot="{g}"; $outDir="{g}/b/{n}"\n'+(s[i:j] if n==0 else s[s.index('Test-KernelSet "ptx_v2_k8"'):j]).replace('Test-KernelSet "ptx_v2_k8"',f'try {{ Test-KernelSet "ptx_v2_k8"').replace(') "sm_75"\n',f') "sm_75"; Write-Host "case {k}: ACCEPTED" }} catch {{ Write-Host "case {k}: REJECTED -" ($_.Exception.Message -split "`n")[0] }}\n')
open(g+"/dll/src/nr_vulkan_fp16.cpp","w").write("// BEGIN KERNEL_SET ptx_v2_k8\n"+"".join(f"NR_PTX(ID, k{q}, ANY_PACK),\n" for q in range(10))+"// END KERNEL_SET\n")
open(g+"/run.ps1","w",encoding="utf-8").write(ps)
