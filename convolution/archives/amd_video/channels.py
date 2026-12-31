import torch
import torch.nn.functional as F
import triton
from family import n1,n2,FMT,base_config,LATE,ENR
import n1_channel,n2_channel,fast_channel,enriched_channel

def original(arch,mode,caller,x,weight,bias,residual,cfg,implementation):
    b,c,d,h,w=x.shape
    cfg=dict(cfg,BN=min(cfg['BN'],c))
    src=n1 if implementation=='dense' else n2
    bm,bn,bk,gm,u,opts=src._conv_config(cfg)
    halo=F.pad(F.pad(x,(1,1,1,1,0,0),mode='reflect'),(0,0,0,0,2,0)).contiguous(memory_format=FMT)
    out=torch.empty_like(x,memory_format=FMT)
    bias,residual=(bias,residual) if caller else (None,None)
    if implementation=='dense':
        n1_channel._conv_gemm[(triton.cdiv(d*h*w,bm)*(c//bn),b)](halo,weight,out,bias,residual,c,d,h,w,bm,bn,bk,gm,u,**opts)
    else:
        for taps,planes in ((1,1),(2,int(d>=2)),(3,max(0,d-2))):
            if planes:
                n2_channel._conv_gemm[(planes*triton.cdiv(h*w,bm)*(c//bn),b)](halo,weight,out,bias,residual,c,d,h,w,taps,planes,bm,bn,bk,gm,u,**opts)
    return out

def run(arch,key,caller,x,pack,bias,residual):
    b,c,d,h,w=x.shape; weight,first=pack
    if key.startswith('round2.'):
        import importlib
        return importlib.import_module('round2_c'+str(c)).run(arch,'pika',caller,x,weight,bias,residual,int(key[-1]))
    if key=='original':return original(arch,'pika',caller,x,weight,bias,residual,base_config(arch),'dense' if arch=='gfx942' else 'edge')
    if key.startswith('round1.'):
        import round1_width
        return round1_width.run(arch,'pika',caller,x,weight,bias,residual,int(key[-1]))
    bias,residual=(bias,residual) if caller else (None,None)
    if key=='guard':
        cfg=dict(LATE[arch]);cfg['BN']=min(c,cfg['BN'])
        return fast_channel.run(x,weight,bias,residual,cfg)
    assert key=='enriched'
    cfg=ENR[arch];bm,bn,bk,warps,group=[cfg[k] for k in ('BM','BN','BK','warps','group')]
    bn=min(c,bn);cm,cn=bm,bn
    while triton.cdiv(h*w,bm)*(c//bn)*d*(bm//cm)*(bn//cn)<384 and (cm>16 or cn>16):
        if cn>64 or cm==16:cn//=2
        else:cm//=2
    halo=F.pad(x,(1,1,1,1,0,0),mode='reflect').contiguous(memory_format=FMT)
    out=torch.empty_like(x,memory_format=FMT)
    grid=(triton.cdiv(h*w,bm)*(c//bn)*d*(bm//cm)*(bn//cn),)
    st=(0,0,0,0) if residual is None else residual.stride()[1:]
    enriched_channel._conv[grid](halo,weight,first,out,bias,residual,c,d,h,w,True,bm,bn,bk,cm,cn,group,0 if bias is None else bias.stride(0),*st,num_warps=warps,num_stages=2,matrix_instr_nonkdim=16)
    return out
