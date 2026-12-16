import json
from pathlib import Path
import torch
import torch.nn.functional as F
import triton
import n1,n2,n1_causal,n2_causal,latest_zero,latest_fast,latest_enriched,enriched_port

FMT=torch.channels_last_3d
def base_config(arch):
    return dict(BASE[arch])
BASE={a:json.loads(Path(__file__).with_name(a+'.base.json').read_text())[0] for a in ('gfx942','gfx950')}
LATE={a:dict(zip(('BM','BN','BK','warps','group'),vals)) for a,vals in [('gfx942',(128,256,64,8,8)),('gfx950',(64,128,64,4,8))]}
ENR={a:dict(zip(('BM','BN','BK','warps','group'),vals)) for a,vals in [('gfx942',(64,128,64,4,8)),('gfx950',(32,64,64,4,8))]}

def original(arch,mode,caller,x,weight,bias,residual,cfg,implementation):
    src=n1 if implementation=='dense' else n2
    if mode=='pilot':
        return (src.block if caller else src.conv)(x,weight,cfg)
    b,c,d,h,w=x.shape
    pad=F.pad(F.pad(x,(1,1,1,1,0,0),mode='reflect'),(0,0,0,0,2,0)).contiguous(memory_format=FMT)
    out=torch.empty_like(x,memory_format=FMT)
    bm,bn,bk,gm,u,launch=src._conv_config(cfg)
    bias,residual=(bias,residual) if caller else (None,None)
    if implementation=='dense':
        grid=(triton.cdiv(d*h*w,bm)*(512//bn),b)
        n1_causal._conv_gemm[grid](pad,weight,out,bias,residual,d,h,w,bm,bn,bk,gm,u,**launch)
    else:
        for taps,planes in ((1,1),(2,int(d>=2)),(3,max(0,d-2))):
            if planes:
                grid=(planes*triton.cdiv(h*w,bm)*(512//bn),b)
                n2_causal._conv_gemm[grid](pad,weight,out,bias,residual,d,h,w,taps,planes,bm,bn,bk,gm,u,**launch)
    return out

def latest(arch,mode,caller,x,packed,bias,residual,variant):
    finite,fast,extra=packed
    use_fast=finite and variant in ('guard','direct')
    d,h,w=x.shape[2:]
    if mode=='pilot':
        x=(n1 if arch=='gfx942' else n2).norm(x) if caller else x
        bias=residual=None
        if use_fast and variant=='direct':
            import direct_zero
            return direct_zero.run(x,fast,None,None,LATE[arch])
        if use_fast:
            # Convert symmetric time to causal time, then select the D requested frames.
            x=F.pad(x,(0,0,0,0,0,1)).contiguous(memory_format=FMT)
            return latest_zero.run(x,fast,None,None,LATE[arch])[:,:,1:].contiguous(memory_format=FMT)
    elif not caller:
        bias=residual=None
    if mode=='pika' and use_fast:
        return latest_fast.run(x,fast,bias,residual,LATE[arch])
    if mode=='pika' and (d,h,w)==(3,32,32):
        return latest_enriched.run(x,extra,bias,residual,ENR[arch])
    cfg=ENR[arch]
    bm,bn,bk,warps,group=(cfg[k] for k in ('BM','BN','BK','warps','group'))
    cm,cn=bm,bn
    while triton.cdiv(h*w,bm)*(512//bn)*d*(bm//cm)*(bn//cn)<384 and (cm>16 or cn>16):
        if cn>64 or cm==16: cn//=2
        else: cm//=2
    padded=F.pad(x,(1,1,1,1,0,0),mode='reflect' if mode=='pika' else 'constant').contiguous(memory_format=FMT)
    out=torch.empty_like(x,memory_format=FMT)
    grid=(triton.cdiv(h*w,bm)*(512//bn)*d*(bm//cm)*(bn//cn),)
    stride=(0,0,0,0) if residual is None else residual.stride()[1:]
    enriched_port._conv[grid](padded,extra[0],extra[1],out,bias,residual,d,h,w,mode=='pika',bm,bn,bk,cm,cn,group,0 if bias is None else bias.stride(0),*stride,num_warps=warps,num_stages=2,matrix_instr_nonkdim=16)
    return out
