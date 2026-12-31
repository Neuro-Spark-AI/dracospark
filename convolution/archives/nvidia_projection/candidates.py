"""B300 convolution experiments. Only the frozen host shapes are eligible."""
import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor
from neuro_conv.qkv import _prefill_kernel

@triton.jit
def _rolling(X,W,S,RD,WR,INIT,Y,T:tl.constexpr,D:tl.constexpr,XT:tl.constexpr,
             SS:tl.constexpr,SH:tl.constexpr,POOL:tl.constexpr,BT:tl.constexpr,
             BC:tl.constexpr,ORDER:tl.constexpr,VEC:tl.constexpr):
    pid=tl.program_id(0)
    if ORDER:
        tb=pid % (T//BT)
        cb=pid // (T//BT)
    else:
        tb=pid // (3*D//BC)
        cb=pid % (3*D//BC)
    plane=cb//(D//BC)
    channel=cb*BC+tl.arange(0,BC)
    x=X+tb*BT*XT+channel
    out=Y+(plane*T+tb*BT)*D+channel%D
    dst=tl.load(WR)
    if (dst<0) | (dst>=POOL):
        for i in tl.static_range(BT):
            tl.store(out+i*D,tl.full((BC,),0,tl.bfloat16))
    else:
        if VEC:
            idx=tl.arange(0,BC*4)
            taps=tl.load(W+cb*BC*4+idx)
            even,odd=tl.split(tl.reshape(taps,(BC,2,2)))
            w0,w2=tl.split(even)
            w1,w3=tl.split(odd)
        else:
            w0=tl.load(W+channel*4)
            w1=tl.load(W+channel*4+1)
            w2=tl.load(W+channel*4+2)
            w3=tl.load(W+channel*4+3)
        if tb==0:
            src=tl.load(RD)
            active=(src>=0)&(src<POOL)&(tl.load(INIT)!=0)
            p=S+tl.maximum(src,0).to(tl.int64)*SS+channel
            a=tl.load(p,active,other=0).to(tl.float32)
            b=tl.load(p+SH,active,other=0).to(tl.float32)
            c=tl.load(p+2*SH,active,other=0).to(tl.float32)
        else:
            a=tl.load(x-3*XT).to(tl.float32)
            b=tl.load(x-2*XT).to(tl.float32)
            c=tl.load(x-XT).to(tl.float32)
        for i in tl.static_range(BT):
            v=tl.load(x+i*XT).to(tl.float32)
            acc=tl.fma(v,w3,tl.fma(c,w2,tl.fma(b,w1,a*w0)))
            tl.store(out+i*D,(acc/(1.+tl.exp(-acc))).to(tl.bfloat16))
            a,b,c=b,c,v
        if tb==0:
            tl.debug_barrier()
            tail=S+dst.to(tl.int64)*SS+channel
            for j in tl.static_range(3):
                tl.store(tail+j*SH,tl.load(X+(T-3+j)*XT+channel))

def launch_qkv(args,spec,resource=None):
    x,w,s,rd,wr,init=args
    t,c=x.shape
    d=c//3
    variant,bt,bc,nw,order,vec=spec
    out=torch.empty((3,t,d),dtype=x.dtype,device=x.device)
    if variant=="tile":
        k=_prefill_kernel[(d//bc,t//bt,3)](x,w,s,rd,wr,init,out,None,t,d,s.size(0),*x.stride(),*w.stride(),*s.stride(),bt,bc,num_warps=nw)
    else:
        k=_rolling[(3*(d//bc)*(t//bt),)](x,w,s,rd,wr,init,out,t,d,x.stride(0),s.stride(0),s.stride(2),s.size(0),bt,bc,order,vec,num_warps=nw)
    if resource is not None:resource.update(regs=k.n_regs,spills=k.n_spills,shared=k.metadata.shared,ctas=3*(d//bc)*(t//bt))
    return out.unbind(0)


@triton.jit
def _tma_project(A,B,Bias,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
                 BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,
                 GROUP_M:tl.constexpr,GRID:tl.constexpr):
    mt:tl.constexpr=(M+BM-1)//BM
    nt:tl.constexpr=N//BN
    for tile in tl.range(tl.program_id(0),mt*nt,GRID):
        first=(tile//(GROUP_M*nt))*GROUP_M
        height=tl.minimum(mt-first,GROUP_M)
        lane=tile%(GROUP_M*nt)
        mi=first+lane%height
        ni=lane//height
        acc=tl.full((BM,BN),0,tl.float32)
        for kb in range((K+BK-1)//BK):
            a=A.load([mi*BM,kb*BK])
            b=B.load([ni*BN,kb*BK])
            acc=tl.dot(a,tl.trans(b),acc)
        m=mi*BM+tl.arange(0,BM)
        n=ni*BN+tl.arange(0,BN)
        acc+=tl.load(Bias+n)[None,:]
        tl.store(Y+m[:,None]*N+n[None,:],acc.to(tl.bfloat16),m[:,None]<M)

def project(rows,packed,bias,outshape,spec,sms,resource=None):
    bm,bn,bk,warps,stages,group,persistent=spec
    m,k=rows.shape
    n,pk=packed.shape
    a=TensorDescriptor(rows,[m,k],list(rows.stride()),[bm,bk])
    b=TensorDescriptor(packed,[n,pk],list(packed.stride()),[bn,bk])
    out=torch.empty(outshape,dtype=rows.dtype,device=rows.device)
    count=triton.cdiv(m,bm)*(n//bn)
    grid=min(count,sms) if persistent else count
    compiled=_tma_project[(grid,)](a,b,bias,out,m,n,k,bm,bn,bk,group,grid,num_warps=warps,num_stages=stages)
    if resource is not None:
        ptx=compiled.asm['ptx']
        resource.update(tcgen05='tcgen05.mma' in ptx,tma='cp.async.bulk.tensor' in ptx,regs=compiled.n_regs,shared=compiled.metadata.shared,spills=compiled.n_spills)
    return out
