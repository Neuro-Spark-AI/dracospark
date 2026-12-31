"""Experiment-only dispatcher for the nine measured caller signatures."""
import importlib,json
from pathlib import Path
import torch
import channels
from family import FMT,base_config,latest,original
ROUTES=json.loads(Path(__file__).with_name('routes.json').read_text())
SIGNATURES={
 ('pilot',512,13,96,168):'pilot_full',('pilot',512,9,64,112):'pilot_large',
 ('pilot',512,5,48,80):'pilot_medium',('pilot',512,3,32,32):'pilot_short',
 ('pilot',512,1,32,32):'pilot_frame',('pika',512,3,32,32):'pika_mid',
 ('pika',512,5,48,80):'pika_medium',('pika',128,5,256,256):'pika_enc128',
 ('pika',256,5,128,128):'pika_enc256'}
def prepare(mode,shape,weight):
    n,c,d,h,w=shape
    if n!=1 or weight.shape!=(c,c,3,3,3) or weight.dtype!=torch.bfloat16:raise ValueError(shape)
    arch=torch.cuda.get_device_properties(weight.device).gcnArchName.split(':')[0]
    key=ROUTES[arch][SIGNATURES[mode,c,d,h,w]]
    finite=bool(torch.isfinite(weight).all().item())
    pw=weight.permute(2,3,4,0,1).reshape(27,c,c//32,32).permute(0,2,1,3).contiguous()
    cfg=base_config(arch)
    if not finite or key=='original':
        fn=original if c==512 else channels.original
        impl='dense' if not finite or arch=='gfx942' else 'edge'
        return lambda caller,x,b,r:fn(arch,mode,caller,x,pw,b,r,cfg,impl)
    if c!=512:
        return lambda caller,x,b,r:channels.run(arch,key,caller,x,(pw,None),b,r)
    if key in ('guard','direct'):
        return lambda caller,x,b,r:latest(arch,mode,caller,x,(True,pw,None),b,r,key)
    name,v=key.split('.'); gen=importlib.import_module(name+'_run'); variant=int(v)
    return lambda caller,x,b,r:gen.run(arch,mode,caller,x,pw,b,r,variant)
