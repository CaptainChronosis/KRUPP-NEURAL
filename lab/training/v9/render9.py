"""Exact V9 shared-board forward and reverse recurrence for moving controls."""
import ctypes as ct
import os
from functools import lru_cache
from pathlib import Path
import torch

from codegen9 import HERE, device_step


def check(status, operation):
    if status: raise RuntimeError(f"{operation}: CUDA status {status}")


class Kernel:
    def __init__(self, device, voices, half, dtype):
        self.scalar=ct.c_float if dtype==torch.float32 else ct.c_double
        s=26*voices+20
        p=53*voices+15
        code=f"using T={'float' if dtype==torch.float32 else 'double'}; enum {{V={voices}, HALF={int(half)}, K={32 if half else 64}, S={s}, P={p}, X={s+4+p+2*voices}}};\n"
        code+=device_step(voices,half,False)+"\n"+device_step(voices,half,True)+"\n"+(HERE/"bptt9.cu").read_text()
        nv=ct.WinDLL(str(next((Path(torch.__file__).parent/"lib").glob("nvrtc64_*_0.dll"))))
        self.driver=ct.WinDLL("nvcuda.dll")
        program=ct.c_void_p()
        check(nv.nvrtcCreateProgram(ct.byref(program),code.encode(),b"bridge.cu",0,None,None),"create")
        major,minor=torch.cuda.get_device_capability(device)
        flags=[f"--gpu-architecture=compute_{major}{minor}".encode(),b"--std=c++14",b"--fmad=false"]
        try:
            status=nv.nvrtcCompileProgram(program,len(flags),(ct.c_char_p*len(flags))(*flags))
            size=ct.c_size_t()
            if status:
                nv.nvrtcGetProgramLogSize(program,ct.byref(size))
                log=ct.create_string_buffer(size.value);nv.nvrtcGetProgramLog(program,log)
                raise RuntimeError(log.value.decode())
            check(nv.nvrtcGetPTXSize(program,ct.byref(size)),"PTX size")
            ptx=ct.create_string_buffer(size.value)
            check(nv.nvrtcGetPTX(program,ptx),"PTX")
        finally:
            nv.nvrtcDestroyProgram(ct.byref(program))
        self.module=ct.c_void_p()
        check(self.driver.cuModuleLoadData(ct.byref(self.module),ptx),"module")
        self.functions={}
        for name in ("advance","adjoint"):
            fn=ct.c_void_p();check(self.driver.cuModuleGetFunction(ct.byref(fn),self.module,name.encode()),name)
            self.functions[name]=fn

    def launch(self,name,tensors,rows,hops,start,end,radiation):
        args=([ct.c_void_p(x.data_ptr()) for x in tensors]+
              [ct.c_int(x) for x in (rows,hops,start,end)]+[self.scalar(radiation)])
        ptr=(ct.c_void_p*len(args))(*(ct.addressof(a) for a in args))
        stream=ct.c_void_p(torch.cuda.current_stream(tensors[0].device).cuda_stream)
        lanes=int(os.environ.get("KN9_LANES",32))
        if lanes not in (4,8,16,32):raise ValueError("Unsupported CUDA row microbatch")
        check(self.driver.cuLaunchKernel(self.functions[name],(rows+lanes-1)//lanes,1,1,lanes,1,1,0,stream,ptr,None),name)


@lru_cache(maxsize=12)
def kernel(device,voices,half,dtype):
    return Kernel(device,voices,half,dtype)


class Bridge(torch.autograd.Function):
    @staticmethod
    def forward(ctx,frames,drive,alive,resets,half,radiation,seam):
        rows,hops,p=frames.shape
        voices=drive.shape[-1]; k=32 if half else 64; n=k*hops; s=26*voices+20
        if (not 1<=voices<=8 or p!=53*voices+15 or drive.shape!=(rows,n,voices) or
            alive.shape!=(rows,hops,voices) or resets.shape!=alive.shape or
            not frames.is_cuda or any(t.device!=frames.device for t in (drive,alive,resets)) or
            frames.dtype not in (torch.float32,torch.float64) or drive.dtype!=frames.dtype or
            alive.dtype!=torch.uint8 or resets.dtype!=torch.uint8 or not 1<=seam<=64):
            raise ValueError("Invalid V9 scene, dtype, device, or launch interval")
        f,u,a,r=(t.contiguous() for t in (frames,drive,alive,resets))
        states=f.new_empty(n+1,s,rows);states[0].zero_()
        writes=f.new_empty(n,4,rows);out=f.new_empty(rows,n)
        with torch.cuda.device(f.device):
            proc=kernel(f.device,voices,half,f.dtype)
            for start in range(0,hops,seam):
                proc.launch("advance",(f,u,a,r,states,writes,out),rows,hops,start,min(hops,start+seam),radiation)
        ctx.save_for_backward(f,u,a,r,states,writes)
        ctx.options=(half,radiation,seam)
        return out

    @staticmethod
    def backward(ctx,grad):
        f,u,a,r,states,writes=ctx.saved_tensors
        half,radiation,seam=ctx.options
        rows,hops,_=f.shape; voices=u.shape[-1]
        df=torch.zeros_like(f);du=torch.empty_like(u)
        delayed=torch.zeros_like(writes);carry=torch.zeros_like(states[0])
        with torch.cuda.device(f.device):
            proc=kernel(f.device,voices,half,f.dtype)
            args=(f,u,a,r,states,writes,grad.contiguous(),df,du,delayed,carry)
            for start in reversed(range(0,hops,seam)):
                proc.launch("adjoint",args,rows,hops,start,min(hops,start+seam),radiation)
        return df,du,None,None,None,None,None


def render(frames,drive,alive,resets,*,half=False,radiation=1.,seam=16):
    return Bridge.apply(frames,drive,alive,resets,half,float(radiation),int(seam))
