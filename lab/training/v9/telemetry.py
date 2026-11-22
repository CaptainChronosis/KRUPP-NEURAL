"""Record GPU activity, power and VRAM with their correct meanings."""
import ctypes as ct
import threading
import time
import numpy as np
import torch


class Util(ct.Structure):
    _fields_=[("gpu",ct.c_uint),("memory",ct.c_uint)]


class Meter:
    def __init__(self):
        self.samples=[];self.end=threading.Event()
        self.lib=ct.WinDLL("nvml.dll");self.handle=ct.c_void_p()
        if self.lib.nvmlInit_v2() or self.lib.nvmlDeviceGetHandleByIndex_v2(0,ct.byref(self.handle)):
            raise RuntimeError("NVML power/utilization sampling unavailable")
        self.thread=threading.Thread(target=self.work,daemon=True);self.thread.start()

    def work(self):
        while not self.end.is_set():
            u=Util();power=ct.c_uint();clock=ct.c_uint()
            if not (self.lib.nvmlDeviceGetUtilizationRates(self.handle,ct.byref(u)) or
                    self.lib.nvmlDeviceGetPowerUsage(self.handle,ct.byref(power)) or
                    self.lib.nvmlDeviceGetClockInfo(self.handle,0,ct.byref(clock))):
                self.samples.append((time.time(),u.gpu,u.memory,power.value/1000,clock.value))
            self.end.wait(.35)

    def report(self):
        p=torch.cuda.get_device_properties(0)
        a=np.array(self.samples or [(time.time(),0,0,0,0)])
        return dict(name=p.name,sm_count=p.multi_processor_count,vram_bytes=p.total_memory,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    samples=len(self.samples),busy_time_p50=float(np.median(a[:,1])),busy_time_p95=float(np.percentile(a[:,1],95)),
                    memory_busy_p50=float(np.median(a[:,2])),power_p50_W=float(np.median(a[:,3])),
                    power_p95_W=float(np.percentile(a[:,3],95)),max_observed_W=float(a[:,3].max()),
                    sm_clock_p50_mhz=float(np.median(a[:,4])),limits="NVML busy is kernel-active time; warp occupancy was not measured.")

    def stop(self):
        self.end.set();self.thread.join();self.lib.nvmlShutdown()
