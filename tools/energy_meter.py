
import time, glob, threading
import pynvml
class Meter:  # RAPL package (contatori) + GPU NVML (sampler integrato), interfaccia read/delta
    def __init__(self, hz=200):
        self.rapl={}
        for d in glob.glob("/sys/class/powercap/intel-rapl/intel-rapl:*")+glob.glob("/sys/class/powercap/intel-rapl/intel-rapl:*/intel-rapl:*:*"):
            try:
                name=open(d+"/name").read().strip()
                int(open(d+"/energy_uj").read().strip())   # readable? (root-only 0400 on recent kernels)
                self.rapl[name]=(d+"/energy_uj", int(open(d+"/max_energy_range_uj").read().strip()))
            except PermissionError:
                print("WARNING: RAPL domain %s not readable (run: sudo chmod a+r %s/energy_uj); skipping it" % (d, d), flush=True)
            except Exception: pass
        pynvml.nvmlInit()
        self.h=pynvml.nvmlDeviceGetHandleByIndex(0)
        self.gpu_acc=0.0
        self.lock=threading.Lock()
        self.dt=1.0/hz
        t=threading.Thread(target=self._loop,daemon=True); t.start()
        self.doms=dict(self.rapl); self.doms["gpu"]=None
    def _loop(self):
        last=time.perf_counter()
        while True:
            now=time.perf_counter(); d=now-last; last=now
            try:
                p=pynvml.nvmlDeviceGetPowerUsage(self.h)/1000.0
                with self.lock: self.gpu_acc+=p*d
            except Exception: pass
            sl=self.dt-(time.perf_counter()-now)
            if sl>0: time.sleep(sl)
    def read(self):
        vals={k: int(open(p).read().strip()) for k,(p,_) in self.rapl.items()}
        with self.lock: vals["gpu"]=self.gpu_acc
        return time.perf_counter(), vals
    def delta(self, s0, s1):
        (t0,e0),(t1,e1)=s0,s1
        out={}
        for k,(p,mx) in self.rapl.items():
            d=e1[k]-e0[k]
            if d<0: d+=mx
            out[k]=d/1e6
        out["gpu"]=e1["gpu"]-e0["gpu"]
        return t1-t0, out
Rapl=Meter
