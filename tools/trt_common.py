
import tensorrt as trt
import numpy as np, os
from cuda import cudart
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def build_or_load(onnx_path, engine_path, tc_path="timing.cache"):
    rt = trt.Runtime(TRT_LOGGER)
    if os.path.exists(engine_path):
        with open(engine_path,"rb") as f:
            return rt.deserialize_cuda_engine(f.read())
    b = trt.Builder(TRT_LOGGER)
    net = b.create_network(0)
    p = trt.OnnxParser(net, TRT_LOGGER)
    with open(onnx_path,"rb") as f:
        if not p.parse(f.read()):
            errs = "; ".join(str(p.get_error(i)) for i in range(p.num_errors))
            raise RuntimeError("parse failed: "+errs)
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1<<30)
    cfg.set_flag(trt.BuilderFlag.FP16)
    if os.path.exists(tc_path):
        tc = cfg.create_timing_cache(open(tc_path,"rb").read())
    else:
        tc = cfg.create_timing_cache(b"")
    cfg.set_timing_cache(tc, ignore_mismatch=False)
    inp = net.get_input(0)
    shape = list(inp.shape)
    if shape[0] == -1:
        shape[0] = 1
        prof = b.create_optimization_profile()
        prof.set_shape(inp.name, shape, shape, shape)
        cfg.add_optimization_profile(prof)
    ser = b.build_serialized_network(net, cfg)
    if ser is None: raise RuntimeError("build failed "+onnx_path)
    with open(engine_path,"wb") as f: f.write(ser)
    with open(tc_path,"wb") as f: f.write(cfg.get_timing_cache().serialize())
    return rt.deserialize_cuda_engine(ser)

class Runner:
    def __init__(self, engine):
        self.ctx = engine.create_execution_context()
        names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        self.inp = [n for n in names if engine.get_tensor_mode(n)==trt.TensorIOMode.INPUT][0]
        self.out = [n for n in names if engine.get_tensor_mode(n)==trt.TensorIOMode.OUTPUT][0]
        ishape = list(engine.get_tensor_shape(self.inp))
        if ishape[0] == -1:
            ishape[0] = 1
            self.ctx.set_input_shape(self.inp, ishape)
        oshape = list(self.ctx.get_tensor_shape(self.out))
        self.ishape, self.oshape = ishape, oshape
        self.isize = int(np.prod(ishape))*4
        self.osize = int(np.prod(oshape))*4
        self.d_in  = cudart.cudaMalloc(self.isize)[1]
        self.d_out = cudart.cudaMalloc(self.osize)[1]
        self.ctx.set_tensor_address(self.inp, self.d_in)
        self.ctx.set_tensor_address(self.out, self.d_out)
        self.stream = cudart.cudaStreamCreate()[1]
        self.h_out = np.empty(oshape, dtype=np.float32)
    def infer(self, x):
        x = np.ascontiguousarray(x, dtype=np.float32)
        cudart.cudaMemcpyAsync(self.d_in, x.ctypes.data, self.isize,
            cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream)
        self.ctx.execute_async_v3(self.stream)
        cudart.cudaMemcpyAsync(self.h_out.ctypes.data, self.d_out, self.osize,
            cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream)
        cudart.cudaStreamSynchronize(self.stream)
        return self.h_out


class MultiRunner:
    """Every output of the engine, each with its own dtype (YOLO heads have 2-3 outputs). Static shapes, batch 1."""
    def __init__(self, engine):
        self.ctx = engine.create_execution_context()
        names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        self.inp = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT][0]
        self.outs = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        ishape = list(engine.get_tensor_shape(self.inp))
        if ishape[0] == -1:
            ishape[0] = 1; self.ctx.set_input_shape(self.inp, ishape)
        self.isize = int(np.prod(ishape)) * 4
        self.d_in = cudart.cudaMalloc(self.isize)[1]; self.ctx.set_tensor_address(self.inp, self.d_in)
        self.h_out, self.d_out = [], []
        for n in self.outs:
            h = np.empty(list(self.ctx.get_tensor_shape(n)), dtype=trt.nptype(engine.get_tensor_dtype(n)))
            d = cudart.cudaMalloc(max(h.nbytes, 1))[1]; self.ctx.set_tensor_address(n, d)
            self.h_out.append(h); self.d_out.append(d)
        self.stream = cudart.cudaStreamCreate()[1]
    def infer(self, x):
        x = np.ascontiguousarray(x, dtype=np.float32)
        cudart.cudaMemcpyAsync(self.d_in, x.ctypes.data, self.isize, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream)
        self.ctx.execute_async_v3(self.stream)
        for h, d in zip(self.h_out, self.d_out):
            cudart.cudaMemcpyAsync(h.ctypes.data, d, h.nbytes, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream)
        cudart.cudaStreamSynchronize(self.stream)
        return self.h_out
