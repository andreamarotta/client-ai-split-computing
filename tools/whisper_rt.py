"""Whisper runtime without torch, shared by the clients (twometer_matrix.py), load_server.py and export_whisper.py.

Files of one model directory (written by export_whisper.py):
  encoder.onnx            mel [1,80,3000] -> encoder output [1,1500,d] (local, server of cut0/cut1_mel, head of cut3_enc)
  head_cut2_half.onnx     mel -> hidden after the first half of the encoder blocks [1,1500,d]
  tail_cut2_half.onnx     hidden -> encoder output
  dec_init.onnx           ids [1,P] (prompt), enc [1,1500,d] -> logits [1,V], self_kv [L,2,1,H,P,dh], cross_kv [L,2,1,H,1500,dh]
  dec_step.onnx           ids [1,1], pos [1], self_kv [L,2,1,H,T,dh], cross_kv -> logits [1,V], self_kv_out [L,2,1,H,T+1,dh]
  gen.json                prompt, eot, suppress lists, max_new; manifest.json (cuts); vocab.json (id -> byte-level BPE string)
  mel_filters.npy         [80,201] (Slaney mel, as the HF feature extractor)
Cuts: cut0 = int16 PCM audio (unpadded), cut1_mel = log-mel fp32, cut2_half = mid-encoder hidden fp32, cut3_enc = encoder output fp32.
Greedy decoding with Whisper's token suppression; the cross-attention K/V are computed once by dec_init and stay on the
device (IO binding) during the decoding loop."""
import json, os, re, numpy as np

N_FFT, HOP, N_SAMPLES = 400, 160, 480000

def log_mel(audio, filters):
    """audio: float32 [n] at 16 kHz (or int16) -> [1,80,3000] float32, as WhisperFeatureExtractor (30 s padding)."""
    if audio.dtype == np.int16: audio = audio.astype(np.float32) / 32768.0
    x = np.zeros(N_SAMPLES, np.float64); n = min(len(audio), N_SAMPLES); x[:n] = audio[:n]
    x = np.pad(x, (N_FFT // 2, N_FFT // 2), mode="reflect")
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)          # periodic Hann
    fr = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP]
    mag = np.abs(np.fft.rfft(fr * win, axis=-1)) ** 2                        # [3001, 201]
    mel = filters.astype(np.float64) @ mag.T                                 # [80, 3001]
    lg = np.log10(np.maximum(mel, 1e-10))[:, :-1]
    lg = np.maximum(lg, lg.max() - 8.0)
    return ((lg + 4.0) / 4.0).astype(np.float32)[None]

# ---- detokenizer and WER
def _byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}
class Detok:
    def __init__(self, path):
        self.v = json.load(open(path)); self.bd = _byte_decoder()
    def __call__(self, toks):
        s = "".join(self.v[t] for t in toks if 0 <= t < len(self.v) and t < 50256)
        return bytearray(self.bd[c] for c in s if c in self.bd).decode("utf-8", errors="replace").strip()
def norm_words(s):
    return re.sub(r"[^a-z0-9' ]+", " ", s.lower().replace("-", " ")).split()
def word_errors(ref, hyp):
    r, h = norm_words(ref), norm_words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (r[i - 1] != h[j - 1]))
    return d[len(h)], len(r)

# ---- decoder (greedy)
class Decoder:
    """backend 'ort' (providers list; CUDA keeps K/V on the GPU through IO binding) or 'ov:<device>' (OpenVINO)."""
    def __init__(self, d, backend="ort", providers=None, threads=4):
        self.g = json.load(open(os.path.join(d, "gen.json")))
        self.V = self.g["vocab_size"]; self.prompt = np.array([self.g["prompt"]], np.int64)
        self.sup = np.zeros(self.V, bool); self.sup[self.g["suppress"]] = True
        self.sup0 = self.sup.copy(); self.sup0[self.g["begin_suppress"]] = True
        self.backend = backend
        if backend == "ort":
            import onnxruntime as ort
            so = ort.SessionOptions(); so.log_severity_level = 3
            if threads: so.intra_op_num_threads = threads
            prov = providers or ["CPUExecutionProvider"]
            self.si = ort.InferenceSession(os.path.join(d, "dec_init.onnx"), so, providers=prov)
            self.ss = ort.InferenceSession(os.path.join(d, "dec_step.onnx"), so, providers=prov)
            self.dev = "cuda" if self.si.get_providers()[0] == "CUDAExecutionProvider" else "cpu"
        else:
            import openvino as ov
            core = ov.Core(); dev = backend.split(":", 1)[1]
            self.ri = core.compile_model(os.path.join(d, "dec_init.onnx"), dev).create_infer_request()
            self.rs = core.compile_model(os.path.join(d, "dec_step.onnx"), dev).create_infer_request()
    def pick(self, logits, first):
        l = np.array(logits, np.float32).reshape(-1); l[self.sup0 if first else self.sup] = -np.inf
        return int(np.argmax(l))
    def greedy(self, enc, max_new=None):
        """enc: numpy [1,1500,d] float32, or an onnxruntime OrtValue already on the device. Returns the token list."""
        mx = max_new or self.g["max_new"]; out = []; P = self.prompt.shape[1]
        if self.backend == "ort":
            import onnxruntime as ort
            b = self.si.io_binding(); b.bind_cpu_input("ids", self.prompt)
            if isinstance(enc, ort.OrtValue): b.bind_ortvalue_input("enc", enc)
            else: b.bind_cpu_input("enc", np.ascontiguousarray(enc, np.float32))
            b.bind_output("logits", "cpu"); b.bind_output("self_kv", self.dev); b.bind_output("cross_kv", self.dev)
            self.si.run_with_iobinding(b); lg, skv, ckv = b.get_outputs()
            t = self.pick(lg.numpy(), True)
            while t != self.g["eot"] and len(out) < mx:
                out.append(t)
                b = self.ss.io_binding()
                b.bind_cpu_input("ids", np.array([[t]], np.int64)); b.bind_cpu_input("pos", np.array([P + len(out) - 1], np.int64))
                b.bind_ortvalue_input("self_kv", skv); b.bind_ortvalue_input("cross_kv", ckv)
                b.bind_output("logits", "cpu"); b.bind_output("self_kv_out", self.dev)
                self.ss.run_with_iobinding(b); lg, skv = b.get_outputs()
                t = self.pick(lg.numpy(), False)
        else:
            r = self.ri.infer({"ids": self.prompt, "enc": np.ascontiguousarray(enc, np.float32)})
            lg, skv, ckv = r["logits"], r["self_kv"], r["cross_kv"]
            t = self.pick(lg, True)
            while t != self.g["eot"] and len(out) < mx:
                out.append(t)
                r = self.rs.infer({"ids": np.array([[t]], np.int64), "pos": np.array([P + len(out) - 1], np.int64), "self_kv": skv, "cross_kv": ckv})
                lg, skv = r["logits"], np.array(r["self_kv_out"])
                t = self.pick(lg, False)
        return out

# ---- server side: one object per model:cut key, same interface as load_server.Model (q, run, shapes)
class WhisperServe:
    def __init__(self, key, d, providers):
        import onnxruntime as ort, queue
        self.key = key; self.cut = key.split(":")[1]; self.q = queue.Queue(); self.shapes = None; self.sess = {1: None}
        so = ort.SessionOptions(); so.log_severity_level = 3
        self.filters = np.load(os.path.join(d, "mel_filters.npy"))
        f = {"cut0": "encoder.onnx", "cut1_mel": "encoder.onnx", "cut2_half": "tail_cut2_half.onnx", "cut3_enc": None}[self.cut]
        self.enc = ort.InferenceSession(os.path.join(d, f), so, providers=providers) if f else None
        self.dec = Decoder(d, "ort", providers, threads=0)
        self.ortv = ort.OrtValue
        self.run([[self.example()]])                                      # warm-up (CUDA kernels, cuBLAS handles)
    def example(self):
        d = self.dec.g["d_model"]
        return {"cut0": np.zeros((1, 16000), np.int16), "cut1_mel": np.zeros((1, 80, 3000), np.float32)}.get(self.cut, np.zeros((1, 1500, d), np.float32))
    def session(self, b): return self.enc or self.dec.si, None
    def one(self, x):
        if self.cut == "cut0": x = log_mel(x.reshape(-1), self.filters)
        if self.enc is None: return self.dec.greedy(np.ascontiguousarray(x, np.float32))
        b = self.enc.io_binding(); b.bind_cpu_input(self.enc.get_inputs()[0].name, np.ascontiguousarray(x, np.float32))
        b.bind_output(self.enc.get_outputs()[0].name, self.dec.dev); self.enc.run_with_iobinding(b)
        return self.dec.greedy(b.get_outputs()[0])
    def run(self, xs):
        """xs: one list of input arrays per request -> [int32 tokens (n, Lmax) padded with -1]."""
        toks = [self.one(x[0]) for x in xs]; L = max(1, max(len(t) for t in toks))
        o = np.full((len(toks), L), -1, np.int32)
        for i, t in enumerate(toks): o[i, :len(t)] = t
        return [o]
