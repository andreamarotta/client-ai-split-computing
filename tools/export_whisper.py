"""Export Whisper (HF openai/whisper-*.en) to the split layout of whisper_rt.py and check it against HF generate.
The encoder/decoder are re-written on top of the HF weights with explicit K/V tensors (simple static ONNX graphs that
ORT CPU/CUDA, TensorRT and OpenVINO all load); fp32 everywhere, opset 17.
Usage: python export_whisper.py OUTDIR HF_SNAPSHOT_DIR [N_CHECK]   (OUTDIR/../audio16.npz holds the test clips)"""
import sys, os, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, onnxruntime as ort
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import whisper_rt as W
from transformers import WhisperForConditionalGeneration, WhisperFeatureExtractor
torch.set_grad_enabled(False)
OUT, SNAP = sys.argv[1], sys.argv[2]; NCHK = int(sys.argv[3]) if len(sys.argv) > 3 else 16
os.makedirs(OUT, exist_ok=True)
hf = WhisperForConditionalGeneration.from_pretrained(SNAP, attn_implementation="eager").eval().requires_grad_(False)
cfg = hf.config; E, D = hf.model.encoder, hf.model.decoder
H = cfg.encoder_attention_heads; d = cfg.d_model; dh = d // H; L = cfg.decoder_layers; LE = cfg.encoder_layers

def heads(x): return x.view(1, -1, H, dh).transpose(1, 2)                    # [1,T,d] -> [1,H,T,dh]
def attend(q, k, v, mask=None):
    a = (q * dh ** -0.5) @ k.transpose(-1, -2)
    if mask is not None: a = a + mask
    return (a.softmax(-1) @ v).transpose(1, 2).reshape(1, -1, d)
def enc_block(l, x):
    h = l.self_attn_layer_norm(x); s = l.self_attn
    x = x + s.out_proj(attend(heads(s.q_proj(h)), heads(s.k_proj(h)), heads(s.v_proj(h))))
    return x + l.fc2(F.gelu(l.fc1(l.final_layer_norm(x))))
class Enc(nn.Module):
    def __init__(s, a, b, stem): super().__init__(); s.hf = hf; s.a, s.b, s.stem = a, b, stem
    def forward(s, x):
        if s.stem: x = F.gelu(E.conv2(F.gelu(E.conv1(x)))).permute(0, 2, 1) + E.embed_positions.weight
        for l in E.layers[s.a:s.b]: x = enc_block(l, x)
        return E.layer_norm(x) if s.b == LE else x
def dec_layer(l, x, pk, pv, ck, cv, mask):
    h = l.self_attn_layer_norm(x); s = l.self_attn
    k = torch.cat([pk, heads(s.k_proj(h))], 2) if pk is not None else heads(s.k_proj(h))
    v = torch.cat([pv, heads(s.v_proj(h))], 2) if pv is not None else heads(s.v_proj(h))
    x = x + s.out_proj(attend(heads(s.q_proj(h)), k, v, mask))
    h = l.encoder_attn_layer_norm(x); c = l.encoder_attn
    x = x + c.out_proj(attend(heads(c.q_proj(h)), ck, cv))
    return x + l.fc2(F.gelu(l.fc1(l.final_layer_norm(x)))), k, v
WT = D.embed_tokens.weight.t().contiguous()                                   # one [d,V] copy shared by embedding and (tied) logits
assert hf.proj_out.weight.data_ptr() == D.embed_tokens.weight.data_ptr()
def embed(ids): return WT.index_select(1, ids.reshape(-1)).t()[None]
def logits(x): return D.layer_norm(x[:, -1]) @ WT
class Base(nn.Module):
    """Owns the HF model and WT so that the exporter stores each weight once as an initializer (not one Constant per use)."""
    def __init__(s): super().__init__(); s.hf = hf; s.register_buffer("WT", WT)
class DecInit(Base):
    def forward(s, ids, enc):
        P = ids.shape[1]; x = embed(ids) + D.embed_positions.weight[:P]
        mask = torch.triu(torch.full((P, P), -1e9), 1)
        skv, ckv = [], []
        for l in D.layers:
            c = l.encoder_attn; ck, cv = heads(c.k_proj(enc)), heads(c.v_proj(enc))
            x, k, v = dec_layer(l, x, None, None, ck, cv, mask); skv.append(torch.stack([k, v])); ckv.append(torch.stack([ck, cv]))
        return logits(x), torch.stack(skv), torch.stack(ckv)
class DecStep(Base):
    def forward(s, ids, pos, self_kv, cross_kv):
        x = embed(ids) + D.embed_positions.weight.index_select(0, pos)[None]
        out = []
        for i, l in enumerate(D.layers):
            x, k, v = dec_layer(l, x, self_kv[i, 0], self_kv[i, 1], cross_kv[i, 0], cross_kv[i, 1], None); out.append(torch.stack([k, v]))
        return logits(x), torch.stack(out)
def export(m, args, name, inames, onames, dyn=None):
    p = os.path.join(OUT, name)
    torch.onnx.export(m.eval(), args, p, input_names=inames, output_names=onames, opset_version=17, dynamo=False,
                      do_constant_folding=True, dynamic_axes=dyn)
    print("exported", name, "%.1f MB" % (os.path.getsize(p) / 1e6), flush=True); return p

g = json.load(open(os.path.join(SNAP, "generation_config.json")))
prompt = [g["decoder_start_token_id"]] + [t for _, t in sorted(g.get("forced_decoder_ids") or [])]
gen = {"prompt": prompt, "eot": g["eos_token_id"], "suppress": g["suppress_tokens"], "begin_suppress": g["begin_suppress_tokens"],
       "max_new": 160, "vocab_size": cfg.vocab_size, "d_model": d, "heads": H, "dec_layers": L, "enc_layers": LE, "source": os.path.basename(os.path.dirname(os.path.dirname(SNAP)))}
json.dump(gen, open(os.path.join(OUT, "gen.json"), "w"), indent=1)
half = LE // 2
json.dump({"cut1_mel": {"bytes": 80 * 3000 * 4}, "cut2_half": {"after_block": half, "bytes": 1500 * d * 4},
           "cut3_enc": {"bytes": 1500 * d * 4}}, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
fe = WhisperFeatureExtractor.from_pretrained(SNAP)
np.save(os.path.join(OUT, "mel_filters.npy"), np.asarray(fe.mel_filters, np.float32).T)
tj = json.load(open(os.path.join(SNAP, "tokenizer.json"))); voc = [""] * cfg.vocab_size
for t, i in tj["model"]["vocab"].items():
    if i < cfg.vocab_size: voc[i] = t
json.dump(voc, open(os.path.join(OUT, "vocab.json"), "w"))

mel = torch.zeros(1, 80, 3000); hid = torch.zeros(1, 1500, d)
export(Enc(0, LE, True), (mel,), "encoder.onnx", ["mel"], ["enc"])
export(Enc(0, half, True), (mel,), "head_cut2_half.onnx", ["mel"], ["hidden"])
export(Enc(half, LE, False), (hid,), "tail_cut2_half.onnx", ["hidden"], ["enc"])
ids = torch.tensor([prompt]); P = len(prompt)
export(DecInit(), (ids, hid), "dec_init.onnx", ["ids", "enc"], ["logits", "self_kv", "cross_kv"])
skv = torch.zeros(L, 2, 1, H, P, dh); ckv = torch.zeros(L, 2, 1, H, 1500, dh)
export(DecStep(), (torch.tensor([[50]]), torch.tensor([P]), skv, ckv), "dec_step.onnx", ["ids", "pos", "self_kv", "cross_kv"],
       ["logits", "self_kv_out"], {"self_kv": {4: "T"}, "self_kv_out": {4: "Tn"}})

# ---- check: numpy mel vs HF, ONNX greedy vs HF generate, split chain equal to whole encoder
aud = np.load(os.path.join(OUT, "..", "audio16.npz")); texts = json.load(open(os.path.join(OUT, "..", "audio16.json")))
filt = np.load(os.path.join(OUT, "mel_filters.npy")); dec = W.Decoder(OUT); det = W.Detok(os.path.join(OUT, "vocab.json"))
so = ort.SessionOptions(); so.log_severity_level = 3
se = ort.InferenceSession(os.path.join(OUT, "encoder.onnx"), so); sh_ = ort.InferenceSession(os.path.join(OUT, "head_cut2_half.onnx"), so)
st = ort.InferenceSession(os.path.join(OUT, "tail_cut2_half.onnx"), so)
same = 0; errs = words = 0; dmel = denc = 0.0
for i in range(NCHK):
    x = aud["a%d" % i]; m = W.log_mel(x, filt)
    mh = fe(x.astype(np.float32) / 32768.0, sampling_rate=16000, return_tensors="np").input_features
    dmel = max(dmel, float(np.abs(m - mh).max()))
    e = se.run(None, {"mel": m})[0]; e2 = st.run(None, {"hidden": sh_.run(None, {"mel": m})[0]})[0]
    denc = max(denc, float(np.abs(e - e2).max()))
    toks = dec.greedy(e)
    ref = hf.generate(torch.from_numpy(mh), max_new_tokens=160)[0].tolist()
    ref = [t for t in ref if t not in prompt and t != gen["eot"]]
    same += toks == ref; hyp = det(toks); we, nw = W.word_errors(texts[i], hyp); errs += we; words += nw
    if toks != ref: print("DIFF", i, hyp, "|", det(ref))
print("mel max|diff| %.2e, split-encoder max|diff| %.2e, tokens equal to HF generate %d/%d, WER %.2f%%" % (dmel, denc, same, NCHK, 100 * errs / words))
