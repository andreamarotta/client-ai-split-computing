"""Two-meter LLM/VLM matrix with llama.cpp (run ON the client, from ~/splitai). Same meters, brackets and control
channel as twometer_matrix.py (load_server on --srv:--port gives ebegin/eend server sensors, netem, ingress shaping);
the inference goes to llama-server instead:
  local     client llama-server, every layer on the client (CPU, or --local-dev CUDA0/Vulkan0),
  splitP    client llama-server with --rpc to the server's ggml-rpc-server: the LAST round(P% of n_layer) layers
            run on the server GPU, embeddings, first layers and sampling on the client (one network round trip per
            token in decode; split100 keeps only embeddings and sampling local),
  offload   the server's llama-server (whole model on the server GPU; prompt up, text down).
Placements are the outer loop and bands the inner one: a client server is started (and, for splitP, the weights are
pushed to the rpc-server, cached there with -c) once per placement at native bandwidth, then every band is measured.
Requests: chat completions, temperature 0, fixed seed, ignore_eos, max_tokens --n-predict, no prompt cache; prompts
(text) or images (VLM) cycled from the same start in every window. Per window: J per request and per output token
at both walls, latency, TTFT (prompt_ms), decode tokens/s, bytes on the client interface per request, texts."""
import argparse, json, os, sys, time, socket, subprocess, glob, base64, re, signal
import urllib.request
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.expanduser("~/splitai/tools")); sys.path.insert(0, os.path.expanduser("~/splitai"))
import gpm8213

ap = argparse.ArgumentParser()
ap.add_argument("--srv", required=True); ap.add_argument("--port", type=int, default=6010, help="load_server control port")
ap.add_argument("--rpc-port", type=int, default=50052)
ap.add_argument("--srv-http", default="q05:8080,q05q8:8083,q15:8081,vlm:8082", help="model:port of the server's llama-servers (offload)")
ap.add_argument("--bin", default=os.path.expanduser("~/llm/llama.cpp/build-cpu/bin/llama-server"))
ap.add_argument("--models-dir", default=os.path.expanduser("~/llm/models"))
ap.add_argument("--local-dev", default=None, help="client accelerator for local layers (CUDA0, Vulkan0); default CPU only")
ap.add_argument("--threads", type=int, default=None); ap.add_argument("--ctx", type=int, default=2048)
ap.add_argument("--models", default="q05,q15"); ap.add_argument("--placements", default="local,split25,split50,split75,split100,offload")
ap.add_argument("--bands", default="native,20,5,1"); ap.add_argument("--netem", default="0")
ap.add_argument("--n-predict", type=int, default=64); ap.add_argument("--prompts", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.json"))
ap.add_argument("--images", default=os.path.expanduser("~/llm/images"), help="dir of .jpg for the VLM")
ap.add_argument("--vlm-question", default="Describe this image in one sentence.")
ap.add_argument("--T", type=float, default=30.0); ap.add_argument("--min-req", type=int, default=5); ap.add_argument("--T-max", type=float, default=300.0)
ap.add_argument("--reps", type=int, default=3); ap.add_argument("--settle", type=float, default=3.0); ap.add_argument("--idle", type=float, default=30.0)
ap.add_argument("--cm", default="192.0.2.3"); ap.add_argument("--cr", type=float, default=0.2)
ap.add_argument("--sm", default="192.0.2.1"); ap.add_argument("--sr", type=float, default=5.0)
ap.add_argument("--shape", default="client", choices=["client", "server"]); ap.add_argument("--iface", default=None)
ap.add_argument("--shape-down", action="store_true"); ap.add_argument("--pre", default=None); ap.add_argument("--post", default=None)
ap.add_argument("--out", required=True); ap.add_argument("--dry", action="store_true")
a = ap.parse_args()

MODELS = {"q05": ("qwen2.5-0.5b-instruct-q4_k_m.gguf", None), "q05q8": ("qwen2.5-0.5b-instruct-q8_0.gguf", None),
          "q15": ("qwen2.5-1.5b-instruct-q4_k_m.gguf", None),
          "vlm": ("SmolVLM-500M-Instruct-Q8_0.gguf", "mmproj-SmolVLM-500M-Instruct-Q8_0.gguf")}
SRV_HTTP = {k: int(v) for k, v in (x.split(":") for x in a.srv_http.split(","))}
LPORT = 8181

def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True)
IF = a.iface or sh("ip route get %s | grep -oP 'dev \\K\\S+'" % a.srv).stdout.strip()
if a.pre: print("pre:", sh(a.pre).returncode, flush=True)

# ---- control channel to load_server (same protocol as twometer_matrix.py)
def recvn(c, n):
    b = bytearray()
    while len(b) < n:
        d = c.recv(min(1 << 20, n - len(b)))
        if not d: raise ConnectionError
        b += d
    return bytes(b)
def rpc(c, obj):
    h = json.dumps(obj).encode(); c.sendall(len(h).to_bytes(4, "big") + h)
    return json.loads(recvn(c, int.from_bytes(recvn(c, 4), "big")))
ctrl_sock = None
def ctl(obj):
    global ctrl_sock
    if a.dry and ctrl_sock is None:
        try: ctrl_sock = socket.create_connection((a.srv, a.port), timeout=5)
        except OSError: return {"ok": True, "J": {}}
    if ctrl_sock is None: ctrl_sock = socket.create_connection((a.srv, a.port), timeout=600); ctrl_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try: return rpc(ctrl_sock, obj)
    except OSError:                                     # load_server drops connections idle > 600 s
        ctrl_sock.close(); ctrl_sock = socket.create_connection((a.srv, a.port), timeout=600); return rpc(ctrl_sock, obj)

# ---- bandwidth: htb on the client egress, every port towards the server (control, rpc, http)
CUR_BW = [None]
def net_clear():
    if a.shape == "server": ctl({"cmd": "shape", "mbit": None}); return
    sh("sudo -n tc qdisc del dev %s root 2>/dev/null" % IF)
def net_set(bw):
    CUR_BW[0] = bw; net_clear()
    if bw is None: return
    if a.shape == "server":
        r = ctl({"cmd": "shape", "mbit": bw})
        if not r.get("ok"): raise RuntimeError("server shaping failed: %s" % r)
        return
    r = sh(("sudo -n tc qdisc add dev {i} root handle 1: htb default 30 && sudo -n tc class add dev {i} parent 1: classid 1:30 htb rate 10gbit && "
            "sudo -n tc class add dev {i} parent 1: classid 1:10 htb rate {b}mbit ceil {b}mbit && "
            "sudo -n tc filter add dev {i} protocol ip parent 1: prio 1 u32 match ip dst {s}/32 flowid 1:10").format(i=IF, b=bw, s=a.srv))
    if r.returncode: raise RuntimeError("tc failed: " + r.stderr)
def netem_set(spec):
    ms, loss = (spec.split("/") + ["0"])[:2]; ms, loss = float(ms), float(loss)
    r = ctl({"cmd": "netem", "ms": ms, "loss": loss, "rate": CUR_BW[0] if a.shape_down else None})
    if not r.get("ok"): raise RuntimeError("netem failed: %s" % r)
    return ms, loss
def app_rtt(n=30):
    v = []
    for _ in range(n):
        t = time.perf_counter(); ctl({"cmd": "stats"}); v.append(time.perf_counter() - t)
    return 1e3 * float(np.median(v))
def if_bytes():
    for l in open("/proc/net/dev"):
        if l.strip().startswith(IF + ":"):
            f = l.split(":")[1].split(); return int(f[0]), int(f[8])     # rx, tx
    return 0, 0

# ---- client sensor (RAPL / INA3221 / none), as in twometer_matrix.py
class NoSensor:
    doms = {}
    def read(self): return time.perf_counter(), {}
    def delta(self, s0, s1): return s1[0] - s0[0], {}
def client_sensor():
    try:
        from energy import Rapl; s = Rapl()
        if s.doms: return s
    except Exception: pass
    doms = {}
    for d in glob.glob("/sys/class/powercap/intel-rapl:*") + glob.glob("/sys/class/powercap/intel-rapl:*/intel-rapl:*:*"):
        try: open(d + "/energy_uj").read(); doms[open(d + "/name").read().strip()] = (d + "/energy_uj", int(open(d + "/max_energy_range_uj").read()))
        except Exception: pass
    if not doms: return NoSensor()
    class R:
        def __init__(s): s.doms = doms
        def read(s): return time.perf_counter(), {k: int(open(p).read()) for k, (p, _) in doms.items()}
        def delta(s, s0, s1): return s1[0] - s0[0], {k: ((s1[1][k] - s0[1][k]) % doms[k][1]) / 1e6 for k in doms}
    return R()

# ---- llama-server management
proc = [None]; log_path = os.path.expanduser("~/llm/client_server.log")
def stop_local():
    p = proc[0]
    if p is not None and p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try: p.wait(20)
        except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL); p.wait()
    proc[0] = None
def http(url, body=None, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r: return json.loads(r.read())
def wait_health(base, t=900):
    t0 = time.time()
    while time.time() - t0 < t:
        if proc[0] is not None and proc[0].poll() is not None: raise RuntimeError("client llama-server exited, see %s" % log_path)
        try:
            if http(base + "/health", timeout=5).get("status") == "ok": return
        except Exception: pass
        time.sleep(1)
    raise RuntimeError("llama-server at %s not ready" % base)
def gguf_block_count(path):
    """n_layer from the GGUF header (<arch>.block_count), without loading the model."""
    import struct
    SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(path, "rb") as f:
        f.read(8); _, nkv = struct.unpack("<QQ", f.read(16))
        def s(): n, = struct.unpack("<Q", f.read(8)); return f.read(n).decode()
        def v(t):
            if t == 8: return s()
            if t == 9:
                et, n = struct.unpack("<IQ", f.read(12)); return [v(et) for _ in range(n)]
            return int.from_bytes(f.read(SZ[t]), "little")
        for _ in range(nkv):
            k = s(); t, = struct.unpack("<I", f.read(4)); x = v(t)
            if k.endswith(".block_count"): return int(x)
    raise ValueError("no block_count in " + path)
N_LAYER = {}
def n_layer(model):
    if model not in N_LAYER: N_LAYER[model] = gguf_block_count(os.path.join(a.models_dir, MODELS[model][0]))
    return N_LAYER[model]
def start_local(model, pl):
    gguf, mmproj = MODELS[model]; nl = n_layer(model)
    cmd = [a.bin, "-m", os.path.join(a.models_dir, gguf), "-np", "1", "-c", str(a.ctx), "--host", "127.0.0.1", "--port", str(LPORT), "--no-webui"]
    if a.threads: cmd += ["-t", str(a.threads)]
    if mmproj: cmd += ["--mmproj", os.path.join(a.models_dir, mmproj)]
    k = 0
    if pl == "local":
        cmd += (["--device", a.local_dev, "-ngl", "999"] if a.local_dev else ["-ngl", "0", "--device", "none"])
    else:
        k = nl if pl == "split100" else int(round(int(pl[5:]) / 100.0 * nl))
        cmd += ["--rpc", "%s:%d" % (a.srv, a.rpc_port)]
        # In llama.cpp -ngl counts the output layer too (the last ngl of n_layer+1 "layers" are offloaded), so k remote
        # blocks need k+1; the head weights (output / tied token_embd, anchored regex: "output.weight" alone would also
        # match every blk.N.attn_output.weight) are pinned back on the client. Only the hidden state crosses the link
        # per token (~3.5 kB down for Qwen2.5-0.5B), never the vocabulary logits (152k x fp32 = 608 kB per token).
        head = r"^(output|token_embd)\.weight$=%s" % (a.local_dev or "CPU")
        if a.local_dev: cmd += ["--device", "%s,RPC0" % a.local_dev, "-ngl", "999", "-ts", "%d,%d" % (nl - k, k + 1), "-ot", head]
        else: cmd += ["--device", "RPC0", "-ngl", str(k + 1), "-ot", head]
        if mmproj: cmd += ["--no-mmproj-offload"] if not a.local_dev else ["--mmproj-offload"]   # vision encoder stays on the client
    env = dict(os.environ)
    proc[0] = subprocess.Popen(cmd, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, start_new_session=True, env=env)
    t0 = time.time(); wait_health("http://127.0.0.1:%d" % LPORT); load_s = time.time() - t0
    return {"cmd": " ".join(cmd), "n_layer": nl, "remote_layers": k, "load_s": load_s}

# ---- requests
PROMPTS = json.load(open(a.prompts))
IMAGES = sorted(glob.glob(os.path.join(a.images, "*.jpg")))
cursor = [0]
def body(model):
    i = cursor[0]; cursor[0] += 1
    if MODELS[model][1]:
        im = IMAGES[i % len(IMAGES)]; b64 = base64.b64encode(open(im, "rb").read()).decode()
        msg = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}}, {"type": "text", "text": a.vlm_question}]}]
        ref = os.path.basename(im)
    else:
        msg = [{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}]; ref = i % len(PROMPTS)
    return {"messages": msg, "max_tokens": a.n_predict, "temperature": 0, "seed": 1, "ignore_eos": True, "cache_prompt": False}, ref
def request(base, model):
    b, ref = body(model); t = time.perf_counter(); r = http(base + "/v1/chat/completions", b); e2e = time.perf_counter() - t
    tm = r.get("timings", {})
    return {"ref": ref, "e2e_ms": 1e3 * e2e, "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
            "predicted_n": tm.get("predicted_n"), "predicted_ms": tm.get("predicted_ms"), "text": r["choices"][0]["message"]["content"]}

# ---- meters and brackets
class FakeMeter:
    idn = "DRY,FAKE,FAKE,0"
    def configure(self, **k): return {"dry": 1}
    def integ_stop(self): pass
    def integ_reset(self): pass
    def integ_start(self): pass
    def integ_state(self): return "RUN"
    def close(self): pass
    def values(self): t = time.perf_counter(); return {"U": 230.0, "I": 0.05, "P": 10.0, "WH": t * 10 / 3600, "TIME": t}
    def read(self): return time.perf_counter(), {}
    def delta(self, s0, s1):
        dt = s1[0] - s0[0]; return dt, {"wh_J": 10 * dt, "wh_J_aligned": 10 * dt, "wh_W": 10.0, "wh_dT": dt, "p_J": 10 * dt, "p_mean_W": 10.0}
CM, SM = (FakeMeter(), FakeMeter()) if a.dry else (gpm8213.Meter(a.cm), gpm8213.Meter(a.sm))
res = {"args": vars(a), "iface": IF, "host": socket.gethostname(), "local_dev": a.local_dev,
       "client_meter": {"idn": CM.idn, "config": CM.configure(current_range=a.cr)},
       "server_meter": {"idn": SM.idn, "config": SM.configure(current_range=a.sr)}, "runs": [], "servers": []}
def start_integ(m):
    for attempt in range(4):
        m.integ_stop(); m.integ_reset(); time.sleep(1.0); m.integ_start(); time.sleep(2.5)
        v1 = m.values(); time.sleep(1.5); v2 = m.values()
        ok = all(isinstance(v.get(k), float) for v in (v1, v2) for k in ("WH", "TIME")) and v2["TIME"] >= 1 and v2["WH"] > v1["WH"]
        print("integrator %s attempt %d: %s -> %s" % (m.idn.split(",")[2], attempt, m.integ_state(), "ok" if ok else "frozen"), flush=True)
        if ok: return
    raise RuntimeError("integrator of %s does not accumulate" % m.idn)
time.sleep(1.5)
for m in (CM, SM): start_integ(m)
SENS = client_sensor(); print("client sensor domains:", list(SENS.doms), flush=True)

def bracket_begin():
    ctl({"cmd": "ebegin"}); return CM.read(), SM.read(), SENS.read(), if_bytes(), time.perf_counter()
def bracket_end(b, n, tok):
    t1 = time.perf_counter(); io1 = if_bytes(); e1 = SENS.read(); c1 = CM.read(); s1 = SM.read(); srv = ctl({"cmd": "eend"})
    c0, s0, e0, io0, t0 = b; dt = t1 - t0
    _, cJ = CM.delta(c0, c1); _, sJ = SM.delta(s0, s1); _, eJ = SENS.delta(e0, e1)
    for J in (cJ, sJ):
        if "wh_J_aligned" in J: J["wh_J"] = J["wh_J_aligned"]
    r = {"n": n, "tokens_out": tok, "dt": dt, "client_wall_J": cJ["wh_J"], "client_wall_W": cJ["wh_J"] / dt, "server_wall_J": sJ["wh_J"],
         "server_wall_W": sJ["wh_J"] / dt, "client_sensor_J": eJ, "server_sensor_J": srv.get("J", {}),
         "if_rx_bytes": io1[0] - io0[0], "if_tx_bytes": io1[1] - io0[1]}
    if n:
        r.update({"client_wall_J_per_req": cJ["wh_J"] / n, "server_wall_J_per_req": sJ["wh_J"] / n, "system_wall_J_per_req": (cJ["wh_J"] + sJ["wh_J"]) / n,
                  "client_sensor_J_per_req": {k: v / n for k, v in eJ.items()}, "server_sensor_J_per_req": {k: v / n for k, v in srv.get("J", {}).items()},
                  "bytes_up_per_req": r["if_tx_bytes"] / n, "bytes_down_per_req": r["if_rx_bytes"] / n})
    if tok:
        r.update({"client_wall_J_per_tok": cJ["wh_J"] / tok, "server_wall_J_per_tok": sJ["wh_J"] / tok, "system_wall_J_per_tok": (cJ["wh_J"] + sJ["wh_J"]) / tok})
    return r
def run_window(base, model):
    cursor[0] = 0
    for _ in range(2): request(base, model)             # warm-up outside the window
    time.sleep(a.settle); cursor[0] = 0; reqs = []
    b = bracket_begin(); t0 = time.perf_counter()
    while True:
        el = time.perf_counter() - t0
        if el >= a.T and (len(reqs) >= a.min_req or el >= a.T_max): break
        reqs.append(request(base, model))
    r = bracket_end(b, len(reqs), sum(x["predicted_n"] or 0 for x in reqs))
    med = lambda k: float(np.median([x[k] for x in reqs if x[k] is not None])) if reqs else float("nan")
    r.update({"e2e_ms": med("e2e_ms"), "ttft_ms": med("prompt_ms"), "decode_tok_s": 1e3 * sum(x["predicted_n"] for x in reqs) / sum(x["predicted_ms"] for x in reqs) if reqs else float("nan"),
              "prompt_n": med("prompt_n"), "e2e_ms_p95": float(np.percentile([x["e2e_ms"] for x in reqs], 95)) if reqs else float("nan"), "requests": reqs})
    return r

try:
    stop_local(); net_clear(); ctl({"cmd": "netem", "ms": 0}); res["app_rtt_ms_base"] = app_rtt(); time.sleep(a.settle)
    b = bracket_begin(); time.sleep(a.idle); res["idle"] = bracket_end(b, 0, 0)
    print("idle: client wall %.2f W, server wall %.2f W" % (res["idle"]["client_wall_W"], res["idle"]["server_wall_W"]), flush=True)
    bands = [None if s == "native" else int(s) for s in a.bands.split(",")]
    for rep in range(a.reps):
        for model in a.models.split(","):
            for pl in a.placements.split(","):
                net_clear(); ctl({"cmd": "netem", "ms": 0}); stop_local()
                try:
                    if pl == "offload": base = "http://%s:%d" % (a.srv, SRV_HTTP[model]); wait_health(base, 30); info = {"remote": base}
                    else: info = start_local(model, pl); base = "http://127.0.0.1:%d" % LPORT
                except Exception as e:
                    print("ERR start rep%d %s %s: %r" % (rep, model, pl, e), flush=True); continue
                info.update({"rep": rep, "model": model, "placement": pl}); res["servers"].append(info)
                print("server %s %s: %s" % (model, pl, {k: v for k, v in info.items() if k != "cmd"}), flush=True)
                for bw in bands:
                    if pl == "local" and bw is not None: continue
                    tag = "native" if bw is None else "%dM" % bw
                    net_set(bw)
                    for ne in a.netem.split(","):
                        if pl == "local" and ne != "0": continue
                        try:
                            nms, nloss = netem_set(ne); rtt = app_rtt(10); r = run_window(base, model)
                        except Exception as e:
                            print("ERR rep%d %s %s %s netem %s: %r" % (rep, tag, model, pl, ne, e), flush=True); continue
                        r.update({"rep": rep, "bw": tag, "netem_ms": nms, "netem_loss": nloss, "app_rtt_ms": rtt, "model": model, "placement": pl,
                                  "remote_layers": info.get("remote_layers"), "n_layer": info.get("n_layer")})
                        if rep > 0:
                            for x in r["requests"]: x.pop("text", None)
                        res["runs"].append(r)
                        sysJ = r["client_wall_J_per_req"] if pl == "local" else r["system_wall_J_per_req"]
                        print(("+%gms " % nms if nms else "") + "rep%d %-6s %-5s %-8s n=%-3d e2e %8.0f ms ttft %7.0f ms %6.1f tok/s | up %8.0f B down %8.0f B /req | client wall %7.2f J (%5.1f W) | server wall %8.2f J (%5.1f W) | sys %8.2f J/req %6.3f J/tok" % (
                            rep, tag, model, pl, r["n"], r["e2e_ms"], r["ttft_ms"], r["decode_tok_s"], r["bytes_up_per_req"], r["bytes_down_per_req"],
                            r["client_wall_J_per_req"], r["client_wall_W"], r["server_wall_J_per_req"], r["server_wall_W"], sysJ, sysJ * r["n"] / max(r["tokens_out"], 1)), flush=True)
                        json.dump(res, open(a.out, "w"), indent=1)
                net_clear()
finally:
    stop_local()
    try: net_clear(); ctl({"cmd": "netem", "ms": 0})
    except Exception: pass
    for m in (CM, SM):
        try: m.integ_stop(); m.close()
        except Exception: pass
    if a.post: print("post:", sh(a.post).returncode, flush=True)
json.dump(res, open(a.out, "w"), indent=1); print("DONE", flush=True)
