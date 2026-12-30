"""GW Instek GPM-8213 power meter over LAN (raw socket, port 23, WT300-style SCPI).

Meter(host).read()/delta(s0, s1) mirror the on-board meters of the testbed (RAPL/INA3221): a window is
bracketed by two read() calls and delta() returns (dt, {"wh_J": joules from the meter's integrator,
"p_J": joules from integrating the sampled active power, "p_mean_W": mean sampled power}).
Energy from the integrator is the reference (the meter integrates internally at its own update rate);
the sampled-power integral is a cross-check. Call configure(current_range=...) before measuring: on a
20 A range a 10 W load (43 mA at 230 V) has no resolution; use 0.2 A for the clients, 2 A for the edge. The integrator
does not accumulate with auto-range on, and range commands are refused until :INTEGRATE:RESET.
"""
import socket, time, threading

class Meter:
    def __init__(self, host="192.0.2.1", port=23, sample_hz=5.0):
        self.s = socket.create_connection((host, port), timeout=5); self.s.settimeout(3)
        self.lock = threading.Lock()
        self.idn = self.query("*IDN?")
        self.acc_J = 0.0; self.n = 0; self.p_sum = 0.0
        self.dt = 1.0 / sample_hz; self._run = True
        self.doms = {"wh": None, "p": None}
        threading.Thread(target=self._loop, daemon=True).start()
    # ---- low level
    def cmd(self, c):
        with self.lock: self.s.sendall((c + "\n").encode())
    def query(self, c):
        with self.lock:
            self.s.sendall((c + "\n").encode()); buf = b""
            while not buf.endswith(b"\n"): buf += self.s.recv(4096)
        return buf.decode().strip()
    # ---- configuration
    def configure(self, current_range="auto", voltage_range=300):
        """current_range: 'auto' or amps (0.005 .. 20); voltage_range: 150/300/600 V."""
        self.cmd(":INTEGRATE:RESET"); time.sleep(0.4)   # ranges are locked while an integration is running/stopped
        self.cmd(":INPUT:MODE ACDC")
        self.cmd(":INPUT:VOLTAGE:RANGE %g" % voltage_range)
        if current_range == "auto": self.cmd(":INPUT:CURRENT:AUTO 1")
        else: self.cmd(":INPUT:CURRENT:AUTO 0"); self.cmd(":INPUT:CURRENT:RANGE %g" % current_range)
        for i, it in enumerate(["U", "I", "P", "WH", "TIME"], 1): self.cmd(":NUMERIC:NORMAL:ITEM%d %s" % (i, it))
        self.cmd(":NUMERIC:NORMAL:NUMBER 5")
        self.cmd(":INTEGRATE:MODE MANUAL"); self.cmd(":INTEGRATE:FUNCTION WATT")
        time.sleep(0.5)
        return {"U_range": self.query(":INPUT:VOLTAGE:RANGE?"), "I_range": self.query(":INPUT:CURRENT:RANGE?"),
                "I_auto": self.query(":INPUT:CURRENT:AUTO?"), "items": self.query(":NUMERIC:NORMAL:VALUE?")}
    def values(self):
        """Returns dict U [V], I [A], P [W], WH [Wh], TIME [s] (TIME as reported, may be h,m,s)."""
        v = self.query(":NUMERIC:NORMAL:VALUE?").split(",")
        out = {}
        for k, x in zip(["U", "I", "P", "WH", "TIME"], v):
            try: out[k] = float(x)
            except ValueError: out[k] = x
        return out
    # ---- integrator control
    def integ_reset(self): self.cmd(":INTEGRATE:RESET")
    def integ_start(self): self.cmd(":INTEGRATE:START")
    def integ_stop(self): self.cmd(":INTEGRATE:STOP")
    def integ_state(self): return self.query(":INTEGRATE:STATE?")
    # ---- sampler thread (cross-check): integrate P at sample_hz
    def _loop(self):
        last = time.perf_counter()
        while self._run:
            try:
                p = self.values()["P"]
                now = time.perf_counter(); d = now - last; last = now
                if isinstance(p, float):
                    with self.lock: self.acc_J += p * d; self.p_sum += p; self.n += 1
            except Exception: pass
            time.sleep(max(0.0, self.dt - (time.perf_counter() - last)))
    def close(self):
        """Stop the sampler and close the socket between queries (an abandoned half-read query can wedge the meter's LAN session)."""
        self._run = False; time.sleep(2 * self.dt)
        with self.lock: self.s.close()
    # ---- RAPL-like API
    def read(self):
        v = self.values()
        with self.lock: return time.perf_counter(), {"wh": v.get("WH", 0.0), "time": v.get("TIME"), "acc_J": self.acc_J, "p_sum": self.p_sum, "n": self.n}
    def delta(self, s0, s1):
        (t0, a), (t1, b) = s0, s1
        n = b["n"] - a["n"]
        out = {"wh_J": (float(b["wh"]) - float(a["wh"])) * 3600.0, "p_J": b["acc_J"] - a["acc_J"],
               "p_mean_W": (b["p_sum"] - a["p_sum"]) / n if n else float("nan")}
        # The meter updates WH and TIME once per second: the raw WH difference can gain or lose up to ~1 s of energy
        # at each edge. wh_W = mean power over the meter's own whole seconds inside the window (edge-error free in
        # count, only shifted by <1 s); wh_J_aligned = wh_W * host window length is the reference energy.
        try:
            dT = float(b["time"]) - float(a["time"])
            if dT >= 1:
                out["wh_W"] = out["wh_J"] / dT; out["wh_dT"] = dT; out["wh_J_aligned"] = out["wh_W"] * (t1 - t0)
        except (TypeError, ValueError): pass
        return t1 - t0, out

if __name__ == "__main__":
    import sys
    m = Meter(sys.argv[1] if len(sys.argv) > 1 else "192.0.2.1")
    print(m.idn)
    print("config:", m.configure(current_range="auto"))
    m.integ_reset(); m.integ_start(); s0 = m.read(); time.sleep(float(sys.argv[2]) if len(sys.argv) > 2 else 5)
    s1 = m.read(); m.integ_stop()
    dt, J = m.delta(s0, s1); print("window %.1f s:" % dt, {k: round(v, 3) for k, v in J.items()}, "state", m.integ_state(), "values", m.values())
