#!/usr/bin/env python3
"""
hbf_model.py -- Analytical sizing / performance model for the HBF-based
LLM inference accelerator described in tex/hbf_accelerator.tex.

Target workload : Llama-3.1-405B (dense), MXFP4 weights, FP8 KV cache.
Memory          : SanDisk HBF (weights, UCIe-attached), Micron HBM4 (KV cache).
Compute         : 1 large MXFP4 systolic array (all weight GEMMs, FFN-dominated)
                  + 4 small FP8 systolic arrays (KV-side attention).

Every number that appears in the document is produced here and written to
../tex/generated/ as LaTeX macros (macros.tex), tables (tab_*.tex) and
pgfplots data (dat_*.dat).  Standard library only.

    python3 model/hbf_model.py
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "tex", "generated"))

KiB, MiB, GiB = 1024, 1024 ** 2, 1024 ** 3
GB, TB = 1e9, 1e12
US, MS = 1e-6, 1e-3


# --------------------------------------------------------------------------
# Workload
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Model:
    name: str = "Llama-3.1-405B"
    layers: int = 126
    d: int = 16384           # hidden size
    ffn: int = 53248         # SwiGLU intermediate size
    hq: int = 128            # query heads
    hkv: int = 8             # KV heads (GQA)
    hd: int = 128            # head dim
    vocab: int = 128256
    w_bits: float = 4.25     # MXFP4: 32 x 4b E2M1 + one 8b E8M0 scale
    kv_elem_bytes: float = 1.0   # FP8 E4M3
    act_bytes: float = 2.0   # BF16 activations kept in on-chip SRAM

    # ---- parameter counts -------------------------------------------------
    @property
    def q_params(self): return self.d * self.hq * self.hd
    @property
    def kv_params(self): return 2 * self.d * self.hkv * self.hd
    @property
    def o_params(self): return self.hq * self.hd * self.d
    @property
    def attn_params(self): return self.q_params + self.kv_params + self.o_params
    @property
    def ffn_params(self): return 3 * self.d * self.ffn
    @property
    def norm_params_layer(self): return 2 * self.d
    @property
    def gemm_params_layer(self): return self.attn_params + self.ffn_params
    @property
    def emb_params(self): return self.vocab * self.d
    @property
    def total_params(self):
        return (self.layers * (self.gemm_params_layer + self.norm_params_layer)
                + 2 * self.emb_params + self.d)

    # ---- bytes -------------------------------------------------------------
    @property
    def bpp(self): return self.w_bits / 8.0      # bytes per weight
    @property
    def layer_w_bytes(self):
        return self.gemm_params_layer * self.bpp + self.norm_params_layer * 2
    @property
    def ffn_w_bytes(self): return self.ffn_params * self.bpp
    @property
    def attn_w_bytes(self): return self.attn_params * self.bpp
    @property
    def lm_head_bytes(self): return self.emb_params * self.bpp
    @property
    def stored_bytes(self):
        return self.layers * self.layer_w_bytes + 2 * self.lm_head_bytes + self.d * 2
    @property
    def streamed_bytes_step(self):
        """Bytes read from HBF per decode step (embedding rows are gathered,
        not streamed)."""
        return self.layers * self.layer_w_bytes + self.lm_head_bytes
    @property
    def kv_bytes_token_layer(self): return 2 * self.hkv * self.hd * self.kv_elem_bytes
    @property
    def kv_bytes_token(self): return self.layers * self.kv_bytes_token_layer
    @property
    def group(self): return self.hq // self.hkv


# --------------------------------------------------------------------------
# Hardware
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class HW:
    f: float = 1.5e9            # core clock (TSMC N3, assumed)
    # big MXFP4 array (weight-stationary, 1 W4A8 MAC / PE / cycle)
    big_r: int = 1024
    big_c: int = 1024
    # attention arrays (FP8, weight(K/V)-stationary, double-buffered)
    att_n: int = 4
    att_r: int = 256
    att_load_rows: int = 16     # stationary rows loaded per cycle per array
    # HBF (SanDisk; OCP HBF spec: 512 GB/stack, 0.4-3.0 TB/s grades, UCIe)
    n_hbf: int = 4
    hbf_bw: float = 1.6e12      # per stack (mid grade, assumed)
    hbf_cap: float = 512e9
    hbf_lat: float = 30e-6      # first-byte read latency (assumed)
    hbf_eff: float = 0.90
    hbf_page: int = 16 * KiB    # read granule per sub-array (assumed)
    # HBM4 (Micron 12-high: 36 GB, 2048-bit, >11 Gb/s/pin => 2.8 TB/s)
    n_hbm: int = 4
    hbm_bw: float = 2.8e12
    hbm_cap: float = 36e9
    hbm_eff: float = 0.90
    kv_reserve: float = 8e9     # HBM kept for runtime, logits, spill, tables
    # on-die SRAM
    wpb: float = 512 * MiB      # weight prefetch buffer
    act_sram: float = 32 * MiB
    att_sram_each: float = 4 * MiB
    misc_sram: float = 3 * MiB
    # efficiencies
    eta_big_dec: float = 0.90
    eta_big_pf: float = 0.85
    eta_att_pf: float = 0.70
    vec_lanes: int = 8192       # BF16 elementwise ops / cycle (vector units)
    t_sync: float = 2e-6        # per-layer sync / pipeline fill overhead
    t_sample: float = 20e-6     # sampling + host notification per step

    # ---- derived -----------------------------------------------------------
    @property
    def peak_big(self): return 2 * self.big_r * self.big_c * self.f
    @property
    def peak_att(self): return self.att_n * 2 * self.att_r ** 2 * self.f
    @property
    def hbf_sus(self): return self.n_hbf * self.hbf_bw * self.hbf_eff
    @property
    def hbm_sus(self): return self.n_hbm * self.hbm_bw * self.hbm_eff
    @property
    def hbm_total(self): return self.n_hbm * self.hbm_cap
    @property
    def hbf_total(self): return self.n_hbf * self.hbf_cap
    @property
    def t_cover(self): return self.wpb / self.hbf_sus

    def att_dec_rate(self, m: Model) -> float:
        """KV bytes/s the attention arrays can consume in decode (GQA group
        of G query heads streams past a stationary K^T or V tile)."""
        G = m.group
        r = self.att_r
        # QK^T: stationary K^T tile = min(r,hd) rows (reduction) x r tokens
        rows_qk = min(r, m.hd)
        b_qk = rows_qk * r * m.kv_elem_bytes
        c_qk = max(G, math.ceil(rows_qk / self.att_load_rows))
        # PV: stationary V tile = r tokens (reduction) x min(r,hd) cols
        b_pv = r * min(r, m.hd) * m.kv_elem_bytes
        c_pv = max(G, math.ceil(r / self.att_load_rows))
        return self.att_n * self.f * (b_qk + b_pv) / (c_qk + c_pv)


M = Model()
H = HW()


# --------------------------------------------------------------------------
# Core equations
# --------------------------------------------------------------------------
def kv_capacity_tokens(m: Model, hw: HW) -> int:
    return int((hw.hbm_total - hw.kv_reserve) // m.kv_bytes_token)


def b_max(m: Model, hw: HW, ctx: int) -> int:
    return kv_capacity_tokens(m, hw) // ctx


def b_star(m: Model, hw: HW) -> float:
    """Token batch at which big-array GEMM time == HBF streaming time."""
    return hw.big_r * hw.big_c * hw.f * hw.eta_big_dec * m.bpp / hw.hbf_sus


def decode_step(m: Model, hw: HW, B: int, ctx: int, T_pf: int = 0,
                pf_pos: int = 0) -> dict:
    """One decode step for B sequences of context ctx, optionally carrying
    T_pf chunked-prefill tokens at average position pf_pos."""
    T = B + T_pf
    P_l = m.gemm_params_layer
    t_W = m.layer_w_bytes / hw.hbf_sus
    t_big = P_l * T / (hw.big_r * hw.big_c * hw.f * hw.eta_big_dec)
    kv_layer = B * ctx * m.kv_bytes_token_layer + T_pf * pf_pos * m.kv_bytes_token_layer
    t_att_dec = kv_layer / min(hw.hbm_sus, hw.att_dec_rate(m))
    t_att_pf = 4 * T_pf * pf_pos * m.hq * m.hd / (hw.peak_att * hw.eta_att_pf)
    t_att = t_att_dec + t_att_pf
    vec_elems = T * (8 * m.d + 3 * m.ffn)
    t_vec = hw.t_sync + vec_elems / (hw.vec_lanes * hw.f)
    exposed = max(0.0, t_att - hw.t_cover)
    t_chain = t_big + t_att + t_vec
    t_stream = t_W + exposed
    t_layer = max(t_chain, t_stream)
    t_lm = max(m.lm_head_bytes / hw.hbf_sus,
               m.emb_params * B / (hw.big_r * hw.big_c * hw.f * hw.eta_big_dec))
    t_step = m.layers * t_layer + t_lm + hw.t_sample
    return dict(
        B=B, ctx=ctx, T=T, T_pf=T_pf, t_W=t_W, t_big=t_big, t_att=t_att,
        t_att_dec=t_att_dec, t_att_pf=t_att_pf, t_vec=t_vec, exposed=exposed,
        t_chain=t_chain, t_stream=t_stream, t_layer=t_layer, t_lm=t_lm,
        t_step=t_step, tps_user=1.0 / t_step, tps_chip=B / t_step,
        bound="HBF" if t_stream >= t_chain else "compute",
        kv_step=kv_layer * m.layers,
        big_util=t_big / t_layer,
    )


def max_prefill_absorb(m: Model, hw: HW, B: int, ctx: int, pf_pos: int,
                       slack: float = 1.05) -> int:
    """Largest number of chunked-prefill tokens per step that slows the
    decode step by at most (slack-1)."""
    base = decode_step(m, hw, B, ctx)["t_step"]
    lo, hi = 0, 4096
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if decode_step(m, hw, B, ctx, mid, pf_pos)["t_step"] <= base * slack:
            lo = mid
        else:
            hi = mid - 1
    return lo


def prefill(m: Model, hw: HW, S: int, chunk: int = 2048) -> dict:
    """Dedicated (no concurrent decode) prefill of one S-token prompt."""
    n_c = math.ceil(S / chunk)
    gemm = 2 * m.layers * m.gemm_params_layer * S + 2 * m.emb_params
    att = m.layers * 2 * S * S * m.hq * m.hd          # causal QK^T + PV
    t_gemm = gemm / (hw.peak_big * hw.eta_big_pf)
    t_att = att / (hw.peak_att * hw.eta_att_pf)
    t_w = n_c * m.streamed_bytes_step / hw.hbf_sus
    ttft = max(t_gemm, t_att, t_w) + min(t_gemm, t_att) / n_c
    # Option: big array runs FP8 x FP8 at half rate and takes a share x of
    # the attention FLOPs so that both engines finish together.
    A = hw.peak_att * hw.eta_att_pf
    Bb = 0.5 * hw.peak_big * hw.eta_big_pf
    x = max(0.0, (att / A - t_gemm) / (1 / A + 1 / Bb))
    t_assist = max(t_gemm + x / Bb, (att - x) / A, t_w)
    ttft_assist = t_assist + min(t_gemm, t_att) / n_c
    return dict(S=S, gemm=gemm, att=att, t_gemm=t_gemm, t_att=t_att,
                t_w=t_w, ttft=ttft, ttft_assist=ttft_assist)


# --------------------------------------------------------------------------
# Area / power (first-order, N3, all coefficients assumed)
# --------------------------------------------------------------------------
AREA = dict(
    pe_fp4_um2=55.0,      # W4A8 MAC + FP32 acc + shadow weight reg
    pe_fp8_um2=140.0,     # FP8 MAC + FP32 acc + shadow reg
    array_ovh=1.30,       # distribution, scale units, edge accumulators
    sram_mb_per_mm2=30.0, # effective macro density (Mbit/mm^2)
    vec_mm2=20.0,
    hbm_phy_mm2=14.0,     # per HBM4 PHY + controller
    hbf_phy_mm2=9.0,      # per HBF UCIe-A PHY cluster + controller
    cpu_ucie_mm2=5.0,
    ctrl_mm2=40.0,        # NoC, DMA, prefetch engine, SMMU/ATC, cmd proc
    whitespace=1.15,
)

ENERGY = dict(
    hbf_pj_bit=4.0,       # NAND sense + UCIe transport (assumed)
    hbm_pj_bit=3.0,       # HBM4 incl. PHY (assumed)
    hbm_static_w=5.0,     # per stack background
    hbf_static_w=4.0,     # per stack background
    mac4_pj=0.12,
    mac8_pj=0.30,
    sram_pj_bit=0.20,
    static_w_mm2=0.08,    # leakage + clock tree + misc per die mm^2
    cpu_w=120.0,
)


def area(m: Model, hw: HW) -> dict:
    a = {}
    a["big"] = hw.big_r * hw.big_c * AREA["pe_fp4_um2"] * AREA["array_ovh"] / 1e6
    a["att"] = hw.att_n * hw.att_r ** 2 * AREA["pe_fp8_um2"] * AREA["array_ovh"] / 1e6
    sram_bits = 8 * (hw.wpb + hw.act_sram + hw.att_n * hw.att_sram_each + hw.misc_sram)
    a["sram"] = sram_bits / 1e6 / AREA["sram_mb_per_mm2"]
    a["vec"] = AREA["vec_mm2"]
    a["hbm_phy"] = hw.n_hbm * AREA["hbm_phy_mm2"]
    a["hbf_phy"] = hw.n_hbf * AREA["hbf_phy_mm2"]
    a["cpu_ucie"] = AREA["cpu_ucie_mm2"]
    a["ctrl"] = AREA["ctrl_mm2"]
    sub = sum(a.values())
    a["white"] = sub * (AREA["whitespace"] - 1)
    a["total"] = sub * AREA["whitespace"]
    return a


def power(m: Model, hw: HW, B: int, ctx: int, T_pf: int, pf_pos: int) -> dict:
    s = decode_step(m, hw, B, ctx, T_pf, pf_pos)
    t = s["t_step"]
    p = {}
    hbf_bw = m.streamed_bytes_step / t
    p["hbf"] = hbf_bw * 8 * ENERGY["hbf_pj_bit"] * 1e-12 + hw.n_hbf * ENERGY["hbf_static_w"]
    hbm_bw = s["kv_step"] / t
    p["hbm"] = hbm_bw * 8 * ENERGY["hbm_pj_bit"] * 1e-12 + hw.n_hbm * ENERGY["hbm_static_w"]
    macs4 = (m.layers * m.gemm_params_layer + m.emb_params) * s["T"]
    p["big"] = macs4 / t * ENERGY["mac4_pj"] * 1e-12
    macs8 = m.layers * (2 * B * ctx * m.hq * m.hd + 2 * T_pf * pf_pos * m.hq * m.hd)
    p["att"] = macs8 / t * ENERGY["mac8_pj"] * 1e-12
    sram_bytes = 2 * m.streamed_bytes_step + 2 * s["kv_step"]
    p["sram"] = sram_bytes / t * 8 * ENERGY["sram_pj_bit"] * 1e-12
    p["static"] = area(m, hw)["total"] * ENERGY["static_w_mm2"]
    p["accel"] = sum(p.values())
    p["cpu"] = ENERGY["cpu_w"]
    p["pkg"] = p["accel"] + p["cpu"]
    p["hbf_bw"] = hbf_bw
    p["hbm_bw"] = hbm_bw
    p["tok_per_j"] = (B + T_pf) / t / p["pkg"]
    return p


# --------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------
MACROS: list[tuple[str, str]] = []


def mac(name: str, val) -> None:
    assert name.isalpha(), name
    MACROS.append((name, str(val)))


def f0(x): return f"{x:,.0f}".replace(",", "{,}")
def f1(x): return f"{x:,.1f}".replace(",", "{,}")
def f2(x): return f"{x:,.2f}".replace(",", "{,}")
def f3(x): return f"{x:.3f}"


def ctx_lbl(c: int) -> str:
    return f"{c // 1024}K"


def write(name: str, text: str) -> None:
    with open(os.path.join(OUT, name), "w") as fh:
        fh.write(text)


def table(name: str, colspec: str, header: list[str], rows: list[list[str]],
          hl_row: int | None = None) -> None:
    lines = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule",
             " & ".join(header) + " \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        line = " & ".join(r) + " \\\\"
        if hl_row is not None and i == hl_row:
            line = "\\rowcolor{hl} " + line
        lines.append(line)
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write(name, "\n".join(lines))


# --------------------------------------------------------------------------
# Main study
# --------------------------------------------------------------------------
def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    m, hw = M, H

    # ---------------- sanity checks ----------------
    assert abs(m.total_params / 405e9 - 1) < 0.01, m.total_params
    assert m.kv_bytes_token == 258048, m.kv_bytes_token
    assert abs(m.stored_bytes / 216e9 - 1) < 0.01, m.stored_bytes

    # ---------------- workload macros ----------------
    mac("ParamTotalB", f1(m.total_params / 1e9))
    mac("ParamAttnLayerM", f0(m.attn_params / 1e6))
    mac("ParamFfnLayerM", f0(m.ffn_params / 1e6))
    mac("ParamLayerB", f2(m.gemm_params_layer / 1e9))
    mac("ParamEmbB", f2(m.emb_params / 1e9))
    mac("FfnFracPct", f1(100 * m.layers * m.ffn_params / m.total_params))
    mac("AttnFracPct", f1(100 * m.layers * m.attn_params / m.total_params))
    mac("WStoredGB", f1(m.stored_bytes / GB))
    mac("WStreamGB", f1(m.streamed_bytes_step / GB))
    mac("WLayerMB", f0(m.layer_w_bytes / 1e6))
    mac("WFfnLayerMB", f0(m.ffn_w_bytes / 1e6))
    mac("WAttnLayerMB", f0(m.attn_w_bytes / 1e6))
    mac("WLmHeadMB", f0(m.lm_head_bytes / 1e6))
    mac("KVTokLayerB", f0(m.kv_bytes_token_layer))
    mac("KVTokB", f0(m.kv_bytes_token))
    mac("KVTokKiB", f0(m.kv_bytes_token / KiB))
    for c, nm in ((8192, "Eight"), (32768, "ThirtyTwo"), (131072, "OneTwentyEight")):
        mac(f"KVSeq{nm}KGB", f1(c * m.kv_bytes_token / GB))
    mac("GQAGroup", m.group)
    mac("DecFlopPerTokG", f0(2 * m.total_params / 1e9))

    # workload table: per-layer breakdown
    rows = [
        ["Q projection", f"$d\\times H_q d_h$", f2(m.q_params / 1e6), f1(m.q_params * m.bpp / 1e6)],
        ["K,V projections", f"$2\\,d\\times H_{{kv}} d_h$", f2(m.kv_params / 1e6), f1(m.kv_params * m.bpp / 1e6)],
        ["O projection", f"$H_q d_h\\times d$", f2(m.o_params / 1e6), f1(m.o_params * m.bpp / 1e6)],
        ["FFN (gate, up, down)", f"$3\\,d\\times d_{{ff}}$", f2(m.ffn_params / 1e6), f1(m.ffn_params * m.bpp / 1e6)],
        ["\\textbf{Per layer}", "", f2(m.gemm_params_layer / 1e6), f1(m.gemm_params_layer * m.bpp / 1e6)],
        [f"\\textbf{{All {m.layers} layers}}", "", f2(m.layers * m.gemm_params_layer / 1e6), f1(m.layers * m.gemm_params_layer * m.bpp / 1e6)],
        ["Embedding + LM head", f"$2\\,V\\times d$", f2(2 * m.emb_params / 1e6), f1(2 * m.lm_head_bytes / 1e6)],
        ["\\textbf{Total}", "", f2(m.total_params / 1e6), f1(m.stored_bytes / 1e6)],
    ]
    table("tab_workload.tex", "llrr", ["Tensor", "Shape", "Params (M)", "MXFP4 (MB)"], rows)

    # KV table vs context
    rows = []
    for c in (2048, 8192, 32768, 131072):
        rows.append([ctx_lbl(c), f1(c * m.kv_bytes_token / GB),
                     f0(kv_capacity_tokens(m, hw) // c)])
    table("tab_kv.tex", "lrr", ["Context", "KV / sequence (GB)", "Max sequences in HBM4"], rows)

    # ---------------- HW macros ----------------
    mac("Freq", f1(hw.f / 1e9))
    mac("BigR", hw.big_r); mac("BigC", hw.big_c)
    mac("BigPEs", f0(hw.big_r * hw.big_c))
    mac("BigPeakPF", f2(hw.peak_big / 1e15))
    mac("AttN", hw.att_n); mac("AttR", hw.att_r)
    mac("AttPEs", f0(hw.att_n * hw.att_r ** 2))
    mac("AttPeakTF", f0(hw.peak_att / 1e12))
    mac("AttEachPeakTF", f0(hw.peak_att / hw.att_n / 1e12))
    mac("AttLoadRows", hw.att_load_rows)
    mac("NHbf", hw.n_hbf); mac("NHbm", hw.n_hbm)
    mac("HbfBwStack", f1(hw.hbf_bw / TB))
    mac("HbfBwTot", f1(hw.n_hbf * hw.hbf_bw / TB))
    mac("HbfBwSus", f2(hw.hbf_sus / TB))
    mac("HbfCapTot", f0(hw.hbf_total / GB))
    mac("HbfLatUs", f0(hw.hbf_lat / US))
    mac("HbmBwStack", f1(hw.hbm_bw / TB))
    mac("HbmBwTot", f1(hw.n_hbm * hw.hbm_bw / TB))
    mac("HbmBwSus", f2(hw.hbm_sus / TB))
    mac("HbmCapTot", f0(hw.hbm_total / GB))
    mac("KVReserveGB", f0(hw.kv_reserve / GB))
    mac("KVCapTok", f0(kv_capacity_tokens(m, hw)))
    mac("KVCapKTok", f0(kv_capacity_tokens(m, hw) / 1000))
    mac("WpbMiB", f0(hw.wpb / MiB))
    mac("TCoverUs", f1(hw.t_cover / US))
    mac("AttDecRateTB", f1(hw.att_dec_rate(m) / TB))
    mac("BStar", f0(b_star(m, hw)))
    mac("ModelFitsX", f1(hw.hbf_total / m.stored_bytes))
    tile_bytes = hw.big_r * hw.big_c * m.bpp
    mac("BigTileKB", f0(tile_bytes / 1000))
    mac("BigTileCycles", f0(tile_bytes / (hw.hbf_sus / hw.f)))
    mac("HbfBytesPerCycle", f0(hw.hbf_sus / hw.f))
    mac("TWLayerUs", f1(m.layer_w_bytes / hw.hbf_sus / US))
    mac("TWStepMs", f1(m.streamed_bytes_step / hw.hbf_sus / MS))
    mac("TokSUserMax", f1(1 / (m.streamed_bytes_step / hw.hbf_sus)))

    # ---------------- design point ----------------
    CTX_D = 8192
    B_D = b_max(m, hw, CTX_D)
    PF_POS = 2048
    d0 = decode_step(m, hw, B_D, CTX_D)
    T_abs = max_prefill_absorb(m, hw, B_D, CTX_D, PF_POS)
    d1 = decode_step(m, hw, B_D, CTX_D, T_abs, PF_POS)
    mac("CtxD", "8K"); mac("BD", B_D); mac("PfPos", "2K")
    mac("DStepMs", f1(d0["t_step"] / MS))
    mac("DTpsUser", f1(d0["tps_user"]))
    mac("DTpsChip", f0(d0["tps_chip"]))
    mac("DTLayerUs", f1(d0["t_layer"] / US))
    mac("DTBigUs", f1(d0["t_big"] / US))
    mac("DTAttUs", f1(d0["t_att"] / US))
    mac("DTWUs", f1(d0["t_W"] / US))
    mac("DExposedUs", f1(d0["exposed"] / US))
    mac("DBound", d0["bound"])
    mac("DBigUtilPct", f0(100 * d0["big_util"]))
    mac("DKVStepGB", f1(d0["kv_step"] / GB))
    mac("PfAbsorb", T_abs)
    mac("PfAbsorbTps", f0(T_abs / d1["t_step"]))
    mac("DMixStepMs", f1(d1["t_step"] / MS))
    mac("DMixTotTok", B_D + T_abs)
    mac("DMixBigUtilPct", f0(100 * d1["big_util"]))

    # single user, short context
    s1 = decode_step(m, hw, 1, 8192)
    mac("SingleTps", f1(s1["tps_user"]))
    mac("SingleStepMs", f1(s1["t_step"] / MS))

    # design point table: per-layer breakdown
    rows = [
        ["Weight stream $t_W$ (HBF)", f1(d0["t_W"] / US), f1(d1["t_W"] / US)],
        ["Big-array GEMMs $t_{big}$", f1(d0["t_big"] / US), f1(d1["t_big"] / US)],
        ["Attention $t_{att}$ (HBM4 + attn arrays)", f1(d0["t_att"] / US), f1(d1["t_att"] / US)],
        ["Vector ops + sync $t_{vec}$", f1(d0["t_vec"] / US), f1(d1["t_vec"] / US)],
        ["WPB cover $t_{cover}$", f1(hw.t_cover / US), f1(hw.t_cover / US)],
        ["Exposed attention", f1(d0["exposed"] / US), f1(d1["exposed"] / US)],
        ["Compute chain $t_{big}+t_{att}+t_{vec}$", f1(d0["t_chain"] / US), f1(d1["t_chain"] / US)],
        ["\\textbf{Layer time}", f1(d0["t_layer"] / US), f1(d1["t_layer"] / US)],
        ["\\textbf{Decode step} (ms)", f1(d0["t_step"] / MS), f1(d1["t_step"] / MS)],
        ["Tokens/s per user", f1(d0["tps_user"]), f1(d1["tps_user"])],
        ["Decode tokens/s per chip", f0(d0["tps_chip"]), f0(d1["tps_chip"])],
        ["Prefill tokens/s per chip (absorbed)", "0", f0(T_abs / d1["t_step"])],
        ["Big-array utilisation", f"{100*d0['big_util']:.0f}\\%", f"{100*d1['big_util']:.0f}\\%"],
        ["Limiter", d0["bound"], d1["bound"]],
    ]
    table("tab_designpoint.tex", "lrr",
          ["Per layer ($\\mu$s unless noted)", f"Decode only (B={B_D})",
           f"+{T_abs} prefill tok/step"], rows)

    # ---------------- stack-mix study ----------------
    rows = []
    best = None
    for nf, nm in ((2, 6), (3, 5), (4, 4), (5, 3), (6, 2)):
        h2 = replace(hw, n_hbf=nf, n_hbm=nm)
        r = [f"{nf} + {nm}", f1(h2.n_hbf * h2.hbf_bw / TB), f0(h2.hbm_total / GB),
             f1(1 / (m.streamed_bytes_step / h2.hbf_sus))]
        score = 0
        for c in (8192, 32768):
            b = b_max(m, h2, c)
            s = decode_step(m, h2, b, c) if b > 0 else None
            r += [str(b), f0(s["tps_chip"]) if s else "--"]
            score += s["tps_chip"] if s else 0
        rows.append((score, nf, r))
    best_score = max(x[0] for x in rows)
    hl = [i for i, x in enumerate(rows) if x[0] == best_score][0]
    assert rows[hl][1] == hw.n_hbf, "baseline stack mix is not the best one"
    table("tab_stackmix.tex", "lrrrrrrr",
          ["HBF+HBM4", "HBF TB/s", "HBM GB", "tok/s/user$_{max}$",
           "$B_{8K}$", "tok/s$_{8K}$", "$B_{32K}$", "tok/s$_{32K}$"],
          [x[2] for x in rows], hl_row=hl)

    # ---------------- big array sweep ----------------
    rows = []
    cands = [(256, 256), (512, 512), (512, 1024), (1024, 1024), (2048, 1024)]
    for (r_, c_) in cands:
        h2 = replace(hw, big_r=r_, big_c=c_)
        bs = b_star(m, h2)
        dd = decode_step(m, h2, B_D, CTX_D)
        ta = max_prefill_absorb(m, h2, B_D, CTX_D, PF_POS)
        dm = decode_step(m, h2, B_D, CTX_D, ta, PF_POS)
        p8 = prefill(m, h2, 8192)
        p32 = prefill(m, h2, 32768)
        rows.append([f"{r_}$\\times${c_}", f2(h2.peak_big / 1e15), f0(bs),
                     f1(dd["tps_user"]), f0(ta / dm["t_step"]),
                     f1(p8["ttft"]), f1(p32["ttft"]),
                     f0(area(m, h2)["big"])])
    hl = cands.index((hw.big_r, hw.big_c))
    table("tab_bigsweep.tex", "lrrrrrrr",
          ["Big array", "PF (MXFP4)", "$B^{*}$", "tok/s/user",
           "Prefill tok/s", "TTFT 8K (s)", "TTFT 32K (s)", "mm$^2$"], rows, hl_row=hl)

    # ---------------- attention array sweep ----------------
    rows = []
    acands = [64, 128, 256, 512]
    for r_ in acands:
        h2 = replace(hw, att_r=r_)
        rate = h2.att_dec_rate(m)
        dd = decode_step(m, h2, B_D, CTX_D)
        p32 = prefill(m, h2, 32768)
        rows.append([f"4 $\\times$ {r_}$\\times${r_}", f0(h2.peak_att / 1e12),
                     f1(rate / TB), f"{min(1.0, rate / h2.hbm_sus) * 100:.0f}\\%",
                     f1(dd["t_att"] / US), f1(dd["tps_user"]),
                     f1(p32["t_att"]), f0(area(m, h2)["att"])])
    hl = acands.index(hw.att_r)
    table("tab_attsweep.tex", "lrrrrrrr",
          ["Attn arrays", "TF (FP8)", "KV TB/s", "of HBM", "$t_{att}$ ($\\mu$s)",
           "tok/s/user", "Attn 32K (s)", "mm$^2$"], rows, hl_row=hl)

    # ---------------- WPB ablation ----------------
    rows = []
    dat = ["wpb tpschip tpsuser area"]
    wcands = [0, 64, 128, 256, 512, 1024]
    for w in wcands:
        h2 = replace(hw, wpb=w * MiB)
        dd = decode_step(m, h2, B_D, CTX_D)
        rows.append([f0(w), f1(h2.t_cover / US), f1(dd["exposed"] / US),
                     f1(dd["t_step"] / MS), f1(dd["tps_user"]), f0(dd["tps_chip"]),
                     f0(area(m, h2)["sram"])])
        dat.append(f"{w} {dd['tps_chip']:.1f} {dd['tps_user']:.2f} {area(m, h2)['sram']:.1f}")
    hl = wcands.index(int(hw.wpb / MiB))
    table("tab_wpb.tex", "rrrrrrr",
          ["WPB (MiB)", "$t_{cover}$ ($\\mu$s)", "Exposed ($\\mu$s/layer)", "Step (ms)",
           "tok/s/user", "tok/s/chip", "SRAM mm$^2$"], rows, hl_row=hl)
    write("dat_wpb.dat", "\n".join(dat) + "\n")
    h0 = replace(hw, wpb=0)
    mac("NoWpbTpsChip", f0(decode_step(m, h0, B_D, CTX_D)["tps_chip"]))

    # ---------------- context sweep ----------------
    dat = ["ctx bmax tpsuser tpschip"]
    rows = []
    for c in (2048, 4096, 8192, 16384, 32768, 65536, 131072):
        b = b_max(m, hw, c)
        s = decode_step(m, hw, b, c)
        dat.append(f"{c // 1024} {b} {s['tps_user']:.2f} {s['tps_chip']:.1f}")
        rows.append([ctx_lbl(c), str(b), f1(s["t_step"] / MS), f1(s["tps_user"]),
                     f0(s["tps_chip"]), f1(s["exposed"] / US), s["bound"]])
    write("dat_ctx.dat", "\n".join(dat) + "\n")
    table("tab_ctx.tex", "lrrrrrl",
          ["Context", "$B_{max}$", "Step (ms)", "tok/s/user", "tok/s/chip",
           "Exposed ($\\mu$s)", "Limiter"], rows)

    # batch sweep at 8K and 32K
    for c, nm in ((8192, "8k"), (32768, "32k")):
        dat = ["b tpsuser tpschip"]
        bm = b_max(m, hw, c)
        b = 1
        while b <= bm:
            s = decode_step(m, hw, b, c)
            dat.append(f"{b} {s['tps_user']:.2f} {s['tps_chip']:.1f}")
            b *= 2
        if (b // 2) != bm:
            s = decode_step(m, hw, bm, c)
            dat.append(f"{bm} {s['tps_user']:.2f} {s['tps_chip']:.1f}")
        write(f"dat_batch_{nm}.dat", "\n".join(dat) + "\n")

    # ---------------- prefill / TTFT ----------------
    dat = ["s ttft tgemm tatt ttftassist"]
    rows = []
    for S in (2048, 4096, 8192, 16384, 32768, 65536, 131072):
        p = prefill(m, hw, S)
        dat.append(f"{S // 1024} {p['ttft']:.3f} {p['t_gemm']:.3f} {p['t_att']:.3f} {p['ttft_assist']:.3f}")
        rows.append([ctx_lbl(S), f1(p["gemm"] / 1e15), f1(p["att"] / 1e15),
                     f2(p["t_gemm"]), f2(p["t_att"]), f2(p["ttft"]), f2(p["ttft_assist"])])
    write("dat_ttft.dat", "\n".join(dat) + "\n")
    table("tab_ttft.tex", "lrrrrrr",
          ["Prompt", "GEMM PFLOP", "Attn PFLOP", "$t_{GEMM}$ (s)", "$t_{attn}$ (s)",
           "TTFT (s)", "TTFT, FP8 assist (s)"], rows)
    mac("TtftOneTwentyEightK", f0(prefill(m, hw, 131072)["ttft"]))
    mac("TtftOneTwentyEightKAssist", f0(prefill(m, hw, 131072)["ttft_assist"]))
    mac("TtftEightK", f1(prefill(m, hw, 8192)["ttft"]))
    mac("TtftThirtyTwoK", f1(prefill(m, hw, 32768)["ttft"]))
    mac("TtftTwoK", f2(prefill(m, hw, 2048)["ttft"]))
    mac("PfDedTps", f0(8192 / prefill(m, hw, 8192)["ttft"]))

    # ---------------- HBF grade sensitivity ----------------
    rows = []
    for g in (0.4, 0.8, 1.6, 2.4, 3.0):
        h2 = replace(hw, hbf_bw=g * TB)
        s1_ = decode_step(m, h2, 1, 8192)
        sd = decode_step(m, h2, B_D, CTX_D)
        rows.append([f1(g), f1(h2.n_hbf * g), f0(b_star(m, h2)), f1(s1_["tps_user"]),
                     f1(sd["tps_user"]), f0(sd["tps_chip"]), sd["bound"]])
    table("tab_hbfgrade.tex", "rrrrrrl",
          ["TB/s/stack", "Aggregate", "$B^{*}$", "tok/s (B=1)",
           f"tok/s/user (B={B_D})", "tok/s/chip", "Limiter"], rows, hl_row=2)

    # ---------------- prefetch / latency hiding ----------------
    rows = []
    for lat in (5, 10, 30, 50, 100):
        h2 = replace(hw, hbf_lat=lat * US)
        infl = h2.hbf_sus * h2.hbf_lat
        per_stack = infl / h2.n_hbf
        rows.append([f0(lat), f1(infl / MiB), f1(per_stack / MiB),
                     f0(per_stack / h2.hbf_page), f0(math.ceil(infl / tile_bytes)),
                     f1(100 * infl / m.layer_w_bytes)])
    table("tab_prefetch.tex", "rrrrrr",
          ["Latency ($\\mu$s)", "In flight (MiB)", "Per stack (MiB)",
           "Outstanding reads/stack", "Lead (big tiles)", "\\% of a layer"], rows, hl_row=2)
    infl = hw.hbf_sus * hw.hbf_lat
    mac("InflightMiB", f0(infl / MiB))
    mac("InflightStackMiB", f0(infl / hw.n_hbf / MiB))
    mac("OutstandingReads", f0(infl / hw.n_hbf / hw.hbf_page))
    mac("LeadTiles", f0(math.ceil(infl / tile_bytes)))
    mac("HbfPageKiB", f0(hw.hbf_page / KiB))
    mac("DescPerStep", f0(m.streamed_bytes_step / tile_bytes))

    # ---------------- read disturb / endurance ----------------
    steps_s = 1 / d1["t_step"]
    rd_day = steps_s * 86400
    rows = []
    for mode, rth, pe, capf in (("TLC (native)", 1e5, 3000, 1.0),
                                ("pSLC", 1e6, 30000, 1 / 3)):
        interval = rth / steps_s
        pe_yr = 365 * 86400 / interval
        life = pe / pe_yr
        rows.append([mode, f0(hw.hbf_total * capf / GB), f"{rth:.0e}".replace("e+0", "e"),
                     f1(interval / 3600), f0(pe_yr), f0(pe), f1(life)])
    table("tab_disturb.tex", "lrrrrrr",
          ["Mode", "Capacity (GB)", "Read-disturb limit", "Refresh every (h)",
           "P/E per year", "Endurance", "Life (yr)"], rows, hl_row=1)
    mac("StepsPerS", f1(steps_s))
    mac("ReadsPerDayM", f1(rd_day / 1e6))
    mac("PslcCapGB", f0(hw.hbf_total / 3 / GB))

    # ---------------- interconnect ----------------
    ucie_mod = 256e9            # UCIe-A x64 @ 32 GT/s, per direction
    mac("UcieModGB", f0(ucie_mod / GB))
    mac("HbfModsPerStack", f0(math.ceil(hw.hbf_bw / ucie_mod)))
    mac("HbfModsPerStackSixtyFour", f0(math.ceil(hw.hbf_bw / (2 * ucie_mod))))
    mac("CpuUcieMods", 4)
    mac("CpuUcieTB", f1(4 * ucie_mod / TB))
    mac("ModelLoadS", f1(m.stored_bytes / (4 * ucie_mod * 0.8)))

    # ---------------- SRAM / area / power ----------------
    sram_rows = [
        ["Weight prefetch buffer (WPB)", f0(hw.wpb / MiB), "HBF $\\rightarrow$ big array; covers attention phase"],
        ["Activation SRAM", f0(hw.act_sram / MiB), f"$T\\le 2B^*$ tokens $\\times$ $d_{{ff}}$ BF16, double-buffered"],
        [f"Attention SRAM ({hw.att_n}$\\times$)", f0(hw.att_n * hw.att_sram_each / MiB), "KV tile ring, Q, softmax state, partial O"],
        ["Descriptor / ATC / misc", f0(hw.misc_sram / MiB), "Prefetch descriptors, ATC, instruction"],
    ]
    tot_sram = hw.wpb + hw.act_sram + hw.att_n * hw.att_sram_each + hw.misc_sram
    sram_rows.append(["\\textbf{Total}", f0(tot_sram / MiB), ""])
    table("tab_sram.tex", "lrp{7cm}", ["Buffer", "MiB", "Purpose / sizing rule"], sram_rows)
    mac("SramTotMiB", f0(tot_sram / MiB))
    act_need = 2 * b_star(m, hw) * m.ffn * m.act_bytes
    mac("ActNeedMiB", f1(act_need / MiB))

    a = area(m, hw)
    names = [("big", f"Big MXFP4 array ({hw.big_r}$\\times${hw.big_c})"),
             ("att", f"Attention arrays ({hw.att_n}$\\times${hw.att_r}$^2$)"),
             ("sram", f"On-die SRAM ({f0(tot_sram / MiB)} MiB)"),
             ("vec", "Vector / SFU units"),
             ("hbm_phy", f"HBM4 PHY + ctrl ($\\times${hw.n_hbm})"),
             ("hbf_phy", f"HBF UCIe PHY + ctrl ($\\times${hw.n_hbf})"),
             ("cpu_ucie", "CPU UCIe (control + coherent)"),
             ("ctrl", "NoC, DMA, prefetch, SMMU-ATC, cmd proc"),
             ("white", "Whitespace / integration (15\\%)"),
             ("total", "\\textbf{Accelerator die total}")]
    table("tab_area.tex", "lr", ["Block", "mm$^2$ (N3)"],
          [[n, f0(a[k])] for k, n in names])
    mac("DieArea", f0(a["total"]))

    p = power(m, hw, B_D, CTX_D, T_abs, PF_POS)
    pn = [("hbf", f"HBF reads ({f1(p['hbf_bw'] / TB)} TB/s avg)"),
          ("hbm", f"HBM4 KV reads ({f1(p['hbm_bw'] / TB)} TB/s avg)"),
          ("big", "Big array MACs"), ("att", "Attention arrays"),
          ("sram", "SRAM traffic"), ("static", "Leakage, clock, misc"),
          ("accel", "\\textbf{Accelerator + memory}"),
          ("cpu", "Arm CPU chiplet"), ("pkg", "\\textbf{Package total}")]
    table("tab_power.tex", "lr", ["Component (design point, decode + prefill)", "W"],
          [[n, f0(p[k])] for k, n in pn])
    mac("PkgPower", f0(p["pkg"]))
    mac("AccelPower", f0(p["accel"]))
    mac("TokPerJ", f1(p["tok_per_j"]))

    # ---------------- assumptions table ----------------
    asm = [
        ["Model", "Llama-3.1-405B: $L$=126, $d$=16384, $d_{ff}$=53248, $H_q$=128, $H_{kv}$=8, $d_h$=128, $V$=128256", "Meta model card"],
        ["Weights", "MXFP4 (OCP MX v1.0): E2M1 + E8M0 scale / 32 = 4.25 b", "OCP MX spec"],
        ["KV cache", "FP8 E4M3, per-head scale; 1 B/element", "Requirement"],
        ["Activations", "MXFP8 into arrays; BF16 in SRAM; FP32 accumulate", "Design choice"],
        ["HBF", f"{hw.n_hbf} stacks $\\times$ 512 GB, {f1(hw.hbf_bw / TB)} TB/s/stack (mid of 0.4--3.0 grades), UCIe host i/f", "OCP HBF spec (2026); BW grade assumed"],
        ["HBF latency", f"{f0(hw.hbf_lat / US)} $\\mu$s first byte, {f0(hw.hbf_page / KiB)} KiB read granule", "Assumed (not published)"],
        ["HBM4", f"{hw.n_hbm} stacks $\\times$ 36 GB (12-high), 2048-bit, {f1(hw.hbm_bw / TB)} TB/s/stack", "Micron HBM4 (11 Gb/s/pin)"],
        ["Sustained efficiency", f"HBF {hw.hbf_eff:.0%}, HBM4 {hw.hbm_eff:.0%}".replace("%", "\\%"), "Assumed"],
        ["Clock / node", f"{f1(hw.f / 1e9)} GHz, TSMC N3", "Assumed"],
        ["Array efficiency", f"big {hw.eta_big_dec:.0%} decode / {hw.eta_big_pf:.0%} prefill; attention {hw.eta_att_pf:.0%} prefill".replace("%", "\\%"), "Assumed"],
        ["HBM reserve", f"{f0(hw.kv_reserve / GB)} GB for runtime, logits, spill", "Assumed"],
        ["UCIe", "UCIe-A x64 module at 32 GT/s = 256 GB/s/dir", "UCIe 1.1/2.0"],
    ]
    table("tab_assumptions.tex", "lp{8.4cm}p{3.6cm}", ["Item", "Value", "Source"], asm)

    # ---------------- macros file ----------------
    lines = ["% Auto-generated by model/hbf_model.py -- do not edit", ""]
    for k, v in MACROS:
        lines.append(f"\\newcommand{{\\{k}}}{{{v}\\xspace}}")
    write("macros.tex", "\n".join(lines) + "\n")

    # ---------------- console summary ----------------
    print(f"params            {m.total_params / 1e9:.2f} B")
    print(f"MXFP4 stored      {m.stored_bytes / GB:.1f} GB, streamed/step {m.streamed_bytes_step / GB:.1f} GB")
    print(f"KV/token          {m.kv_bytes_token} B")
    print(f"KV capacity       {kv_capacity_tokens(m, hw)} tokens")
    print(f"B*                {b_star(m, hw):.1f}")
    print(f"att decode rate   {hw.att_dec_rate(m) / TB:.2f} TB/s vs HBM sus {hw.hbm_sus / TB:.2f}")
    print(f"design B={B_D} ctx={CTX_D}: step {d0['t_step'] / MS:.2f} ms, "
          f"{d0['tps_user']:.1f} tok/s/user, {d0['tps_chip']:.0f} tok/s/chip, {d0['bound']}")
    print(f"  + {T_abs} prefill tok/step -> step {d1['t_step'] / MS:.2f} ms, "
          f"{T_abs / d1['t_step']:.0f} prefill tok/s")
    print(f"TTFT 8K {prefill(m, hw, 8192)['ttft']:.2f} s, 32K {prefill(m, hw, 32768)['ttft']:.2f} s")
    print(f"die area {a['total']:.0f} mm2, package power {p['pkg']:.0f} W")
    print(f"wrote {len(MACROS)} macros to {OUT}")


if __name__ == "__main__":
    main()
