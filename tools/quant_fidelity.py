#!/usr/bin/env python3
"""Exact full-vocab KL + paired strided PPL for MLX quantization fidelity.

Defaults mirror avlp12/qwen38_alis_mlx: KL uses non-overlapping ctx=2048
windows; PPL uses ctx=2048/stride=1024 and scores only newly covered targets.
"""
from __future__ import annotations
import argparse, gc, hashlib, json, math, os
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.utils import load

GIB = 1024**3


def target_spec(s):
    if "=" in s:
        label, path = s.split("=", 1)
        return label.strip(), path.strip()
    return Path(s).name or s, s


def weight_size(path):
    p = Path(os.path.expanduser(path))
    if not p.exists(): return {"base": None, "sidecar": None, "total": None}
    files = list(p.rglob("*.safetensors")) if p.is_dir() else [p]
    base = side = 0
    for f in files:
        if not f.is_file(): continue
        rel = str(f.relative_to(p) if p.is_dir() else f.name).lower()
        if any(k in rel for k in ("mtp", "draft", "drafter", "dflash")): side += f.stat().st_size
        else: base += f.stat().st_size
    return {"base": base, "sidecar": side, "total": base + side}


def sha(ids):
    return hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()


def logits(model, tokens):
    out = model(tokens)
    if hasattr(out, "logits"): out = out.logits
    elif isinstance(out, (tuple, list)): out = out[0]
    if out.ndim == 3: out = out[0]
    if out.ndim != 2: raise RuntimeError(f"unexpected logits shape {tuple(out.shape)}")
    return out


def logprobs(model, ids, strict_fp32=False):
    lg = logits(model, mx.array(ids, dtype=mx.int32)[None])
    if strict_fp32:
        lg = lg.astype(mx.float32)
        return lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    return (lg - mx.logsumexp(lg, axis=-1, keepdims=True)).astype(mx.float32)


def block_sem(x, block):
    n = len(x) // block
    if n < 2: return float(np.std(x, ddof=1) / math.sqrt(len(x))) if len(x) > 1 else 0.0
    b = x[:n*block].reshape(n, block).mean(1)
    return float(b.std(ddof=1) / math.sqrt(n))


def exact_kl(ref, tgt, ids, ctx, block, strict, tag):
    n = (len(ids)//ctx)*ctx
    if n < ctx: raise ValueError(f"{tag}: fewer than {ctx} tokens")
    ks, ag = [], []
    for j, i in enumerate(range(0, n, ctx), 1):
        r, t = logprobs(ref, ids[i:i+ctx], strict), logprobs(tgt, ids[i:i+ctx], strict)
        k = (mx.exp(r) * (r-t)).sum(-1)
        a = mx.argmax(r, -1) == mx.argmax(t, -1)
        mx.eval(k, a)
        ks.append(np.array(k, dtype=np.float64, copy=True)); ag.append(np.array(a, copy=True))
        del r, t, k, a; mx.clear_cache()
        if j % 4 == 0 or j == n//ctx: print(f"  KL {tag}: {j}/{n//ctx}", flush=True)
    k, a = np.concatenate(ks), np.concatenate(ag)
    return {"n_tokens": len(k), "mean_kl": float(k.mean()), "median_kl": float(np.median(k)),
            "p95_kl": float(np.percentile(k,95)), "p99_kl": float(np.percentile(k,99)),
            "max_kl": float(k.max()), "kl_block_sem": block_sem(k,block),
            "top1_agree_pct": float(a.mean()*100), "top1_flip_pct": float((1-a.mean())*100),
            "token_sha256": sha(ids[:n])}


def strided_nll(model, ids_np, ctx, stride, tag):
    ids, n, out, prev = mx.array(ids_np, dtype=mx.int32), len(ids_np), [], 0
    for j, begin in enumerate(range(0, n, stride), 1):
        end = min(begin+ctx, n)
        if end-begin < 2: break
        w = ids[begin:end]; lg = logits(model, w[None,:-1]); y = w[1:]
        k = min(end-prev, int(y.size))
        ce = nn.losses.cross_entropy(lg[-k:].astype(mx.float32), y[-k:], reduction="none")
        mx.eval(ce); out.append(np.array(ce, dtype=np.float64, copy=True)); prev = end
        del lg, y, ce; mx.clear_cache()
        if j % 8 == 0 or end == n: print(f"  PPL {tag}: {end}/{n}", flush=True)
        if end == n: break
    v = np.concatenate(out)
    if len(v) != n-1: raise RuntimeError(f"strided NLL {len(v)} != {n-1}")
    return v


def ppl_summary(r, t, block):
    d = t-r; rm, tm = float(r.mean()), float(t.mean()); rp, tp = math.exp(rm), math.exp(tm)
    se = block_sem(d, block); dm = float(d.mean())
    return {"n_tokens": len(r), "ref_ppl": rp, "target_ppl": tp, "ref_mean_nll": rm,
            "target_mean_nll": tm, "delta_nll": dm, "delta_nll_block_sem": se,
            "delta_nll_ci95": [dm-1.96*se, dm+1.96*se], "ppl_ratio": tp/rp,
            "ppl_loss_pct": (tp/rp-1)*100}


def weighted(d, key):
    n = sum(v["n_tokens"] for v in d.values())
    return sum(v[key]*v["n_tokens"] for v in d.values())/n


def overall_kl(d):
    top = weighted(d,"top1_agree_pct")
    return {"n_tokens": sum(v["n_tokens"] for v in d.values()), "mean_kl": weighted(d,"mean_kl"),
            "top1_agree_pct": top, "top1_flip_pct": 100-top}


def overall_ppl(d):
    rn, tn = weighted(d,"ref_mean_nll"), weighted(d,"target_mean_nll"); rp, tp = math.exp(rn), math.exp(tn)
    return {"n_tokens": sum(v["n_tokens"] for v in d.values()), "ref_ppl": rp, "target_ppl": tp,
            "delta_nll": tn-rn, "ppl_ratio": tp/rp, "ppl_loss_pct": (tp/rp-1)*100}


def table(report):
    rows = [("reference", report["reference"]["weight_gib"]["total"], 0.0, 0.0, 100.0)]
    for t in report["targets"]:
        rows.append((t["label"], t["weight_gib"]["total"], t["kl"]["overall"]["mean_kl"],
                     t["ppl"]["overall"]["ppl_loss_pct"], t["kl"]["overall"]["top1_agree_pct"]))
    lines = ["# Quantization fidelity summary", "",
             "| Model | Total GiB | Exact KL ↓ | ΔPPL % ↓ | Top-1 agree % ↑ | Pareto |",
             "|---|---:|---:|---:|---:|---|"]
    for name,size,kl,loss,top in rows:
        dom = size is not None and any(s is not None and s<=size and k<=kl and (s<size or k<kl)
                                       for n,s,k,l,tp in rows if n != name)
        sz = "—" if size is None else f"{size:.2f}"
        lines.append(f"| {name} | {sz} | {kl:.6f} | {loss:+.4f}% | {top:.3f}% | {'dominated' if dom else 'frontier'} |")
    return "\n".join(lines)+"\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True); ap.add_argument("--target", action="append", required=True)
    ap.add_argument("--corpus-dir", required=True, type=Path); ap.add_argument("--slices", default="en,ko,code")
    ap.add_argument("--ctx", type=int, default=2048); ap.add_argument("--stride", type=int, default=1024)
    ap.add_argument("--block", type=int, default=512); ap.add_argument("--strict-fp32-kl", action="store_true")
    ap.add_argument("--out", required=True, type=Path); a = ap.parse_args()
    slices = tuple(x.strip() for x in a.slices.split(",") if x.strip())
    if not 0 < a.stride <= a.ctx: raise SystemExit("need 0 < stride <= ctx")
    info = mx.device_info()
    if "max_recommended_working_set_size" in info: mx.set_wired_limit(info["max_recommended_working_set_size"])

    texts = {s:(a.corpus_dir/f"{s}.txt").read_text(encoding="utf-8") for s in slices}
    print(f"loading reference {a.ref}", flush=True); ref, tok = load(a.ref, lazy=False)
    ids = {s:np.asarray(tok.encode(texts[s]), dtype=np.int64) for s in slices}
    ref_nll = {s:strided_nll(ref, ids[s], a.ctx, a.stride, f"ref/{s}") for s in slices}
    rw = weight_size(a.ref)
    report = {"protocol":{"kl":{"direction":"KL(reference||target)","full_vocabulary":True,"ctx":a.ctx,
              "windowing":"non-overlapping","block":a.block,"strict_fp32":a.strict_fp32_kl},
              "ppl":{"ctx":a.ctx,"stride":a.stride,"windowing":"strided-new-suffix",
              "ppl_loss_pct":"(target_ppl/reference_ppl-1)*100"}},
              "reference":{"path":a.ref,"weight_gib":{k:(None if v is None else v/GIB) for k,v in rw.items()}},
              "corpus":{s:{"n_tokens":len(ids[s]),"token_sha256":sha(ids[s])} for s in slices}, "targets":[]}
    a.out.parent.mkdir(parents=True, exist_ok=True)

    for raw in a.target:
        label,path = target_spec(raw); print(f"loading target {label}: {path}", flush=True)
        tgt, ttok = load(path, lazy=False)
        for s in slices:
            ti = np.asarray(ttok.encode(texts[s]), dtype=np.int64)
            if not np.array_equal(ti, ids[s]): raise RuntimeError(f"tokenizer mismatch: {s}")
        kw = weight_size(path); res={"label":label,"path":path,"weight_gib":{k:(None if v is None else v/GIB) for k,v in kw.items()},
                                      "kl":{"slices":{}},"ppl":{"slices":{}}}
        for s in slices:
            res["kl"]["slices"][s]=exact_kl(ref,tgt,ids[s],a.ctx,a.block,a.strict_fp32_kl,s)
            tn=strided_nll(tgt,ids[s],a.ctx,a.stride,s); ps=ppl_summary(ref_nll[s],tn,a.block); ps["token_sha256"]=sha(ids[s])
            res["ppl"]["slices"][s]=ps
            print(f"  {s}: KL={res['kl']['slices'][s]['mean_kl']:.6f} ΔPPL={ps['ppl_loss_pct']:+.4f}%", flush=True)
        res["kl"]["overall"]=overall_kl(res["kl"]["slices"]); res["ppl"]["overall"]=overall_ppl(res["ppl"]["slices"])
        report["targets"].append(res); del tgt,ttok; gc.collect(); mx.clear_cache()
        a.out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        a.out.with_suffix(".md").write_text(table(report),encoding="utf-8")
        print(f"DONE {label}: KL={res['kl']['overall']['mean_kl']:.6f} ΔPPL={res['ppl']['overall']['ppl_loss_pct']:+.4f}%",flush=True)
    return 0

if __name__ == "__main__": raise SystemExit(main())
