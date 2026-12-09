#!/usr/bin/env python3
"""Educational end-to-end EEG artifact-removal demo with FastICA and Infomax.

Run:
    python ica_eeg_pipeline_demo.py

Outputs (next to this file):
    ica_eeg_pipeline_demo.png  static report
    ica_eeg_pipeline_demo.gif  iteration-by-iteration animation (if Pillow is installed)
    ica_eeg_pipeline_demo.npz  arrays and optimization histories for reuse

This is a controlled synthetic example, not a clinical preprocessing recipe.
"""
from pathlib import Path
import argparse
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy import signal
from scipy.optimize import linear_sum_assignment

OUT = Path(__file__).resolve().parent
COLORS = ["#4A4E8A", "#2E6F95", "#A45A2A", "#54806B"]
NAMES = ["Brain alpha", "Brain theta", "Eye blink", "Muscle burst"]


def make_sources(fs=250, seconds=6.0, seed=18):
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * seconds)) / fs
    # Brain rhythms with slow amplitude modulation.
    alpha = (0.8 + 0.2*np.sin(2*np.pi*0.25*t)) * np.sin(2*np.pi*10*t + 0.3)
    theta = (0.65 + 0.30*np.sin(2*np.pi*0.18*t + 1)) * np.sin(2*np.pi*6*t)
    # Ocular component: broad, slow blink deflections.
    blink = np.zeros_like(t)
    for center, amp, width in [(1.0, 2.8, .075), (2.6, -2.3, .09),
                               (4.05, 2.5, .07), (5.15, -2.0, .085)]:
        blink += amp * np.exp(-0.5*((t-center)/width)**2)
    # Muscle burst: high-frequency activity localized in time.
    env = np.exp(-0.5*((t-3.65)/0.38)**2) + 0.8*np.exp(-0.5*((t-5.45)/0.25)**2)
    muscle = env * (0.7*np.sin(2*np.pi*38*t) + 0.45*np.sin(2*np.pi*47*t+0.5)
                    + 0.18*rng.standard_normal(t.size))
    return t, np.vstack([alpha, theta, blink, muscle])


def preprocess(x, fs):
    # Center each channel, 1-45 Hz band-pass, then 50 Hz notch (illustrative).
    x = x - x.mean(axis=1, keepdims=True)
    sos = signal.butter(4, [1, 80], btype="bandpass", fs=fs, output="sos")
    xf = signal.sosfiltfilt(sos, x, axis=1)
    b, a = signal.iirnotch(50, 30, fs=fs)
    xf = signal.filtfilt(b, a, xf, axis=1)
    return xf


def symmetric_decorrelation(w):
    vals, vecs = np.linalg.eigh(w @ w.T)
    vals = np.maximum(vals, 1e-12)
    return (vecs * (1.0 / np.sqrt(vals))) @ vecs.T @ w


def whiten(x):
    # x: channels x samples. Return whitened channels x samples and whitening matrix.
    cov = np.cov(x)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    keep = vals > vals[0] * 1e-10
    vals, vecs = vals[keep], vecs[:, keep]
    v = (vecs / np.sqrt(vals)) @ vecs.T
    return v @ x, v


def standardized_logcosh(y):
    y = y - y.mean(axis=1, keepdims=True)
    y = y / (y.std(axis=1, keepdims=True) + 1e-12)
    return np.mean(np.log(np.cosh(np.clip(y, -15, 15))), axis=1)


def negentropy_proxy(y):
    """Absolute log-cosh contrast from the unit Gaussian reference."""
    gaussian_reference = 0.3745672075
    return np.abs(standardized_logcosh(y) - gaussian_reference)


def fastica(z, seed=3, max_iter=250, tol=1e-6):
    rng = np.random.default_rng(seed)
    n = z.shape[0]
    w = symmetric_decorrelation(rng.normal(size=(n, n)))
    history = []
    snapshots = []
    for it in range(max_iter):
        y = w @ z
        g = np.tanh(y)
        gp = 1.0 - g*g
        w_new = (g @ z.T) / z.shape[1] - np.diag(gp.mean(axis=1)) @ w
        w_new = symmetric_decorrelation(w_new)
        delta = np.max(np.abs(np.abs(np.diag(w_new @ w.T)) - 1.0))
        w = w_new
        scores = negentropy_proxy(w @ z)
        history.append(float(np.sum(scores)))
        if it in {0, 1, 2, 4, 7, 11, 17, 25, 39, 59, 89, 129, 179, 249}:
            snapshots.append((it+1, w.copy(), history[-1]))
        if delta < tol:
            if not snapshots or snapshots[-1][0] != it+1:
                snapshots.append((it+1, w.copy(), history[-1]))
            break
    return w, np.asarray(history), snapshots


def infomax(z, seed=7, max_iter=700, learning_rate=0.012):
    """Tanh natural-gradient Infomax on whitened data, with decaying step size."""
    rng = np.random.default_rng(seed)
    n, ns = z.shape
    w = symmetric_decorrelation(np.eye(n) + 0.08*rng.normal(size=(n,n)))
    history, snapshots = [], []
    keep = {0, 1, 2, 4, 7, 11, 17, 25, 39, 59, 89, 129, 179, 249, 349, 499, 699}
    for it in range(max_iter):
        y = w @ z
        # Super-Gaussian score phi(y) = -tanh(y), so I - phi(y)y^T
        # becomes I + tanh(y)y^T, matching the Infomax natural-gradient form.
        score = np.eye(n) + (np.tanh(y) @ y.T) / ns
        lr = learning_rate / (1.0 + it / 180.0)
        update = score @ w
        w = symmetric_decorrelation(w + lr * update)
        # The Infomax natural-gradient update increases this tanh/log-cosh contrast.
        value = float(np.sum(standardized_logcosh(w @ z)))
        history.append(value)
        if it in keep:
            snapshots.append((it+1, w.copy(), value))
        if not np.isfinite(w).all():
            raise FloatingPointError("Infomax diverged; try lowering learning_rate")
    return w, np.asarray(history), snapshots


def match_components(y, sources):
    """Reorder/sign components to best match known synthetic sources (visualization only)."""
    ys = y / (y.std(axis=1, keepdims=True) + 1e-12)
    ss = sources / (sources.std(axis=1, keepdims=True) + 1e-12)
    corr = np.corrcoef(np.vstack([ys, ss]))[:len(ys), len(ys):]
    rows, cols = linear_sum_assignment(-np.abs(corr))
    order = rows[np.argsort(cols)]
    out = ys[order].copy()
    cc = corr[order, np.arange(len(order))]
    out *= np.sign(cc)[:, None]
    return out, np.abs(cc), order


def corr_matrix(a, b):
    aa = a / (a.std(axis=1, keepdims=True) + 1e-12)
    bb = b / (b.std(axis=1, keepdims=True) + 1e-12)
    return np.corrcoef(aa, bb)[:len(a), len(a):]


def make_report(t, sources, raw, filt, z, fast_y, info_y, clean_f, clean_i,
                fast_hist, info_hist, outpath):
    fig = plt.figure(figsize=(16, 14), facecolor="white")
    gs = fig.add_gridspec(5, 2, height_ratios=[1, 1, 1, 1, .9], hspace=.50, wspace=.20)
    fig.suptitle("ICA for EEG artifact removal: synthetic end-to-end demo",
                 fontsize=19, fontweight="bold", color="#1F3A5F", y=.985)
    ax = fig.add_subplot(gs[0,0]); plot_stack(ax,t,raw,"Input: mixed EEG channels",["#74879A"]*raw.shape[0])
    ax = fig.add_subplot(gs[0,1]); plot_stack(ax,t,filt,"Preprocessed: 1–80 Hz + 50 Hz notch",["#1F4E79"]*filt.shape[0])
    ax = fig.add_subplot(gs[1,0]); plot_stack(ax,t,z,"Whitened sensor mixtures",["#698A9E"]*z.shape[0])
    ax = fig.add_subplot(gs[1,1]); plot_stack(ax,t,sources,"Ground-truth sources (synthetic)",COLORS)
    ax = fig.add_subplot(gs[2,0]); plot_stack(ax,t,fast_y,"FastICA final components (matched for display)",COLORS)
    ax = fig.add_subplot(gs[2,1]); plot_stack(ax,t,info_y,"Infomax final components (matched for display)",COLORS)
    ax = fig.add_subplot(gs[3,0]); plot_stack(ax,t,clean_f,"FastICA: reconstructed EEG after artifact IC removal",["#1F4E79"]*clean_f.shape[0])
    ax = fig.add_subplot(gs[3,1]); plot_stack(ax,t,clean_i,"Infomax: reconstructed EEG after artifact IC removal",["#A45A2A"]*clean_i.shape[0])
    ax = fig.add_subplot(gs[4,:])
    fast_progress=(fast_hist-fast_hist[0])/(fast_hist[-1]-fast_hist[0]+1e-12)
    info_progress=(info_hist-info_hist[0])/(info_hist[-1]-info_hist[0]+1e-12)
    ax.plot(np.linspace(0,100,len(fast_hist)), fast_progress, color="#1F4E79", lw=2.4,
            marker="o",ms=3,label=f"FastICA: negentropy contrast ({len(fast_hist)} updates)")
    ax.plot(np.linspace(0,100,len(info_hist)), info_progress, color="#A45A2A", lw=2,
            label=f"Infomax: log-cosh contrast ({len(info_hist)} updates)")
    ax.set_title("Relative objective improvement (each method normalized: start = 0, final = 1)",loc="left",fontsize=11)
    ax.set_xlabel("Fraction of that method's training run (%)"); ax.set_ylabel("relative objective change")
    ax.set_ylim(-.08,1.12)
    ax.grid(alpha=.22); ax.legend(frameon=False, ncol=2)
    fig.text(.5,.008,
      "Synthetic demo. FastICA and Infomax optimize different contrasts; known source identities are used only to label/remove blink and muscle.",
      ha="center",fontsize=9,color="#5B6472")
    fig.savefig(outpath,dpi=170,bbox_inches="tight")
    plt.close(fig)


def plot_stack(ax, t, data, title, colors):
    k = data.shape[0]
    scaled = data / (np.std(data, axis=1, keepdims=True) + 1e-12)
    offsets = np.arange(k)[::-1] * 3.4
    for i in range(k):
        ax.plot(t, scaled[i] + offsets[i], color=colors[i % len(colors)], lw=.75)
        ax.text(t[0]-.02*(t[-1]-t[0]), offsets[i], f"{i+1}", ha="right", va="center", fontsize=8, color="#59636F")
    ax.set_yticks([]); ax.set_xlim(t[0],t[-1]); ax.grid(axis="x",alpha=.15)
    ax.set_title(title,loc="left",fontsize=10.5,fontweight="bold",color="#263849")
    ax.set_xlabel("Time (s)",fontsize=8)
    for s in ["left","right","top"]: ax.spines[s].set_visible(False)


def draw_animation(t, sources, fast_snaps, info_snaps, fast_hist, info_hist, outpath):
    # Snapshot counts may differ; hold the last frame once an optimizer converges.
    count = max(len(fast_snaps), len(info_snaps))
    fig, axes = plt.subplots(3, 2, figsize=(13, 8), gridspec_kw={"height_ratios":[1,1,.75]})
    fig.suptitle("Watch the estimated independent components separate",fontsize=16,fontweight="bold",color="#1F3A5F")
    lines = [[[] for _ in range(4)] for _ in range(2)]
    for col, snaps in enumerate([fast_snaps,info_snaps]):
        for i in range(4):
            line, = axes[0,col].plot([],[],lw=1.0,color=COLORS[i],label=NAMES[i])
            lines[col][i].append(line)
        axes[0,col].set_title("FastICA",loc="left",fontweight="bold") if col == 0 else axes[0,col].set_title("Infomax",loc="left",fontweight="bold")
        axes[0,col].set_xlim(t[0],t[-1]); axes[0,col].set_ylim(-5,17); axes[0,col].set_yticks([]); axes[0,col].grid(alpha=.15)
        axes[0,col].legend(fontsize=7,ncol=2,frameon=False,loc="upper right")
    loss_axes=[axes[1,0],axes[1,1]]
    for ax, hist, colr, name in zip(loss_axes,[fast_hist,info_hist],["#1F4E79","#A45A2A"],["FastICA","Infomax"]):
        ax.plot(np.arange(1,len(hist)+1),hist,color=colr,alpha=.22,lw=1)
        cursor,=ax.plot([],[],"o",color=colr,ms=6)
        ax._cursor=cursor; ax.set_title(name+" objective progress",loc="left",fontsize=9)
        ax.set_xlabel("iteration",fontsize=8); ax.set_ylabel("objective score",fontsize=8); ax.grid(alpha=.18)
    axes[2,0].axis("off"); axes[2,1].axis("off")
    note=fig.text(.5,.035,"",ha="center",fontsize=10,color="#5B6472")
    def update(frame):
        labels=[]
        for col,(snaps,hist) in enumerate([(fast_snaps,fast_hist),(info_snaps,info_hist)]):
            idx=min(frame,len(snaps)-1)
            iteration,w,_=snaps[idx]
            y,_,_=match_components(w @ z_global, sources)
            offsets=np.arange(4)[::-1]*4.0
            for i in range(4): lines[col][i][0].set_data(t,y[i]+offsets[i])
            loss_axes[col]._cursor.set_data([iteration],[hist[min(iteration-1,len(hist)-1)]])
            labels.append(f"{iteration} updates")
        note.set_text(f"FastICA: {labels[0]}     |     Infomax: {labels[1]}   (each component is order/sign matched only for display)")
        return [line for group in lines for row in group for line in row]+[a._cursor for a in loss_axes]+[note]
    anim=FuncAnimation(fig,update,frames=count,interval=650,blit=False,repeat=True)
    anim.save(outpath,writer=PillowWriter(fps=1.5),dpi=110)
    plt.close(fig)


def main():
    global z_global
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-gif',action='store_true',help='only write static PNG and arrays')
    parser.add_argument('--seconds',type=float,default=6.0)
    args=parser.parse_args()
    fs=250
    t,s=make_sources(fs,args.seconds)
    # Four observed channels and four sources; fixed invertible mixing for reproducibility.
    a=np.array([[1.00,.42,.62,.12],[.35,1.00,.58,.30],[.72,.20,1.00,.55],[.15,.63,.38,1.00]])
    line=np.sin(2*np.pi*50*t)[None,:]
    drift=.35*np.sin(2*np.pi*.25*t+0.4)[None,:]
    rng=np.random.default_rng(24)
    raw=a@s + .23*line*np.array([[1.0],[.7],[.45],[.8]]) + drift*np.array([[.7],[.4],[1.0],[.5]]) + .06*rng.standard_normal((4,len(t)))
    filt=preprocess(raw,fs)
    z,v=whiten(filt)
    z_global=z
    wf,hf,snf=fastica(z)
    wi,hi,sni=infomax(z)
    yf=wf@z; yi=wi@z
    yf_match,cf,ord_f=match_components(yf,s)
    yi_match,ci,ord_i=match_components(yi,s)
    # Known source identities label this synthetic example only; real EEG needs review.
    # Reorder estimated unmixing rows by synthetic source identity, then omit blink/muscle.
    wf_ordered=wf[ord_f]
    wi_ordered=wi[ord_i]
    yf_ordered=wf_ordered@z
    yi_ordered=wi_ordered@z
    af=np.linalg.pinv(wf_ordered@v)
    ai=np.linalg.pinv(wi_ordered@v)
    keep=np.array([1.,1.,0.,0.])
    clean_f=af@(yf_ordered*keep[:,None])
    clean_i=ai@(yi_ordered*keep[:,None])

    # Scale reconstruction panels relative to filtered and source signals.
    report=OUT/'ica_eeg_pipeline_demo.png'
    make_report(t,s,raw,filt,z,yf_match,yi_match,clean_f,clean_i,hf,hi,report)
    if not args.no_gif:
        gif=OUT/'ica_eeg_pipeline_demo.gif'
        try:
            draw_animation(t,s,snf,sni,hf,hi,gif)
            print(f"Animation: {gif}")
        except Exception as exc:
            warnings.warn(f"GIF could not be written ({exc}); PNG and NPZ are available.")
    np.savez_compressed(OUT/'ica_eeg_pipeline_demo.npz',t=t,sources=s,mixing=a,raw=raw,filtered=filt,whitened=z,
                        fastica_components=yf_match,infomax_components=yi_match,
                        fastica_loss=hf,infomax_loss=hi,fastica_clean=clean_f,infomax_clean=clean_i,
                        fastica_source_corr=cf,infomax_source_corr=ci)
    print(f"Static report: {report}")
    print(f"Data bundle: {OUT/'ica_eeg_pipeline_demo.npz'}")
    print(f"FastICA iterations={len(hf)}, final source correlations={np.round(cf,3)}")
    print(f"Infomax iterations={len(hi)}, final source correlations={np.round(ci,3)}")
    print("Note: known synthetic source identities are used to label the demonstration; real EEG requires human component review.")

if __name__=='__main__':
    main()
