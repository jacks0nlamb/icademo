"""Small NumPy-only EEG simulation helpers for the Vercel Streamlit package."""
from itertools import permutations
import numpy as np

NAMES = ["Brain alpha", "Brain theta", "Eye blink", "Muscle burst"]


def make_sources(fs=250, seconds=6.0, seed=18):
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * seconds)) / fs
    alpha = (0.8 + 0.2*np.sin(2*np.pi*0.25*t))*np.sin(2*np.pi*10*t+0.3)
    theta = (0.65 + 0.30*np.sin(2*np.pi*0.18*t+1))*np.sin(2*np.pi*6*t)
    blink = np.zeros_like(t)
    for center, amp, width in [(1.,2.8,.075),(2.6,-2.3,.09),(4.05,2.5,.07),(5.15,-2.,.085)]:
        blink += amp*np.exp(-.5*((t-center)/width)**2)
    env=np.exp(-.5*((t-3.65)/.38)**2)+.8*np.exp(-.5*((t-5.45)/.25)**2)
    muscle=env*(.7*np.sin(2*np.pi*38*t)+.45*np.sin(2*np.pi*47*t+.5)+.18*rng.standard_normal(t.size))
    return t,np.vstack([alpha,theta,blink,muscle])


def symmetric_decorrelation(w):
    vals,vecs=np.linalg.eigh(w@w.T)
    return (vecs*(1/np.sqrt(np.maximum(vals,1e-12))))@vecs.T@w


def standardized_logcosh(y):
    y=y-y.mean(axis=1,keepdims=True)
    y=y/(y.std(axis=1,keepdims=True)+1e-12)
    return np.mean(np.log(np.cosh(np.clip(y,-15,15))),axis=1)


def negentropy_proxy(y):
    return np.abs(standardized_logcosh(y)-.3745672075)


def match_components(y,sources):
    ys=(y-y.mean(axis=1,keepdims=True))/(y.std(axis=1,keepdims=True)+1e-12)
    ss=(sources-sources.mean(axis=1,keepdims=True))/(sources.std(axis=1,keepdims=True)+1e-12)
    corr=ys@ss.T/ys.shape[1]
    n=min(corr.shape)
    best=max(permutations(range(n)),key=lambda order:sum(abs(corr[i,order[i]]) for i in range(n)))
    order=np.asarray(best,dtype=int)
    signs=np.sign(corr[np.arange(n),order]);signs[signs==0]=1
    displayed=ys[:n]*signs[:,None]
    return displayed,np.abs(corr[np.arange(n),order]),order


def zero_phase_filter(x,fs,low,high,notch=True,order=4,line_hz=50.,q=30.):
    """Zero-phase frequency-domain Butterworth-like band-pass and optional notch.

    This smooth response is computed with NumPy's FFT to avoid bundling SciPy's
    compiled stack into the Vercel function. Forward/backward filtering is
    represented by squaring each one-pass magnitude response.
    """
    x=np.asarray(x,dtype=float)
    centered=x-x.mean(axis=1,keepdims=True)
    n=centered.shape[1]
    f=np.fft.rfftfreq(n,1/fs)
    eps=np.finfo(float).tiny
    hp=1/np.sqrt(1+(low/np.maximum(f,eps))**(2*order))
    lp=1/np.sqrt(1+(f/max(high,eps))**(2*order))
    response=(hp*lp)**2
    if notch:
        w=2*np.pi*f/fs;w0=2*np.pi*line_hz/fs;alpha=np.sin(w0)/(2*q)
        b0=1/(1+alpha);b1=-2*np.cos(w0)/(1+alpha);b2=b0
        a1=b1;a2=(1-alpha)/(1+alpha)
        z1=np.exp(-1j*w);z2=z1*z1
        numerator=b0+b1*z1+b2*z2
        denominator=1+a1*z1+a2*z2
        response*=np.abs(numerator/denominator)**2
    return np.fft.irfft(np.fft.rfft(centered,axis=1)*response[None,:],n=n,axis=1)


def welch(y,fs=250,nperseg=512):
    """Dependency-free Welch PSD estimate with 50% segment overlap."""
    y=np.asarray(y,dtype=float);nperseg=max(8,min(int(nperseg),y.size));step=max(1,nperseg//2)
    window=np.hanning(nperseg);norm=fs*np.sum(window*window);spectra=[]
    for start in range(0,max(1,y.size-nperseg+1),step):
        segment=y[start:start+nperseg]
        if segment.size<nperseg:break
        power=np.abs(np.fft.rfft((segment-segment.mean())*window))**2/norm
        if nperseg%2==0:power[1:-1]*=2
        else:power[1:]*=2
        spectra.append(power)
    if not spectra:spectra=[np.abs(np.fft.rfft((y[:nperseg]-y[:nperseg].mean())*window))**2/norm]
    return np.fft.rfftfreq(nperseg,1/fs),np.mean(spectra,axis=0)
