"""Sound for «شوارع فارغة», synthesised from scratch: rain, wet tyres, a straight six, cut whooshes, far thunder, a low pad.
python audio.py OUT.wav"""
import sys, numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
import motion as mo

SR = 48000; T = mo.NF / mo.FPS; N = int(SR * T); t = np.arange(N) / SR
R = np.random.default_rng(435)
CUTS = [s['f'][0] / mo.FPS for s in mo.SHOTS]
name = lambda x: mo.shot_of(min(int(x * mo.FPS), mo.NF - 1))['n']


def filt(x, lo=None, hi=None, o=2):
    if lo and hi: s = butter(o, [lo, hi], 'band', fs=SR, output='sos')
    elif lo: s = butter(o, lo, 'high', fs=SR, output='sos')
    else: s = butter(o, hi, 'low', fs=SR, output='sos')
    return sosfilt(s, x)


def level(by_shot, ramp=.09):
    """Loudness follows the camera: a value for each shot, eased across the cuts."""
    q = np.array([by_shot[name(k / 100)] for k in range(int(T * 100) + 1)]); w = np.hanning(int(ramp * 200) | 1); q = np.convolve(np.pad(q, len(w), mode='edge'), w / w.sum(), 'same')[len(w):-len(w)]
    return np.interp(t, np.arange(len(q)) / 100, q)


def slow(rate, seed, lo=0., hi=1.):
    r = np.random.default_rng(seed); n = int(T * rate) + 4; return np.interp(t, np.arange(n) / rate, r.uniform(lo, hi, n))


def rain():
    out = []
    for ch in range(2):
        r = np.random.default_rng(10 + ch); n = r.standard_normal(N); bed = filt(n, 900, 9000) * .30 + filt(n, 250, 900) * .16
        # single drops on glass and steel
        d = np.zeros(N + SR); 
        for a, dens, f0, f1, q in ((.5, 260, 2200, 7000, 260), (1.0, 46, 700, 2400, 120)):
            for s in r.integers(0, N, int(dens * T)):
                L = int(SR * r.uniform(.004, .016)); x = np.arange(L) / SR; d[s:s + L] += a * r.uniform(.15, 1)**2 * np.sin(2 * np.pi * r.uniform(f0, f1) * x + r.uniform(0, 6)) * np.exp(-x * q * r.uniform(1.2, 3))
        out.append(bed * slow(3, 20 + ch, .85, 1.1) * .34 + d[:N] * .16)
    return np.stack(out)


def tyres():
    """Hiss of water leaving the tread, plus the low roll of the carcass."""
    out = []
    for ch in range(2):
        r = np.random.default_rng(40 + ch); n = r.standard_normal(N); h = filt(n, 1800, 7500) * .8 + filt(n, 500, 1800) * .7; roll = filt(r.standard_normal(N), 45, 170) * 1.7
        flut = 1 + .18 * np.sin(2 * np.pi * mo.V / (2 * np.pi * .322) * t + ch * .7) * slow(4, 50 + ch, .4, 1); out.append((h * flut * slow(6, 60 + ch, .8, 1.15) + roll) * .30)
    return np.stack(out)


def engine():
    """Six cylinders, three firings a turn, at an easy 1650 rpm with the load breathing a little."""
    rpm = 1640 + 55 * np.sin(2 * np.pi * .11 * t + .6) + 18 * (slow(5, 70) - .5) + 130 * np.clip((t - 12.25) / 2.75, 0, 1)**1.5; ph = 2 * np.pi * np.cumsum(rpm / 60) / SR; x = np.zeros(N)
    for k, a in ((.5, .10), (1, .16), (1.5, .30), (2, .10), (3, 1.0), (4.5, .34), (6, .48), (7.5, .13), (9, .24), (12, .12), (15, .06)): x += a * np.sin(k * ph + R.uniform(0, 6))
    x = np.tanh(x * 1.1) * .55 + filt(R.standard_normal(N), 90, 420) * .10 * (1 + .8 * np.sin(3 * ph)); x = filt(x, 38, 900); return np.stack([x, np.roll(x, 23)])


def whoosh(at, dur=.62, f0=320, f1=2600, g=1.):
    n = int(SR * dur); u = np.linspace(0, 1, n); src = R.standard_normal(n); e = np.where(u < .62, (u / .62)**2.2, (1 - (u - .62) / .38)**1.6); y = np.zeros(n)
    for k, c in enumerate(np.geomspace(f0, f1, 7)): y += filt(src, c * .75, c * 1.33, 1) * np.exp(-((u - (k + .5) / 7 * .8 - .1) / .22)**2)
    out = np.zeros((2, N)); s = int(SR * (at - dur * .62)); y = y * e * g; pan = np.linspace(.25, .75, n); a, b = max(s, 0), min(s + n, N); q = slice(a - s, b - s)
    out[0, a:b] = y[q] * np.cos(pan[q] * np.pi / 2); out[1, a:b] = y[q] * np.sin(pan[q] * np.pi / 2); return out


def thunder(at, g=1., seed=3):
    r = np.random.default_rng(seed); n = int(SR * 5.5); x = np.arange(n) / SR; e = sum(a * np.where(x > d, np.exp(-(x - d) * q), 0) for a, d, q in ((1, .0, 1.1), (.8, .35, 1.4), (.6, .95, .9), (.35, 1.9, .8))); e = np.convolve(e, np.hanning(4801) / 2400, 'same'); out = np.zeros((2, N)); s = int(at * SR)
    for ch in range(2):
        y = (filt(r.standard_normal(n), 22, 95, 2) * 2.4 + filt(r.standard_normal(n), 95, 260, 1) * .35) * e; m = min(n, N - s); out[ch, s:s + m] = y[:m]
    return out * g


def pad():
    """D minor, very low and slow; opens towards the towers."""
    chords = ((0., (73.42, 110., 146.83, 174.61)), (5.25, (58.27, 116.54, 146.83, 174.61)), (10.25, (65.41, 98., 164.81, 196.)), (12.25, (73.42, 146.83, 220., 293.66, 349.23))); out = np.zeros((2, N))
    for i, (a, ns) in enumerate(chords):
        b = chords[i + 1][0] if i + 1 < len(chords) else T + 2; e = np.clip((t - a + .5) / 1.3, 0, 1) * np.clip((b + .8 - t) / 1.3, 0, 1); e = e * e * (3 - 2 * e)
        for k, f in enumerate(ns):
            for ch in range(2):
                for d in (-.35, .22): 
                    p = 2 * np.pi * f * (1 + d * .004 * (1 if ch else -1)) * t + k + ch; out[ch] += e * (np.sin(p) + .28 * np.sin(2 * p) + .10 * np.sin(3 * p + .5 * np.sin(2 * np.pi * .2 * t))) / (1.4 + k * .5)
    return out * (.05 + .035 * np.clip((t - 11.5) / 2.5, 0, 1))


def room(x, sec=1.6, wet=.2):
    n = int(SR * sec); r = np.random.default_rng(9); e = np.exp(-np.arange(n) / SR * 4.2); return x + wet * np.stack([fftconvolve(c, filt(r.standard_normal(n) * e, 200, 5200, 1), 'full')[:N] * .035 for c in x])


def mix():
    L = dict(rain=dict(lines=1., front=.85, lamp=.75, wheel=.6, flank=.7, side=1.1, rear=1.), tyres=dict(lines=.9, front=.8, lamp=.45, wheel=1.7, flank=.85, side=.7, rear=1.0), engine=dict(lines=.35, front=.8, lamp=1., wheel=.5, flank=.7, side=.42, rear=.95))
    st = {'rain': rain() * level(L['rain']) * .62, 'tyres': tyres() * level(L['tyres']) * .34, 'engine': engine() * level(L['engine']) * .24, 'pad': pad(), 'thunder': thunder(.25, .20, 3) + thunder(12.0, .26, 5)}
    st['whoosh'] = sum(whoosh(c, g=.30 if name(c + .01) in ('wheel', 'rear') else .20) for c in CUTS[1:])
    x = room(sum(st.values())); fade = np.clip(t / .35, 0, 1) * np.clip((T - t) / .9, 0, 1)**.8; x = np.tanh(x * fade * 1.25) / 1.25; x *= 10**(-1.2 / 20) / np.abs(x).max(); return x, st


if __name__ == '__main__':
    from scipy.io import wavfile
    x, st = mix(); wavfile.write(sys.argv[1], SR, (x.T * 32767).astype(np.int16)); print('seconds', x.shape[1] / SR, 'peak dB', round(20 * np.log10(np.abs(x).max()), 2), 'rms dB', round(20 * np.log10(np.sqrt((x**2).mean())), 1))
    for k, v in st.items(): print(f'{k:8s} rms dB', round(20 * np.log10(np.sqrt((v**2).mean()) + 1e-9), 1))
