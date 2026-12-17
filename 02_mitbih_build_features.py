"""Build the beat-level MIT-BIH feature set used in the revised manuscript.

What changed relative to the submitted FeatureExtraction.ipynb (see DIAGNOSIS.md):
  * Labels follow the ANSI/AAMI EC57 beat classes (N, S, V, F, Q) mapped from the
    MIT-BIH beat annotations. The submitted code produced groups that were
    renamed NSR / Arrhythmia / AF / CHF; the MIT-BIH Arrhythmia Database has
    no heart-failure or patient-level diagnosis labels.
  * Non-beat annotations (e.g. code 28 = rhythm change '+') are no longer
    treated as Normal beats.
  * Every class is processed by the SAME function. In the submitted code the
    Normal branch computed features 5-9 from a detail of D3 instead of D4 and
    used the previous beat for lead MLII; such class-dependent processing makes
    the classes separable by construction.
  * Paced records (102, 104, 107, 217) are excluded, as recommended by AAMI.
  * The record number is kept with every beat so that train/test splits can be
    made by patient (inter-patient protocol, de Chazal et al., 2004).
  * Lead order is normalised to [MLII, V1/V2/V4/V5] (record 114 has them swapped).

Signal processing (unchanged in spirit, now fully specified):
  fs = 360 Hz; beat window = R-peak +/- 96 samples (192 samples = 0.533 s).
  Denoising: 4-level DWT, db6, 'symmetric' extension; D1 and D2 set to zero
  (removes roughly > 45 Hz content), reconstruct and trim to 192 samples.
  Wavelet features: 4-level db6 DWT of the denoised beat; for D3 and D4:
  max, min, mean, variance, energy (sum of squares)  -> 10 per lead.
  Higher-order statistics per lead: 2nd-order cumulant at lag 0 (variance),
  3rd-order cumulant at lag 0 (third central moment), maximum bicoherence
  (direct method, segment 10 samples, 50% overlap, Hann window, nfft = 64,
  principal domain, DC bins excluded)                   -> 3 per lead.
  RR features (new, used only in the 'extended' ablation row): previous RR,
  next RR, local mean RR (+/- 10 beats), previous RR / local mean RR.

Output: results/mitbih_beats.npz
Run:    .venv\\Scripts\\python.exe 02_mitbih_build_features.py
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pywt
import scipy.io as sio
from scipy.signal.windows import hann

from common import MITDB_DIR, RESULTS

DATA = MITDB_DIR


def _find(name: str, sub: str) -> Path:
    """Accept both layouts: files directly in mitdb/ (PhysioNet download) or in mitdb/<sub>/."""
    p = DATA / sub / name
    return p if p.exists() else DATA / name
FS = 360
HALF = 96
WIN = 2 * HALF

# WFDB annotation codes -> AAMI class
CODE_TO_AAMI = {
    1: "N", 2: "N", 3: "N", 11: "N", 34: "N",      # N, L, R, j (nodal esc.), e (atrial esc.)
    4: "S", 7: "S", 8: "S", 9: "S", 35: "S",       # a, J, A, S, n
    5: "V", 10: "V",                               # V, E
    6: "F",                                        # F
    12: "Q", 13: "Q", 38: "Q",                     # /, Q, f
}
BEAT_CODES = set(CODE_TO_AAMI)
AAMI = ["N", "S", "V", "F", "Q"]
PACED = {102, 104, 107, 217}
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]


def read_atr(path: Path):
    """Parse a MIT-format annotation file. Returns sample, code, aux arrays."""
    b = np.fromfile(path, dtype=np.uint8).astype(np.int64)
    t, i = 0, 0
    samples, codes, aux = [], [], []
    while i + 1 < len(b):
        w = b[i] | (b[i + 1] << 8)
        i += 2
        a, interval = w >> 10, w & 0x3FF
        if a == 0 and interval == 0:
            break
        if a == 59:  # SKIP: PDP-11 long (high word first)
            hi = b[i] | (b[i + 1] << 8)
            lo = b[i + 2] | (b[i + 3] << 8)
            val = (hi << 16) | lo
            if val >= 2 ** 31:
                val -= 2 ** 32
            t += val
            i += 4
            continue
        if a in (60, 61, 62):  # NUM, SUB, CHN
            continue
        if a == 63:  # AUX string belongs to the previous annotation
            n = interval
            if aux:
                aux[-1] = bytes(b[i:i + n].astype(np.uint8)).decode("latin1").strip("\x00")
            i += n + (n & 1)
            continue
        t += interval
        samples.append(t)
        codes.append(a)
        aux.append("")
    return np.array(samples), np.array(codes), aux


def denoise(x: np.ndarray) -> np.ndarray:
    coeffs = pywt.wavedec(x, "db6", level=4, mode="symmetric")  # [A4, D4, D3, D2, D1]
    coeffs[-1] = np.zeros_like(coeffs[-1])
    coeffs[-2] = np.zeros_like(coeffs[-2])
    return pywt.waverec(coeffs, "db6", mode="symmetric")[: len(x)]


def wavelet_stats(x: np.ndarray) -> np.ndarray:
    _, d4, d3, _, _ = pywt.wavedec(x, "db6", level=4, mode="symmetric")
    out = []
    for d in (d3, d4):
        out += [d.max(), d.min(), d.mean(), d.var(), np.sum(d ** 2)]
    return np.array(out)


_NSAMP, _ADV, _NFFT = 10, 5, 64
_WIN = hann(_NSAMP)
_NSEG = (WIN - _NSAMP) // _ADV + 1
_K = _NFFT // 2 + 1
_F1, _F2 = np.meshgrid(np.arange(_K), np.arange(_K), indexing="ij")
_F12 = (_F1 + _F2) % _NFFT
_VALID = (_F1 > 0) & (_F2 > 0) & (_F1 + _F2 <= _NFFT // 2)


def max_bicoherence(batch: np.ndarray) -> np.ndarray:
    """Direct-method bicoherence for a batch of beats (B, 192) -> (B,)."""
    idx = np.arange(_NSAMP)[None, :] + _ADV * np.arange(_NSEG)[:, None]
    seg = batch[:, idx]                                  # (B, S, 10)
    seg = (seg - seg.mean(axis=2, keepdims=True)) * _WIN
    Y = np.fft.fft(seg, _NFFT, axis=2) / _NSAMP          # (B, S, nfft)
    P = np.mean(np.abs(Y) ** 2, axis=1)                  # (B, nfft)
    Yk = Y[:, :, :_K]
    B = np.mean(Yk[:, :, :, None] * Yk[:, :, None, :] * np.conj(Y[:, :, _F12]), axis=1)
    denom = P[:, :_K, None] * P[:, None, :_K] * P[:, _F12]
    with np.errstate(divide="ignore", invalid="ignore"):
        bic = np.abs(B) ** 2 / denom
    bic = np.where(_VALID[None], bic, np.nan)
    return np.nanmax(bic.reshape(len(batch), -1), axis=1)


def hos(batch: np.ndarray) -> np.ndarray:
    c = batch - batch.mean(axis=1, keepdims=True)
    c2 = np.mean(c ** 2, axis=1)
    c3 = np.mean(c ** 3, axis=1)
    bic = np.concatenate([max_bicoherence(batch[i:i + 256]) for i in range(0, len(batch), 256)])
    return np.stack([c2, c3, bic], axis=1)


def rr_features(all_beat_samples: np.ndarray) -> np.ndarray:
    rr = np.diff(all_beat_samples) / FS
    pre = np.r_[rr[0], rr]
    post = np.r_[rr, rr[-1]]
    local = np.array([pre[max(0, k - 10):k + 11].mean() for k in range(len(pre))])
    return np.stack([pre, post, local, pre / local], axis=1)


def read_dat212(path: Path, n_sig: int = 2) -> np.ndarray:
    """Read a PhysioNet format-212 signal file (2 x 12-bit samples packed in 3 bytes).
    Returns raw ADC values (n_sig, n_samples), identical to the 'val' array of the .mat export."""
    b = np.fromfile(path, dtype=np.uint8).astype(np.int32)
    b = b[: len(b) // 3 * 3].reshape(-1, 3)
    s0 = b[:, 0] | ((b[:, 1] & 0x0F) << 8)
    s1 = b[:, 2] | ((b[:, 1] & 0xF0) << 4)
    s0 = np.where(s0 > 2047, s0 - 4096, s0)
    s1 = np.where(s1 > 2047, s1 - 4096, s1)
    return np.stack([s0, s1])[:n_sig]


def load_signal(rec: int) -> np.ndarray:
    mat = _find(f"{rec}m.mat", "data")
    if mat.exists():
        return sio.loadmat(mat)["val"].astype(float)
    return read_dat212(_find(f"{rec}.dat", "data")).astype(float)


def available_records() -> list[int]:
    recs = set()
    for d in (DATA / "data", DATA):
        recs |= {int(p.stem[:-1]) for p in d.glob("*m.mat") if p.stem[:-1].isdigit()}
        recs |= {int(p.stem) for p in d.glob("*.dat") if p.stem.isdigit()}
    return sorted(recs)


def process_record(rec: int):
    val = load_signal(rec)
    if rec == 114:  # lead order is V5, MLII in this record
        val = val[::-1]
    val = val / 200.0  # ADC gain 200 adu/mV -> mV (baseline irrelevant after mean removal)
    samples, codes, _ = read_atr(_find(f"{rec}.atr", "atr"))
    is_beat = np.isin(codes, list(BEAT_CODES))
    bs, bc = samples[is_beat], codes[is_beat]
    rr = rr_features(bs)
    keep = (bs - HALF >= 0) & (bs + HALF <= val.shape[1])
    keep[:1] = False   # first and last beat have incomplete RR context
    keep[-1:] = False
    bs, bc, rr = bs[keep], bc[keep], rr[keep]
    raw = np.stack([val[:, s - HALF:s + HALF] for s in bs])  # (n, 2, 192)
    den = np.stack([[denoise(beat[0]), denoise(beat[1])] for beat in raw])
    wav = np.stack([np.r_[wavelet_stats(b[0]), wavelet_stats(b[1])] for b in den])
    h = np.concatenate([hos(den[:, 0]), hos(den[:, 1])], axis=1)
    wav_raw = np.stack([np.r_[wavelet_stats(b[0]), wavelet_stats(b[1])] for b in raw])
    h_raw = np.concatenate([hos(raw[:, 0]), hos(raw[:, 1])], axis=1)
    y = np.array([AAMI.index(CODE_TO_AAMI[c]) for c in bc])
    return dict(raw=raw.astype(np.float32), den=den.astype(np.float32),
                feat_den=np.c_[wav, h].astype(np.float32), feat_raw=np.c_[wav_raw, h_raw].astype(np.float32),
                rr=rr.astype(np.float32), y=y, code=bc, sample=bs, record=np.full(len(y), rec))


def main():
    available = available_records()
    records = [r for r in available if r not in PACED]
    missing = sorted(set(DS1 + DS2) - set(records))
    print(f"{len(records)} non-paced records with signals; missing from DS1/DS2: {missing}")
    parts = []
    t0 = time.time()
    for r in records:
        parts.append(process_record(r))
        counts = np.bincount(parts[-1]["y"], minlength=5)
        print(f"  {r}: {dict(zip(AAMI, counts))}  ({time.time() - t0:.0f}s)")
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    names = []
    for lead in ("MLII", "V"):
        for d in ("D3", "D4"):
            names += [f"{lead}_{d}_{s}" for s in ("max", "min", "mean", "var", "energy")]
    names += [f"{lead}_{s}" for lead in ("MLII", "V") for s in ("cum2", "cum3", "maxbicoh")]
    np.savez_compressed(RESULTS / "mitbih_beats.npz", **out, feature_names=np.array(names),
                        rr_names=np.array(["RR_pre", "RR_post", "RR_local", "RR_ratio"]),
                        classes=np.array(AAMI), DS1=np.array(DS1), DS2=np.array(DS2))
    print("total beats per class:", dict(zip(AAMI, np.bincount(out["y"], minlength=5))))
    print("saved", RESULTS / "mitbih_beats.npz")


if __name__ == "__main__":
    main()
