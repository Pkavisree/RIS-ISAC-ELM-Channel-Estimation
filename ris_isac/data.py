"""Dataset generation with noise augmentation (Section III-C, eqs. (30)-(31))."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .links import add_noise, cplx_to_feat


@dataclass
class Dataset:
    noisy: np.ndarray    # (n, n_sig_feat)  noisy received signal features   (Stage-1 input)
    clean: np.ndarray    # (n, n_sig_feat)  noise-free received signal       (Stage-1 target)
    ch: np.ndarray       # (n, n_ch_feat)   ground-truth channel features    (Stage-2 target)
    snr: np.ndarray      # (n,)             SNR in dB of each sample
    group: np.ndarray    # (n,)             id of the channel realisation (for leak-free splits)

    def __len__(self):
        return self.noisy.shape[0]

    def subset(self, idx) -> "Dataset":
        return Dataset(self.noisy[idx], self.clean[idx], self.ch[idx], self.snr[idx], self.group[idx])


def make_dataset(link, rng, n_real: int, n_noise: int, snr_list) -> Dataset:
    """For every SNR in `snr_list`: draw `n_real` channel realisations (Q) and create
    `n_noise` independent noisy copies of each (X), giving Q*X samples per SNR level."""
    noisy, clean, ch, snr, group = [], [], [], [], []
    gid = 0
    for s in snr_list:
        chan = link.draw_channels(rng, n_real)
        sig = link.clean_signal(chan)
        clean_f, ch_f = cplx_to_feat(sig), link.channel_to_feat(chan)
        ids = gid + np.arange(n_real)
        gid += n_real
        for _ in range(n_noise):
            noisy.append(cplx_to_feat(add_noise(sig, s, rng)))
            clean.append(clean_f)
            ch.append(ch_f)
            snr.append(np.full(n_real, s))
            group.append(ids)
    return Dataset(np.concatenate(noisy), np.concatenate(clean), np.concatenate(ch),
                   np.concatenate(snr), np.concatenate(group))


def split_by_realisation(ds: Dataset, val_fraction: float, rng):
    """Train / validation split BY CHANNEL REALISATION, so the X noisy copies of one
    realisation never straddle the split (no leakage into the early-stopping set)."""
    groups = np.unique(ds.group)
    rng.shuffle(groups)
    n_val = max(1, int(round(val_fraction * len(groups))))
    is_val = np.isin(ds.group, groups[:n_val])
    return ds.subset(np.where(~is_val)[0]), ds.subset(np.where(is_val)[0])
