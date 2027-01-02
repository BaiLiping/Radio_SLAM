"""Calibrated complex PRS observations from the Tampere 60 GHz sweep binaries.

Rastorgueva-Foi et al., IEEE DataPort, https://doi.org/10.21227/xskh-dk87 .
Inputs are the binary recordings and the supplied radio calibration files.
No survey coordinates, path tables, detections or ray labels are used.
"""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.fft import fft, ifft
from scipy.io import loadmat

C = 299_792_458.0
TAPS = np.arange(-8, 56)
START = 320  # offset into the cyclic part of the windowed PRS symbol
MANIFEST = Path(__file__).with_name("reference") / "tampere-iq.sha256"


def checksums():
    return {
        name: sha for sha, name in (line.split() for line in MANIFEST.read_text().splitlines())
    }


class Sounder:
    def __init__(self, root):
        self.root = Path(root)
        aux = self.root / "Auxiliary_files"
        params = loadmat(self.root / "measParam.mat", simplify_cells=True)
        tx = loadmat(aux / "Transmitted_PRS_config.mat", simplify_cells=True)["TX_PRS_config"]
        cal = loadmat(aux / "ToA_calibration_16_17_03_2023.mat", simplify_cells=True)
        ref = loadmat(aux / "PRS_waveform_bank_PRS_IDs_0_62.mat")["refWaveform"]
        # Keep the native RX-major file order. Negating the angles is the
        # supplied MATLAB convention, with no axis reversal needed here.
        self.tx = np.deg2rad(-params["TX_angles"])
        self.rx = np.deg2rad(-params["RX_angles"])
        self.ns, self.nfft, self.fs = params["BlockSize"], tx["Nfft"], tx["SampleRate"]
        if (len(self.rx), len(self.tx), self.ns, self.nfft, self.fs) != (
            252,
            126,
            6305,
            4096,
            491520000,
        ):
            raise ValueError("Unexpected Tampere sweep dimensions or sampling rate")
        tones = tx["NSizeGrid"] * 12
        self.comb = tx["prs"]["CombSize"]
        self.bins = np.arange(-tones // 2, tones // 2, self.comb)
        self.bank = fft(ref[START : START + self.nfft], axis=0)[self.bins].T.conj()
        if (
            self.comb != 2
            or self.bank.shape != (63, 1584)
            or not np.allclose(abs(self.bank), 1)
        ):
            raise ValueError("Expected 63 unit-modulus PRS codes on even subcarriers")
        # Choose a common cyclic window. Correct the fractional electronic
        # delay by the coordinate of each resulting complex tap.
        bias = cal["d_est"] - cal["d_cal"]
        shift = int(np.floor(bias * self.fs / C))
        self.start = START + shift
        self.step = C * self.nfft / (self.fs * self.comb * len(self.bins))
        self.ranges = TAPS * self.step + shift * C / self.fs - bias
        self.phase = -2j * np.pi * np.arange(self.nfft) / self.fs
        self.offsets = np.arange(-10, 11) * self.fs / self.nfft / 2
        self.rotations = np.exp(self.offsets[:, None] * self.phase)
        self.digests = checksums()

    def _correct(self, y):
        """Resolve the 240 kHz frequency ambiguity on each 63-beam burst."""
        rows = y.reshape(-1, 63, self.nfft)
        peak = np.argmax(np.linalg.norm(rows, axis=2), axis=1)
        ref = rows[np.arange(len(rows)), peak]
        z = fft(ref[:, None] * self.rotations, axis=-1)[:, :, self.bins]
        profile = ifft(z * self.bank[peak, None], axis=-1)
        coarse = self.offsets[abs(profile[:, :, TAPS]).max(axis=2).argmax(axis=1)]
        half = self.nfft // 2
        # With even tones the two halves repeat. Phase over half a symbol
        # measures residual carrier offset without an estimated path delay.
        cross = np.sum(rows[:, :, half:] * rows[:, :, :half].conj(), axis=2)
        period = self.fs / half
        fine = (
            np.angle(cross * np.exp(-2j * np.pi * coarse[:, None] / period))
            * period
            / (2 * np.pi)
        )
        cfo = coarse[:, None] + fine
        rows *= np.exp(cfo[:, :, None] * self.phase)
        return cfo

    def project(self, wave):
        """All beams remain distinct. The unitary delay transform retains complex phase."""
        y = wave[..., self.start : self.start + self.nfft].copy().reshape(-1, 63, self.nfft)
        cfo = self._correct(y)
        grid = fft(y, axis=-1, norm="ortho")[:, :, self.bins] * self.bank
        response = ifft(grid, axis=-1, norm="ortho")
        # Estimate noise from out-of-window taps, separately for every beam.
        # The median of squared circular Gaussian noise is log(2) times its mean.
        noise = np.median(abs(response[:, :, 160:800]) ** 2, axis=-1) / np.log(2)
        if not (np.isfinite(noise) & (noise > 0)).all():
            raise ValueError("Invalid noise floor")
        shape = (*wave.shape[:-1], len(TAPS))
        return (response[:, :, TAPS] / np.sqrt(noise[:, :, None])).reshape(shape), cfo.reshape(
            shape[:-1]
        )

    def sweep(self, position):
        files = []
        for ch in ("I", "Q"):
            paths = list(self.root.glob(f"pos{position}_{ch}_*.bin"))
            if (
                len(paths) != 1
                or paths[0].stat().st_size != len(self.tx) * len(self.rx) * self.ns * 8
            ):
                raise ValueError(
                    f"Missing, duplicate or incomplete data at position {position} {ch}"
                )
            files.append(paths[0])
        digests = [hashlib.sha256(), hashlib.sha256()]
        shape = (len(self.rx), len(self.tx))
        iq = np.empty((*shape, len(TAPS)), np.complex64)
        cfo = np.empty(shape, np.float32)
        with files[0].open("rb") as fi, files[1].open("rb") as fq:
            for start in range(0, len(self.rx), 4):
                arrays = []
                for stream, digest in zip((fi, fq), digests, strict=True):
                    raw = stream.read(4 * len(self.tx) * self.ns * 8)
                    digest.update(raw)
                    arrays.append(
                        np.frombuffer(raw, dtype=">f8").reshape(-1, len(self.tx), self.ns)
                    )
                wave = arrays[0] + 1j * arrays[1]
                if not np.isfinite(wave).all():
                    raise ValueError(f"Nonfinite input at position {position}")
                iq[start : start + 4], cfo[start : start + 4] = self.project(wave)
        for file, digest in zip(files, digests, strict=True):
            if self.digests.get(file.name) != digest.hexdigest():
                raise ValueError(f"Checksum mismatch for {file.name}")
        return dict(
            position=position,
            iq=iq,
            rx=self.rx,
            tx=self.tx,
            ranges=self.ranges,
            cfo_hz=cfo,
            files=[p.name for p in files],
            sha256=[d.hexdigest() for d in digests],
        )


def extract(root, output, positions):
    for name, expected in checksums().items():
        if (
            name.endswith(".mat")
            and hashlib.sha256((Path(root) / name).read_bytes()).hexdigest() != expected
        ):
            raise ValueError(f"Checksum mismatch for {name}")
    sounder = Sounder(root)
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    for position in positions:
        path = output / f"pos{position:02d}.npz"
        if path.exists():
            raise ValueError(f"Choose an unused output path for the sweep ({path})")
        start = perf_counter()
        data = sounder.sweep(position)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **data)
        tmp.replace(path)
        # One diagnostic maximum for checking indexing and calibration only.
        j, i, t = np.unravel_index(abs(data["iq"]).argmax(), data["iq"].shape)
        print(
            f"{position:2d}  verified I/Q  {perf_counter() - start:.1f} s  "
            f"max tap {sounder.ranges[t]:.2f} m TX {np.rad2deg(sounder.tx[i]):.1f} RX {np.rad2deg(sounder.rx[j]):.1f}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--positions", type=int, nargs="+", default=range(1, 46))
    args = parser.parse_args()
    extract(args.raw, args.output, args.positions)
