"""Read the Tampere 60 GHz release and build a paired planar tracking experiment."""

import csv
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..model import Config, Scan
from ..shared.geometry import wrap

PATH_TABLES = ("ieee-p99.9", "ieee-p99", "ieee-p99.99", "iq-strongest", "iq-peaks")
TABLE_RUNS = ("combined", *PATH_TABLES)
PATH_SETS = ("canonical", "expanded", "all", *TABLE_RUNS)


@dataclass(frozen=True)
class IndoorData:
    """Only the scans, station location and first pose are needed by the trackers."""

    scans: tuple[Scan, ...]
    positions: tuple[int, ...]
    survey: np.ndarray  # x, y, antenna yaw, in scan order
    station: tuple[float, float]
    inputs: dict[str, str]
    format: str
    combination: tuple[dict, ...] = ()


def _controls(previous, current):
    """Invert the constant body velocity model over one nominal second.

    Motion direction need not equal antenna yaw. Rotate the displacement back
    at the midpoint yaw and compensate for the arc in geometry.move.
    """
    dx, dy, _ = current - previous
    turn = wrap(current[2] - previous[2])
    mid = previous[2] + turn / 2
    c, s = np.cos(mid), np.sin(mid)
    scale = np.sinc(turn / (2 * np.pi))
    return (c * dx + s * dy) / scale, (-s * dx + c * dy) / scale, turn


def _paths(payload, name, tx_yaw, index_key, n, peaks, *, all_rows):
    """Keep the original file order for raw components and index order for peaks."""
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        lengths = data["path_length_m"]
        tx, rx = data["tx_azimuth_rad"], data["rx_azimuth_rad"]
        index = data[index_key]
    if any(a.shape != (n,) for a in (lengths, tx, rx, index)):
        raise ValueError(f"Misaligned path arrays in {name}")
    chosen = np.flatnonzero(index >= 0)
    chosen = chosen[np.argsort(index[chosen])]
    if not np.array_equal(index[chosen], np.arange(peaks)):
        raise ValueError(f"Inconsistent peak indices in {name}")
    if all_rows:
        chosen = np.arange(n)
    if np.any(lengths[chosen] <= 0):
        raise ValueError(f"Nonpositive path length in {name}")
    return _observations(lengths[chosen], tx[chosen], rx[chosen], tx_yaw)


def _observations(lengths, tx, rx, tx_yaw):
    # Only the transmitter is world-aligned in RadioSLAM. The receiver
    # bearing stays antenna-relative, including arrivals from the rear.
    return np.column_stack((lengths, wrap(tx + tx_yaw), wrap(rx)))


def _table_scans(rows, frames):
    """Join released paths by frame and position. Never pass match IDs to SLAM."""
    grouped = {(int(f["frame_index"]), int(f["position"])): {} for f in frames}
    for row in rows:
        key = int(row["frame_index"]), int(row["position"])
        index = int(row["row"])
        if key not in grouped or index in grouped[key]:
            raise ValueError(f"Unknown position or duplicate path at frame {key[0]}")
        length = float(row["path_length_m"])
        if not np.isfinite(length) or length <= 0:
            raise ValueError(f"Invalid path length at frame {key[0]}")
        grouped[key][index] = length, float(row["tx_azimuth_deg"]), float(row["rx_azimuth_deg"])
    result = {}
    for key, group in grouped.items():
        if not group or sorted(group) != list(range(len(group))):
            raise ValueError(f"Missing path rows at frame {key[0]}")
        values = np.array([group[j] for j in range(len(group))])
        values[:, 1:] = np.deg2rad(values[:, 1:])
        result[key] = values
    return result


def _combine_paths(ieee, strongest):
    """Keep the MATLAB beam once and retain the other IEEE 99% paths.

    Both tables describe the same sweep. Match in the local antenna frames
    using the survey's range and half-beamwidth gates, before yaw rotation.
    """
    gates = np.array([1.0, np.deg2rad(4.3), np.deg2rad(6.4)])
    combined, audit = {}, []
    for key, paths in ieee.items():
        if len(strongest[key]) != 1:
            raise ValueError(f"Expected one strongest beam at frame {key[0]}")
        beam = strongest[key][0]
        delta = beam - paths
        delta[:, 1:] = wrap(delta[:, 1:])
        eligible = np.flatnonzero((np.abs(delta) <= gates).all(axis=1))
        if len(eligible):
            scores = np.sum((delta[eligible] / gates) ** 2, axis=1)
            index = int(eligible[scores.argmin()])
            combined[key] = paths.copy()
            combined[key][index] = beam
        else:
            index = None
            combined[key] = np.vstack((paths, beam))
        audit.append(
            dict(
                frame_id=key[0],
                position=key[1],
                ieee_paths=len(paths),
                matched_ieee_row=index,
                strongest_output_row=index if index is not None else len(paths),
                retained_ieee_paths=len(combined[key]) - 1,
                combined_paths=len(combined[key]),
                range_delta_m=delta[index, 0] if index is not None else None,
                tx_delta_deg=np.rad2deg(delta[index, 1]) if index is not None else None,
                rx_delta_deg=np.rad2deg(delta[index, 2]) if index is not None else None,
            )
        )
    return combined, tuple(audit)


def load_indoor(root, *, paths="canonical"):
    """Read either release in survey order, keeping explicitly empty scans."""
    if paths not in PATH_SETS:
        raise ValueError(f"Choose one of {PATH_SETS}")
    try:
        return _read_release(root, paths)
    except KeyError as exc:
        raise ValueError(f"Missing field in 60 GHz dataset: {exc}") from exc


def _read_release(root, paths):
    root = Path(root).resolve()
    inputs = {}

    def read(name, expected=None):
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Dataset path outside {root}")
        payload = path.read_bytes()
        inputs[name] = hashlib.sha256(payload).hexdigest()
        if expected is not None and inputs[name] != expected:
            raise ValueError(f"Parameter SHA-256 mismatch in {name}")
        return payload

    def table(name):
        return list(csv.DictReader(io.StringIO(read(name).decode("utf-8-sig"))))

    meta = json.loads(read("DATASET.json"))
    version = meta["format"]
    if (
        version not in ("indoor_radio_paths_v1", "indoor_radio_paths_v2")
        or meta["elevation_measured"]
    ):
        raise ValueError("Expected indoor_radio_paths_v1 or v2 with azimuth measurements")
    if paths == "expanded" and version == "indoor_radio_paths_v1":
        raise ValueError("Expanded peaks require indoor_radio_paths_v2")
    frames = sorted(table(meta["frame_mapping"]), key=lambda r: int(r["position"]))
    survey = table(meta["survey"])
    by_frame = {int(r["frame_index"]): r for r in survey}
    if not frames or not len(frames) == len(survey) == len(by_frame) == meta["frame_count"]:
        raise ValueError("Inconsistent frame counts in dataset, mapping and survey")
    tables, combination = None, ()
    if paths in TABLE_RUNS:
        checksums = {
            name: sha
            for sha, name in (
                line.split(maxsplit=1)
                for line in read("SHA256SUMS").decode().splitlines()
                if line.strip()
            )
        }

        def load_paths(name):
            filename = f"path_sets/{name}.csv"
            records = table(filename)
            if inputs[filename] != checksums.get(filename):
                raise ValueError(f"Path table SHA-256 mismatch in {filename}")
            return _table_scans(records, frames)

        if paths == "combined":
            tables, combination = _combine_paths(
                load_paths("ieee-p99"), load_paths("iq-strongest")
            )
        else:
            tables = load_paths(paths)
    scans, poses, positions = [], [], []
    for i, row in enumerate(frames):
        frame, position = int(row["frame_index"]), int(row["position"])
        ref = by_frame.get(frame)
        if ref is None or int(ref["position"]) != position or position in positions:
            raise ValueError(f"Invalid frame/position correspondence at frame {frame}")
        if scans and frame <= scans[-1].frame_id:
            raise ValueError("Frame indices must increase in position order")
        pose = np.array(
            [float(ref["rx_x_m"]), float(ref["rx_y_m"]), np.deg2rad(float(ref["rx_yaw_deg"]))]
        )
        tx = (float(ref["tx_x_m"]), float(ref["tx_y_m"]), np.deg2rad(float(ref["tx_yaw_deg"])))
        if not np.isfinite(pose).all() or not np.isfinite(tx).all():
            raise ValueError(f"Nonfinite survey coordinates at frame {frame}")
        if i == 0:
            station = tx
        elif tx != station:
            raise ValueError("Expected a single fixed transmitter pose")
        if tables is not None:
            lengths, departure, arrival = tables[frame, position].T
            z = _observations(lengths, departure, arrival, tx[2])
        else:
            z = _frame_scans(row, tx[2], paths, version, read)
        speed, lateral, turn = _controls(poses[-1], pose) if i else (0.0, 0.0, 0.0)
        scans.append(Scan(frame, float(i), z, speed, turn, lateral_speed=lateral, planar=True))
        poses.append(pose)
        positions.append(position)
    return IndoorData(
        tuple(scans),
        tuple(positions),
        np.array(poses),
        station[:2],
        inputs,
        version,
        combination,
    )


def _frame_scans(row, tx_yaw, paths, version, read):
    sources = [
        (
            row["parameters_path"],
            row["parameters_sha256"],
            "canonical_measurement_row",
            int(row["raw_component_count"]),
            int(row["measurement_count"]),
        )
    ]
    if version == "indoor_radio_paths_v2" and paths != "canonical":
        sources.append(
            (
                row["additional_file"],
                row["additional_sha256"],
                "additional_path_row",
                int(row["additional_rows"]),
                int(row["additional_paths"]),
            )
        )
    blocks = []
    for name, digest, key, count, peaks in sources:
        data = read(name, digest)
        blocks.append(_paths(data, name, tx_yaw, key, count, peaks, all_rows=paths == "all"))
    return np.concatenate(blocks)


def indoor_config(data, *, particles=64, position_std=0.05, yaw_std_deg=1.0, **options):
    """One calibrated indoor model for every method, with exact initial pose."""
    x, y, yaw = data.survey[0]
    return Config(
        base_station=data.station,
        initial_mean=(x, y, yaw, 0.0),
        initial_std=(0.0,) * 4,
        process_std=(position_std, position_std, np.deg2rad(yaw_std_deg), 0.0),
        measurement_std=(0.3, np.deg2rad(5.0), np.deg2rad(5.0)),
        particles=particles,
        # Indoor VA/SP priors in metres. Diffuse clutter competes with new
        # returns in range and two azimuths, in the same units as the likelihood.
        prior_std=(16.0, 9.0),
        initial_mass=(6.0, 6.0),
        birth_mass=(0.5, 0.5),
        clutter_density=5.0 / (60.0 * (2 * np.pi) ** 2),
        los_probability=0.8,
        detection_probability=0.65,
        gate=16.0,
        **options,
    )
