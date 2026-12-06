"""Reference tensor and specimen identity readers."""

from dataclasses import dataclass
import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd


@dataclass
class ReferenceTensor:
    source_row_index: int
    stiffness_gpa: np.ndarray
    conductivity_flux: np.ndarray
    seed: int | None = None
    ngrains: int | None = None
    area_m2: float | None = None


def _read_tar_csv_by_basename(archive_path, basename):
    """Read one CSV member by basename without extracting the archive."""
    import io

    matches = []
    with tarfile.open(archive_path, mode="r:gz") as archive:
        for member in archive.getmembers():
            if member.isfile() and Path(member.name).name == basename:
                matches.append(member)
        if len(matches) != 1:
            raise ValueError(
                f"expected exactly one {basename!r} member in {archive_path}, found {len(matches)}"
            )
        stream = archive.extractfile(matches[0])
        if stream is None:
            raise ValueError(f"could not read tar member {matches[0].name!r}")
        return pd.read_csv(io.BytesIO(stream.read()))


def _finite_matrix(value, shape, label):
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != shape or not np.isfinite(matrix).all():
        raise ValueError(f"invalid {label} matrix: expected finite shape {shape}, got {matrix.shape}")
    return matrix


def _read_2d_references(archive_path):
    tensors = _read_tar_csv_by_basename(archive_path, "apparent_tensors.csv")
    row_map = _read_tar_csv_by_basename(archive_path, "row_map.csv")
    for frame, label in ((tensors, "apparent_tensors.csv"), (row_map, "row_map.csv")):
        if "artifact_row_index" not in frame:
            raise ValueError(f"{label} is missing artifact_row_index")
        if frame["artifact_row_index"].duplicated().any():
            raise ValueError(f"duplicate artifact_row_index in {label}")
    required_map = {"source_archive_row_index", "seed", "ngrains", "tensor_status"}
    required_tensor = {"status", "stiffness_json", "conductivity_flux_json"}
    if required_map - set(row_map.columns):
        raise ValueError(f"row_map.csv missing columns: {sorted(required_map - set(row_map.columns))}")
    if required_tensor - set(tensors.columns):
        raise ValueError(f"apparent_tensors.csv missing columns: {sorted(required_tensor - set(tensors.columns))}")

    accepted_map = row_map.loc[
        row_map["tensor_status"] == "accepted",
        ["artifact_row_index", "source_archive_row_index", "seed", "ngrains", "tensor_status"],
    ].copy()
    accepted_tensors = tensors.loc[
        tensors["status"] == "accepted",
        ["artifact_row_index", "status", "stiffness_json", "conductivity_flux_json"],
    ].copy()
    joined = accepted_map.merge(
        accepted_tensors,
        on="artifact_row_index",
        how="outer",
        validate="one_to_one",
        indicator=True,
        suffixes=("_map", "_tensor"),
    )
    if not (joined["_merge"] == "both").all():
        raise ValueError("accepted 2D tensor and row-map artifact_row_index sets differ")
    joined = joined.drop(columns="_merge")
    joined["source_archive_row_index"] = pd.to_numeric(
        joined["source_archive_row_index"], errors="raise"
    ).astype("int64")
    joined["seed"] = pd.to_numeric(joined["seed"], errors="raise").astype("int64")
    joined["ngrains"] = pd.to_numeric(joined["ngrains"], errors="raise").astype("int64")
    if joined["source_archive_row_index"].duplicated().any():
        raise ValueError("duplicate source_archive_row_index in accepted 2D references")
    if joined.duplicated(["seed", "ngrains"]).any():
        raise ValueError("duplicate seed/ngrains identity in accepted 2D references")

    refs = {}
    for row in joined.to_dict("records"):
        c_data = json.loads(row["stiffness_json"])
        k_data = json.loads(row["conductivity_flux_json"])
        c = _finite_matrix(c_data["C_GPa"], (3, 3), "2D stiffness")
        k = _finite_matrix(k_data["K_W_mK"], (2, 2), "2D flux conductivity")
        if not np.allclose(c, c.T, rtol=1e-12, atol=1e-12):
            raise ValueError(f"nonsymmetric 2D stiffness at source row {row['source_archive_row_index']}")
        if not np.allclose(k, k.T, rtol=1e-12, atol=1e-12):
            raise ValueError(f"nonsymmetric 2D flux conductivity at source row {row['source_archive_row_index']}")
        area = c_data.get("area_m2")
        if area is not None:
            area = float(area)
            if not np.isfinite(area) or area <= 0:
                raise ValueError(f"invalid 2D area at source row {row['source_archive_row_index']}")
        source_id = int(row["source_archive_row_index"])
        refs[source_id] = ReferenceTensor(
            source_row_index=source_id,
            stiffness_gpa=c,
            conductivity_flux=k,
            seed=int(row["seed"]),
            ngrains=int(row["ngrains"]),
            area_m2=area,
        )
    return refs


def _read_3d_references(archive_path):
    main = _read_tar_csv_by_basename(archive_path, "tensors_consolidated_9986.csv")
    fixture = _read_tar_csv_by_basename(archive_path, "row4768_tensors.csv")
    frame = pd.concat([main, fixture], ignore_index=True)
    if "row_index" not in frame:
        raise ValueError("3D reference CSV is missing row_index")
    ids = pd.to_numeric(frame["row_index"], errors="raise").astype("int64")
    if ids.duplicated().any():
        raise ValueError("duplicate row_index across 3D reference CSVs")
    if len(fixture) != 1 or int(pd.to_numeric(fixture.iloc[0]["row_index"])) != 4768:
        raise ValueError("row4768_tensors.csv must contain exactly source row 4768")

    c_pairs = [
        (0, 0, "C_11_11_GPa"), (0, 1, "C_11_22_GPa"), (0, 2, "C_11_33_GPa"),
        (0, 3, "C_11_23_GPa"), (0, 4, "C_11_13_GPa"), (0, 5, "C_11_12_GPa"),
        (1, 1, "C_22_22_GPa"), (1, 2, "C_22_33_GPa"), (1, 3, "C_22_23_GPa"),
        (1, 4, "C_22_13_GPa"), (1, 5, "C_22_12_GPa"),
        (2, 2, "C_33_33_GPa"), (2, 3, "C_33_23_GPa"), (2, 4, "C_33_13_GPa"),
        (2, 5, "C_33_12_GPa"), (3, 3, "C_23_23_GPa"), (3, 4, "C_23_13_GPa"),
        (3, 5, "C_23_12_GPa"), (4, 4, "C_13_13_GPa"), (4, 5, "C_13_12_GPa"),
        (5, 5, "C_12_12_GPa"),
    ]
    k_pairs = [
        (0, 0, "K_xx_W_mK"), (0, 1, "K_xy_W_mK"), (0, 2, "K_xz_W_mK"),
        (1, 1, "K_yy_W_mK"), (1, 2, "K_yz_W_mK"), (2, 2, "K_zz_W_mK"),
    ]
    required = {name for _, _, name in c_pairs + k_pairs}
    if required - set(frame.columns):
        raise ValueError(f"3D reference CSVs missing columns: {sorted(required - set(frame.columns))}")

    refs = {}
    for _, row in frame.iterrows():
        source_id = int(row["row_index"])
        c = np.zeros((6, 6), dtype=float)
        k = np.zeros((3, 3), dtype=float)
        for i, j, name in c_pairs:
            c[i, j] = c[j, i] = float(row[name])
        for i, j, name in k_pairs:
            k[i, j] = k[j, i] = float(row[name])
        c = _finite_matrix(c, (6, 6), "3D stiffness")
        k = _finite_matrix(k, (3, 3), "3D flux conductivity")
        refs[source_id] = ReferenceTensor(source_id, c, k)
    return refs


def read_reference_archive(path, dimension) -> dict[int, ReferenceTensor]:
    """Read DNS reference tensors directly from a tar.gz archive."""
    if dimension == 2:
        return _read_2d_references(path)
    if dimension == 3:
        return _read_3d_references(path)
    raise ValueError("dimension must be 2 or 3")


def read_specimens(path, dimension) -> pd.DataFrame:
    """Load an explicit cache/source identity and normalization-measure table."""
    if dimension not in (2, 3):
        raise ValueError("dimension must be 2 or 3")
    frame = pd.read_csv(path)
    measure_column = "area_m2" if dimension == 2 else "volume_m3"
    required = {"cache_index", "source_row_index", "seed", "ngrains", measure_column}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"specimen manifest missing columns: {sorted(missing)}")
    for key in ("cache_index", "source_row_index", "seed", "ngrains"):
        frame[key] = pd.to_numeric(frame[key], errors="raise").astype("int64")
    if frame["cache_index"].duplicated().any():
        raise ValueError("duplicate cache_index in specimen manifest")
    if frame["source_row_index"].duplicated().any():
        raise ValueError("duplicate source_row_index in specimen manifest")
    measure = pd.to_numeric(frame[measure_column], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(measure).all() or (measure <= 0).any():
        raise ValueError(f"{measure_column} must be finite and positive")
    frame[measure_column] = measure
    return frame


def aligned_references(specimens, refs, symbol):
    """Stack C or flux-K references in manifest order after validating identity."""
    if symbol not in ("C", "K"):
        raise ValueError("symbol must be 'C' or 'K'")
    if not isinstance(specimens, pd.DataFrame):
        raise TypeError("specimens must be a DataFrame returned by read_specimens")
    dimension = 2 if "area_m2" in specimens.columns else 3 if "volume_m3" in specimens.columns else None
    if dimension is None:
        raise ValueError("specimen manifest must include area_m2 (2D) or volume_m3 (3D)")
    matrices = []
    seen = set()
    for row in specimens.to_dict("records"):
        source_id = int(row["source_row_index"])
        if source_id in seen:
            raise ValueError(f"duplicate source_row_index {source_id} in specimen manifest")
        seen.add(source_id)
        ref = refs.get(source_id)
        if ref is None:
            raise ValueError(f"missing reference for source_row_index {source_id}")
        if ref.source_row_index != source_id:
            raise ValueError(f"reference key/source identity mismatch at {source_id}")
        if dimension == 2:
            if ref.seed is None or ref.ngrains is None:
                raise ValueError(f"2D reference lacks seed/ngrains identity at source row {source_id}")
            if ref.seed != int(row["seed"]) or ref.ngrains != int(row["ngrains"]):
                raise ValueError(f"2D seed/ngrains mismatch at source row {source_id}")
            if ref.area_m2 is not None and not np.isclose(
                ref.area_m2, float(row["area_m2"]), rtol=1e-12, atol=0.0
            ):
                raise ValueError(f"2D area_m2 mismatch at source row {source_id}")
        # 3D archive tensors omit normalization. Require the explicit specimen
        # manifest's positive volume (checked by read_specimens); never infer it
        # from a row number or dataframe position.
        matrices.append(ref.stiffness_gpa if symbol == "C" else ref.conductivity_flux)
    if not matrices:
        raise ValueError("specimen manifest is empty")
    return np.stack(matrices, axis=0)
