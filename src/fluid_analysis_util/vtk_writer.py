from typing import BinaryIO

import numpy as np
import pyarrow as pa
from polars import DataFrame


def write_header(buffer: BinaryIO, size: int, x: int, y: int, z: int, length: int):
    buffer.write(b"# vtk DataFile Version 3.0\n")
    buffer.write(b"Fluid Simulation Data\n")
    buffer.write(b"BINARY\n")
    buffer.write(b"DATASET STRUCTURED_POINTS\n")
    buffer.write(f"DIMENSIONS {size} {size} {size}\n".encode("ascii"))
    buffer.write(f"ORIGIN {x} {y} {z}\n".encode("ascii"))
    buffer.write(b"SPACING 1 1 1\n")
    buffer.write(f"POINT_DATA {length}\n".encode("ascii"))


def write_scalar_data(buffer: BinaryIO, values: np.ndarray, name: str):
    buffer.write(f"SCALARS {name} float\n".encode("ascii"))
    buffer.write(b"LOOKUP_TABLE default\n")
    arr = np.asarray(values).ravel()
    buffer.write(arr.astype(">f4", copy=False).tobytes())


def write_vector_data(buffer: BinaryIO, values: np.ndarray, name: str):
    buffer.write(f"VECTORS {name} float\n".encode("ascii"))
    arr = np.asarray(values).reshape(-1, np.asarray(values).shape[-1])
    buffer.write(arr.astype(">f4", copy=False).ravel().tobytes())


def save(
    filename: str,
    df: DataFrame,
    size: int,
    x: int,
    y: int,
    z: int,
    scalar_fields: list[str] | None = None,
    vector_fields: dict[str, list[str]] | None = None,
):
    length = len(df)
    with open(filename, "wb") as f:
        write_header(f, size, x, y, z, length)
        if scalar_fields:
            for field in scalar_fields:
                write_scalar_data(f, df.select(field).to_numpy(), field)
        if vector_fields:
            for field_name, field_list in vector_fields.items():
                write_vector_data(f, df.select(field_list).to_numpy(), field_name)


def _write_scalar_data_arrow(buffer: BinaryIO, arrow_array: pa.Array, name: str):
    buffer.write(f"SCALARS {name} float\n".encode("ascii"))
    buffer.write(b"LOOKUP_TABLE default\n")
    arr = arrow_array.to_numpy(zero_copy_only=False).flatten()
    buffer.write(arr.astype(">f4", copy=False).tobytes())


def _write_vector_data_arrow(
    buffer: BinaryIO,
    arrow_table: pa.Table,
    field_names: list[str],
    name: str,
):
    buffer.write(f"VECTORS {name} float\n".encode("ascii"))
    arrays = [arrow_table[field].to_numpy(zero_copy_only=False) for field in field_names]
    combined = np.column_stack(arrays)
    buffer.write(combined.astype(">f4", copy=False).ravel().tobytes())


def save_arrow(
    filename: str,
    df: DataFrame,
    size: int,
    x: int,
    y: int,
    z: int,
    scalar_fields: list[str] | None = None,
    vector_fields: dict[str, list[str]] | None = None,
):
    length = len(df)
    arrow_table = df.to_arrow()
    with open(filename, "wb") as f:
        write_header(f, size, x, y, z, length)
        if scalar_fields:
            for field in scalar_fields:
                _write_scalar_data_arrow(f, arrow_table[field], field)
        if vector_fields:
            for field_name, field_list in vector_fields.items():
                _write_vector_data_arrow(f, arrow_table, field_list, field_name)
