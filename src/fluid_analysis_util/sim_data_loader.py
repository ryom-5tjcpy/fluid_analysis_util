import glob
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import polars as pl
from polars import col


class SimulationDataLoader:
    """Load and query simulation data stored as Arrow IPC files."""

    GRID_CELL_SIZE = 100

    def __init__(self, pattern: str, index_file: str = "file_index.json"):
        self.pattern = pattern
        self.index_file = index_file
        self.files = sorted(glob.glob(pattern))

        if not self.files:
            raise FileNotFoundError(
                f"No IPC files found for pattern: {pattern}. "
                "Please verify the dataset key and base path."
            )

        index_path = Path(index_file)
        try:
            if index_path.exists():
                with open(index_path, "r") as f:
                    self.file_index = json.load(f)
                need_reindex = len(self.file_index) != len(self.files)
            else:
                need_reindex = True
        except Exception as error:
            print(f"Error occurred while loading index: {error}")
            need_reindex = True

        if need_reindex:
            self.create_index(100)

        self._build_spatial_index()

    def _build_spatial_index(self):
        self.spatial_grid = defaultdict(list)
        for file_idx, file_info in enumerate(self.file_index):
            gnx_min, gnx_max = file_info["gnx_range"]
            gny_min, gny_max = file_info["gny_range"]
            grid_x_min = gnx_min // self.GRID_CELL_SIZE
            grid_x_max = gnx_max // self.GRID_CELL_SIZE
            grid_y_min = gny_min // self.GRID_CELL_SIZE
            grid_y_max = gny_max // self.GRID_CELL_SIZE
            for gx in range(grid_x_min, grid_x_max + 1):
                for gy in range(grid_y_min, grid_y_max + 1):
                    self.spatial_grid[(gx, gy)].append(file_idx)

    def create_index(self, max_workers: int | None = None, use_processes: bool = False):
        if max_workers is None:
            cpu_count = os.cpu_count() or 4
            max_workers = cpu_count if use_processes else min(cpu_count * 2, 16)

        def process_single_file(file_path):
            try:
                df = pl.scan_ipc(file_path).select(["gnx", "gny"])
                stats = df.select([
                    col("gnx").min().alias("min_gnx"),
                    col("gnx").max().alias("max_gnx"),
                    col("gny").min().alias("min_gny"),
                    col("gny").max().alias("max_gny"),
                    pl.len().alias("row_count"),
                ]).collect(streaming=True)
                row = stats.row(0, named=True)
                return {
                    "file": file_path,
                    "gnx_range": (row["min_gnx"], row["max_gnx"]),
                    "gny_range": (row["min_gny"], row["max_gny"]),
                    "row_count": row["row_count"],
                }
            except Exception as error:
                print(f"Error occurred while scanning {file_path}: {error}")
                return None

        executor_class = ProcessPoolExecutor if use_processes else ThreadPoolExecutor
        with executor_class(max_workers=max_workers) as executor:
            futures = {
                executor.submit(process_single_file, file_path): file_path
                for file_path in self.files
            }
            self.file_index = [
                result
                for future in futures
                if (result := future.result()) is not None
            ]

        try:
            with open(self.index_file, "w") as f:
                json.dump(self.file_index, f)
        except Exception as error:
            print(f"Error occurred while saving index: {error}")

        self._build_spatial_index()

    def find_files(self, gnx_range, gny_range):
        grid_x_min = int(gnx_range[0] // self.GRID_CELL_SIZE)
        grid_x_max = int((gnx_range[1] - 1) // self.GRID_CELL_SIZE)
        grid_y_min = int(gny_range[0] // self.GRID_CELL_SIZE)
        grid_y_max = int((gny_range[1] - 1) // self.GRID_CELL_SIZE)

        candidate_indices = set()
        for gx in range(grid_x_min, grid_x_max + 1):
            for gy in range(grid_y_min, grid_y_max + 1):
                candidate_indices.update(self.spatial_grid.get((gx, gy), []))

        target_files = []
        for file_idx in candidate_indices:
            file_info = self.file_index[file_idx]
            gnx_min, gnx_max = file_info["gnx_range"]
            gny_min, gny_max = file_info["gny_range"]
            if (
                gnx_min < gnx_range[1]
                and gnx_max > gnx_range[0]
                and gny_min < gny_range[1]
                and gny_max > gny_range[0]
            ):
                target_files.append(file_info["file"])
        return target_files

    def query(
        self,
        target_files=None,
        columns=None,
        conditions=None,
        sort_order=None,
        descending=False,
        limit=None,
        streaming=False,
    ) -> pl.DataFrame:
        target_files = target_files or self.files
        print(f" Querying {len(target_files)}/{len(self.files)} files")
        df = pl.scan_ipc(target_files)
        if conditions:
            df = df.filter(pl.all_horizontal(conditions))
        if columns:
            df = df.select(columns)
        if sort_order:
            df = df.sort(sort_order, descending=descending)
        if limit is not None:
            df = df.head(limit)
        return df.collect(streaming=streaming)

    def fetch_boxcell(
        self,
        x,
        y,
        z,
        size,
        columns=None,
        sort_order=None,
        descending=False,
        limit=None,
        streaming=False,
    ) -> pl.DataFrame:
        target_files = self.find_files((x, x + size), (y, y + size))
        conditions = [
            col("gnx").is_between(x, x + size, closed="left"),
            col("gny").is_between(y, y + size, closed="left"),
            col("nn").is_between(z, z + size, closed="left"),
        ]
        return self.query(
            target_files=target_files,
            columns=columns,
            conditions=conditions,
            sort_order=sort_order,
            descending=descending,
            limit=limit,
            streaming=streaming,
        )
