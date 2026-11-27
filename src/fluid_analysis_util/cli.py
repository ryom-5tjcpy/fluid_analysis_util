import argparse
import json
from importlib.resources import files

from .sim_data_loader import SimulationDataLoader
from . import vtk_writer as vw


def load_dataset_config(dataset_key: str) -> dict:
    try:
        config_text = files("fluid_analysis_util").joinpath("dataset_options.json").read_text()
        options = json.loads(config_text)
    except (FileNotFoundError, ModuleNotFoundError):
        with open("dataset_options.json", "r") as f:
            options = json.load(f)

    try:
        return options[dataset_key]
    except KeyError as error:
        raise ValueError(f"Unknown dataset: {dataset_key}") from error


def init_loader(dataset_key: str, dataset: dict | None = None) -> SimulationDataLoader:
    dataset = dataset or load_dataset_config(dataset_key)
    base_path = f"/data/arrow_files/{dataset['data_type']}_{dataset['data_size']}_{dataset['step']}"
    data_pattern = f"{base_path}/data/{dataset['data_type']}_{dataset['data_size']}_*.arrow"
    index_file = f"{dataset['data_type']}_{dataset['data_size']}_index.json"
    return SimulationDataLoader(data_pattern, index_file)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fluid Analysis Utility - Export simulation data"
    )
    parser.add_argument("--dataset", required=True, help="Type of the dataset")
    parser.add_argument("--output", required=True, help="Output VTK or CSV file path")
    parser.add_argument(
        "--format",
        dest="output_format",
        choices=("csv", "vtk"),
        help="Output format (defaults to the output filename extension)",
    )
    parser.add_argument("--velocity", action="store_true", help="Include velocity fields")
    parser.add_argument("x", type=int)
    parser.add_argument("y", type=int)
    parser.add_argument("z", type=int)
    parser.add_argument("size", type=int)
    parser.add_argument("columns", nargs="*", help="Column names to fetch")

    args = parser.parse_args()

    output_format = args.output_format
    if output_format is None:
        if args.output.lower().endswith(".csv"):
            output_format = "csv"
        elif args.output.lower().endswith(".vtk"):
            output_format = "vtk"
        else:
            parser.error("Output file must have a .csv or .vtk extension.")
    if not args.output.lower().endswith(f".{output_format}"):
        parser.error(f"Output file must have a .{output_format} extension.")

    if args.velocity:
        missing = {"u", "v", "w"} - set(args.columns)
        if missing:
            parser.error(
                "--velocity requires u, v, w. Missing: " + ", ".join(sorted(missing))
            )

    print(f"Dataset: {args.dataset}")
    print(f"Output file: {args.output}")
    print(f"Origin: ({args.x}, {args.y}, {args.z})")
    print(f"Size: {args.size}")
    print(f"Columns to fetch: {args.columns}")

    loader = init_loader(args.dataset)
    boxcell = loader.fetch_boxcell(
        args.x,
        args.y,
        args.z,
        args.size,
        args.columns,
        sort_order=["nn", "gny", "gnx"],
        streaming=True,
    )

    if output_format == "csv":
        boxcell.write_csv(args.output)
    elif args.velocity:
        scalar_fields = [column for column in args.columns if column not in {"u", "v", "w"}]
        vw.save(
            args.output,
            boxcell,
            args.size,
            args.x,
            args.y,
            args.z,
            scalar_fields,
            {"velocity": ["u", "v", "w"]},
        )
    else:
        vw.save(
            args.output,
            boxcell,
            args.size,
            args.x,
            args.y,
            args.z,
            args.columns,
        )


if __name__ == "__main__":
    main()
