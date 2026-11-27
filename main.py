from fluid_analysis_util import cli

load_dataset_config = cli.load_dataset_config
init_loader = cli.init_loader


def main():
    cli.init_loader = init_loader
    cli.load_dataset_config = load_dataset_config
    cli.main()

if __name__ == "__main__":
    main()
