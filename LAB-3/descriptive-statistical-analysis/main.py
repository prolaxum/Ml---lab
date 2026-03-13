from src.load_data import load_dataset, show_basic_info
from src.central_tendency import compute_central_tendency
from src.dispersion import compute_dispersion
from src.quartiles import compute_quartiles
from src.correlation_covariance import compute_relationships
from src.visualization import create_visualizations


def main():

    df = load_dataset("data/StudentsPerformance.csv")

    show_basic_info(df)

    compute_central_tendency(df)

    compute_dispersion(df)

    compute_quartiles(df)

    compute_relationships(df)

    create_visualizations(df)


if __name__ == "__main__":
    main()