from src.experiments import main as run_experiments
from src.statistical_analysis import main as run_statistics
from src.visualization import main as generate_figures

def main():

    """
    Execute the Final RUL Prediction and Evaluation pipeline

    """
    # Run the experiments
    run_experiments()

    # Perform statistical analysis
    run_statistics()

    # Generate visualizations
    generate_figures()

    print("\nProject Pipeline execution completed successfully.")

if __name__ == "__main__":
    main()