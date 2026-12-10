"""Plot Step 40 inference embeddings or the saved projections from a grouped Step 42 run."""

from importlib import import_module


if __name__ == "__main__":
    import_module("44_plot_da_cvae_metrics").main(__doc__, projections_only=True)
