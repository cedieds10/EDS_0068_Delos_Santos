import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.stats import skew
import os


def load_dataset():
    try:
        df = pd.read_csv("data/dataset_original.csv")

        print("\nDataset loaded successfully!\n")
        print("First 5 rows:")
        print(df.head())

        print("\nColumn Names:")
        print(df.columns)

        return df

    except FileNotFoundError:
        print("Error: dataset_original.csv not found inside data folder.")
        return None

    except Exception as e:
        print("Error loading dataset:", e)
        return None


def clean_dataset(df):
    print("\nCleaning dataset...")

    df = df.drop_duplicates()
    df = df.dropna()

    print("Cleaning complete!")
    print(f"Remaining rows: {len(df)}")

    return df


def apply_unique_filter(df):
    print("\nApplying unique filter logic...")

    # Keep only OpenAI models
    df_filtered = df[df["Creator"] == "OpenAI"]

    print(f"Rows after filtering OpenAI models: {len(df_filtered)}")

    return df_filtered


def save_cleaned_dataset(df):
    os.makedirs("data", exist_ok=True)

    df.to_csv(
        "data/dataset_cleaned.csv",
        index=False
    )

    print("\nCleaned dataset saved as dataset_cleaned.csv")


def statistical_analysis(df):
    print("\n=== STATISTICAL ANALYSIS ===\n")

    try:
        speed = pd.to_numeric(df.iloc[:, 5], errors="coerce").dropna()
        latency = pd.to_numeric(df.iloc[:, 6], errors="coerce").dropna()

        print("=== SPEED STATISTICS ===")
        print("Mean:", np.mean(speed))
        print("Median:", np.median(speed))
        print("Variance:", np.var(speed))
        print("Standard Deviation:", np.std(speed))
        print("Skewness:", skew(speed))

        print("\n=== LATENCY STATISTICS ===")
        print("Mean:", np.mean(latency))
        print("Median:", np.median(latency))
        print("Variance:", np.var(latency))
        print("Standard Deviation:", np.std(latency))
        print("Skewness:", skew(latency))

    except Exception as e:
        print("Error in statistical analysis:", e)


def correlation_analysis(df):
    print("\n=== CORRELATION ANALYSIS ===\n")

    try:
        context = pd.to_numeric(
            df.iloc[:, 1]
            .astype(str)
            .str.replace("k", "000")
            .str.replace("m", "000000"),
            errors="coerce"
        ).dropna()

        speed = pd.to_numeric(df.iloc[:, 5], errors="coerce").dropna()
        latency = pd.to_numeric(df.iloc[:, 6], errors="coerce").dropna()

        min_len = min(len(context), len(speed), len(latency))

        context = context.iloc[:min_len]
        speed = speed.iloc[:min_len]
        latency = latency.iloc[:min_len]

        corr_context_latency = np.corrcoef(context, latency)[0, 1]
        corr_context_speed = np.corrcoef(context, speed)[0, 1]

        print("Correlation between Context Window and Latency:")
        print(corr_context_latency)

        print("\nCorrelation between Context Window and Speed:")
        print(corr_context_speed)

        return corr_context_latency, corr_context_speed

    except Exception as e:
        print("Error in correlation analysis:", e)
        return None, None


def create_static_graphs(df):
    print("\n=== CREATING STATIC GRAPHS ===\n")

    os.makedirs("outputs", exist_ok=True)

    try:
        speed = pd.to_numeric(df.iloc[:, 5], errors="coerce").dropna()
        latency = pd.to_numeric(df.iloc[:, 6], errors="coerce").dropna()

        blue = "#1F4E79"
        orange = "#F4A261"
        teal = "#2A9D8F"
        dark_gray = "#264653"
        red = "#E76F51"
        purple = "#6A4C93"

        # =====================================
        # Figure 1: Latency Histogram
        # =====================================
        plt.figure(figsize=(8, 5))
        plt.hist(latency, bins=10, color=blue, edgecolor="black")
        plt.title("Latency Distribution of OpenAI Models", color=dark_gray)
        plt.xlabel("Latency (seconds)")
        plt.ylabel("Frequency")
        plt.grid(alpha=0.3)
        plt.savefig("outputs/latency_histogram.png", bbox_inches="tight")
        plt.close()

        # =====================================
        # Figure 2: Speed Histogram
        # =====================================
        plt.figure(figsize=(8, 5))
        plt.hist(speed, bins=10, color=orange, edgecolor="black")
        plt.title("Speed Distribution of OpenAI Models", color=dark_gray)
        plt.xlabel("Speed (tokens/sec)")
        plt.ylabel("Frequency")
        plt.grid(alpha=0.3)
        plt.savefig("outputs/speed_histogram.png", bbox_inches="tight")
        plt.close()

        # =====================================
        # Figure 3: Speed vs Latency Scatter Plot
        # =====================================
        min_len = min(len(speed), len(latency))
        speed = speed.iloc[:min_len]
        latency = latency.iloc[:min_len]

        plt.figure(figsize=(8, 5))
        plt.scatter(
            speed,
            latency,
            color=teal,
            s=100,
            edgecolors="black",
            alpha=0.8
        )
        plt.title("Speed vs Latency Comparison", color=dark_gray)
        plt.xlabel("Speed (tokens/sec)")
        plt.ylabel("Latency (seconds)")
        plt.grid(alpha=0.3)
        plt.savefig("outputs/speed_vs_latency.png", bbox_inches="tight")
        plt.close()

        # =====================================
        # Figure 4: Latency Boxplot (NEW)
        # =====================================
        plt.figure(figsize=(8, 5))
        plt.boxplot(latency, patch_artist=True)
        plt.title("Latency Outlier Detection", color=dark_gray)
        plt.ylabel("Latency (seconds)")
        plt.grid(alpha=0.3)
        plt.savefig("outputs/latency_boxplot.png", bbox_inches="tight")
        plt.close()

        print("4 static graphs saved successfully.")

    except Exception as e:
        print("Error creating static graphs:", e)


def create_correlation_graph():
    print("\n=== CREATING CORRELATION GRAPH ===\n")

    try:
        labels = [
            "Context vs Latency",
            "Context vs Speed"
        ]

        values = [
            0.4735975279068828,
            -0.8637257120126784
        ]

        colors = [
            "#2A9D8F",
            "#E76F51"
        ]

        plt.figure(figsize=(8, 5))
        plt.bar(labels, values, color=colors)

        plt.title("Correlation Analysis Results")
        plt.ylabel("Correlation Value")
        plt.grid(axis="y", alpha=0.3)

        plt.savefig(
            "outputs/correlation_bargraph.png",
            bbox_inches="tight"
        )

        plt.close()

        print("Correlation bar graph saved successfully.")

    except Exception as e:
        print("Error creating correlation graph:", e)


def create_animated_graphs(df):
    print("\n=== CREATING ANIMATED GRAPHS ===\n")

    try:
        speed = pd.to_numeric(
            df.iloc[:, 5],
            errors="coerce"
        ).dropna().reset_index(drop=True)

        latency = pd.to_numeric(
            df.iloc[:, 6],
            errors="coerce"
        ).dropna().reset_index(drop=True)

        blue = "#1F4E79"
        orange = "#F4A261"

        # =====================================
        # Animation 1: Latency Trend
        # =====================================
        fig, ax = plt.subplots(figsize=(8, 5))

        def update_latency(frame):
            ax.clear()

            ax.plot(
                latency[:frame + 1],
                color=blue,
                linewidth=2
            )

            ax.set_title("Animated Latency Trend")
            ax.set_xlabel("Model Index")
            ax.set_ylabel("Latency (seconds)")
            ax.grid(alpha=0.3)

        ani1 = FuncAnimation(
            fig,
            update_latency,
            frames=len(latency),
            repeat=False
        )

        ani1.save(
            "outputs/latency_animation.gif",
            writer="pillow"
        )

        plt.close()

        # =====================================
        # Animation 2: Speed Comparison
        # =====================================
        fig, ax = plt.subplots(figsize=(8, 5))

        def update_speed(frame):
            ax.clear()

            ax.bar(
                range(frame + 1),
                speed[:frame + 1],
                color=orange
            )

            ax.set_title("Animated Speed Comparison")
            ax.set_xlabel("Model Index")
            ax.set_ylabel("Speed (tokens/sec)")
            ax.grid(alpha=0.3)

        ani2 = FuncAnimation(
            fig,
            update_speed,
            frames=len(speed),
            repeat=False
        )

        ani2.save(
            "outputs/speed_animation.gif",
            writer="pillow"
        )

        plt.close()

        print("2 animated graphs saved successfully.")

    except Exception as e:
        print("Error creating animated graphs:", e)


def main():
    df = load_dataset()

    if df is not None:
        df = clean_dataset(df)
        df = apply_unique_filter(df)

        save_cleaned_dataset(df)

        statistical_analysis(df)
        correlation_analysis(df)

        create_static_graphs(df)
        create_correlation_graph()
        create_animated_graphs(df)

        print("\nProject completed successfully.")


if __name__ == "__main__":
    main()
    