# Analysis of Inference Latency Spikes in OpenAI Large Language Models Using Context Window and Performance Metrics

## Project Overview

This project analyzes inference latency spikes in Large Language Models (LLMs) using performance metrics from OpenAI models. The study focuses on understanding how context window size affects inference latency and token generation speed.

A unique filtering logic was applied to retain only OpenAI-created models to ensure consistency and reduce variability caused by comparing models from different providers.

The system performs automated dataset preprocessing, statistical analysis, correlation analysis, static visualization generation, and animated graph generation using Python.

---

## Objectives

- Analyze inference latency spikes in OpenAI LLMs
- Measure token generation speed and response latency
- Evaluate statistical behavior using:
  - Mean
  - Median
  - Variance
  - Standard Deviation
  - Skewness
- Perform correlation analysis between:
  - Context Window vs Latency
  - Context Window vs Speed
- Generate static and animated visualizations for result interpretation

---

## Technologies Used

- Python 3
- Pandas
- NumPy
- Matplotlib
- Matplotlib Animation
- SciPy
- OS Library

---

## Project Structure

project-folder/

│

├── data/

│   ├── dataset_original.csv

│   └── dataset_cleaned.csv

│

├── outputs/

│   ├── latency_histogram.png

│   ├── speed_histogram.png

│   ├── latency_boxplot.png

│   ├── speed_vs_latency.png

│   ├── correlation_bargraph.png

│   ├── latency_animation.gif

│   └── speed_animation.gif

│

├── main.py

├── requirements.txt

└── README.md

---

## How to Run

### Step 1: Install Required Libraries

```bash

pip install -r requirements.txt
tep 2: Run the Program
python main.py
Unique Filter Logic

The dataset was filtered using the following condition:

df_filtered = df[df["Creator"] == "OpenAI"]

This ensures that only OpenAI-created models are included in the final analysis.

Output Files
Static Visualizations
Latency Distribution Histogram
Speed Distribution Histogram
Latency Outlier Detection Boxplot
Speed vs Latency Scatter Plot
Correlation Analysis Bar Graph
Animated Visualizations
Animated Latency Trend
Animated Speed Comparison
Processed Dataset
dataset_cleaned.csv
Statistical Results
Speed Statistics
Mean: 176.85
Median: 174.00
Variance: 10513.67
Standard Deviation: 102.54
Skewness: 0.141
Latency Statistics
Mean: 25.86
Median: 8.53
Variance: 1511.95
Standard Deviation: 38.88
Skewness: 1.547
Correlation Analysis
Context Window vs Latency: 0.474
Context Window vs Speed: -0.864
Research Significance

This project demonstrates that larger context windows contribute to higher inference latency and reduced token generation speed in OpenAI Large Language Models. The findings highlight the importance of optimizing context management for better deployment efficiency in real-world AI systems.

Author

Peter Cedric C. Delos Santos
Department of Electronics Engineering
Technological University of the Philippines – Manila