"""
Visualization script for model results
Creates plots comparing model performance
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def create_performance_comparison():
    """Create bar chart comparing model performance"""

    # Read results
    results_path = Path("predictions/model_comparison.csv")
    results = pd.read_csv(results_path)

    # Add baseline and target
    baseline_df = pd.DataFrame({
        'Model': ['Baseline (Linear Reg)', 'Kaggle Winner Target'],
        'RMSE': [1.03942, 0.76940]
    })

    all_results = pd.concat([results, baseline_df], ignore_index=True)
    all_results = all_results.sort_values('RMSE')

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))

    colors = ['#2ecc71', '#3498db', '#9b59b6', '#e74c3c', '#f39c12', '#95a5a6']
    bars = ax.barh(all_results['Model'], all_results['RMSE'], color=colors)

    # Highlight best model
    bars[0].set_color('#27ae60')
    bars[0].set_edgecolor('black')
    bars[0].set_linewidth(2)

    # Add value labels
    for i, (model, rmse) in enumerate(zip(all_results['Model'], all_results['RMSE'])):
        ax.text(rmse + 0.02, i, f'{rmse:.5f}', va='center', fontweight='bold')

    # Add vertical line for Kaggle winner
    ax.axvline(x=0.76940, color='red', linestyle='--', linewidth=2, label='Kaggle Winner')

    # Styling
    ax.set_xlabel('RMSE (Lower is Better)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Model', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Comparison\nKaggle Algorithmic Trading Challenge',
                 fontsize=14, fontweight='bold', pad=20)
    ax.legend(fontsize=10)
    ax.grid(axis='x', alpha=0.3)

    # Invert y-axis so best model is on top
    ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig('predictions/model_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: predictions/model_comparison.png")


def create_improvement_chart():
    """Create chart showing % improvement over baseline"""

    results_path = Path("predictions/model_comparison.csv")
    results = pd.read_csv(results_path)

    baseline_rmse = 1.03942
    kaggle_target = 0.76940

    # Calculate improvements
    results['Improvement (%)'] = ((baseline_rmse - results['RMSE']) / baseline_rmse) * 100

    # Add Kaggle winner
    kaggle_improvement = ((baseline_rmse - kaggle_target) / baseline_rmse) * 100
    kaggle_df = pd.DataFrame({
        'Model': ['Kaggle Winner Target'],
        'RMSE': [kaggle_target],
        'Improvement (%)': [kaggle_improvement]
    })

    all_results = pd.concat([results, kaggle_df], ignore_index=True)
    all_results = all_results.sort_values('Improvement (%)', ascending=False)

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))

    colors = ['#27ae60', '#2ecc71', '#3498db', '#9b59b6', '#e74c3c']
    bars = ax.barh(all_results['Model'], all_results['Improvement (%)'], color=colors)

    # Highlight best model
    bars[0].set_edgecolor('black')
    bars[0].set_linewidth(2)

    # Add value labels
    for i, (model, improvement) in enumerate(zip(all_results['Model'], all_results['Improvement (%)'])):
        ax.text(improvement + 1, i, f'{improvement:.2f}%', va='center', fontweight='bold')

    # Styling
    ax.set_xlabel('Improvement over Baseline (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Model', fontsize=12, fontweight='bold')
    ax.set_title('Model Improvement over Baseline Linear Regression\nKaggle Algorithmic Trading Challenge',
                 fontsize=14, fontweight='bold', pad=20)
    ax.grid(axis='x', alpha=0.3)

    # Invert y-axis
    ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig('predictions/improvement_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: predictions/improvement_comparison.png")


def create_summary_table():
    """Create a summary table image"""

    results_path = Path("predictions/model_comparison.csv")
    results = pd.read_csv(results_path)

    baseline_rmse = 1.03942
    kaggle_target = 0.76940

    # Calculate statistics
    results['Improvement (%)'] = ((baseline_rmse - results['RMSE']) / baseline_rmse) * 100
    results['vs Kaggle (%)'] = ((kaggle_target - results['RMSE']) / kaggle_target) * 100

    # Round for display
    display_df = results.copy()
    display_df['RMSE'] = display_df['RMSE'].round(5)
    display_df['Improvement (%)'] = display_df['Improvement (%)'].round(2)
    display_df['vs Kaggle (%)'] = display_df['vs Kaggle (%)'].round(2)

    # Create figure
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis('tight')
    ax.axis('off')

    # Create table
    table = ax.table(
        cellText=display_df.values,
        colLabels=display_df.columns,
        cellLoc='center',
        loc='center',
        bbox=[0, 0, 1, 1]
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)

    # Style header
    for i in range(len(display_df.columns)):
        cell = table[(0, i)]
        cell.set_facecolor('#3498db')
        cell.set_text_props(weight='bold', color='white')

    # Style best row
    for i in range(len(display_df.columns)):
        cell = table[(1, i)]
        cell.set_facecolor('#2ecc71')
        cell.set_text_props(weight='bold')

    # Add title
    plt.title('Advanced Models - Performance Summary', fontsize=16, fontweight='bold', pad=20)

    plt.savefig('predictions/summary_table.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: predictions/summary_table.png")


def main():
    """Generate all visualizations"""

    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60 + "\n")

    try:
        create_performance_comparison()
        create_improvement_chart()
        create_summary_table()

        print("\n" + "="*60)
        print("VISUALIZATION COMPLETE")
        print("="*60)
        print("\nGenerated files:")
        print("  - predictions/model_comparison.png")
        print("  - predictions/improvement_comparison.png")
        print("  - predictions/summary_table.png")
        print()

    except Exception as e:
        print(f"Error generating visualizations: {e}")


if __name__ == "__main__":
    main()
