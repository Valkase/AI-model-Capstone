"""
Traffic Performance Graph Generator
Reads CSV data from Unity and creates visualization graphs
Shows clear comparison between Rule-Based and AI control
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import sys

def load_data(csv_file):
    """Load metrics data from CSV"""
    try:
        df = pd.read_csv(csv_file)
        print(f"✅ Loaded {len(df)} data points from {csv_file}")
        return df
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        sys.exit(1)

def create_comparison_graphs(df, output_dir="graphs"):
    """Create comprehensive comparison graphs"""
    
    # Create output directory
    Path(output_dir).mkdir(exist_ok=True)
    
    # Split data by mode
    rule_based = df[df['Mode'] == 'RuleBased']
    ai_model = df[df['Mode'] == 'AIModel']
    
    print(f"\n📊 Generating graphs...")
    print(f"   Rule-Based samples: {len(rule_based)}")
    print(f"   AI Model samples: {len(ai_model)}")
    
    # Graph 1: Queue Length Over Time
    create_queue_length_graph(rule_based, ai_model, output_dir)
    
    # Graph 2: Wait Time Comparison
    create_wait_time_graph(rule_based, ai_model, output_dir)
    
    # Graph 3: Congestion Events
    create_congestion_graph(rule_based, ai_model, output_dir)
    
    # Graph 4: Throughput Comparison
    create_throughput_graph(rule_based, ai_model, output_dir)
    
    # Graph 5: Statistical Summary
    create_summary_graph(rule_based, ai_model, output_dir)
    
    # Graph 6: All Lanes Comparison
    create_lanes_comparison(rule_based, ai_model, output_dir)
    
    print(f"\n✅ All graphs saved to '{output_dir}/' folder")

def create_queue_length_graph(rule_based, ai_model, output_dir):
    """Graph 1: Total Queue Length Over Time"""
    plt.figure(figsize=(14, 6))
    
    # Normalize time to start from 0 for each mode
    rb_time = rule_based['Timestamp'] - rule_based['Timestamp'].min()
    ai_time = ai_model['Timestamp'] - ai_model['Timestamp'].min()
    
    plt.plot(rb_time, rule_based['TotalQueue'], 
             color='red', linewidth=2, label='Rule-Based', alpha=0.7)
    plt.plot(ai_time, ai_model['TotalQueue'], 
             color='green', linewidth=2, label='AI Model', alpha=0.7)
    
    # Add average lines
    plt.axhline(y=rule_based['TotalQueue'].mean(), color='red', 
                linestyle='--', alpha=0.5, label=f'RB Avg: {rule_based["TotalQueue"].mean():.1f}')
    plt.axhline(y=ai_model['TotalQueue'].mean(), color='green', 
                linestyle='--', alpha=0.5, label=f'AI Avg: {ai_model["TotalQueue"].mean():.1f}')
    
    plt.xlabel('Time (seconds)', fontsize=12)
    plt.ylabel('Total Queue Length (vehicles)', fontsize=12)
    plt.title('Queue Length Over Time: Rule-Based vs AI Model', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.savefig(f'{output_dir}/01_queue_length_comparison.png', dpi=300, bbox_inches='tight')
    print("   ✓ Queue length graph")
    plt.close()

def create_wait_time_graph(rule_based, ai_model, output_dir):
    """Graph 2: Average Wait Time"""
    plt.figure(figsize=(10, 6))
    
    modes = ['Rule-Based', 'AI Model']
    wait_times = [
        rule_based['AvgWaitTime'].mean(),
        ai_model['AvgWaitTime'].mean()
    ]
    max_wait_times = [
        rule_based['AvgWaitTime'].max(),
        ai_model['AvgWaitTime'].max()
    ]
    
    x = np.arange(len(modes))
    width = 0.35
    
    bars1 = plt.bar(x - width/2, wait_times, width, label='Average', color=['red', 'green'], alpha=0.7)
    bars2 = plt.bar(x + width/2, max_wait_times, width, label='Maximum', color=['darkred', 'darkgreen'], alpha=0.7)
    
    plt.xlabel('Control Mode', fontsize=12)
    plt.ylabel('Wait Time (seconds)', fontsize=12)
    plt.title('Average Wait Time Comparison', fontsize=14, fontweight='bold')
    plt.xticks(x, modes)
    plt.legend()
    plt.grid(True, axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}s',
                    ha='center', va='bottom', fontsize=10)
    
    plt.savefig(f'{output_dir}/02_wait_time_comparison.png', dpi=300, bbox_inches='tight')
    print("   ✓ Wait time graph")
    plt.close()

def create_congestion_graph(rule_based, ai_model, output_dir):
    """Graph 3: Congestion Events"""
    plt.figure(figsize=(10, 6))
    
    rb_congestion = (rule_based['CongestionCount'] > 0).sum()
    ai_congestion = (ai_model['CongestionCount'] > 0).sum()
    
    rb_percentage = (rb_congestion / len(rule_based)) * 100
    ai_percentage = (ai_congestion / len(ai_model)) * 100
    
    modes = ['Rule-Based', 'AI Model']
    congestion_pct = [rb_percentage, ai_percentage]
    
    bars = plt.bar(modes, congestion_pct, color=['red', 'green'], alpha=0.7, edgecolor='black')
    
    plt.ylabel('Congestion Time (%)', fontsize=12)
    plt.title('Percentage of Time in Congestion State', fontsize=14, fontweight='bold')
    plt.ylim(0, max(congestion_pct) * 1.2)
    plt.grid(True, axis='y', alpha=0.3)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # Add reduction annotation
    reduction = rb_percentage - ai_percentage
    plt.text(0.5, max(congestion_pct) * 0.9, 
            f'Reduction: {reduction:.1f}%',
            ha='center', fontsize=12, 
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
    
    plt.savefig(f'{output_dir}/03_congestion_comparison.png', dpi=300, bbox_inches='tight')
    print("   ✓ Congestion graph")
    plt.close()

def create_throughput_graph(rule_based, ai_model, output_dir):
    """Graph 4: Vehicle Throughput"""
    plt.figure(figsize=(14, 6))
    
    rb_time = rule_based['Timestamp'] - rule_based['Timestamp'].min()
    ai_time = ai_model['Timestamp'] - ai_model['Timestamp'].min()
    
    # Smooth throughput with rolling average
    rb_throughput = rule_based['Throughput'].rolling(window=10, min_periods=1).mean()
    ai_throughput = ai_model['Throughput'].rolling(window=10, min_periods=1).mean()
    
    plt.plot(rb_time, rb_throughput, 
             color='red', linewidth=2, label='Rule-Based', alpha=0.7)
    plt.plot(ai_time, ai_throughput, 
             color='green', linewidth=2, label='AI Model', alpha=0.7)
    
    # Add average lines
    plt.axhline(y=rule_based['Throughput'].mean(), color='red', 
                linestyle='--', alpha=0.5, label=f'RB Avg: {rule_based["Throughput"].mean():.1f}')
    plt.axhline(y=ai_model['Throughput'].mean(), color='green', 
                linestyle='--', alpha=0.5, label=f'AI Avg: {ai_model["Throughput"].mean():.1f}')
    
    plt.xlabel('Time (seconds)', fontsize=12)
    plt.ylabel('Throughput (vehicles/minute)', fontsize=12)
    plt.title('Vehicle Throughput Over Time', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.savefig(f'{output_dir}/04_throughput_comparison.png', dpi=300, bbox_inches='tight')
    print("   ✓ Throughput graph")
    plt.close()

def create_summary_graph(rule_based, ai_model, output_dir):
    """Graph 5: Statistical Summary with Improvements"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Performance Metrics Summary: Rule-Based vs AI Model', 
                 fontsize=16, fontweight='bold')
    
    # Calculate improvements
    metrics = {
        'Avg Queue Length': (rule_based['TotalQueue'].mean(), ai_model['TotalQueue'].mean()),
        'Avg Wait Time': (rule_based['AvgWaitTime'].mean(), ai_model['AvgWaitTime'].mean()),
        'Max Queue Length': (rule_based['TotalQueue'].max(), ai_model['TotalQueue'].max()),
        'Avg Throughput': (rule_based['Throughput'].mean(), ai_model['Throughput'].mean())
    }
    
    positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
    
    for (metric_name, (rb_val, ai_val)), (row, col) in zip(metrics.items(), positions):
        ax = axes[row, col]
        
        bars = ax.bar(['Rule-Based', 'AI Model'], [rb_val, ai_val], 
                     color=['red', 'green'], alpha=0.7, edgecolor='black')
        
        ax.set_title(metric_name, fontsize=12, fontweight='bold')
        ax.grid(True, axis='y', alpha=0.3)
        
        # Add values on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}',
                   ha='center', va='bottom', fontsize=10)
        
        # Calculate improvement
        if metric_name == 'Avg Throughput':
            improvement = ((ai_val - rb_val) / rb_val) * 100
            color = 'green' if improvement > 0 else 'red'
            label = f'+{improvement:.1f}%' if improvement > 0 else f'{improvement:.1f}%'
        else:
            improvement = ((rb_val - ai_val) / rb_val) * 100
            color = 'green' if improvement > 0 else 'red'
            label = f'-{improvement:.1f}%' if improvement > 0 else f'+{abs(improvement):.1f}%'
        
        ax.text(0.5, 0.9, label, transform=ax.transAxes,
               ha='center', fontsize=12, fontweight='bold',
               bbox=dict(boxstyle='round', facecolor=color, alpha=0.3))
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/05_summary_statistics.png', dpi=300, bbox_inches='tight')
    print("   ✓ Summary statistics graph")
    plt.close()

def create_lanes_comparison(rule_based, ai_model, output_dir):
    """Graph 6: Individual Lane Performance"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Queue Length by Lane: Rule-Based vs AI Model', 
                 fontsize=14, fontweight='bold')
    
    lanes = [
        ('North', 'QueueNorth'),
        ('East', 'QueueEast'),
        ('West', 'QueueWest')
    ]
    
    for ax, (lane_name, column) in zip(axes, lanes):
        rb_avg = rule_based[column].mean()
        ai_avg = ai_model[column].mean()
        
        bars = ax.bar(['Rule-Based', 'AI Model'], [rb_avg, ai_avg],
                     color=['red', 'green'], alpha=0.7, edgecolor='black')
        
        ax.set_title(f'{lane_name} Lane', fontsize=12, fontweight='bold')
        ax.set_ylabel('Avg Queue Length', fontsize=10)
        ax.grid(True, axis='y', alpha=0.3)
        
        # Add values
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}',
                   ha='center', va='bottom', fontsize=10)
        
        # Show improvement
        improvement = ((rb_avg - ai_avg) / rb_avg) * 100
        ax.text(0.5, 0.85, f'{improvement:+.1f}%', transform=ax.transAxes,
               ha='center', fontsize=11, fontweight='bold',
               bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/06_lanes_comparison.png', dpi=300, bbox_inches='tight')
    print("   ✓ Lanes comparison graph")
    plt.close()

def print_statistics(df):
    """Print detailed statistics"""
    rule_based = df[df['Mode'] == 'RuleBased']
    ai_model = df[df['Mode'] == 'AIModel']
    
    print("\n" + "="*70)
    print("STATISTICAL ANALYSIS")
    print("="*70)
    
    print("\n🔴 RULE-BASED CONTROL:")
    print(f"   Avg Queue Length: {rule_based['TotalQueue'].mean():.2f} vehicles")
    print(f"   Max Queue Length: {rule_based['TotalQueue'].max():.0f} vehicles")
    print(f"   Avg Wait Time: {rule_based['AvgWaitTime'].mean():.2f} seconds")
    print(f"   Throughput: {rule_based['Throughput'].mean():.2f} vehicles/min")
    print(f"   Congestion Time: {((rule_based['CongestionCount'] > 0).sum() / len(rule_based)) * 100:.1f}%")
    
    print("\n🤖 AI MODEL CONTROL:")
    print(f"   Avg Queue Length: {ai_model['TotalQueue'].mean():.2f} vehicles")
    print(f"   Max Queue Length: {ai_model['TotalQueue'].max():.0f} vehicles")
    print(f"   Avg Wait Time: {ai_model['AvgWaitTime'].mean():.2f} seconds")
    print(f"   Throughput: {ai_model['Throughput'].mean():.2f} vehicles/min")
    print(f"   Congestion Time: {((ai_model['CongestionCount'] > 0).sum() / len(ai_model)) * 100:.1f}%")
    
    print("\n📈 IMPROVEMENTS:")
    queue_improvement = ((rule_based['TotalQueue'].mean() - ai_model['TotalQueue'].mean()) / 
                         rule_based['TotalQueue'].mean()) * 100
    wait_improvement = ((rule_based['AvgWaitTime'].mean() - ai_model['AvgWaitTime'].mean()) / 
                        rule_based['AvgWaitTime'].mean()) * 100
    throughput_improvement = ((ai_model['Throughput'].mean() - rule_based['Throughput'].mean()) / 
                              rule_based['Throughput'].mean()) * 100
    
    print(f"   ✅ Queue Length: {queue_improvement:.1f}% reduction")
    print(f"   ✅ Wait Time: {wait_improvement:.1f}% reduction")
    print(f"   ✅ Throughput: {throughput_improvement:.1f}% increase")
    print("\n" + "="*70)

if __name__ == "__main__":
    print("="*70)
    print("📊 TRAFFIC PERFORMANCE GRAPH GENERATOR")
    print("="*70)
    
    # Find latest CSV file
    import glob
    csv_files = glob.glob("TrafficMetrics_*.csv")
    
    if not csv_files:
        print("❌ No CSV files found!")
        print("   Export data from Unity first using PerformanceAnalytics")
        sys.exit(1)
    
    # Use most recent file
    latest_csv = max(csv_files, key=lambda x: x)
    print(f"\n📁 Using file: {latest_csv}")
    
    # Load and process
    df = load_data(latest_csv)
    print_statistics(df)
    create_comparison_graphs(df)
    
    print("\n✅ Done! Check the 'graphs' folder for all visualizations")
    print("   You can now include these graphs in your presentation!")