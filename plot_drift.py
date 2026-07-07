import re
import matplotlib.pyplot as plt

LOG_FILE = "app.log"
PLOT_FILE = "drift_analysis.png"

def parse_log():
    batches = []
    drifts = []
    batch_accs = []
    rolling_accs = []
    
    pattern = re.compile(
        r"Batch\s+(\d+)\s*\|\s*Drift:\s*([\d.]+)\s*\|\s*Batch\s+Acc:\s*([\d.]+)\s*\|\s*Rolling\s+Acc:\s*([\d.]+)"
    )
    
    try:
        with open(LOG_FILE, "r") as f:
            for line in f:
                match = pattern.search(line)
                if match:
                    batches.append(int(match.group(1)))
                    drifts.append(float(match.group(2)))
                    batch_accs.append(float(match.group(3)))
                    rolling_accs.append(float(match.group(4)))
    except FileNotFoundError:
        print(f"Log file {LOG_FILE} not found. Please run monitor.py first.")
        return None
        
    return batches, drifts, batch_accs, rolling_accs

def generate_plot():
    data = parse_log()
    if not data or not data[0]:
        print("No valid logs found to plot.")
        return
        
    batches, drifts, batch_accs, rolling_accs = data
    
    # Extract the last sequence starting at Batch 0 to plot the latest simulation run
    start_idx = 0
    for i in range(len(batches) - 1, -1, -1):
        if batches[i] == 0:
            start_idx = i
            break
            
    batches = batches[start_idx:]
    drifts = drifts[start_idx:]
    batch_accs = batch_accs[start_idx:]
    rolling_accs = rolling_accs[start_idx:]
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # Plot accuracy metrics
    color = 'tab:blue'
    ax1.set_xlabel('Batch Number')
    ax1.set_ylabel('Accuracy', color=color)
    line1 = ax1.plot(batches, batch_accs, label='Batch Accuracy', color='lightblue', linestyle='--', marker='o')
    line2 = ax1.plot(batches, rolling_accs, label='Rolling Accuracy (Window=200)', color=color, linewidth=2, marker='s')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.set_ylim(0.0, 1.05)
    ax1.axhline(y=0.85, color='r', linestyle=':', label='Retrain Threshold (0.85)')
    
    # Second y-axis for drift factor
    ax2 = ax1.twinx()  
    color = 'tab:orange'
    ax2.set_ylabel('Drift Factor', color=color)  
    line3 = ax2.plot(batches, drifts, label='Drift Factor', color=color, linewidth=2, linestyle='-.', marker='x')
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.set_ylim(-0.05, 1.05)
    
    # Add legends
    lines = line1 + line2 + line3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='lower left')
    
    plt.title('Concept Drift Monitoring & Automated Model Retraining')
    fig.tight_layout()  
    
    print(f"Saving drift analysis plot to {PLOT_FILE}...")
    plt.savefig(PLOT_FILE, dpi=150)
    plt.close()

if __name__ == "__main__":
    generate_plot()
