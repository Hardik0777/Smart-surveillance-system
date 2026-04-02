import csv
import matplotlib.pyplot as plt
import os
import glob
from collections import Counter

def main():
    log_files = glob.glob("logs/*.csv")
    if not log_files:
        print("No log files found!")
        return

    latest_log = max(log_files, key=os.path.getctime)
    print(f"Reading: {latest_log}")

    timestamps = []
    people = []
    masks = []
    no_masks = []
    breaches = []
    intruders = []
    sd_violations = []
    crowd_levels = []
    loitering = []

    with open(latest_log, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            timestamps.append(row.get('Timestamp', ''))

            people.append(int(row.get('People_Count', row.get('People', 0))))
            masks.append(int(row.get('With_Mask', row.get('Mask', 0))))
            no_masks.append(int(row.get('No_Mask', row.get('NoMask', 0))))

            breach_val = row.get('Zone_Breach', row.get('Breach', 'False'))
            breaches.append(1 if str(breach_val).lower() == 'true' else 0)

            intruders.append(int(row.get('Intruder_Count', row.get('Intruders', 0))))
            sd_violations.append(int(row.get('Social_Distance_Violations', row.get('SD_Violations', 0))))
            crowd_levels.append(row.get('Crowd_Level', 'UNKNOWN'))

            loiter_val = row.get('Loitering', 'False')
            loitering.append(1 if str(loiter_val).lower() == 'true' else 0)

    if len(timestamps) == 0:
        print("No data in log file!")
        return

    print(f"Total data points: {len(timestamps)}")

    fig, axes = plt.subplots(6, 1, figsize=(14, 16))
    fig.suptitle('Smart Surveillance System - Final Analytics Report',
                 fontsize=18, fontweight='bold')

    x = range(len(timestamps))

    # 1. People count
    axes[0].plot(x, people, color='green', linewidth=1.5, label='People')
    axes[0].fill_between(x, people, alpha=0.3, color='green')
    axes[0].set_ylabel('People')
    axes[0].set_title('People Detected Over Time')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # 2. Mask compliance
    axes[1].plot(x, masks, color='green', linewidth=1.5, label='With Mask')
    axes[1].plot(x, no_masks, color='red', linewidth=1.5, label='No Mask')
    axes[1].fill_between(x, masks, alpha=0.2, color='green')
    axes[1].fill_between(x, no_masks, alpha=0.2, color='red')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Mask Compliance')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    # 3. Zone breach + intruders
    axes[2].bar(x, breaches, color='red', alpha=0.5, label='Zone Breach')
    axes[2].plot(x, intruders, color='darkred', linewidth=1.5, label='Intruders')
    axes[2].set_ylabel('Events')
    axes[2].set_title('Zone Breach and Intruder Count')
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    # 4. Social distancing
    axes[3].plot(x, sd_violations, color='orange', linewidth=1.5, label='SD Violations')
    axes[3].fill_between(x, sd_violations, alpha=0.3, color='orange')
    axes[3].set_ylabel('Violations')
    axes[3].set_title('Social Distance Violations')
    axes[3].grid(True, alpha=0.3)
    axes[3].legend()

    # 5. Loitering events
    axes[4].bar(x, loitering, color='purple', alpha=0.7, label='Loitering')
    axes[4].set_ylabel('Loitering')
    axes[4].set_title('Loitering Events')
    axes[4].set_yticks([0, 1])
    axes[4].set_yticklabels(['No', 'Yes'])
    axes[4].grid(True, alpha=0.3)
    axes[4].legend()

    # 6. Summary box
    axes[5].axis('off')

    total_time = len(timestamps)
    total_breaches = sum(breaches)
    total_intruders = sum(intruders)
    avg_people = sum(people) / len(people) if people else 0
    total_no_mask = sum(no_masks)
    total_sd = sum(sd_violations)
    total_loiter = sum(loitering)

    crowd_counter = Counter(crowd_levels)
    most_common_crowd = crowd_counter.most_common(1)[0][0] if crowd_counter else "UNKNOWN"

    summary = f"""
SMART SURVEILLANCE SUMMARY REPORT

Total Monitoring Time : {total_time} seconds
Average People Count  : {avg_people:.2f}
Total Zone Breaches   : {total_breaches}
Total Intruders       : {total_intruders}
Total No-Mask Events  : {total_no_mask}
Total SD Violations   : {total_sd}
Total Loitering Events: {total_loiter}
Most Common Crowd     : {most_common_crowd}

Start Time            : {timestamps[0] if timestamps else 'N/A'}
End Time              : {timestamps[-1] if timestamps else 'N/A'}
Log File              : {os.path.basename(latest_log)}
"""
    axes[5].text(
        0.05, 0.5, summary,
        fontsize=12,
        fontfamily='monospace',
        verticalalignment='center',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8)
    )

    plt.tight_layout()

    report_file = "final_analytics_report.png"
    plt.savefig(report_file, dpi=150, bbox_inches='tight')
    print(f"\nReport saved as: {report_file}")

    plt.show()

if __name__ == '__main__':
    main()