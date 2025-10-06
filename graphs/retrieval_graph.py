import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Set stylish theme
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Data - These scores represent HYBRID SEARCH performance
questions = ['Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q6', 'Q7', 'Q8', 'Q9']
retrieval_scores = [0.94, 1.00, 0.76, 0.77, 0.86, 0.70, 0.76, 0.90, 0.77]

# Create the plot
fig, ax = plt.subplots(figsize=(14, 8))

# Color code by performance level
colors = []
for score in retrieval_scores:
    if score >= 0.9:
        colors.append('#00D26A')  # Green for excellent
    elif score >= 0.8:
        colors.append('#FFD166')  # Yellow for good
    elif score >= 0.7:
        colors.append('#FF9A3C')  # Orange for average
    else:
        colors.append('#FF6B6B')  # Red for poor

bars = ax.bar(questions, retrieval_scores, color=colors, alpha=0.9,
              edgecolor='black', linewidth=1.5)

# Customize the chart
ax.set_title('HYBRID SEARCH RETRIEVAL: Vector + Keyword', 
             fontsize=16, fontweight='bold', pad=20)
ax.set_xlabel('Question Number', fontsize=12, fontweight='bold')
ax.set_ylabel('Retrieval Accuracy Score', fontsize=12, fontweight='bold')
ax.set_ylim(0.6, 1.05)

# Add value labels on bars
for bar, score in zip(bars, retrieval_scores):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
            f'{score:.2f}', ha='center', va='bottom', 
            fontweight='bold', fontsize=11)

# Add grid
ax.grid(True, alpha=0.3, axis='y')

# Add architecture explanation
ax.text(0.02, 0.98, 'Architecture: Vector Search + Keyword Search', 
        transform=ax.transAxes, fontsize=12, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

# Add performance insights
ax.text(0.02, 0.15, 'Q2: Perfect retrieval (simple factual query)\nQ6: Most challenging (complex algorithmic concept)', 
        transform=ax.transAxes, fontsize=11, verticalalignment='bottom',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.tight_layout()
plt.show()