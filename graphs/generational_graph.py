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

# Generation Accuracy Data - This is where models actually differ
generation_data = np.array([
    [0.49, 0.42, 0.45, 0.61],  # Q1
    [0.96, 1.00, 1.00, 1.00],  # Q2
    [0.45, 0.45, 0.71, 0.59],  # Q3
    [0.40, 0.39, 0.50, 0.36],  # Q4
    [0.47, 0.46, 0.47, 0.34],  # Q5
    [0.50, 0.23, 0.65, 0.56],  # Q6
    [0.48, 0.45, 0.50, 0.59],  # Q7
    [0.48, 0.43, 0.57, 0.32],  # Q8
    [0.38, 0.34, 0.36, 0.32]   # Q9
]).T

models = ['Mistral', 'Llama3.2', 'GPT-4o', 'DeepSeek']

# Create line plot with markers
fig, ax = plt.subplots(figsize=(14, 8))

# Define markers and line styles
markers = ['o', 's', '^', 'D']
line_styles = ['-', '--', '-.', ':']
colors = ['#FF6B9D', '#4ECDC4', '#45B7D1', '#FFD166']

for i in range(4):
    ax.plot(questions, generation_data[i], 
            marker=markers[i], 
            linestyle=line_styles[i],
            color=colors[i], 
            linewidth=3,
            markersize=8,
            label=models[i],
            markerfacecolor='white',
            markeredgecolor=colors[i],
            markeredgewidth=2)

ax.set_title('GENERATION ACCURACY: Model Performance on Identical Retrieved Context', 
             fontsize=16, fontweight='bold', pad=20)
ax.set_xlabel('Question Number', fontsize=12, fontweight='bold')
ax.set_ylabel('Generation Accuracy Score', fontsize=12, fontweight='bold')
ax.set_ylim(0.2, 1.05)

# Add value annotations for key points
for i in range(4):
    for j, score in enumerate(generation_data[i]):
        if score > 0.6 or score < 0.4:  # Highlight notable performances
            ax.annotate(f'{score:.2f}', 
                       xy=(j, score), 
                       xytext=(0, 15 if score > 0.6 else -20),
                       textcoords='offset points',
                       ha='center', va='bottom' if score > 0.6 else 'top',
                       fontweight='bold',
                       fontsize=9,
                       color=colors[i],
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

ax.grid(True, alpha=0.3)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), 
          ncol=4, frameon=True, fancybox=True)

# Add key insight
ax.text(0.02, 0.98, 'Key Insight: All models receive SAME retrieved context\nGPT-4o shows superior answer synthesis capability', 
        transform=ax.transAxes, fontsize=12, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

# Highlight GPT-4o's dominance on complex questions
ax.axvspan(2.5, 6.5, alpha=0.1, color='red')
ax.text(4.5, 0.25, 'Complex Questions\n(GPT-4o Excels)', 
        ha='center', va='center', fontweight='bold', color='red')

plt.tight_layout()
plt.show()