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


# Overall Accuracy Data - Combined hybrid search + model generation
overall_data = np.array([
    [0.69, 0.58, 0.65, 0.74],
    [0.98, 1.00, 1.00, 1.00],
    [0.58, 0.57, 0.73, 0.68],
    [0.56, 0.55, 0.62, 0.56],
    [0.62, 0.60, 0.62, 0.56],
    [0.58, 0.40, 0.71, 0.65],
    [0.59, 0.56, 0.63, 0.69],
    [0.65, 0.61, 0.72, 0.56],
    [0.54, 0.51, 0.54, 0.54]
])

# Create heatmap
fig, ax = plt.subplots(figsize=(12, 8))

im = ax.imshow(overall_data, cmap='RdYlGn', aspect='auto', vmin=0.4, vmax=1.0)

# Set labels
ax.set_xticks(np.arange(len(models)))
ax.set_yticks(np.arange(len(questions)))
ax.set_xticklabels(models)
ax.set_yticklabels(questions)

plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

# Add text annotations
for i in range(len(questions)):
    for j in range(len(models)):
        text = ax.text(j, i, f'{overall_data[i, j]:.2f}',
                      ha="center", va="center", 
                      color="black" if overall_data[i, j] > 0.7 else "darkred",
                      fontweight='bold', fontsize=11)

ax.set_title('END-TO-END PERFORMANCE: Hybrid Search + Model Generation', 
             fontsize=16, fontweight='bold', pad=20)
ax.set_xlabel('AI Models (Generation Component)', fontsize=12, fontweight='bold')
ax.set_ylabel('Question Number', fontsize=12, fontweight='bold')

# Add colorbar
cbar = ax.figure.colorbar(im, ax=ax)
cbar.ax.set_ylabel('Overall RAG Accuracy', rotation=-90, va="bottom")

# Add system architecture note
ax.text(4.2, 3, 'Retrieval: Hybrid Search\n(Vector + Keyword)', 
        ha='center', va='center',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
        fontweight='bold', fontsize=10)

plt.tight_layout()
plt.show()

# Create a comprehensive summary dashboard
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

# 1. Architecture Diagram (simplified)
ax1.axis('off')
architecture_text = """
RAG SYSTEM ARCHITECTURE

1. INPUT: User Question
   ↓
2. HYBRID RETRIEVAL:
   • Vector Search (semantic)
   • Keyword Search (lexical)
   ↓
3. CONTEXT: Retrieved Documents
   ↓
4. MODEL GENERATION:
   • Same context → All models
   ↓
5. OUTPUT: Generated Answers
"""

ax1.text(0.1, 0.9, architecture_text, transform=ax1.transAxes, fontsize=12,
         verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
ax1.set_title('System Architecture', fontsize=14, fontweight='bold')

# 2. Retrieval Performance Summary
avg_retrieval = np.mean(retrieval_scores)
ax2.bar(['Hybrid Search'], [avg_retrieval], color='#4ECDC4', alpha=0.8)
ax2.set_ylim(0.7, 1.0)
ax2.set_ylabel('Average Retrieval Accuracy')
ax2.text(0, avg_retrieval + 0.01, f'{avg_retrieval:.3f}', 
         ha='center', va='bottom', fontweight='bold')
ax2.set_title('Retrieval Performance', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3, axis='y')

# 3. Model Generation Ranking
avg_generation = generation_data.mean(axis=1)
model_names = ['Mistral', 'Llama3.2', 'GPT-4o', 'DeepSeek']
colors = ['#FF6B9D', '#4ECDC4', '#45B7D1', '#FFD166']

bars = ax3.bar(model_names, avg_generation, color=colors, alpha=0.8)
ax3.set_ylim(0.3, 0.6)
ax3.set_ylabel('Average Generation Accuracy')

for bar, score in zip(bars, avg_generation):
    ax3.text(bar.get_x() + bar.get_width()/2., score + 0.01,
            f'{score:.3f}', ha='center', va='bottom', fontweight='bold')

ax3.set_title('Model Generation Performance', fontsize=14, fontweight='bold')
ax3.grid(True, alpha=0.3, axis='y')

# 4. Final Rankings
ax4.axis('off')
ranking_text = """
FINAL RANKINGS (Based on Overall Performance)

1. GPT-4o - Most consistent, excels on complex questions
2. DeepSeek - Strong on factual questions, inconsistent on complex
3. Mistral - Reliable baseline performance  
4. Llama3.2 - Developing, shows potential

Key Finding: Hybrid retrieval provides strong foundation,
model choice determines final answer quality.
"""

ax4.text(0.1, 0.9, ranking_text, transform=ax4.transAxes, fontsize=12,
         verticalalignment='top', fontweight='bold',
         bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.tight_layout()
plt.show()