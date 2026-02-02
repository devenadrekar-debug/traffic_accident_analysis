# ==============================
# 🚗 TRAFFIC ACCIDENT DATA ANALYTICS PROJECT
# Dataset: India State/UT Road Accidents (2016–2019)
# Theme: Modern (Blue + Purple + Gray)
# Tools: Pandas, NumPy, Matplotlib, Seaborn
# ==============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings

warnings.filterwarnings('ignore')

# ==============================
# 🎨 MODERN THEME COLORS (Blue + Purple + Gray)
# ==============================
BLUE = "#3498db"
PURPLE = "#9b59b6"
GRAY = "#34495e"
LIGHT_GRAY = "#ecf0f1"
DARK_GRAY = "#2c3e50"

# Seaborn style
sns.set_style("whitegrid")

# Matplotlib global settings
plt.rcParams["figure.figsize"] = (14, 7)
plt.rcParams["font.size"] = 10

print("=" * 70)
print("🚗 TRAFFIC ACCIDENT ANALYSIS - INDIA (2016-2019)")
print("=" * 70)

# ==============================
# 1) LOAD DATASET
# ==============================
file_path = r"C:\Users\USER\OneDrive\Desktop\traffic_Accident_Analysis\RA2019_A2.csv"

try:
    df = pd.read_csv(file_path)
    print("\n✅ Dataset Loaded Successfully!")
    print(f"📊 Dataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")
except FileNotFoundError:
    print(f"\n❌ Error: File not found!")
    print(f"Expected location: {file_path}")
    print("\n💡 Solutions:")
    print("1. Make sure RA2019_A2.csv is in the same folder as this script")
    print("2. Or update the file_path with the correct file location")
    exit()

# ==============================
# 2) DATA OVERVIEW
# ==============================
print("\n" + "=" * 70)
print("📋 DATASET OVERVIEW")
print("=" * 70)

print("\n🔍 First 5 rows:")
print(df.head())

print("\n📌 Column Names:")
for i, col in enumerate(df.columns, 1):
    print(f"  {i}. {col}")

print("\n📊 Basic Statistics:")
print(df.describe())

print("\n🔎 Missing Values:")
missing = df.isnull().sum()
if missing.sum() > 0:
    print(missing[missing > 0])
else:
    print("  ✅ No missing values found!")

# ==============================
# 3) DATA CLEANING
# ==============================
print("\n" + "=" * 70)
print("🧹 DATA CLEANING")
print("=" * 70)

df_clean = df.rename(columns={
    "States/UTs": "State",
    "State/UT-Wise Total Number of Road Accidents during 2016": "Accidents_2016",
    "State/UT-Wise Total Number of Road Accidents during 2017": "Accidents_2017",
    "State/UT-Wise Total Number of Road Accidents during 2018": "Accidents_2018",
    "State/UT-Wise Total Number of Road Accidents during 2019 - Numbers": "Accidents_2019",
    "State/UT-Wise Total Number of Road Accidents during 2019 - Rank": "Rank_2019",
    "Total Number of Accidents Per Lakh Population - 2016": "Per_Lakh_Pop_2016",
    "Total Number of Accidents Per Lakh Population - 2017": "Per_Lakh_Pop_2017",
    "Total Number of Accidents Per Lakh Population - 2018": "Per_Lakh_Pop_2018",
    "Total Number of Accidents Per Lakh Population - 2019": "Per_Lakh_Pop_2019",
})

# Convert numeric accident columns
numeric_cols = ['Accidents_2016', 'Accidents_2017', 'Accidents_2018', 'Accidents_2019']
for col in numeric_cols:
    df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')

# ==============================
# 4) FEATURE ENGINEERING
# ==============================
print("⚙️ Creating new features...")

df_clean['Total_Accidents'] = (
    df_clean['Accidents_2016'] +
    df_clean['Accidents_2017'] +
    df_clean['Accidents_2018'] +
    df_clean['Accidents_2019']
)

df_clean['Avg_Accidents_Per_Year'] = df_clean['Total_Accidents'] / 4

df_clean['Growth_Rate_%'] = (
    (df_clean['Accidents_2019'] - df_clean['Accidents_2016']) /
    df_clean['Accidents_2016'] * 100
)

df_clean['Change_2016_2017'] = df_clean['Accidents_2017'] - df_clean['Accidents_2016']
df_clean['Change_2017_2018'] = df_clean['Accidents_2018'] - df_clean['Accidents_2017']
df_clean['Change_2018_2019'] = df_clean['Accidents_2019'] - df_clean['Accidents_2018']

print("✅ Feature engineering completed!")

# ==============================
# 5) VISUALIZATIONS
# ==============================
print("\n" + "=" * 70)
print("📊 GENERATING VISUALIZATIONS")
print("=" * 70)

# Create output directory
if not os.path.exists('analysis_outputs'):
    os.makedirs('analysis_outputs')
    print("✅ Created folder: analysis_outputs/")

# -----------------------------------
# VISUALIZATION 1: Top 10 States by Total Accidents
# -----------------------------------
print("\n📈 1. Top 10 States with Highest Accidents...")

top10_states = df_clean.nlargest(10, 'Total_Accidents')

fig, ax = plt.subplots(figsize=(14, 7))
ax.barh(top10_states['State'], top10_states['Total_Accidents'], color=BLUE)

ax.set_xlabel('Total Accidents (2016-2019)', fontsize=12, fontweight='bold', color=GRAY)
ax.set_ylabel('State/UT', fontsize=12, fontweight='bold', color=GRAY)
ax.set_title('🚨 Top 10 States/UTs with Highest Road Accidents (2016-2019)',
             fontsize=14, fontweight='bold', pad=20, color=DARK_GRAY)

ax.invert_yaxis()

for i, value in enumerate(top10_states['Total_Accidents']):
    ax.text(value + 1000, i, f'{value:,.0f}', va='center', fontweight='bold', color=GRAY)

plt.tight_layout()
plt.savefig('analysis_outputs/1_top10_states_total.png', dpi=300, bbox_inches='tight')
plt.show()

# -----------------------------------
# VISUALIZATION 2: Year-wise Total Accidents in India
# -----------------------------------
print("\n📈 2. Year-wise trend of total accidents...")

yearly_totals = {
    '2016': df_clean['Accidents_2016'].sum(),
    '2017': df_clean['Accidents_2017'].sum(),
    '2018': df_clean['Accidents_2018'].sum(),
    '2019': df_clean['Accidents_2019'].sum()
}

years = list(yearly_totals.keys())
values = list(yearly_totals.values())

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(years, values, marker='o', linewidth=3, markersize=10, color=PURPLE)
ax.fill_between(range(len(years)), values, alpha=0.25, color=PURPLE)

ax.set_xlabel('Year', fontsize=12, fontweight='bold', color=GRAY)
ax.set_ylabel('Total Accidents', fontsize=12, fontweight='bold', color=GRAY)
ax.set_title('📉 Total Road Accidents in India (2016-2019)',
             fontsize=14, fontweight='bold', pad=20, color=DARK_GRAY)

ax.grid(True, alpha=0.3)

for x, y in zip(years, values):
    ax.text(x, y + 2000, f'{y:,.0f}', ha='center', fontweight='bold', color=GRAY)

plt.tight_layout()
plt.savefig('analysis_outputs/2_yearly_trend_india.png', dpi=300, bbox_inches='tight')
plt.show()

# -----------------------------------
# VISUALIZATION 3: Top 5 States - Year-wise Trend
# -----------------------------------
print("\n📈 3. Accident trends for top 5 states...")

top5_states = top10_states.head(5)['State'].tolist()
df_top5 = df_clean[df_clean['State'].isin(top5_states)]

trend_data = df_top5[['State', 'Accidents_2016', 'Accidents_2017', 'Accidents_2018', 'Accidents_2019']]
trend_melted = trend_data.melt(id_vars='State', var_name='Year', value_name='Accidents')
trend_melted['Year'] = trend_melted['Year'].str.replace('Accidents_', '')

fig, ax = plt.subplots(figsize=(14, 7))

# Use alternating Blue/Purple shades for clean modern look
state_colors = [BLUE, PURPLE, GRAY, "#5dade2", "#af7ac5"]

for state, c in zip(top5_states, state_colors):
    state_data = trend_melted[trend_melted['State'] == state]
    ax.plot(state_data['Year'], state_data['Accidents'],
            marker='o', linewidth=2.5, markersize=8, label=state, color=c)

ax.set_xlabel('Year', fontsize=12, fontweight='bold', color=GRAY)
ax.set_ylabel('Number of Accidents', fontsize=12, fontweight='bold', color=GRAY)
ax.set_title('📊 Accident Trends - Top 5 States (2016-2019)',
             fontsize=14, fontweight='bold', pad=20, color=DARK_GRAY)

ax.legend(title='State', fontsize=10, title_fontsize=11, loc='best')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('analysis_outputs/3_top5_states_trend.png', dpi=300, bbox_inches='tight')
plt.show()

# -----------------------------------
# VISUALIZATION 4: States by Growth Rate
# -----------------------------------
print("\n📈 4. States with highest growth rates...")

df_sorted_growth = df_clean.sort_values('Growth_Rate_%', ascending=False).head(10)

fig, ax = plt.subplots(figsize=(14, 7))

# Modern colors:
# Purple for positive growth, Gray for negative growth
colors = [PURPLE if x >= 0 else GRAY for x in df_sorted_growth['Growth_Rate_%']]

ax.barh(df_sorted_growth['State'], df_sorted_growth['Growth_Rate_%'], color=colors)

ax.set_xlabel('Growth Rate % (2016→2019)', fontsize=12, fontweight='bold', color=GRAY)
ax.set_ylabel('State/UT', fontsize=12, fontweight='bold', color=GRAY)
ax.set_title('📈 Top 10 States by Accident Growth Rate (2016→2019)',
             fontsize=14, fontweight='bold', pad=20, color=DARK_GRAY)

ax.axvline(x=0, color=DARK_GRAY, linestyle='--', linewidth=1.5)
ax.invert_yaxis()

for i, value in enumerate(df_sorted_growth['Growth_Rate_%']):
    offset = 1 if value > 0 else -1
    ax.text(value + offset, i, f'{value:.1f}%',
            va='center', ha='left' if value > 0 else 'right',
            fontweight='bold', color=GRAY)

plt.tight_layout()
plt.savefig('analysis_outputs/4_growth_rate_states.png', dpi=300, bbox_inches='tight')
plt.show()

# -----------------------------------
# VISUALIZATION 5: Heatmap of Accidents by State & Year
# -----------------------------------
print("\n📈 5. Heatmap of accidents by state and year...")

heatmap_data = df_clean.set_index('State')[['Accidents_2016', 'Accidents_2017', 'Accidents_2018', 'Accidents_2019']]
heatmap_data.columns = ['2016', '2017', '2018', '2019']

fig, ax = plt.subplots(figsize=(10, 16))

# Use "Purples" for modern heatmap theme
sns.heatmap(
    heatmap_data,
    cmap="Purples",
    linewidths=0.5,
    annot=False,
    fmt='g',
    cbar_kws={'label': 'Number of Accidents'},
    ax=ax
)

ax.set_title('🔥 Road Accidents Heatmap by State/UT (2016-2019)',
             fontsize=14, fontweight='bold', pad=20, color=DARK_GRAY)
ax.set_xlabel('Year', fontsize=12, fontweight='bold', color=GRAY)
ax.set_ylabel('State/UT', fontsize=12, fontweight='bold', color=GRAY)

plt.tight_layout()
plt.savefig('analysis_outputs/5_heatmap_states_years.png', dpi=300, bbox_inches='tight')
plt.show()

# ----- VISUALIZATION 6: Distribution of Accidents in 2019 -----
print("\n📈 6. Distribution of accidents across states (2019)...")

fig, ax = plt.subplots(figsize=(18, 8))  # Bigger figure for more space

df_sorted_2019 = df_clean.sort_values('Accidents_2019', ascending=False)

# Modern theme gradient (Blues)
colors_gradient = plt.cm.Blues(np.linspace(0.35, 0.95, len(df_sorted_2019)))

# Plot bars
ax.bar(df_sorted_2019['State'], df_sorted_2019['Accidents_2019'], color=colors_gradient)

ax.set_xlabel('States/UTs (Sorted by Accidents)', fontsize=12, fontweight='bold', color=GRAY)
ax.set_ylabel('Number of Accidents (2019)', fontsize=12, fontweight='bold', color=GRAY)
ax.set_title('🚦 Distribution of Road Accidents Across All States (2019)',
             fontsize=14, fontweight='bold', pad=20, color=DARK_GRAY)

# Show all state names clearly
ax.set_xticks(range(len(df_sorted_2019)))
ax.set_xticklabels(df_sorted_2019['State'], rotation=90, fontsize=8)

ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('analysis_outputs/6_distribution_2019.png', dpi=300, bbox_inches='tight')
plt.show()

print("   ✅ Saved: analysis_outputs/6_distribution_2019.png")

# -----------------------------------
# VISUALIZATION 7: Comparison - Highest vs Lowest
# -----------------------------------
print("\n📈 7. Comparison of highest vs lowest accident states...")

top5 = df_clean.nlargest(5, 'Total_Accidents')
bottom5 = df_clean.nsmallest(5, 'Total_Accidents')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Top 5 (Blue)
ax1.barh(top5['State'], top5['Total_Accidents'], color=BLUE)
ax1.set_xlabel('Total Accidents', fontsize=11, fontweight='bold', color=GRAY)
ax1.set_title('🔵 Top 5 States (Highest)', fontsize=12, fontweight='bold', color=DARK_GRAY)
ax1.invert_yaxis()

for i, value in enumerate(top5['Total_Accidents']):
    ax1.text(value + 1000, i, f'{value:,.0f}', va='center', fontweight='bold', color=GRAY)

# Bottom 5 (Gray)
ax2.barh(bottom5['State'], bottom5['Total_Accidents'], color=GRAY)
ax2.set_xlabel('Total Accidents', fontsize=11, fontweight='bold', color=GRAY)
ax2.set_title('⚪ Bottom 5 States (Lowest)', fontsize=12, fontweight='bold', color=DARK_GRAY)
ax2.invert_yaxis()

for i, value in enumerate(bottom5['Total_Accidents']):
    ax2.text(value + 50, i, f'{value:,.0f}', va='center', fontweight='bold', fontsize=9, color=GRAY)

fig.suptitle('⚖️ Comparison: Highest vs Lowest Accident States (2016-2019)',
             fontsize=14, fontweight='bold', y=1.02, color=DARK_GRAY)

plt.tight_layout()
plt.savefig('analysis_outputs/7_comparison_top_bottom.png', dpi=300, bbox_inches='tight')
plt.show()

# ----- VISUALIZATION 8: Pie Chart - Top 10 States Contribution (2019) -----
print("\n🥧 8. Pie Chart: Top 10 States contribution in 2019...")

# Sort states by accidents in 2019
df_sorted_2019 = df_clean.sort_values('Accidents_2019', ascending=False)

# Take top 10 states
top10_2019 = df_sorted_2019.head(10)

# Sum of remaining states = Others
others_total = df_sorted_2019['Accidents_2019'].iloc[10:].sum()

# ✅ Add index numbers to state labels
indexed_labels = [f"{i+1}. {state}" for i, state in enumerate(top10_2019['State'])]
labels = indexed_labels + ["11. Others"]

values = top10_2019['Accidents_2019'].tolist() + [others_total]

# Modern theme colors (Blue + Purple + Gray)
pie_colors = [
    BLUE, PURPLE, GRAY, "#5dade2", "#af7ac5",
    "#85929e", "#2980b9", "#8e44ad", "#566573", "#7fb3d5",
    LIGHT_GRAY  # Others
]

fig, ax = plt.subplots(figsize=(10, 10))

ax.pie(
    values,
    labels=labels,
    autopct='%1.1f%%',
    startangle=140,
    colors=pie_colors,
    textprops={'fontsize': 9}
)

ax.set_title("🥧 Top 10 States Contribution to Road Accidents (2019)",
             fontsize=14, fontweight='bold', color=DARK_GRAY)

plt.tight_layout()
plt.savefig('analysis_outputs/8_pie_top10_2019.png', dpi=300, bbox_inches='tight')
plt.show()

print("   ✅ Saved: analysis_outputs/8_pie_top10_2019.png")



# ==============================
# 6) STATISTICAL SUMMARY
# ==============================
print("\n" + "=" * 70)
print("📊 STATISTICAL SUMMARY")
print("=" * 70)

print(f"\n🚗 Total Accidents in India:")
print(f"   2016: {df_clean['Accidents_2016'].sum():>12,}")
print(f"   2017: {df_clean['Accidents_2017'].sum():>12,}")
print(f"   2018: {df_clean['Accidents_2018'].sum():>12,}")
print(f"   2019: {df_clean['Accidents_2019'].sum():>12,}")

overall_total = df_clean['Total_Accidents'].sum()
print(f"\n   📌 TOTAL (2016-2019): {overall_total:>12,}")

overall_growth = (
    (df_clean['Accidents_2019'].sum() - df_clean['Accidents_2016'].sum()) /
    df_clean['Accidents_2016'].sum() * 100
)
print(f"   📈 Overall Growth: {overall_growth:>12.2f}%")

print(f"\n🏆 Top 5 States by Total Accidents (2016-2019):")
top5_display = df_clean.nlargest(5, 'Total_Accidents')[['State', 'Total_Accidents', 'Growth_Rate_%']]
for _, row in top5_display.iterrows():
    print(f"   {row['State']:.<30} {row['Total_Accidents']:>10,.0f}  ({row['Growth_Rate_%']:>6.1f}%)")

print(f"\n📉 States with Highest Decline (2016→2019):")
decline = df_clean.nsmallest(3, 'Growth_Rate_%')[['State', 'Growth_Rate_%']]
for _, row in decline.iterrows():
    print(f"   {row['State']:.<30} {row['Growth_Rate_%']:>6.1f}%")

print(f"\n📈 States with Highest Increase (2016→2019):")
increase = df_clean.nlargest(3, 'Growth_Rate_%')[['State', 'Growth_Rate_%']]
for _, row in increase.iterrows():
    print(f"   {row['State']:.<30} {row['Growth_Rate_%']:>6.1f}%")

# ==============================
# 7) SAVE OUTPUTS
# ==============================
print("\n" + "=" * 70)
print("💾 SAVING OUTPUTS")
print("=" * 70)

# Save cleaned dataset
output_csv = 'analysis_outputs/cleaned_traffic_data.csv'
df_clean.to_csv(output_csv, index=False)
print(f"✅ Cleaned dataset saved: {output_csv}")

# Save report file
report_file = 'analysis_outputs/ANALYSIS_REPORT.txt'
with open(report_file, 'w', encoding='utf-8') as f:
    f.write("=" * 70 + "\n")
    f.write("🚗 TRAFFIC ACCIDENT ANALYSIS REPORT\n")
    f.write("   India Road Accidents (2016-2019)\n")
    f.write("=" * 70 + "\n\n")

    f.write("📊 OVERALL STATISTICS\n")
    f.write("-" * 70 + "\n")
    f.write(f"Total Accidents (2016): {df_clean['Accidents_2016'].sum():,}\n")
    f.write(f"Total Accidents (2017): {df_clean['Accidents_2017'].sum():,}\n")
    f.write(f"Total Accidents (2018): {df_clean['Accidents_2018'].sum():,}\n")
    f.write(f"Total Accidents (2019): {df_clean['Accidents_2019'].sum():,}\n")
    f.write(f"\nGrand Total (2016-2019): {overall_total:,}\n")
    f.write(f"Overall Growth Rate: {overall_growth:.2f}%\n\n")

    f.write("🏆 TOP 10 STATES BY TOTAL ACCIDENTS\n")
    f.write("-" * 70 + "\n")
    top10_report = df_clean.nlargest(10, 'Total_Accidents')[['State', 'Total_Accidents', 'Growth_Rate_%']]
    f.write(top10_report.to_string(index=False))
    f.write("\n\n")

    f.write("📈 TOP 10 STATES BY GROWTH RATE\n")
    f.write("-" * 70 + "\n")
    growth_report = df_clean.nlargest(10, 'Growth_Rate_%')[['State', 'Growth_Rate_%']]
    f.write(growth_report.to_string(index=False))
    f.write("\n\n")

    f.write("📉 STATES WITH DECLINE\n")
    f.write("-" * 70 + "\n")
    decline_report = df_clean[df_clean['Growth_Rate_%'] < 0].sort_values('Growth_Rate_%')[['State', 'Growth_Rate_%']]
    f.write(decline_report.to_string(index=False))
    f.write("\n\n")

    f.write("📁 GENERATED FILES\n")
    f.write("-" * 70 + "\n")
    f.write("1. 1_top10_states_total.png\n")
    f.write("2. 2_yearly_trend_india.png\n")
    f.write("3. 3_top5_states_trend.png\n")
    f.write("4. 4_growth_rate_states.png\n")
    f.write("5. 5_heatmap_states_years.png\n")
    f.write("6. 6_distribution_2019.png\n")
    f.write("7. 7_comparison_top_bottom.png\n")
    f.write("8. cleaned_traffic_data.csv\n")

print(f"✅ Analysis report saved: {report_file}")

# ==============================
# 8) FINAL SUMMARY
# ==============================
print("\n" + "=" * 70)
print("🎉 ANALYSIS COMPLETE!")
print("=" * 70)

print(f"\n📂 All outputs saved to: {os.path.abspath('analysis_outputs')}")
print("\n📊 Generated Files:")
print("   • 7 visualization PNG files")
print("   • 1 cleaned CSV dataset")
print("   • 1 detailed analysis report (TXT)")
print("\n✅ You can now open the 'analysis_outputs' folder to view all results!")
print("=" * 70)
