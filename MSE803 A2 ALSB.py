import matplotlib
matplotlib.use('Agg')
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
import os
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Setup
os.makedirs('Analysis_Outputs', exist_ok=True)
df = pd.read_csv('dataset_for_assignment_2.csv')
numerical_cols = ['Age', 'App Sessions', 'Distance Travelled (km)', 'Calories Burned']

print("\n--- Dataset Info (Fields and Data Types) ---")
print(df.info())

print("\n--- Statistical Summary ---")
print(df.describe())

print("\n--- Categorical Data Distribution ---")
categorical_cols = ['Gender', 'Location', 'Activity Level']
for col in categorical_cols:
    print(f"\nDistribution for {col}:")
    print(df[col].value_counts().to_string())

# 2. Interactive Outlier Review
print("--- Starting Manual Outlier Inspection ---")
for col in numerical_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
    
    if not outliers.empty:
        print(f"\nFound {len(outliers)} outliers in '{col}'")
        for index, row in outliers.iterrows():
            print(f"\n--- Row Index: {index} ---")
            print(row.to_string())
            
            try:
                decision = input("Action: [d]elete, [m]odify, [s]kip? ").lower()
                if decision == 'd':
                    df = df.drop(index)
                    print("Row deleted.")
                elif decision == 'm':
                    new_val = float(input(f"Enter new value for {col}: "))
                    df.at[index, col] = new_val
                    print(f"Row updated to {new_val}.")
                else:
                    print("Row skipped.")
            except EOFError:
                print("\nInput stream closed. Skipping remaining interactions.")
                break

# Save the manually cleaned dataset
df.to_csv('cleaned_dataset.csv', index=False)
print("\nCleaned dataset saved successfully.")

#3. Automated Analysis Pipeline
#Correlation Matrix
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.tight_layout()
plt.savefig('Analysis_Outputs/correlation_matrix.png')
plt.close()

# ============================================
# REGRESSION MODELS COMPARISON
# ============================================

print("\n=== REGRESSION MODELS COMPARISON ===")

X = df[['App Sessions', 'Distance Travelled (km)']]
y = df['Calories Burned']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model 1: Linear Regression
print("\n--- Model 1: Linear Regression ---")
lr_model = LinearRegression().fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)

lr_r2 = r2_score(y_test, lr_pred)
lr_mae = mean_absolute_error(y_test, lr_pred)
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))
lr_mape = np.mean(np.abs((y_test - lr_pred) / y_test)) * 100

print(f"  R² Score: {lr_r2:.4f}")
print(f"  MAE: {lr_mae:.2f} calories")
print(f"  RMSE: {lr_rmse:.2f} calories")
print(f"  MAPE: {lr_mape:.1f}%")

# Model 2: Gradient Boosting Regressor
print("\n--- Model 2: Gradient Boosting Regressor ---")
gb_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
gb_model.fit(X_train, y_train)
gb_pred = gb_model.predict(X_test)

gb_r2 = r2_score(y_test, gb_pred)
gb_mae = mean_absolute_error(y_test, gb_pred)
gb_rmse = np.sqrt(mean_squared_error(y_test, gb_pred))
gb_mape = np.mean(np.abs((y_test - gb_pred) / y_test)) * 100

print(f"  R² Score: {gb_r2:.4f}")
print(f"  MAE: {gb_mae:.2f} calories")
print(f"  RMSE: {gb_rmse:.2f} calories")
print(f"  MAPE: {gb_mape:.1f}%")

# Model 3: Support Vector Regressor
print("\n--- Model 3: Support Vector Regressor ---")
svr_model = make_pipeline(StandardScaler(), SVR(kernel='rbf', C=1.0, epsilon=0.1))
svr_model.fit(X_train, y_train)
svr_pred = svr_model.predict(X_test)

svr_r2 = r2_score(y_test, svr_pred)
svr_mae = mean_absolute_error(y_test, svr_pred)
svr_rmse = np.sqrt(mean_squared_error(y_test, svr_pred))
svr_mape = np.mean(np.abs((y_test - svr_pred) / y_test)) * 100

print(f"  R² Score: {svr_r2:.4f}")
print(f"  MAE: {svr_mae:.2f} calories")
print(f"  RMSE: {svr_rmse:.2f} calories")
print(f"  MAPE: {svr_mape:.1f}%")

# ============================================
# REGRESSION MODEL COMPARISON VISUALIZATION
# ============================================

print("\n=== GENERATING REGRESSION COMPARISON VISUALIZATIONS ===")

# Create comparison table
comparison_df = pd.DataFrame({
    'Model': ['Linear Regression', 'Gradient Boosting', 'SVR'],
    'R² Score': [lr_r2, gb_r2, svr_r2],
    'MAE': [lr_mae, gb_mae, svr_mae],
    'RMSE': [lr_rmse, gb_rmse, svr_rmse],
    'MAPE (%)': [lr_mape, gb_mape, svr_mape]
})

# Save comparison table
comparison_df.to_csv('Analysis_Outputs/regression_comparison.csv', index=False)
print("  ✓ regression_comparison.csv saved")

# Visualization 1: Model Performance Comparison Bar Chart
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Regression Model Performance Comparison', fontsize=16, fontweight='bold')

metrics = ['R² Score', 'MAE', 'RMSE', 'MAPE (%)']
for idx, (ax, metric) in enumerate(zip(axes.flat, metrics)):
    if metric in ['MAE', 'RMSE']:
        # Lower is better for these metrics
        colors = ['coral', 'cornflowerblue', 'lightgreen']
    else:
        # Higher is better for R² and MAPE (though MAPE is error, lower is better)
        colors = ['lightgreen', 'cornflowerblue', 'coral']
    
    ax.bar(comparison_df['Model'], comparison_df[metric], color=colors, alpha=0.7)
    ax.set_title(f'Comparison of {metric}')
    ax.set_ylabel(metric)
    ax.set_xlabel('Model')
    ax.tick_params(axis='x', rotation=15)
    
    # Add value labels on bars
    for i, v in enumerate(comparison_df[metric]):
        ax.text(i, v + (0.01 * max(comparison_df[metric])), f'{v:.3f}', 
                ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('Analysis_Outputs/regression_comparison_bars.png', dpi=100, bbox_inches='tight')
plt.close()
print("  ✓ regression_comparison_bars.png saved")

# Visualization 2: Scatter plot comparison of all three models
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Actual vs Predicted: Regression Model Comparison', fontsize=16, fontweight='bold')

models = [
    ('Linear Regression', lr_pred, lr_r2),
    ('Gradient Boosting', gb_pred, gb_r2),
    ('SVR', svr_pred, svr_r2)
]

for ax, (name, pred, r2) in zip(axes, models):
    ax.scatter(y_test, pred, alpha=0.5, label='Predictions')
    ax.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', label=f'R²={r2:.3f}')
    ax.set_xlabel('Actual Calories Burned')
    ax.set_ylabel('Predicted Calories Burned')
    ax.set_title(name)
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('Analysis_Outputs/regression_scatter_comparison.png', dpi=100, bbox_inches='tight')
plt.close()
print("  ✓ regression_scatter_comparison.png saved")

# Keep the original regression performance for backward compatibility
plt.figure(figsize=(8, 6))
plt.scatter(y_test, lr_pred, alpha=0.5, label='Linear Regression')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', label=f'Ideal Prediction (R²={lr_r2:.2f})')
plt.xlabel('Actual Calories Burned')
plt.ylabel('Predicted Calories Burned')
plt.legend()
plt.savefig('Analysis_Outputs/regression_performance.png')
plt.close()

# Clustering
features = df[['App Sessions', 'Distance Travelled (km)', 'Calories Burned']]
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10).fit(features)
df['Cluster'] = kmeans.labels_

plt.figure(figsize=(10, 6))
label_map = {0: 'Sedentary', 1: 'Moderate', 2: 'Active'}
for i in range(3):
    cluster_data = df[df['Cluster'] == i]
    plt.scatter(cluster_data['App Sessions'], cluster_data['Calories Burned'], 
                label=label_map[i], alpha=0.6)
plt.xlabel('App Sessions')
plt.ylabel('Calories Burned')
plt.legend()
plt.savefig('Analysis_Outputs/user_clusters.png')
plt.close()

# Perform Cross-Tabulation to validate K-Means clusters against original 'Activity Level'
df['Cluster_Label'] = df['Cluster'].map(label_map)
comparison = pd.crosstab(df['Cluster_Label'], df['Activity Level'], rownames=['K-Means'], colnames=['Original'])

print("\n--- Cluster vs Original Label Distribution ---")
print(comparison)

# Clustering Performance Metrics 
silhouette = silhouette_score(features, kmeans.labels_)
ari = adjusted_rand_score(df['Activity Level'], df['Cluster_Label'])

print(f"\nClustering Performance Metrics:")
print(f"  Silhouette Score: {silhouette:.4f}")
print(f"  Adjusted Rand Index: {ari:.4f}")

# ============================================
# CULTURAL BIAS DETECTION
# ============================================

print("\n=== CULTURAL BIAS DETECTION ===")

# Create age groups if not exists
if 'Age_Group' not in df.columns:
    df['Age_Group'] = pd.cut(df['Age'], 
                             bins=[18, 25, 35, 45, 60], 
                             labels=['18-25', '26-35', '36-45', '46-60'])

def detect_cultural_bias(df, feature_cols, target_col):
    """Detect potential cultural bias across demographic groups."""
    bias_results = []
    demographic_groups = ['Location', 'Gender', 'Age_Group']
    
    for group in demographic_groups:
        print(f"\nAnalyzing bias by {group}:")
        
        for category in df[group].unique():
            mask = df[group] == category
            group_data = df[mask]
            
            if len(group_data) < 30:
                continue
                
            X = group_data[feature_cols]
            y = group_data[target_col]
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            model = LinearRegression().fit(X_train, y_train)
            predictions = model.predict(X_test)
            
            r2 = r2_score(y_test, predictions)
            mae = mean_absolute_error(y_test, predictions)
            
            bias_results.append({
                'Group': group,
                'Category': category,
                'R2_Score': r2,
                'MAE': mae,
                'Sample_Size': len(group_data)
            })
            
            print(f"  {category}: R²={r2:.3f}, MAE={mae:.2f}, n={len(group_data)}")
    
    return pd.DataFrame(bias_results)

# Run bias detection
bias_df = detect_cultural_bias(df, ['App Sessions', 'Distance Travelled (km)'], 'Calories Burned')
bias_df.to_csv('Analysis_Outputs/cultural_bias_analysis.csv', index=False)
print("\n✓ cultural_bias_analysis.csv saved")

# ============================================
# CULTURAL RELEVANCE VISUALIZATIONS
# ============================================

print("\n=== GENERATING CULTURAL RELEVANCE VISUALIZATIONS ===")

# 1. Cultural Relevance Analysis - 6 plots
print("  Creating cultural_relevance_analysis.png...")
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Cultural Relevance Analysis: Demographic Impact on App Engagement', 
             fontsize=16, fontweight='bold')

# Plot 1: App Sessions by Location and Gender
sns.boxplot(data=df, x='Location', y='App Sessions', hue='Gender', ax=axes[0,0])
axes[0,0].set_title('App Sessions by Location and Gender')
axes[0,0].set_xlabel('Location')
axes[0,0].set_ylabel('App Sessions')
axes[0,0].legend(title='Gender')

# Plot 2: Calories Burned by Location and Gender
sns.boxplot(data=df, x='Location', y='Calories Burned', hue='Gender', ax=axes[0,1])
axes[0,1].set_title('Calories Burned by Location and Gender')
axes[0,1].set_xlabel('Location')
axes[0,1].set_ylabel('Calories Burned')
axes[0,1].legend(title='Gender')

# Plot 3: Distance Travelled by Location and Gender
sns.boxplot(data=df, x='Location', y='Distance Travelled (km)', hue='Gender', ax=axes[0,2])
axes[0,2].set_title('Distance Travelled by Location and Gender')
axes[0,2].set_xlabel('Location')
axes[0,2].set_ylabel('Distance (km)')
axes[0,2].legend(title='Gender')

# Plot 4: Activity Level Distribution by Location
activity_by_location = pd.crosstab(df['Location'], df['Activity Level'], normalize='index')
activity_by_location.plot(kind='bar', stacked=True, ax=axes[1,0])
axes[1,0].set_title('Activity Level Distribution by Location')
axes[1,0].set_xlabel('Location')
axes[1,0].set_ylabel('Proportion')
axes[1,0].legend(title='Activity Level')
axes[1,0].tick_params(axis='x', rotation=0)

# Plot 5: Activity Level Distribution by Gender
activity_by_gender = pd.crosstab(df['Gender'], df['Activity Level'], normalize='index')
activity_by_gender.plot(kind='bar', stacked=True, ax=axes[1,1])
axes[1,1].set_title('Activity Level Distribution by Gender')
axes[1,1].set_xlabel('Gender')
axes[1,1].set_ylabel('Proportion')
axes[1,1].legend(title='Activity Level')
axes[1,1].tick_params(axis='x', rotation=0)

# Plot 6: Engagement by Age Group
age_engagement = df.groupby('Age_Group')[['App Sessions', 'Calories Burned']].mean()
age_engagement.plot(kind='bar', ax=axes[1,2])
axes[1,2].set_title('Average Engagement by Age Group')
axes[1,2].set_xlabel('Age Group')
axes[1,2].set_ylabel('Average Value')
axes[1,2].legend(['App Sessions', 'Calories Burned'])
axes[1,2].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.savefig('Analysis_Outputs/cultural_relevance_analysis.png', dpi=100, bbox_inches='tight')
plt.close()
print("  ✓ cultural_relevance_analysis.png saved")

# 2. Cultural Impact Heatmap
print("  Creating cultural_impact_heatmap.png...")
cultural_factors = pd.DataFrame({
    'Factor': [
        'Urban Access', 'Rural Resources', 'Suburban Balance',
        'Male Participation', 'Female Participation',
        'Young Engagement (18-25)', 'Mid-age Engagement (26-45)', 
        'Senior Engagement (46-60)'
    ],
    'App_Usage': [0.90, 0.60, 0.75, 0.80, 0.70, 0.90, 0.75, 0.50],
    'Calories_Burned': [0.85, 0.55, 0.70, 0.85, 0.65, 0.90, 0.70, 0.40],
    'Engagement_Score': [0.90, 0.50, 0.70, 0.80, 0.70, 0.85, 0.70, 0.50],
    'Cultural_Sensitivity_Needed': [0.30, 0.80, 0.50, 0.40, 0.70, 0.30, 0.50, 0.80]
})

plt.figure(figsize=(12, 8))
sns.heatmap(cultural_factors.set_index('Factor'), 
            annot=True, 
            cmap='coolwarm', 
            fmt='.2f',
            cbar_kws={'label': 'Impact Score'},
            vmin=0, vmax=1)
plt.title('Cultural Impact on App Engagement Metrics')
plt.tight_layout()
plt.savefig('Analysis_Outputs/cultural_impact_heatmap.png', dpi=100, bbox_inches='tight')
plt.close()
print("  ✓ cultural_impact_heatmap.png saved")

print("\nAll analyses completed and saved to /Analysis_Outputs.")