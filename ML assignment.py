import os
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, classification_report, accuracy_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.cluster import KMeans


def data_loader(file_path, city_name):
    data = pd.read_csv(file_path)
    data = data[['Time', city_name]].copy()
    data['Time'] = pd.to_datetime(data['Time'], format='mixed', errors='coerce')
    data[city_name] = pd.to_numeric(data[city_name], errors='coerce')
    data = data.dropna()
    return data.sort_values('Time').reset_index(drop=True)


def data_handler(data, city_name):
    data = data.copy()
    # Create time-based features and previous API value
    data['year'] = data['Time'].dt.year
    data['month'] = data['Time'].dt.month
    # Use ordinals for time-based trends
    data['time_ordinal'] = data['Time'].map(pd.Timestamp.toordinal)
    # Seasonal encoding for month to capture pollution cycles
    data['month_sin'] = np.sin(2 * np.pi * data['month'] / 12)
    data['month_cos'] = np.cos(2 * np.pi * data['month'] / 12)
    # Lag feature for previous month's API to capture temporal dependencies
    data['prev_API_1'] = data[city_name].shift(1)
    data['prev_API_2'] = data[city_name].shift(2)
    data['prev_API_3'] = data[city_name].shift(3)
    data['rolling_mean_3'] = data[city_name].shift(1).rolling(3).mean()
    data['rolling_std_3'] = data[city_name].shift(1).rolling(3).std()
    
    def api_categeory(api):
        if api <= 50:
            return 'Good'
        elif api <= 100:
            return 'Moderate'
        elif api <= 200:
            return 'Unhealthy'
        elif api <= 300:
            return 'Very Unhealthy'
        else:
            return 'Hazardous'
    
    data['API_Category'] = data[city_name].apply(api_categeory)

    return data.dropna()


def regression_model(X_train, X_test, y_train): 
    # Polynomial Regression
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)
    
    pr_model = LinearRegression()
    pr_model.fit(X_train_poly, y_train)
    pr_predictions = pr_model.predict(X_test_poly)
    
    # Random Forest Regression
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_predictions = rf_model.predict(X_test)
    
    # XG Boosting Regression
    boost_model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    boost_model.fit(X_train, y_train)
    boost_predictions = boost_model.predict(X_test)

    return pr_predictions, rf_predictions, boost_predictions


def classification_model(X_train, X_test, y_train_class, y_test_class):
    class_model = RandomForestClassifier(n_estimators=100, random_state=42)
    class_model.fit(X_train, y_train_class)
    class_predictions = class_model.predict(X_test)
    class_accuracy = accuracy_score(y_test_class, class_predictions)
    report = classification_report(y_test_class, class_predictions, zero_division=0)
    return class_accuracy, report


def clustering_model(file_path):
    cluster_data = pd.read_csv(file_path)
    all_cities = [col for col in cluster_data.columns if col != 'Time']
    cities_data = cluster_data[all_cities].apply(pd.to_numeric, errors='coerce')
    cities_data = cluster_data[all_cities].dropna(axis=1, thresh=1000)
    
    # Required statistic for each city: mean pollution level and volatility (std dev)
    stats = cities_data.agg(['mean', 'std']).T
    stats.columns = ['Mean_API', 'Volatility_Std']
    scaler = StandardScaler()
    scaled_stats = scaler.fit_transform(stats)
    # K-Means to find regional hotspots based on pollution levels and volatility
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    stats['Cluster'] = kmeans.fit_predict(scaled_stats)
    # print("---Regional Clustering Results---\n", stats_sorted)
    stats.to_csv('grouped_city_clusters.csv')
    stats_sorted = stats.sort_values(by='Cluster')
    return stats_sorted

    
def smart_city_alarm(predicted_api):
    if predicted_api <= 50:
        status = "Good"
        action = "No action required."
    elif predicted_api <= 100:
        status = "Moderate"
        action = "Normal activities."
    elif predicted_api <= 200:
        status = "Unhealthy"
        action = "ALARM: Notify schools to cancel outdoor activities!"
    else:
        status = "Hazardous"
        action = "EMERGENCY: Advise all citizens to stay indoors!"
        
    return status, action
    

def regression_plot(data, y_test, rf_predictions, pr_predictions, boost_predictions, city_name):
    plot_n = min(200, len(y_test))  # Plot the last 200 points or less if not available
    time_subset = data['Time'].iloc[-plot_n:]
    actual = y_test.iloc[-plot_n:]
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    
    plots = [('PR Predicted', pr_predictions, 'red', '--'), 
             ('RF Predicted', rf_predictions, 'blue', '--'), 
             ('XGBoost Predicted', boost_predictions, 'green', '--')]
    
    for ax, (label, preds, color, ls) in zip(axes, plots):
        ax.plot(time_subset, actual, label='Actual', color='black', alpha=0.5)
        ax.plot(time_subset, preds[-plot_n:], label=label, color=color, ls=ls)
        ax.set_title(f'{label} Performance')
        ax.legend()
        
    # format axes
    axes[-1].set_xlabel("Time", fontsize=11)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%y-%m-%d %H"))
    axes[-1].xaxis.set_major_locator(mdates.AutoDateLocator())
    axes[-1].set_ylabel("API", fontsize=11)
    
    plt.xticks(rotation=30)
    plt.suptitle(f"Regression Model Comparison for Air Quality Prediction ({city_name})", fontsize=16, y=0.98)
    
    plot_folder = "Models_Plots"
    if not os.path.exists(plot_folder):
        os.makedirs(plot_folder)
    
    save_path = os.path.join(plot_folder, f"Regression_Plot_{city_name}.png")
    plt.savefig(save_path, dpi=300)
    print(f"\n>>> Regression Plot for {city_name} saved in: {save_path}")
    plt.close()
    

def clustering_plot(stats_sorted):
    plt.figure(figsize=(12, 8))
    
    centers = stats_sorted.groupby('Cluster')['Mean_API'].mean().sort_values()
    risk_map = {
        centers.index[0]: "Low Risk (Stable/Clean)",
        centers.index[1]: "Moderate Risk (Urban)",
        centers.index[2]: "High Risk (Industrial/Critical)"
    }
    
    # plot each cluster separately
    for cluster in stats_sorted['Cluster'].unique():
        cluster_data = stats_sorted[stats_sorted['Cluster'] == cluster]
        plt.scatter(cluster_data['Mean_API'], cluster_data['Volatility_Std'], label=risk_map.get(cluster, f"Cluster {cluster}"), s=100, alpha=0.8)
    
    # only label selected points to reduce clutter
    for city, row in stats_sorted.iterrows():
        # if (row['Mean_API'] > stats_sorted['Mean_API'].quantile(0.85)) or (row['Volatility_Std'] > stats_sorted['Volatility_Std'].quantile(0.85)) or city in ['Petaling Jaya', 'Shah Alam', 'Klang', 'Banting']:  
            plt.annotate(city, (row['Mean_API'], row['Volatility_Std']), fontsize=8, alpha=0.8)
    
    
    plt.xlabel('Mean API (Average Pollution Level)')
    plt.ylabel('Volatility (Std Dev)')
    plt.title('K-Means Clustering: Regional Air Quality Risk Profiling')
    plt.legend(title="Risk Category")
    plt.grid()
    
    plot_folder = "Models_Plots"
    if not os.path.exists(plot_folder):
        os.makedirs(plot_folder)
        
    save_path = os.path.join(plot_folder, "National_Clustering_Risk_Analysis.png")
    plt.savefig(save_path, dpi=300)
    print(f"\n>>> National Clustering Plot saved in: {save_path}")
    plt.close()
    
    
    
if __name__ == "__main__":
    file_path = r"C:\Users\Acer\Dropbox\My PC (LAPTOP-ED1LA2HD)\Desktop\UM\Studies\Y4 SEM2\KIE4031 Machine Learning\APIMS-final.csv"
    log_file = "system_execution_log.txt"
    if os.path.exists(log_file): 
        os.remove(log_file)
    
    # Global Time Sync
    raw_data_sync = pd.read_csv(file_path)
    raw_data_sync['Time'] = pd.to_datetime(raw_data_sync['Time'], format='mixed', errors='coerce')
    global_latest_time = raw_data_sync['Time'].max()
    target_forecast_time = global_latest_time + pd.Timedelta(hours=1)
    
    all_cities = [col for col in pd.read_csv(file_path).columns if col != 'Time']
    features = ['time_ordinal', 'month_sin', 'month_cos', 'prev_API_1', 'prev_API_2', 'prev_API_3', 'rolling_mean_3', 'rolling_std_3']
    
    city_count = 0
    all_city_results = []
    plotted_models = set()

    for city in all_cities:
        print(f"Syncing City: {city}...")
        
        try:
            data = data_loader(file_path, city)
            
            max_city_time = data['Time'].max()
            time_diff = global_latest_time - max_city_time

            if time_diff > pd.Timedelta(days=2):
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(f"Skipping {city}: Data is stale.\n")
                continue
            
            data = data[data['Time'] <= global_latest_time].copy()
            data_prep = data_handler(data, city)
            
            if len(data_prep) < 200:
                print(f"Not enough data for {city} after preprocessing. Skipping...")
                continue
    
            # Spilt Training and Testing Data
            X = data_prep[features]
            y = data_prep[city]
            y_class = data_prep['API_Category']
            
            train_size = int(len(data_prep) * 0.8)
            X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
            y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]
            y_train_class, y_test_class = y_class.iloc[:train_size], y_class.iloc[train_size:]
    
            # Regression - Smart City Alarm for the last predicted API value using the best performing model)
            pr_preds, rf_preds, boost_preds = regression_model(X_train, X_test, y_train)

            model_results = [("Polynomial Regression", pr_preds), ("Random Forest", rf_preds), ("XGBoost", boost_preds)]
            model_scores = {name: r2_score(y_test, preds) for name, preds in model_results}
            
            # Audit Logging for Metrics
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"\n{'='*30}\nProcessing City: {city}\n{'='*30}\n")
                f.write("--- Regression Metrics Comparison ---\n")
                for name, preds in model_results:
                    mae, mse, r2 = mean_absolute_error(y_test, preds), mean_squared_error(y_test, preds), model_scores[name]
                    rmse = np.sqrt(mse)
                    f.write(f"{name}:\n  MAE: {mae:.4f} | MSE: {mse:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f}\n")
                    f.write("-" * 20 + "\n")
                
                best_model = max(model_scores, key=model_scores.get)
                prediction_map = {"Polynomial Regression": pr_preds, "Random Forest": rf_preds, "XGBoost": boost_preds}
                latest_api = prediction_map[best_model][-1]
                status, action = smart_city_alarm(latest_api)
                
                current_time = data_prep['Time'].iloc[-1]
                prediction_time = current_time + pd.Timedelta(hours=1)
                
                # RESTORED YOUR SPECIFIC LOG FORMAT
                decision_log = (f"\n>>> INTELLIGENT SELECTION: System chose '{best_model}' for the Alarm Trigger\n"
                               f"---- Air Quality Forecast in {city} ----\n"
                               f"Current System Time: {current_time}\n"
                               f"Target Time: {prediction_time}\n"
                               f"Forecasted API: {latest_api:.2f}\n"
                               f"Status: {status}\n"
                               f"Action: {action}\n")
                f.write(decision_log)
    
                # Classification
                acc, report = classification_model(X_train, X_test, y_train_class, y_test_class)
                f.write(f"\n--- Classification Performance for {city} ---\n")
                f.write(f"Accuracy Score: {acc:.4f}\n")
                f.write("Full Classification Report:\n")
                f.write(report)
                f.write("-" * 40 + "\n")
            
            reason = "Tree-based - Spike Detection" if best_model != "Polynomial Regression" else "Trend-based - Stable"
            
            all_city_results.append({
                'City': city,
                'Best_Model': best_model,
                'Latest_API_Prediction': round(latest_api, 2),
                'Health_Status': status,
                'Action': action,
                'Model_Logic': reason,
                'R2_Score': round(model_scores[best_model], 4),
                'Class_Accuracy': round(acc, 4)
            })

            # If this city features a 'Best Model' we haven't saved a plot for yet, save it!
            if best_model not in plotted_models:
                # Add the 'Best Model' name to the plot title so it's clear in the report
                regression_plot(data_prep, y_test, rf_preds, pr_preds, boost_preds, city)
                plotted_models.add(best_model)
        
        except Exception as e:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"Error processing {city}: {e}\n")
            continue
        
    # Save all city results to a DataFrame and CSV
    results_df = pd.DataFrame(all_city_results)
    results_df.columns = ['City', 'Optimized Model', 'API Forecast', 'Status', 'Action', 'Model Logic', 'R2 Score', 'Class Accuracy']
    
    output_file = 'Forecast_Results.csv'
    if os.path.exists(output_file): 
        os.remove(output_file)
    
    # Save the renamed DataFrame
    results_df.to_csv(output_file, index=False)
    print(f"\n>>> Professional Report generated: {output_file}")
    
    print("\n" + "="*85 + "\nNATIONAL SMART CITY AIR QUALITY DASHBOARD\n" + "="*85)
    print(f"System Status    : LIVE & SYNCHRONIZED")
    print(f"Current Time  : {global_latest_time}")
    print(f"Forecast Horizon : +1 Hour from Global Cut-off ({global_latest_time})")
    print(f"Total Cities   : {len(results_df)}")
    print("-" * 85)
    
    # Table formatting
    w_city = 25
    w_model = 25
    w_api = 20
    w_status = 15
    
    header = f"{'CITY STATION':<{w_city}} | {'OPTIMIZED MODEL':<{w_model}} | {'API FORECAST':<{w_api}} | {'STATUS':<{w_status}}"
    print(header)
    print("-" * len(header)) # Line under the title

    # Loop through the results to print each row left-aligned
    for _, row in results_df.iterrows():
        city = str(row['City'])
        model = str(row['Optimized Model'])
        api = f"{row['API Forecast']:.2f}"
        status = str(row['Status'])
        
        print(f"{city:<{w_city}} | {model:<{w_model}} | {api:<{w_api}} | {status:<{w_status}}")
    
    print("="*85)
            
    # Clustering
    stats_results = clustering_model(file_path)
    clustering_plot(stats_results)
    print(f"\nExecution Complete. Full audit log saved to: {log_file}")