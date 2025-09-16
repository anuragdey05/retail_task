"""
Retail Data Prediction - Model Prediction
Clean, concise implementation for making predictions
"""

import pandas as pd
import numpy as np
import pickle
import os
import sys
import json
from datetime import datetime

# Import model classes
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from train_model import LinearRegression, RidgeRegression, LassoRegression, PolynomialFeatures


def load_model(model_path):
    """Load trained model from pickle file"""
    with open(model_path, 'rb') as f:
        return pickle.load(f)


def inverse_log_transform(y_log):
    """Convert log predictions back to original scale"""
    return np.expm1(np.array(y_log))


def calculate_metrics(y_true, y_pred):
    """Calculate prediction metrics"""
    mse = np.mean((y_true - y_pred)**2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    
    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    
    return {'RMSE': rmse, 'MAE': mae, 'R2': r2}


def preprocess_data(df, feature_columns=None):
    """Apply the same preprocessing steps used in training"""
    print("Preprocessing data for prediction...")
    
    # Step 1: Drop irrelevant columns and date columns
    irrelevant_cols = [
        'transaction_id', 'product_id', 'promotion_id', 'customer_zip_code', 'store_zip_code'
    ]
    date_cols = [
        'transaction_date', 'last_purchase_date', 'product_manufacture_date', 
        'product_expiry_date', 'promotion_start_date', 'promotion_end_date'
    ]
    
    # Drop irrelevant and date columns
    cols_to_drop = irrelevant_cols + date_cols
    df = df.drop(columns=cols_to_drop, errors='ignore')

    print(f"After dropping irrelevant and date columns: {df.shape}")
    
    # Additional check: remove any remaining date-like columns
    remaining_date_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
    if remaining_date_cols:
        print(f"Removing additional date-like columns: {remaining_date_cols}")
        df = df.drop(columns=remaining_date_cols, errors='ignore')
        print(f"After removing additional date columns: {df.shape}")
    
    # Step 2: Handle missing values
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Fill numeric columns with median
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())
    
    # Fill categorical columns with mode
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'Unknown')
    
    # Step 3: Log1p transform heavy-tailed features
    log_features = [
        'total_sales', 'total_items_purchased', 'avg_purchase_value',
        'avg_transaction_value', 'max_single_purchase_value', 'min_single_purchase_value',
        'quantity', 'website_visits', 'total_discounts_received', 'avg_spent_per_category'
    ]
    for col in log_features:
        if col in df.columns:
            df[col] = np.log1p(df[col])
    
    # Step 4: Create binned features
    if 'customer_support_calls' in df.columns:
        df['customer_support_calls_binned'] = pd.cut(
            df['customer_support_calls'], bins=[-1,0,2,df['customer_support_calls'].max()], labels=['0','1-2','3+']
        )
    if 'product_review_count' in df.columns:
        df['product_review_count_binned'] = pd.cut(
            df['product_review_count'], bins=[-1,0,10,df['product_review_count'].max()], labels=['0','1-10','10+']
        )
    if 'days_since_last_purchase' in df.columns:
        df['days_since_last_purchase_binned'] = pd.cut(
            df['days_since_last_purchase'], bins=[-1,30,180,df['days_since_last_purchase'].max()], labels=['recent','medium','inactive']
        )
    
    # Step 5: Cyclic encoding for time variables
    time_vars = [
        ('transaction_hour', 24, 'hour'),
        ('week_of_year', 52, 'week'),
        ('month_of_year', 12, 'month')
    ]
    for col, period, prefix in time_vars:
        if col in df.columns:
            df[f'{prefix}_sin'] = np.sin(2 * np.pi * df[col] / period)
            df[f'{prefix}_cos'] = np.cos(2 * np.pi * df[col] / period)
            df = df.drop(columns=[col])
    
    # Step 6: Standardize features
    bounded_features = ['discount_applied', 'avg_discount_used', 'product_return_rate']
    for col in bounded_features:
        if col in df.columns:
            df[col] = (df[col] - df[col].mean()) / df[col].std()
    
    scale_features = [
        'age', 'membership_years', 'product_weight', 'product_shelf_life', 'distance_to_store'
    ]
    for col in scale_features:
        if col in df.columns:
            df[col] = (df[col] - df[col].mean()) / df[col].std()
    
        # Step 7: One-hot encode categorical variables (memory-efficient)
        onehot_features = [
            'number_of_children', 'customer_support_calls_binned',
            'product_review_count_binned', 'days_since_last_purchase_binned'
        ]
        
        # Only include features that actually exist in the dataframe
        existing_onehot_features = [col for col in onehot_features if col in df.columns]
        cat_features = [col for col in df.select_dtypes(include=['object', 'category']).columns if col not in existing_onehot_features]

        # Filter out high-cardinality features
        low_cardinality_features = []
        for col in cat_features:
            unique_count = df[col].nunique()
            if unique_count <= 20:  # Only encode features with <= 20 unique values
                low_cardinality_features.append(col)

        features_to_encode = existing_onehot_features + low_cardinality_features
        if features_to_encode:  # Only encode if there are features to encode
            df = pd.get_dummies(df, columns=features_to_encode, drop_first=True)
        
        # Convert all one-hot encoded columns to numeric (0/1)
        for col in df.columns:
            if df[col].dtype == 'bool':
                df[col] = df[col].astype(int)
            elif df[col].dtype == 'object':
                # Convert any remaining object columns to numeric if possible
                try:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                except:
                    pass
    
        print(f"Preprocessing completed. Final shape: {df.shape}")
        
        # Align features with training data if feature_columns provided
        if feature_columns is not None:
            # Add missing columns with zeros
            missing_cols = set(feature_columns) - set(df.columns)
            for col in missing_cols:
                df[col] = 0
            
            # Remove extra columns
            extra_cols = set(df.columns) - set(feature_columns)
            if extra_cols:
                df = df.drop(columns=list(extra_cols))
            
            # Reorder columns to match training
            df = df[feature_columns]
            print(f"Aligned features. Final shape: {df.shape}")
        
        return df


def make_predictions(model_path, data_path, output_path):
    """Make predictions using trained model"""
    print(f"Loading model from {model_path}...")
    
    # Load model
    model_data = load_model(model_path)
    
    # Load and preprocess data
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    print(f"Original data shape: {df.shape}")
    
    # Load preprocessing info for feature alignment
    preprocessing_info_path = 'models/preprocessing_info.json'
    feature_columns = None
    if os.path.exists(preprocessing_info_path):
        with open(preprocessing_info_path, 'r') as f:
            preprocessing_info = json.load(f)
            feature_columns = preprocessing_info.get('feature_columns', None)
            if feature_columns:
                # Keep target column in the list for proper alignment
                # We'll separate it later
                pass
    
    # Preprocess data (same as training) with feature alignment
    df_processed = preprocess_data(df, feature_columns)
    
    # Prepare features (exclude target if present)
    if 'avg_purchase_value' in df_processed.columns:
        X = df_processed.drop(columns=['avg_purchase_value'])
        y_true = df_processed['avg_purchase_value']
        has_target = True
    else:
        print("Error: Target column 'avg_purchase_value' not found in processed data")
        print(f"Available columns: {list(df_processed.columns)}")
        return None
    
    # Convert to numpy with better error handling
    try:
        # Check for any remaining non-numeric columns
        non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
        if non_numeric_cols:
            print(f"Warning: Found non-numeric columns: {non_numeric_cols}")
            print("Dropping non-numeric columns...")
            X = X.select_dtypes(include=[np.number])
        
        X_np = X.to_numpy().astype(np.float64)
        
        # Check for any NaN or Inf values
        if np.isnan(X_np).any():
            print("Warning: NaN values found. Filling with median...")
            X_np = np.nan_to_num(X_np, nan=np.nanmedian(X_np))
        
        if np.isinf(X_np).any():
            print("Warning: Inf values found. Replacing with max/min...")
            X_np = np.nan_to_num(X_np, posinf=np.nanmax(X_np), neginf=np.nanmin(X_np))
            
    except Exception as e:
        print(f"Error converting data to numeric: {e}")
        print("Available columns:", list(X.columns))
        print("Data types:", X.dtypes.value_counts())
        raise
    
    # Handle different model types
    if isinstance(model_data, dict) and 'transformer' in model_data:
        # Polynomial regression
        transformer = model_data['transformer']
        model = model_data['model']
        X_transformed = transformer.fit_transform(X_np)
        
        # Apply same feature selection as in training
        if X_transformed.shape[1] > 100:
            feature_vars = np.var(X_transformed, axis=0)
            top_features = np.argsort(feature_vars)[-100:]
            X_transformed = X_transformed[:, top_features]
        
        y_pred_log = model.predict(X_transformed)
        print(f"Using polynomial regression")
        print(f"Features: {X_np.shape[1]} → {X_transformed.shape[1]}")
    else:
        # Linear, Ridge, or Lasso regression
        model = model_data
        y_pred_log = model.predict(X_np)
    
    # Convert to original scale
    y_pred_original = inverse_log_transform(y_pred_log)
    
    # Create results dataframe
    results = pd.DataFrame({
        'Predicted_Avg_Purchase_Value_Log': y_pred_log,
        'Predicted_Avg_Purchase_Value': y_pred_original
    })
    
    # Add true values if available
    if has_target and y_true is not None:
        y_true_original = inverse_log_transform(y_true)
        
        results['True_Avg_Purchase_Value_Log'] = y_true
        results['True_Avg_Purchase_Value'] = y_true_original
        results['Error'] = abs(y_true_original - y_pred_original)
        results['Error_Percentage'] = (results['Error'] / y_true_original) * 100
        
        # Calculate and display metrics
        metrics = calculate_metrics(y_true_original, y_pred_original)
        print(f"\nPrediction Metrics:")
        print(f"RMSE: ${metrics['RMSE']:,.2f}")
        print(f"MAE:  ${metrics['MAE']:,.2f}")
        print(f"R²:   {metrics['R2']:.4f}")
        
        # Save metrics
        os.makedirs('results', exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open('results/prediction_metrics.txt', 'w') as f:
            f.write(f"PREDICTION METRICS\n")
            f.write(f"Date: {timestamp}\n")
            f.write(f"Model: {model_path}\n")
            f.write(f"Data: {data_path}\n\n")
            f.write(f"RMSE: ${metrics['RMSE']:,.2f}\n")
            f.write(f"MAE:  ${metrics['MAE']:,.2f}\n")
            f.write(f"R²:   {metrics['R2']:.4f}\n")
    else:
        print("No target values found - predictions only")
    
    # Save predictions
    os.makedirs('results', exist_ok=True)
    results.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")
    
    # Display sample predictions
    print(f"\nSample Predictions:")
    print(results.head(10).to_string(index=False, float_format='%.2f'))
    
    return results


def compare_all_models():
    """Compare predictions from all trained models"""
    print("="*60)
    print("MODEL COMPARISON")
    print("="*60)
    
    models = {
        'Linear Regression': 'models/regression_model1.pkl',
        'Polynomial Regression': 'models/regression_model2.pkl',
        'Ridge Regression': 'models/regression_model3.pkl',
        'Lasso Regression': 'models/regression_model4.pkl',
        'Best Model': 'models/regression_model_final.pkl'
    }
    
    # Use a sample of the original data for testing
    data_path = 'data/Retail.csv'
    
    comparison_results = []
    
    for model_name, model_path in models.items():
        if not os.path.exists(model_path):
            print(f"Model {model_name} not found at {model_path}")
            continue
            
        print(f"\nTesting {model_name}...")
        
        try:
            # Load and preprocess data
            df = pd.read_csv(data_path, nrows=10000)  # Use sample for testing
            
            # Load preprocessing info for feature alignment
            preprocessing_info_path = 'models/preprocessing_info.json'
            feature_columns = None
            if os.path.exists(preprocessing_info_path):
                with open(preprocessing_info_path, 'r') as f:
                    preprocessing_info = json.load(f)
                    feature_columns = preprocessing_info.get('feature_columns', None)
                    if feature_columns:
                        # Keep target column in the list for proper alignment
                        # We'll separate it later
                        pass
            
            df_processed = preprocess_data(df, feature_columns)
            
            # Prepare features and target
            if 'avg_purchase_value' in df_processed.columns:
                X = df_processed.drop(columns=['avg_purchase_value'])
                y_true = df_processed['avg_purchase_value']
            else:
                print("  Error: Target column 'avg_purchase_value' not found in processed data")
                print(f"  Available columns: {list(df_processed.columns)}")
                continue
            
            
            # Convert to numpy with error handling
            try:
                # Check for any remaining non-numeric columns
                non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
                if non_numeric_cols:
                    print(f"  Warning: Found non-numeric columns: {non_numeric_cols}")
                    X = X.select_dtypes(include=[np.number])
                
                X_np = X.to_numpy().astype(np.float64)
                
                # Check for any NaN or Inf values
                if np.isnan(X_np).any():
                    X_np = np.nan_to_num(X_np, nan=np.nanmedian(X_np))
                if np.isinf(X_np).any():
                    X_np = np.nan_to_num(X_np, posinf=np.nanmax(X_np), neginf=np.nanmin(X_np))
                    
            except Exception as e:
                print(f"  Error converting data to numeric: {e}")
                continue
                
            y_true_original = inverse_log_transform(y_true)
            
            # Load and predict
            model_data = load_model(model_path)
            
            if isinstance(model_data, dict) and 'transformer' in model_data:
                # Polynomial regression
                transformer = model_data['transformer']
                model = model_data['model']
                X_transformed = transformer.fit_transform(X_np)
                
                # Apply same feature selection as in training
                if X_transformed.shape[1] > 100:
                    feature_vars = np.var(X_transformed, axis=0)
                    top_features = np.argsort(feature_vars)[-100:]
                    X_transformed = X_transformed[:, top_features]
                
                y_pred_log = model.predict(X_transformed)
                print(f"  Polynomial features: {X_transformed.shape[1]}")
            else:
                # Linear, Ridge, or Lasso regression
                model = model_data
                y_pred_log = model.predict(X_np)
            
            y_pred_original = inverse_log_transform(y_pred_log)
            
            # Calculate metrics
            metrics = calculate_metrics(y_true_original, y_pred_original)
            
            comparison_results.append({
                'Model': model_name,
                'RMSE': metrics['RMSE'],
                'MAE': metrics['MAE'],
                'R2': metrics['R2']
            })
            
            print(f"  RMSE: ${metrics['RMSE']:,.2f}")
            print(f"  MAE:  ${metrics['MAE']:,.2f}")
            print(f"  R²:   {metrics['R2']:.4f}")
            
        except Exception as e:
            print(f"  Error testing {model_name}: {e}")
            continue
    
    # Save comparison results
    if comparison_results:
        comparison_df = pd.DataFrame(comparison_results)
        os.makedirs('results', exist_ok=True)
        comparison_df.to_csv('results/model_comparison.csv', index=False)
        print(f"\nComparison saved to 'results/model_comparison.csv'")
        
        # Find best model
        best_model = comparison_df.loc[comparison_df['RMSE'].idxmin()]
        print(f"\nBest Model: {best_model['Model']}")
        print(f"Best RMSE: ${best_model['RMSE']:,.2f}")


def predict_new_data(model_path, data_path, output_path):
    """Make predictions on new data without target values"""
    print("="*60)
    print("PREDICTING ON NEW DATA")
    print("="*60)
    
    return make_predictions(model_path, data_path, output_path)


def main():
    """Main prediction function"""
    print("="*60)
    print("RETAIL DATA PREDICTION")
    print("="*60)
    
    if len(sys.argv) > 1:
        if sys.argv[1] == 'compare':
            compare_all_models()
        elif sys.argv[1] == 'predict':
            if len(sys.argv) > 2:
                data_path = sys.argv[2]
                output_path = sys.argv[3] if len(sys.argv) > 3 else 'results/new_predictions.csv'
                predict_new_data('models/regression_model_final.pkl', data_path, output_path)
            else:
                print("Usage: python predict.py predict <data_path> [output_path]")
        else:
            print("Usage: python predict.py [compare|predict <data_path>]")
    else:
        # Default: compare all models
        compare_all_models()


if __name__ == '__main__':
    main()
