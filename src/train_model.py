import pandas as pd
import numpy as np
import os
import pickle

class BaseRegression:
    def __init__(self, learning_rate=0.01, n_iterations=1000, batch_size=32, verbose=True):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.batch_size = batch_size
        self.verbose = verbose
        self.weights = None
        self.bias = None
        self.cost_history = []

    def _add_intercept(self, X):
        return X

    def predict(self, X):
        X = self._add_intercept(X)
        return np.dot(X, self.weights) + self.bias

    def _compute_gradient(self, X_batch, y_batch):
        raise NotImplementedError("This method should be implemented by subclasses.")

    def fit(self, X, y):
        n_samples, n_features = X.shape

        # Small random initialization to avoid symmetry and large initial gradients
        rng = np.random.default_rng(42)
        self.weights = rng.normal(loc=0.0, scale=0.01, size=n_features)
        self.bias = 0.0
        self.cost_history = []

        X_train = np.array(X)
        y_train = np.array(y)

        for i in range(self.n_iterations):
            indices = np.arange(n_samples)
            np.random.shuffle(indices)
            X_train = X_train[indices]
            y_train = y_train[indices]

            cost_per_epoch = []

            for start in range(0, n_samples, self.batch_size):
                end = start + self.batch_size
                X_batch = X_train[start:end]
                y_batch = y_train[start:end]

                dw, db = self._compute_gradient(X_batch, y_batch)
                # Gradient clipping to stabilize training
                max_grad = 1.0
                dw = np.clip(dw, -max_grad, max_grad)
                db = np.clip(db, -max_grad, max_grad)

                self.weights -= self.learning_rate * dw
                self.bias -= self.learning_rate * db

                predictions = np.dot(X_batch, self.weights) + self.bias
                cost = (1 / (2 * len(y_batch))) * np.sum((predictions - y_batch) ** 2)
                cost_per_epoch.append(cost)

            avg_epoch_cost = np.mean(cost_per_epoch) if cost_per_epoch else float('inf')
            self.cost_history.append(avg_epoch_cost)

            if self.verbose and (i % 100 == 0):
                print(f"Iteration {i}: Cost = {avg_epoch_cost:.4f}")

            # Early stopping on NaN or divergence
            if np.isnan(avg_epoch_cost) or np.isinf(avg_epoch_cost):
                print("Stopping training early due to NaN/Inf cost.")
                break

        return self

class LinearRegression(BaseRegression):
    def _compute_gradient(self, X_batch, y_batch):
        n_batch_samples = len(y_batch)
        predictions = self.predict(X_batch)
        error = predictions - y_batch

        dw = (1 / n_batch_samples) * np.dot(X_batch.T, error)
        db = (1 / n_batch_samples) * np.sum(error)

        return dw, db

class RidgeRegression(BaseRegression):
    def __init__(self, alpha=1.0, **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha

    def _compute_gradient(self, X_batch, y_batch):
        n_batch_samples = len(y_batch)
        predictions = self.predict(X_batch)
        error = predictions - y_batch

        dw = (1 / n_batch_samples) * np.dot(X_batch.T, error) + (self.alpha / n_batch_samples) * self.weights
        db = (1 / n_batch_samples) * np.sum(error)

        return dw, db

class LassoRegression(BaseRegression):
    def __init__(self, alpha=1.0, **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha

    def _compute_gradient(self, X_batch, y_batch):
        n_batch_samples = len(y_batch)
        predictions = self.predict(X_batch)
        error = predictions - y_batch

        l1_grad = self.alpha * np.sign(self.weights)

        dw = (1 / n_batch_samples) * np.dot(X_batch.T, error) + (l1_grad / n_batch_samples)
        db = (1 / n_batch_samples) * np.sum(error)

        return dw, db

class PolynomialFeatures:
    def __init__(self, degree=2):
        if degree < 1:
            raise ValueError("Degree must be at least 1.")
        self.degree = degree

    def fit_transform(self, X):
        if not isinstance(X, np.ndarray):
            X = np.array(X)

        n_samples, n_features = X.shape
        poly_features = [np.ones((n_samples, 1))]

        for i in range(n_features):
            poly_features.append(X[:, i:i+1])

        if self.degree > 1:
            from itertools import combinations
            for d in range(2, self.degree + 1):
                for i in range(n_features):
                    poly_features.append(X[:, i:i+1]**d)
                for i, j in combinations(range(n_features), 2):
                    poly_features.append((X[:, i] * X[:, j]).reshape(-1, 1))

        return np.hstack(poly_features)[:, 1:]

def cross_validate(model_class, X, y, param_grid, k=5):
    print(f"Running {k}-fold cross-validation for {model_class.__name__}...")

    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    fold_size = len(indices) // k

    best_param = None
    best_avg_rmse = float('inf')

    for param_name, param_values in param_grid.items():
        for param_value in param_values:
            fold_rmses = []

            for i in range(k):
                val_start = i * fold_size
                val_end = val_start + fold_size
                val_indices = indices[val_start:val_end]
                train_indices = np.delete(indices, np.arange(val_start, val_end))

                X_train_fold, y_train_fold = X[train_indices], y[train_indices]
                X_val_fold, y_val_fold = X[val_indices], y[val_indices]

                model = model_class(**{param_name: param_value}, n_iterations=500, verbose=False)
                model.fit(X_train_fold, y_train_fold)

                predictions = model.predict(X_val_fold)
                mse = np.mean((predictions - y_val_fold)**2)
                rmse = np.sqrt(mse)
                fold_rmses.append(rmse)

            avg_rmse = np.mean(fold_rmses)
            print(f"  {param_name} = {param_value:.4f}, Average Validation RMSE = {avg_rmse:.4f}")

            if avg_rmse < best_avg_rmse:
                best_avg_rmse = avg_rmse
                best_param = param_value

    print(f"Best parameter found: alpha = {best_param:.4f} with RMSE = {best_avg_rmse:.4f}")
    return best_param

def preprocess_data(df):
    """Preprocess the retail data for training"""
    print("Starting data preprocessing...")
    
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
    return df

def save_preprocessing_info(df_processed, model_dir):
    """Save preprocessing information for future use"""
    preprocessing_info = {
        'feature_columns': list(df_processed.columns),
        'target_column': 'avg_purchase_value',
        'n_features': df_processed.shape[1] - 1,  # Exclude target
        'n_samples': df_processed.shape[0]
    }
    
    import json
    with open(os.path.join(model_dir, 'preprocessing_info.json'), 'w') as f:
        json.dump(preprocessing_info, f, indent=2)
    
    print("Preprocessing information saved to preprocessing_info.json")

if __name__ == '__main__':
    # Fix data path to use the actual Retail.csv file
    DATA_PATH = os.path.join(os.path.dirname(__file__), '../data/Retail.csv')
    MODEL_DIR = os.path.join(os.path.dirname(__file__), '../models')

    os.makedirs(MODEL_DIR, exist_ok=True)

    # Load and preprocess data
    print("Loading data...")
    df = pd.read_csv(DATA_PATH, nrows=100000)  # Use sample for training to avoid memory issues
    print(f"Loaded data shape: {df.shape}")
    
    # Preprocess the data
    df_processed = preprocess_data(df)
    
    # Save preprocessing information
    # Save preprocessing info with correct features (no date columns)
    save_preprocessing_info(df_processed, MODEL_DIR)
    
    # Prepare features and target
    X = df_processed.drop(columns=['avg_purchase_value'])
    y = df_processed['avg_purchase_value']

    # Validate data
    print("Validating data...")
    
    # Check for non-numeric columns
    non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric_cols:
        print(f"Warning: Non-numeric columns found: {non_numeric_cols}")
        print("Dropping non-numeric columns...")
        X = X.select_dtypes(include=[np.number])
    
    # Check if target column exists
    if 'avg_purchase_value' not in df_processed.columns:
        print("Warning: 'avg_purchase_value' not found. Using first numeric column as target.")
        numeric_cols = df_processed.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            target_col = numeric_cols[0]
            y = df_processed[target_col]
            X = df_processed.drop(columns=[target_col])
            print(f"Using '{target_col}' as target variable.")
        else:
            raise ValueError("No numeric columns found for target variable.")
    
    X_np = X.to_numpy()
    y_np = y.to_numpy()

    # Check for NaNs and Infs
    if np.isnan(X_np).any():
        print("Warning: NaN values found in features. Filling with median...")
        X_np = np.nan_to_num(X_np, nan=np.nanmedian(X_np))
    
    if np.isinf(X_np).any():
        print("Warning: Inf values found in features. Replacing with max/min...")
        X_np = np.nan_to_num(X_np, posinf=np.nanmax(X_np), neginf=np.nanmin(X_np))
    
    if np.isnan(y_np).any():
        print("Warning: NaN values found in target. Filling with median...")
        y_np = np.nan_to_num(y_np, nan=np.nanmedian(y_np))
    
    if np.isinf(y_np).any():
        print("Warning: Inf values found in target. Replacing with max/min...")
        y_np = np.nan_to_num(y_np, posinf=np.nanmax(y_np), neginf=np.nanmin(y_np))
    
    print(f"Final feature shape: {X_np.shape}")
    print(f"Final target shape: {y_np.shape}")
    print(f"Feature min: {X_np.min():.4f}, max: {X_np.max():.4f}")
    print(f"Target min: {y_np.min():.4f}, max: {y_np.max():.4f}")
    
    # Check for constant features
    constant_features = np.where(np.std(X_np, axis=0) == 0)[0]
    if len(constant_features) > 0:
        print(f"Warning: {len(constant_features)} constant features found. Removing them...")
        X_np = np.delete(X_np, constant_features, axis=1)
        print(f"Features after removing constants: {X_np.shape}")


    try:
        print("\n--- Training Linear Regression ---")
        linear_model = LinearRegression(n_iterations=1000, learning_rate=0.001, verbose=True)
        linear_model.fit(X_np, y_np)
        
        # Calculate training metrics
        train_pred = linear_model.predict(X_np)
        train_mse = np.mean((train_pred - y_np) ** 2)
        train_rmse = np.sqrt(train_mse)
        print(f"Linear Regression - Training RMSE: {train_rmse:.4f}")
        
        with open(os.path.join(MODEL_DIR, 'regression_model1.pkl'), 'wb') as f:
            pickle.dump(linear_model, f)
        print("Linear Regression model saved.")

        print("\n--- Training Polynomial Regression (Degree 1) ---")
        poly_features = PolynomialFeatures(degree=1)  # Back to degree 1 for stability
        X_poly = poly_features.fit_transform(X_np)
        print(f"Polynomial features shape: {X_poly.shape}")
        
        # Limit features to prevent numerical explosion
        if X_poly.shape[1] > 100:
            print(f"Too many features ({X_poly.shape[1]}), selecting top 100 by variance")
            feature_vars = np.var(X_poly, axis=0)
            top_features = np.argsort(feature_vars)[-100:]
            X_poly = X_poly[:, top_features]
            print(f"Reduced to {X_poly.shape[1]} features")
        
        poly_model = LinearRegression(n_iterations=1000, learning_rate=0.0001, verbose=True)
        poly_model.fit(X_poly, y_np)
        
        # Calculate training metrics
        poly_train_pred = poly_model.predict(X_poly)
        poly_train_mse = np.mean((poly_train_pred - y_np) ** 2)
        poly_train_rmse = np.sqrt(poly_train_mse)
        print(f"Polynomial Regression - Training RMSE: {poly_train_rmse:.4f}")
        
        poly_model_package = {'transformer': poly_features, 'model': poly_model}
        with open(os.path.join(MODEL_DIR, 'regression_model2.pkl'), 'wb') as f:
            pickle.dump(poly_model_package, f)
        print("Polynomial Regression model saved.")


        print("\n--- Training Ridge Regression ---")
        # Use a reasonable default alpha instead of expensive cross-validation
        final_ridge_model = RidgeRegression(alpha=1.0, n_iterations=1000, learning_rate=0.001, verbose=True)
        final_ridge_model.fit(X_np, y_np)
        
        # Calculate training metrics
        ridge_train_pred = final_ridge_model.predict(X_np)
        ridge_train_mse = np.mean((ridge_train_pred - y_np) ** 2)
        ridge_train_rmse = np.sqrt(ridge_train_mse)
        print(f"Ridge Regression - Training RMSE: {ridge_train_rmse:.4f}")
        
        with open(os.path.join(MODEL_DIR, 'regression_model3.pkl'), 'wb') as f:
            pickle.dump(final_ridge_model, f)
        print("Ridge Regression model saved.")

        print("\n--- Training Lasso Regression ---")
        # Use a reasonable default alpha instead of expensive cross-validation
        final_lasso_model = LassoRegression(alpha=0.1, n_iterations=1000, learning_rate=0.001, verbose=True)
        final_lasso_model.fit(X_np, y_np)
        
        # Calculate training metrics
        lasso_train_pred = final_lasso_model.predict(X_np)
        lasso_train_mse = np.mean((lasso_train_pred - y_np) ** 2)
        lasso_train_rmse = np.sqrt(lasso_train_mse)
        print(f"Lasso Regression - Training RMSE: {lasso_train_rmse:.4f}")
        
        with open(os.path.join(MODEL_DIR, 'regression_model4.pkl'), 'wb') as f:
            pickle.dump(final_lasso_model, f)
        print("Lasso Regression model saved.")

        # Choose best model based on training RMSE
        model_scores = {
            'Linear': train_rmse,
            'Polynomial': poly_train_rmse,
            'Ridge': ridge_train_rmse,
            'Lasso': lasso_train_rmse
        }
        
        best_model_name = min(model_scores, key=model_scores.get)
        print(f"\n--- Best Model: {best_model_name} (RMSE: {model_scores[best_model_name]:.4f}) ---")
        
        # Save the best model as final
        if best_model_name == 'Ridge':
            final_model = final_ridge_model
        elif best_model_name == 'Lasso':
            final_model = final_lasso_model
        elif best_model_name == 'Polynomial':
            final_model = poly_model_package
        else:
            final_model = linear_model
            
        with open(os.path.join(MODEL_DIR, 'regression_model_final.pkl'), 'wb') as f:
            pickle.dump(final_model, f)
        print(f"Best model ({best_model_name}) saved as regression_model_final.pkl")

        print("\n=== MODEL TRAINING COMPLETE ===")
        print("Model Performance Summary:")
        for model_name, score in model_scores.items():
            print(f"  {model_name}: RMSE = {score:.4f}")
            
    except Exception as e:
        print(f"Error during model training: {e}")
        print("Training failed. Please check the data and try again.")
        raise
