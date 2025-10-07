#!/usr/bin/env python3
"""
Example usage of the Advanced Linear Regression module.

This script demonstrates how to use the advanced_linear_regression module
as a drop-in replacement for scikit-learn's LinearRegression with additional features.
"""

import numpy as np
from sklearn.datasets import make_regression, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt

# Import our custom module
from advanced_linear_regression import (
    AdvancedLinearRegression, 
    create_model,
    SGDOptimizer, 
    AdamOptimizer
)

def compare_with_sklearn():
    """Compare our implementation with scikit-learn models."""
    
    print("="*80)
    print("ADVANCED LINEAR REGRESSION - COMPARISON WITH SCIKIT-LEARN")
    print("="*80)
    
    # Generate synthetic data
    X, y = make_regression(n_samples=1000, n_features=20, noise=10, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Train: {X_train_scaled.shape[0]}, Test: {X_test_scaled.shape[0]}")
    print()
    
    # Test different configurations
    configurations = [
        ("Basic Linear Regression", AdvancedLinearRegression(optimizer='adam', regularization='none')),
        ("Ridge Regression", AdvancedLinearRegression(optimizer='adam', regularization='l2', alpha=0.1)),
        ("Lasso Regression", AdvancedLinearRegression(optimizer='adam', regularization='l1', alpha=0.1)),
        ("ElasticNet", AdvancedLinearRegression(optimizer='adam', regularization='elasticnet', alpha=0.1)),
        ("SGD with Momentum", AdvancedLinearRegression(optimizer='sgd', regularization='l2', alpha=0.1)),
        ("RMSprop", AdvancedLinearRegression(optimizer='rmsprop', regularization='l2', alpha=0.1)),
        ("AdaGrad", AdvancedLinearRegression(optimizer='adagrad', regularization='l2', alpha=0.1)),
        ("Adamax", AdvancedLinearRegression(optimizer='adamax', regularization='l2', alpha=0.1)),
    ]
    
    # Compare with scikit-learn
    sklearn_models = [
        ("Sklearn LinearRegression", LinearRegression()),
        ("Sklearn Ridge", Ridge(alpha=0.1)),
        ("Sklearn Lasso", Lasso(alpha=0.1)),
    ]
    
    results = []
    
    print("TRAINING CUSTOM MODELS:")
    print("-" * 50)
    
    for name, model in configurations:
        print(f"Training {name}...", end=" ")
        model.fit(X_train_scaled, y_train, verbose=False)
        
        train_score = model.score(X_train_scaled, y_train)
        test_score = model.score(X_test_scaled, y_test)
        
        results.append({
            'name': name,
            'train_r2': train_score,
            'test_r2': test_score,
            'type': 'custom'
        })
        
        print(f"Train R²: {train_score:.4f}, Test R²: {test_score:.4f}")
    
    print("\nTRAINING SCIKIT-LEARN MODELS:")
    print("-" * 50)
    
    for name, model in sklearn_models:
        print(f"Training {name}...", end=" ")
        model.fit(X_train_scaled, y_train)
        
        train_score = model.score(X_train_scaled, y_train)
        test_score = model.score(X_test_scaled, y_test)
        
        results.append({
            'name': name,
            'train_r2': train_score,
            'test_r2': test_score,
            'type': 'sklearn'
        })
        
        print(f"Train R²: {train_score:.4f}, Test R²: {test_score:.4f}")
    
    # Display results summary
    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    
    # Sort by test R² score
    results.sort(key=lambda x: x['test_r2'], reverse=True)
    
    print(f"{'Rank':<4} {'Model':<25} {'Type':<8} {'Train R²':<10} {'Test R²':<10}")
    print("-" * 65)
    
    for i, result in enumerate(results, 1):
        print(f"{i:<4} {result['name']:<25} {result['type']:<8} "
              f"{result['train_r2']:<10.4f} {result['test_r2']:<10.4f}")
    
    # Find best custom model
    custom_results = [r for r in results if r['type'] == 'custom']
    best_custom = max(custom_results, key=lambda x: x['test_r2'])
    
    print(f"\n🏆 Best Custom Model: {best_custom['name']} (R² = {best_custom['test_r2']:.4f})")
    
    return results


def demonstrate_optimizers():
    """Demonstrate different optimizers on the same problem."""
    
    print("\n" + "="*80)
    print("OPTIMIZER COMPARISON")
    print("="*80)
    
    # Load diabetes dataset
    from sklearn.datasets import load_diabetes
    data = load_diabetes()
    X, y = data.data, data.target
    
    # Split and scale data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    optimizers = ['sgd', 'adagrad', 'rmsprop', 'adam', 'adamax']
    results = []
    
    for opt_name in optimizers:
        print(f"Testing {opt_name.upper()}...", end=" ")
        
        model = AdvancedLinearRegression(
            optimizer=opt_name,
            regularization='l2',
            alpha=0.1,
            max_iter=1000,
            early_stopping=True,
            verbose=False
        )
        
        model.fit(X_train_scaled, y_train)
        score = model.score(X_test_scaled, y_test)
        results.append((opt_name, score))
        
        print(f"R² = {score:.4f}")
    
    # Sort by performance
    results.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\nOptimizer Rankings:")
    for i, (opt, score) in enumerate(results, 1):
        print(f"{i}. {opt.upper()}: {score:.4f}")


def demonstrate_early_stopping():
    """Demonstrate early stopping functionality."""
    
    print("\n" + "="*80)
    print("EARLY STOPPING DEMONSTRATION")
    print("="*80)
    
    # Generate data with some noise
    X, y = make_regression(n_samples=500, n_features=10, noise=15, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Model with early stopping
    model = AdvancedLinearRegression(
        optimizer='adam',
        regularization='l2',
        alpha=0.01,
        max_iter=2000,
        early_stopping=True,
        patience=50,
        verbose=True
    )
    
    print("Training with early stopping...")
    model.fit(X_train_scaled, y_train, X_val_scaled, y_val)
    
    print(f"\nFinal Results:")
    print(f"Training iterations: {model.n_iter_}")
    print(f"Train R²: {model.score(X_train_scaled, y_train):.4f}")
    print(f"Validation R²: {model.score(X_val_scaled, y_val):.4f}")
    print(f"Test R²: {model.score(X_test_scaled, y_test):.4f}")


def demonstrate_convenience_functions():
    """Demonstrate convenience functions."""
    
    print("\n" + "="*80)
    print("CONVENIENCE FUNCTIONS DEMONSTRATION")
    print("="*80)
    
    # Generate data
    X, y = make_regression(n_samples=200, n_features=5, noise=5, random_state=42)
    
    # Using create_model function
    models = [
        create_model('adam', 'none'),
        create_model('sgd', 'l2', alpha=0.1),
        create_model('adam', 'elasticnet', alpha=0.01),
    ]
    
    for i, model in enumerate(models, 1):
        print(f"Model {i}: {model.optimizer} + {model.regularization}")
        model.fit(X, y, verbose=False)
        score = model.score(X, y)
        print(f"  R² Score: {score:.4f}")
        print()


if __name__ == "__main__":
    # Run all demonstrations
    compare_with_sklearn()
    demonstrate_optimizers()
    demonstrate_early_stopping()
    demonstrate_convenience_functions()
    
    print("\n" + "="*80)
    print("DEMONSTRATION COMPLETE!")
    print("="*80)
    print("\nThe advanced_linear_regression module provides:")
    print("✓ Drop-in replacement for scikit-learn LinearRegression")
    print("✓ 5 different optimizers (SGD, AdaGrad, RMSprop, Adam, Adamax)")
    print("✓ Multiple regularization types (L1, L2, ElasticNet)")
    print("✓ Early stopping and mini-batch training")
    print("✓ Training history tracking")
    print("✓ Comprehensive documentation and type hints")
    print("\nImport and use like any scikit-learn model!")
