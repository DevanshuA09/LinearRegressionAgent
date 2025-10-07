# Advanced Linear Regression with AI Agent 🤖

A production-ready Python module that implements advanced linear regression with automatic hyperparameter optimization, featuring multiple optimizers and regularization techniques that can match or exceed scikit-learn's performance. Now includes an **AI-powered agent** that analyzes your data and recommends optimal configurations with natural language explanations!

## Features

### 🚀 **5 Optimization Algorithms**
- **SGD with Momentum**: Classic gradient descent with velocity accumulation
- **AdaGrad**: Adaptive learning rates for sparse data
- **RMSprop**: Exponential moving average of squared gradients
- **Adam**: Adaptive moment estimation with bias correction
- **Adamax**: Adam variant using infinity norm

### 🎯 **Multiple Regularization Types**
- **L1 (Lasso)**: Feature selection through sparsity
- **L2 (Ridge)**: Weight decay for generalization
- **ElasticNet**: Combination of L1 and L2 regularization
- **None**: Standard linear regression

### ⚡ **Advanced Features**
- Mini-batch gradient descent
- Early stopping with validation monitoring
- Gradient clipping for stability
- Comprehensive training history tracking
- Scikit-learn compatible API

### 🤖 **NEW: AI-Powered Agent**
- **Automatic data analysis**: Detects multicollinearity, outliers, sparsity
- **Smart recommendations**: Suggests optimal optimizer + regularization
- **Natural language explanations**: Understands "why" behind each choice
- **Interactive Q&A**: Ask questions about recommendations
- **Auto-report generation**: Creates detailed HTML reports with visualizations
- **Adaptive intelligence**: Adjusts strategy based on data characteristics

## Installation

```bash
# Clone or download the module
# No additional dependencies beyond standard ML libraries
```

**Dependencies:**
- numpy
- pandas
- scikit-learn
- matplotlib (for examples)

## Quick Start

### 🤖 AI Agent (Recommended - Easiest Way!)

```python
from regression_agent import quick_analyze
from sklearn.datasets import load_diabetes

# Load your data
X, y = load_diabetes(return_X_y=True)

# Let AI agent analyze and recommend optimal configuration
agent, model = quick_analyze(X, y)

# AI automatically selected best optimizer, regularization, and parameters!
# Train with recommended configuration
model.fit(X, y)
print(f"R² Score: {model.score(X, y):.4f}")

# Get detailed explanation
print(agent.explain_recommendation())

# Ask questions
print(agent.answer_question("Why did you choose this optimizer?"))

# Generate comprehensive report
agent.generate_report(X, y, output_path='my_report.html')
```

### Basic Usage (Manual Configuration)

```python
from advanced_linear_regression import AdvancedLinearRegression
from sklearn.datasets import make_regression

# Generate sample data
X, y = make_regression(n_samples=100, n_features=10, random_state=42)

# Create and train model
model = AdvancedLinearRegression(optimizer='adam', regularization='l2')
model.fit(X, y)

# Make predictions
predictions = model.predict(X)
score = model.score(X, y)
print(f"R² Score: {score:.4f}")
```

### Using Convenience Functions

```python
from advanced_linear_regression import create_model

# Quick model creation
model = create_model('adam', 'l2', alpha=0.1)
model.fit(X, y)
```

### Advanced Configuration

```python
# Custom optimizer with early stopping
model = AdvancedLinearRegression(
    optimizer='adam',
    regularization='elasticnet',
    alpha=0.01,
    l1_ratio=0.5,
    learning_rate=0.001,
    max_iter=2000,
    early_stopping=True,
    patience=50,
    batch_size=32,
    gradient_clip=1.0,
    random_state=42
)

# Train with validation data for early stopping
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2)
model.fit(X_train, y_train, X_val, y_val)
```

## API Reference

### AdvancedLinearRegression

#### Parameters
- `optimizer` (str or Optimizer): Optimization algorithm ('sgd', 'adagrad', 'rmsprop', 'adam', 'adamax')
- `learning_rate` (float): Learning rate for optimizer (default: 0.01)
- `max_iter` (int): Maximum training iterations (default: 1000)
- `batch_size` (int or None): Batch size for mini-batch training (default: 32)
- `regularization` (str): Type of regularization ('none', 'l1', 'l2', 'elasticnet')
- `alpha` (float): Regularization strength (default: 0.01)
- `l1_ratio` (float): ElasticNet mixing parameter (default: 0.5)
- `early_stopping` (bool): Whether to use early stopping (default: True)
- `patience` (int): Early stopping patience (default: 20)
- `tol` (float): Convergence tolerance (default: 1e-4)
- `gradient_clip` (float or None): Maximum gradient norm for clipping
- `random_state` (int or None): Random state for reproducibility

#### Methods
- `fit(X, y, X_val=None, y_val=None, verbose=True)`: Train the model
- `predict(X)`: Make predictions
- `score(X, y)`: Calculate R² score

#### Attributes
- `coef_`: Estimated coefficients
- `intercept_`: Independent term
- `n_iter_`: Number of training iterations
- `history_`: Training history dictionary

### Optimizer Classes

All optimizers inherit from the base `Optimizer` class and implement:
- `update(params, grads)`: Update parameters using gradients
- `reset()`: Reset optimizer state

Available optimizers:
- `SGDOptimizer`: SGD with momentum
- `AdaGradOptimizer`: Adaptive gradient
- `RMSpropOptimizer`: Root mean square propagation
- `AdamOptimizer`: Adaptive moment estimation
- `AdamaxOptimizer`: Adam with infinity norm

## Examples

### 🤖 AI Agent Examples

#### Full Agent Workflow
```python
from regression_agent import LinearRegressionAgent
from sklearn.model_selection import train_test_split

# Create agent
agent = LinearRegressionAgent(verbose=True)

# Analyze your data
agent.analyze(X, y)

# Get detailed recommendation with reasoning
print(agent.explain_recommendation())

# Interactive Q&A
print(agent.answer_question("Why this regularization?"))
print(agent.answer_question("Are there outliers in my data?"))
print(agent.answer_question("What's your confidence level?"))

# Create model with recommended config
model = agent.create_model()

# Train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model.fit(X_train, y_train)

# Visualize data characteristics
agent.visualize_data_characteristics(save_path='analysis.png')

# Generate comprehensive HTML report
agent.generate_report(X, y, output_path='analysis_report.html')
```

#### Override Agent Recommendations
```python
agent, model = quick_analyze(X, y)

# You can override specific parameters if needed
custom_model = agent.create_model(
    max_iter=2000,  # Override max iterations
    batch_size=64   # Override batch size
)
```

### Comparison with Scikit-Learn

```python
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from advanced_linear_regression import AdvancedLinearRegression

# Create models
sklearn_model = LinearRegression()
custom_model = AdvancedLinearRegression(optimizer='adam', regularization='l2')

# Train both
sklearn_model.fit(X_train, y_train)
custom_model.fit(X_train, y_train)

# Compare performance
sklearn_score = sklearn_model.score(X_test, y_test)
custom_score = custom_model.score(X_test, y_test)

print(f"Sklearn R²: {sklearn_score:.4f}")
print(f"Custom R²: {custom_score:.4f}")
```

### Optimizer Comparison

```python
optimizers = ['sgd', 'adagrad', 'rmsprop', 'adam', 'adamax']
results = []

for opt in optimizers:
    model = AdvancedLinearRegression(optimizer=opt, regularization='l2')
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)
    results.append((opt, score))

# Sort by performance
results.sort(key=lambda x: x[1], reverse=True)
for opt, score in results:
    print(f"{opt.upper()}: {score:.4f}")
```

### Training History Visualization

```python
import matplotlib.pyplot as plt

model = AdvancedLinearRegression(optimizer='adam', max_iter=1000)
model.fit(X_train, y_train, X_val, y_val)

# Plot training history
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(model.history_['train_loss'], label='Train Loss')
plt.plot(model.history_['val_loss'], label='Val Loss')
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.legend()
plt.title('Training History')

plt.subplot(1, 2, 2)
plt.plot(model.history_['train_r2'], label='Train R²')
plt.plot(model.history_['val_r2'], label='Val R²')
plt.xlabel('Iteration')
plt.ylabel('R² Score')
plt.legend()
plt.title('R² History')

plt.tight_layout()
plt.show()
```

## Performance

The module is designed to match or exceed scikit-learn's performance while offering additional flexibility:

- **🤖 AI-powered configuration**: Agent automatically analyzes data and recommends optimal settings
- **Automatic optimizer selection** not available in sklearn
- **Multiple regularization types** in a single model
- **Early stopping** and **mini-batch training**
- **Training history tracking** for analysis
- **Gradient clipping** for numerical stability
- **Natural language explanations**: Understand every decision the agent makes
- **Interactive Q&A**: Ask why specific choices were made

## Mathematical Foundations

### Linear Regression Model
$$\hat{y} = X\theta + \epsilon$$

### Loss Functions
- **MSE**: $\mathcal{L}_{MSE}(\theta) = \frac{1}{2n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$
- **Ridge**: $\mathcal{L}_{Ridge}(\theta) = \mathcal{L}_{MSE}(\theta) + \alpha \lVert\theta\rVert_2^2$
- **Lasso**: $\mathcal{L}_{Lasso}(\theta) = \mathcal{L}_{MSE}(\theta) + \alpha \lVert\theta\rVert_1$
- **ElasticNet**: $\mathcal{L}_{ElasticNet}(\theta) = \mathcal{L}_{MSE}(\theta) + \alpha\rho \lVert\theta\rVert_1 + \frac{\alpha(1-\rho)}{2} \lVert\theta\rVert_2^2$

### Optimizers
Each optimizer implements different update rules for parameter optimization, from simple SGD to sophisticated adaptive methods like Adam.

## Contributing

This is a production-ready module with comprehensive documentation, type hints, and scikit-learn compatibility. The code follows Python best practices and includes extensive examples.

## License

MIT License - feel free to use in your projects!

## Version

Current version: 1.0.0

---

## 🤖 AI Agent Capabilities

The AI Regression Agent is the standout feature that sets this implementation apart:

### What It Does
1. **Analyzes Your Data**
   - Detects multicollinearity (high feature correlations)
   - Identifies outliers using statistical methods
   - Measures data sparsity
   - Calculates condition numbers
   - Evaluates feature-target correlations

2. **Makes Smart Recommendations**
   - Suggests optimal optimizer based on data size and characteristics
   - Recommends regularization type based on multicollinearity and feature count
   - Selects appropriate learning rate based on feature scales
   - Provides confidence scores for all recommendations

3. **Explains Its Reasoning**
   - Natural language explanations for every choice
   - Example: "Selected Adam optimizer because your dataset is large (10,000 samples). Adam efficiently handles large-scale data with mini-batch training..."

4. **Interactive Q&A**
   - Ask: "Why did you choose this optimizer?"
   - Ask: "Is there multicollinearity in my data?"
   - Ask: "What's your confidence level?"
   - Get detailed, data-specific answers

5. **Generates Reports**
   - HTML reports with comprehensive analysis
   - Visualizations of data characteristics
   - Feature importance rankings
   - Model configuration recommendations

### Why It's Unique
**Key Advantage**: Unlike scikit-learn's LinearRegression or any other library, this implementation includes an **AI agent that understands your data** and explains its recommendations in natural language. No more guessing which optimizer or regularization to use - the agent analyzes your specific dataset and tells you exactly what to use and why.
# LinearRegressionAgent
