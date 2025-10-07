"""
AI-Powered Linear Regression Agent

An intelligent agent that analyzes datasets, recommends optimal configurations,
and provides natural language explanations for regression tasks.

Author: Advanced ML Team
Version: 1.0.0
License: MIT
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_regression
from scipy.stats import pearsonr, spearmanr
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

from advanced_linear_regression import AdvancedLinearRegression

warnings.filterwarnings('ignore')


@dataclass
class DataCharacteristics:
    """Container for dataset characteristics"""
    n_samples: int
    n_features: int
    feature_scales: np.ndarray
    feature_correlations: np.ndarray
    target_correlation: np.ndarray
    has_outliers: bool
    outlier_percentage: float
    is_sparse: bool
    sparsity_level: float
    multicollinearity_detected: bool
    high_correlation_pairs: List[Tuple[int, int, float]]
    condition_number: float
    feature_variance: np.ndarray


@dataclass
class AgentRecommendation:
    """Container for agent recommendations"""
    optimizer: str
    regularization: str
    learning_rate: float
    alpha: float
    reasoning: Dict[str, str]
    confidence_score: float
    warnings: List[str]
    suggestions: List[str]


class LinearRegressionAgent:
    """
    AI-powered agent that analyzes data and recommends optimal
    linear regression configuration with natural language explanations.

    Capabilities:
    - Automatic data characteristic detection
    - Intelligent optimizer and regularization recommendation
    - Natural language explanations for all decisions
    - Interactive Q&A about recommendations
    - Automated report generation with visualizations

    Example:
    --------
    >>> agent = LinearRegressionAgent()
    >>> agent.analyze(X, y)
    >>> recommendation = agent.get_recommendation()
    >>> print(agent.explain_recommendation())
    >>> model = agent.create_model()
    >>> agent.generate_report(X, y, output_path='report.html')
    """

    def __init__(self, verbose: bool = True):
        """
        Initialize the regression agent.

        Parameters:
        -----------
        verbose : bool
            Whether to print analysis progress
        """
        self.verbose = verbose
        self.data_chars: Optional[DataCharacteristics] = None
        self.recommendation: Optional[AgentRecommendation] = None
        self.analysis_complete = False
        self.X_analyzed: Optional[np.ndarray] = None
        self.y_analyzed: Optional[np.ndarray] = None

    def analyze(self, X: np.ndarray, y: np.ndarray) -> DataCharacteristics:
        """
        Analyze dataset characteristics to inform recommendations.

        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Feature matrix
        y : array-like, shape (n_samples,)
            Target values

        Returns:
        --------
        DataCharacteristics
            Detected data characteristics
        """
        if self.verbose:
            print("\n" + "="*80)
            print("🤖 AI REGRESSION AGENT - DATA ANALYSIS")
            print("="*80)

        X = np.array(X)
        y = np.array(y).flatten()

        self.X_analyzed = X
        self.y_analyzed = y

        n_samples, n_features = X.shape

        if self.verbose:
            print(f"\n📊 Dataset Overview:")
            print(f"   • Samples: {n_samples:,}")
            print(f"   • Features: {n_features}")

        # Analyze feature scales
        feature_scales = np.std(X, axis=0)
        scale_variation = np.max(feature_scales) / (np.min(feature_scales) + 1e-10)

        # Feature correlations
        feature_corr = np.corrcoef(X.T)
        np.fill_diagonal(feature_corr, 0)

        # Target correlations
        target_corr = np.array([pearsonr(X[:, i], y)[0] for i in range(n_features)])

        # Detect outliers using IQR method
        Q1 = np.percentile(X, 25, axis=0)
        Q3 = np.percentile(X, 75, axis=0)
        IQR = Q3 - Q1
        outlier_mask = ((X < (Q1 - 1.5 * IQR)) | (X > (Q3 + 1.5 * IQR))).any(axis=1)
        has_outliers = outlier_mask.any()
        outlier_percentage = outlier_mask.sum() / n_samples * 100

        # Detect sparsity
        sparsity_level = np.sum(X == 0) / X.size
        is_sparse = sparsity_level > 0.5

        # Detect multicollinearity
        high_corr_pairs = []
        for i in range(n_features):
            for j in range(i + 1, n_features):
                corr_val = feature_corr[i, j]
                if abs(corr_val) > 0.8:
                    high_corr_pairs.append((i, j, corr_val))

        multicollinearity_detected = len(high_corr_pairs) > 0

        # Condition number (indicates multicollinearity)
        try:
            condition_number = np.linalg.cond(X)
        except:
            condition_number = np.inf

        # Feature variance
        feature_variance = np.var(X, axis=0)

        self.data_chars = DataCharacteristics(
            n_samples=n_samples,
            n_features=n_features,
            feature_scales=feature_scales,
            feature_correlations=feature_corr,
            target_correlation=target_corr,
            has_outliers=has_outliers,
            outlier_percentage=outlier_percentage,
            is_sparse=is_sparse,
            sparsity_level=sparsity_level,
            multicollinearity_detected=multicollinearity_detected,
            high_correlation_pairs=high_corr_pairs,
            condition_number=condition_number,
            feature_variance=feature_variance
        )

        if self.verbose:
            print(f"\n🔍 Data Characteristics:")
            print(f"   • Feature scale variation: {scale_variation:.2f}x")
            print(f"   • Outliers detected: {'Yes' if has_outliers else 'No'} "
                  f"({outlier_percentage:.1f}% of samples)")
            print(f"   • Sparsity: {sparsity_level*100:.1f}% zeros")
            print(f"   • Multicollinearity: {'Yes' if multicollinearity_detected else 'No'} "
                  f"({len(high_corr_pairs)} high-correlation pairs)")
            print(f"   • Condition number: {condition_number:.2e}")

        self.analysis_complete = True
        self._generate_recommendation()

        return self.data_chars

    def _generate_recommendation(self) -> AgentRecommendation:
        """
        Generate intelligent recommendations based on data characteristics.

        Returns:
        --------
        AgentRecommendation
            Recommended configuration with reasoning
        """
        if not self.analysis_complete:
            raise ValueError("Must run analyze() first")

        dc = self.data_chars
        reasoning = {}
        warnings_list = []
        suggestions = []

        # ==================
        # OPTIMIZER SELECTION
        # ==================

        # Small datasets: SGD or Adam
        if dc.n_samples < 1000:
            if dc.n_samples < 100:
                optimizer = 'adam'
                reasoning['optimizer'] = (
                    f"Selected **Adam** optimizer because your dataset is very small "
                    f"({dc.n_samples} samples). Adam's adaptive learning rates and momentum "
                    f"help achieve fast convergence on limited data."
                )
            else:
                optimizer = 'adam'
                reasoning['optimizer'] = (
                    f"Selected **Adam** optimizer for your moderate dataset "
                    f"({dc.n_samples} samples). Adam combines the benefits of momentum and "
                    f"adaptive learning rates, making it robust for mid-sized problems."
                )

        # Sparse data: AdaGrad or Adam
        elif dc.is_sparse:
            optimizer = 'adagrad'
            reasoning['optimizer'] = (
                f"Selected **AdaGrad** optimizer because your data is sparse "
                f"({dc.sparsity_level*100:.1f}% zeros). AdaGrad adapts learning rates "
                f"per-feature, giving infrequent features larger updates - ideal for sparse data."
            )

        # Large datasets: Adam or RMSprop
        elif dc.n_samples > 10000:
            optimizer = 'adam'
            reasoning['optimizer'] = (
                f"Selected **Adam** optimizer for your large dataset "
                f"({dc.n_samples:,} samples). Adam efficiently handles large-scale data "
                f"with mini-batch training and provides fast, stable convergence."
            )

        # Default: Adam (most robust)
        else:
            optimizer = 'adam'
            reasoning['optimizer'] = (
                f"Selected **Adam** optimizer as the robust default choice. "
                f"It combines momentum and adaptive learning rates, working well "
                f"across diverse problem types without extensive tuning."
            )

        # =======================
        # REGULARIZATION SELECTION
        # =======================

        # High multicollinearity: Ridge (L2)
        if dc.multicollinearity_detected or dc.condition_number > 30:
            regularization = 'l2'
            alpha = 0.1 if dc.condition_number > 100 else 0.01
            reasoning['regularization'] = (
                f"Selected **L2 (Ridge)** regularization with α={alpha} because "
                f"multicollinearity was detected. {len(dc.high_correlation_pairs)} feature pairs "
                f"have high correlation (>0.8), and condition number is {dc.condition_number:.1f}. "
                f"Ridge regression shrinks correlated coefficients, improving stability."
            )
            warnings_list.append(
                f"⚠️  High multicollinearity detected (condition number: {dc.condition_number:.1f}). "
                f"Consider removing redundant features."
            )

        # Many features relative to samples: Lasso (L1) for feature selection
        elif dc.n_features > dc.n_samples * 0.5:
            regularization = 'l1'
            alpha = 0.05
            reasoning['regularization'] = (
                f"Selected **L1 (Lasso)** regularization with α={alpha} because you have "
                f"many features ({dc.n_features}) relative to samples ({dc.n_samples}). "
                f"Lasso performs automatic feature selection by driving irrelevant coefficients "
                f"to exactly zero, reducing overfitting risk."
            )
            suggestions.append(
                "💡 Consider examining which features Lasso sets to zero - "
                "this indicates redundant predictors."
            )

        # High feature variance + some correlation: ElasticNet
        elif dc.feature_variance.max() / dc.feature_variance.min() > 100:
            regularization = 'elasticnet'
            alpha = 0.05
            reasoning['regularization'] = (
                f"Selected **ElasticNet** regularization (α={alpha}, l1_ratio=0.5) because "
                f"feature variances span a wide range ({dc.feature_variance.max()/dc.feature_variance.min():.1f}x). "
                f"ElasticNet combines L1 and L2 penalties, balancing feature selection with "
                f"coefficient shrinkage."
            )

        # Clean data: Light or no regularization
        else:
            if dc.n_samples > dc.n_features * 10:
                regularization = 'none'
                alpha = 0.0
                reasoning['regularization'] = (
                    f"Selected **no regularization** because your data is well-behaved: "
                    f"{dc.n_samples} samples for {dc.n_features} features (ratio: "
                    f"{dc.n_samples/dc.n_features:.1f}:1), low multicollinearity, and "
                    f"sufficient data. Standard linear regression should work well."
                )
            else:
                regularization = 'l2'
                alpha = 0.01
                reasoning['regularization'] = (
                    f"Selected **light L2 regularization** (α={alpha}) as a precaution. "
                    f"While data quality is good, mild regularization prevents overfitting "
                    f"without significantly biasing estimates."
                )

        # ======================
        # LEARNING RATE SELECTION
        # ======================

        # Base learning rate on optimizer and data scale
        if optimizer in ['adam', 'adamax', 'rmsprop']:
            learning_rate = 0.001  # Adaptive methods use smaller base rates
            reasoning['learning_rate'] = (
                f"Set learning rate to {learning_rate} for {optimizer.upper()}. "
                f"Adaptive optimizers use smaller base rates because they automatically "
                f"adjust per-parameter learning rates during training."
            )
        else:  # SGD, AdaGrad
            max_scale = dc.feature_scales.max()
            if max_scale > 10:
                learning_rate = 0.001
                reasoning['learning_rate'] = (
                    f"Set learning rate to {learning_rate} because features have large scales "
                    f"(max std: {max_scale:.2f}). Smaller rates prevent gradient explosion. "
                    f"**Recommendation:** Standardize features before training."
                )
                suggestions.append(
                    "💡 Strongly recommend standardizing features (mean=0, std=1) for better convergence."
                )
            else:
                learning_rate = 0.01
                reasoning['learning_rate'] = (
                    f"Set learning rate to {learning_rate} for {optimizer.upper()}. "
                    f"Feature scales are reasonable, allowing a standard learning rate."
                )

        # ======================
        # CONFIDENCE SCORE
        # ======================

        confidence = 0.9

        # Reduce confidence for problematic data
        if dc.condition_number > 100:
            confidence -= 0.15
        if dc.outlier_percentage > 20:
            confidence -= 0.1
            warnings_list.append(
                f"⚠️  {dc.outlier_percentage:.1f}% of samples are outliers. "
                f"Consider outlier removal or robust regression methods."
            )
        if dc.n_samples < 100:
            confidence -= 0.1
            warnings_list.append(
                f"⚠️  Small dataset ({dc.n_samples} samples). Results may have high variance."
            )

        confidence = max(confidence, 0.5)  # Minimum confidence

        self.recommendation = AgentRecommendation(
            optimizer=optimizer,
            regularization=regularization,
            learning_rate=learning_rate,
            alpha=alpha,
            reasoning=reasoning,
            confidence_score=confidence,
            warnings=warnings_list,
            suggestions=suggestions
        )

        if self.verbose:
            print(f"\n💡 Recommendations Generated (Confidence: {confidence*100:.0f}%)")

        return self.recommendation

    def get_recommendation(self) -> AgentRecommendation:
        """
        Get the agent's recommendation.

        Returns:
        --------
        AgentRecommendation
            Configuration recommendation with reasoning
        """
        if self.recommendation is None:
            raise ValueError("Must run analyze() first")
        return self.recommendation

    def explain_recommendation(self, detailed: bool = True) -> str:
        """
        Generate natural language explanation of recommendations.

        Parameters:
        -----------
        detailed : bool
            Whether to include detailed reasoning

        Returns:
        --------
        str
            Natural language explanation
        """
        if self.recommendation is None:
            raise ValueError("Must run analyze() first")

        rec = self.recommendation

        explanation = "\n" + "="*80 + "\n"
        explanation += "🤖 AI AGENT RECOMMENDATION REPORT\n"
        explanation += "="*80 + "\n\n"

        explanation += f"**Confidence Level:** {rec.confidence_score*100:.0f}%\n\n"

        explanation += "📋 RECOMMENDED CONFIGURATION:\n"
        explanation += "-" * 40 + "\n"
        explanation += f"• Optimizer:       {rec.optimizer.upper()}\n"
        explanation += f"• Regularization:  {rec.regularization.upper()}\n"
        explanation += f"• Learning Rate:   {rec.learning_rate}\n"
        explanation += f"• Alpha:           {rec.alpha}\n\n"

        if detailed:
            explanation += "🧠 REASONING:\n"
            explanation += "-" * 40 + "\n\n"

            for key, reason in rec.reasoning.items():
                explanation += f"**{key.replace('_', ' ').title()}:**\n"
                explanation += f"{reason}\n\n"

        if rec.warnings:
            explanation += "⚠️  WARNINGS:\n"
            explanation += "-" * 40 + "\n"
            for warning in rec.warnings:
                explanation += f"{warning}\n"
            explanation += "\n"

        if rec.suggestions:
            explanation += "💡 SUGGESTIONS:\n"
            explanation += "-" * 40 + "\n"
            for suggestion in rec.suggestions:
                explanation += f"{suggestion}\n"
            explanation += "\n"

        explanation += "="*80 + "\n"

        return explanation

    def answer_question(self, question: str) -> str:
        """
        Answer user questions about the recommendation.

        Parameters:
        -----------
        question : str
            User's question

        Returns:
        --------
        str
            Natural language answer
        """
        if self.recommendation is None:
            return "⚠️  Please run analyze() first to get recommendations."

        question_lower = question.lower()
        rec = self.recommendation
        dc = self.data_chars

        # Optimizer questions
        if 'optimizer' in question_lower or 'adam' in question_lower or 'sgd' in question_lower:
            return f"**Question:** {question}\n\n**Answer:** {rec.reasoning.get('optimizer', 'Optimizer reasoning not available.')}"

        # Regularization questions
        elif 'regularization' in question_lower or 'ridge' in question_lower or 'lasso' in question_lower or 'l1' in question_lower or 'l2' in question_lower:
            return f"**Question:** {question}\n\n**Answer:** {rec.reasoning.get('regularization', 'Regularization reasoning not available.')}"

        # Learning rate questions
        elif 'learning rate' in question_lower or 'learning_rate' in question_lower:
            return f"**Question:** {question}\n\n**Answer:** {rec.reasoning.get('learning_rate', 'Learning rate reasoning not available.')}"

        # Data characteristics questions
        elif 'multicollinearity' in question_lower:
            if dc.multicollinearity_detected:
                return (f"**Question:** {question}\n\n**Answer:** Yes, multicollinearity was detected. "
                       f"Found {len(dc.high_correlation_pairs)} pairs of highly correlated features (|r| > 0.8). "
                       f"The condition number is {dc.condition_number:.2f}. High multicollinearity can make "
                       f"coefficient estimates unstable, which is why I recommended regularization.")
            else:
                return (f"**Question:** {question}\n\n**Answer:** No significant multicollinearity detected. "
                       f"Feature correlations are within acceptable ranges (condition number: {dc.condition_number:.2f}).")

        elif 'outlier' in question_lower:
            if dc.has_outliers:
                return (f"**Question:** {question}\n\n**Answer:** Yes, outliers were detected in approximately "
                       f"{dc.outlier_percentage:.1f}% of samples using the IQR method. Outliers can skew "
                       f"coefficient estimates. Consider using robust scaling or removing extreme outliers.")
            else:
                return (f"**Question:** {question}\n\n**Answer:** No significant outliers detected using the IQR method.")

        elif 'sparse' in question_lower or 'sparsity' in question_lower:
            return (f"**Question:** {question}\n\n**Answer:** Your data has {dc.sparsity_level*100:.1f}% zero values. "
                   f"{'This is considered sparse data.' if dc.is_sparse else 'This is not considered sparse.'} "
                   f"Sparse data benefits from optimizers like AdaGrad that adapt learning rates per-feature.")

        elif 'feature' in question_lower and 'correlation' in question_lower:
            top_idx = np.argsort(np.abs(dc.target_correlation))[::-1][:5]
            feature_info = ", ".join([f"Feature {i} (r={dc.target_correlation[i]:.3f})" for i in top_idx])
            return (f"**Question:** {question}\n\n**Answer:** Top 5 features by correlation with target: {feature_info}. "
                   f"Features with higher absolute correlation are likely more predictive.")

        # Confidence questions
        elif 'confidence' in question_lower:
            return (f"**Question:** {question}\n\n**Answer:** My confidence in this recommendation is "
                   f"{rec.confidence_score*100:.0f}%. This is based on data quality factors like multicollinearity "
                   f"({dc.condition_number:.1f}), outliers ({dc.outlier_percentage:.1f}%), and sample size ({dc.n_samples}).")

        # General fallback
        else:
            return (f"**Question:** {question}\n\n**Answer:** I can answer questions about:\n"
                   f"• Optimizer choice (why Adam, SGD, etc.)\n"
                   f"• Regularization selection (why Ridge, Lasso, etc.)\n"
                   f"• Learning rate selection\n"
                   f"• Data characteristics (multicollinearity, outliers, sparsity)\n"
                   f"• Feature correlations\n"
                   f"• Confidence level\n\n"
                   f"Please ask a more specific question, or use explain_recommendation() for full details.")

    def create_model(self, **override_params) -> AdvancedLinearRegression:
        """
        Create a model with recommended configuration.

        Parameters:
        -----------
        **override_params : dict
            Optional parameters to override recommendations

        Returns:
        --------
        AdvancedLinearRegression
            Configured model instance
        """
        if self.recommendation is None:
            raise ValueError("Must run analyze() first")

        rec = self.recommendation

        # Start with recommendations
        params = {
            'optimizer': rec.optimizer,
            'regularization': rec.regularization,
            'learning_rate': rec.learning_rate,
            'alpha': rec.alpha,
            'max_iter': 1000,
            'early_stopping': True,
            'patience': 30,
            'batch_size': min(32, self.data_chars.n_samples // 4) if self.data_chars.n_samples < 200 else 32
        }

        # Override with user params
        params.update(override_params)

        if self.verbose:
            print(f"\n🚀 Creating model with configuration:")
            for key, val in params.items():
                print(f"   • {key}: {val}")

        return AdvancedLinearRegression(**params)

    def visualize_data_characteristics(self, save_path: Optional[str] = None):
        """
        Create visualizations of data characteristics.

        Parameters:
        -----------
        save_path : str, optional
            Path to save figure
        """
        if self.data_chars is None:
            raise ValueError("Must run analyze() first")

        dc = self.data_chars

        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        # 1. Feature correlation heatmap
        ax1 = fig.add_subplot(gs[0:2, 0:2])
        sns.heatmap(dc.feature_correlations, cmap='coolwarm', center=0,
                   square=True, ax=ax1, cbar_kws={'label': 'Correlation'})
        ax1.set_title('Feature Correlation Matrix', fontweight='bold', fontsize=12)

        # 2. Target correlation
        ax2 = fig.add_subplot(gs[0, 2])
        feature_indices = np.arange(dc.n_features)
        colors = ['green' if abs(c) > 0.3 else 'gray' for c in dc.target_correlation]
        ax2.barh(feature_indices, dc.target_correlation, color=colors, alpha=0.7)
        ax2.set_xlabel('Correlation with Target')
        ax2.set_ylabel('Feature Index')
        ax2.set_title('Feature-Target Correlations', fontweight='bold', fontsize=10)
        ax2.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        ax2.grid(axis='x', alpha=0.3)

        # 3. Feature scales
        ax3 = fig.add_subplot(gs[1, 2])
        ax3.bar(feature_indices, dc.feature_scales, alpha=0.7, color='steelblue')
        ax3.set_xlabel('Feature Index')
        ax3.set_ylabel('Standard Deviation')
        ax3.set_title('Feature Scales', fontweight='bold', fontsize=10)
        ax3.grid(axis='y', alpha=0.3)

        # 4. Data quality metrics
        ax4 = fig.add_subplot(gs[2, 0])
        metrics = ['Samples', 'Features', 'Sparsity\n(%)', 'Outliers\n(%)']
        values = [dc.n_samples, dc.n_features, dc.sparsity_level*100, dc.outlier_percentage]
        colors_bars = ['#2ecc71', '#3498db', '#e74c3c' if dc.is_sparse else '#95a5a6',
                      '#e74c3c' if dc.outlier_percentage > 10 else '#95a5a6']
        ax4.bar(metrics, values, color=colors_bars, alpha=0.7)
        ax4.set_ylabel('Value')
        ax4.set_title('Dataset Metrics', fontweight='bold', fontsize=10)
        ax4.grid(axis='y', alpha=0.3)

        # 5. Multicollinearity info
        ax5 = fig.add_subplot(gs[2, 1])
        ax5.axis('off')
        info_text = (
            f"Multicollinearity Analysis\n"
            f"{'='*30}\n\n"
            f"Condition Number: {dc.condition_number:.2f}\n"
            f"Status: {'⚠️ High' if dc.condition_number > 30 else '✓ Low'}\n\n"
            f"High-Correlation Pairs: {len(dc.high_correlation_pairs)}\n"
        )
        if dc.high_correlation_pairs and len(dc.high_correlation_pairs) <= 5:
            info_text += "\nTop correlations:\n"
            for i, j, corr in dc.high_correlation_pairs[:5]:
                info_text += f"  • F{i}-F{j}: {corr:.3f}\n"
        ax5.text(0.1, 0.9, info_text, transform=ax5.transAxes,
                fontsize=9, verticalalignment='top', family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

        # 6. Recommendation summary
        ax6 = fig.add_subplot(gs[2, 2])
        ax6.axis('off')
        if self.recommendation:
            rec = self.recommendation
            rec_text = (
                f"🤖 Agent Recommendation\n"
                f"{'='*30}\n\n"
                f"Optimizer: {rec.optimizer.upper()}\n"
                f"Regularization: {rec.regularization.upper()}\n"
                f"Learning Rate: {rec.learning_rate}\n"
                f"Alpha: {rec.alpha}\n\n"
                f"Confidence: {rec.confidence_score*100:.0f}%\n"
            )
            ax6.text(0.1, 0.9, rec_text, transform=ax6.transAxes,
                    fontsize=9, verticalalignment='top', family='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

        plt.suptitle('🤖 AI Agent - Data Characteristics Analysis',
                    fontsize=14, fontweight='bold', y=0.995)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            if self.verbose:
                print(f"\n💾 Visualization saved to: {save_path}")

        plt.tight_layout()
        plt.show()

    def generate_report(self, X: np.ndarray, y: np.ndarray,
                       output_path: str = 'regression_agent_report.html'):
        """
        Generate comprehensive HTML report with analysis and recommendations.

        Parameters:
        -----------
        X : array-like
            Feature matrix
        y : array-like
            Target values
        output_path : str
            Path for HTML report
        """
        if self.recommendation is None:
            self.analyze(X, y)

        rec = self.recommendation
        dc = self.data_chars

        # Build HTML report
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>AI Regression Agent Report</title>
            <style>
                body {{
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    margin: 40px;
                    background-color: #f5f5f5;
                }}
                .container {{
                    max-width: 1000px;
                    margin: auto;
                    background: white;
                    padding: 30px;
                    border-radius: 10px;
                    box-shadow: 0 2px 10px rgba(0,0,0,0.1);
                }}
                h1 {{
                    color: #2c3e50;
                    border-bottom: 3px solid #3498db;
                    padding-bottom: 10px;
                }}
                h2 {{
                    color: #34495e;
                    margin-top: 30px;
                }}
                .metric {{
                    background: #ecf0f1;
                    padding: 15px;
                    margin: 10px 0;
                    border-radius: 5px;
                    border-left: 4px solid #3498db;
                }}
                .recommendation {{
                    background: #d5f4e6;
                    padding: 20px;
                    margin: 20px 0;
                    border-radius: 5px;
                    border-left: 4px solid #27ae60;
                }}
                .warning {{
                    background: #ffe5e5;
                    padding: 15px;
                    margin: 10px 0;
                    border-radius: 5px;
                    border-left: 4px solid #e74c3c;
                }}
                .suggestion {{
                    background: #fff3cd;
                    padding: 15px;
                    margin: 10px 0;
                    border-radius: 5px;
                    border-left: 4px solid #f39c12;
                }}
                .confidence {{
                    font-size: 24px;
                    font-weight: bold;
                    color: #27ae60;
                    text-align: center;
                    margin: 20px 0;
                }}
                table {{
                    width: 100%;
                    border-collapse: collapse;
                    margin: 20px 0;
                }}
                th, td {{
                    padding: 12px;
                    text-align: left;
                    border-bottom: 1px solid #ddd;
                }}
                th {{
                    background-color: #3498db;
                    color: white;
                }}
                .footer {{
                    margin-top: 40px;
                    text-align: center;
                    color: #7f8c8d;
                    font-size: 12px;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>🤖 AI Regression Agent Report</h1>
                <p><strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

                <div class="confidence">
                    Confidence Level: {rec.confidence_score*100:.0f}%
                </div>

                <h2>📊 Dataset Overview</h2>
                <div class="metric">
                    <strong>Samples:</strong> {dc.n_samples:,}<br>
                    <strong>Features:</strong> {dc.n_features}<br>
                    <strong>Sparsity:</strong> {dc.sparsity_level*100:.1f}%<br>
                    <strong>Outliers:</strong> {dc.outlier_percentage:.1f}%<br>
                    <strong>Condition Number:</strong> {dc.condition_number:.2f}
                </div>

                <h2>💡 Recommended Configuration</h2>
                <div class="recommendation">
                    <table>
                        <tr>
                            <th>Parameter</th>
                            <th>Value</th>
                        </tr>
                        <tr>
                            <td>Optimizer</td>
                            <td><strong>{rec.optimizer.upper()}</strong></td>
                        </tr>
                        <tr>
                            <td>Regularization</td>
                            <td><strong>{rec.regularization.upper()}</strong></td>
                        </tr>
                        <tr>
                            <td>Learning Rate</td>
                            <td><strong>{rec.learning_rate}</strong></td>
                        </tr>
                        <tr>
                            <td>Alpha</td>
                            <td><strong>{rec.alpha}</strong></td>
                        </tr>
                    </table>
                </div>

                <h2>🧠 Reasoning</h2>
        """

        for key, reason in rec.reasoning.items():
            html += f"""
                <div class="metric">
                    <h3>{key.replace('_', ' ').title()}</h3>
                    <p>{reason}</p>
                </div>
            """

        if rec.warnings:
            html += "<h2>⚠️ Warnings</h2>"
            for warning in rec.warnings:
                html += f'<div class="warning">{warning}</div>'

        if rec.suggestions:
            html += "<h2>💡 Suggestions</h2>"
            for suggestion in rec.suggestions:
                html += f'<div class="suggestion">{suggestion}</div>'

        # Feature correlation info
        top_corr_idx = np.argsort(np.abs(dc.target_correlation))[::-1][:10]
        html += """
            <h2>🎯 Top Features (by Target Correlation)</h2>
            <table>
                <tr>
                    <th>Feature Index</th>
                    <th>Correlation</th>
                    <th>Strength</th>
                </tr>
        """

        for idx in top_corr_idx:
            corr_val = dc.target_correlation[idx]
            strength = "Strong" if abs(corr_val) > 0.5 else "Moderate" if abs(corr_val) > 0.3 else "Weak"
            html += f"""
                <tr>
                    <td>Feature {idx}</td>
                    <td>{corr_val:.4f}</td>
                    <td>{strength}</td>
                </tr>
            """

        html += """
            </table>

            <h2>📝 Next Steps</h2>
            <div class="metric">
                <ol>
                    <li>Create model using <code>agent.create_model()</code></li>
                    <li>Consider standardizing features for better convergence</li>
                    <li>Train with validation split for early stopping</li>
                    <li>Monitor training history for overfitting</li>
                    <li>Evaluate on held-out test set</li>
                </ol>
            </div>

            <div class="footer">
                <p>Report generated by AI Regression Agent v1.0.0</p>
                <p>Advanced Linear Regression Framework</p>
            </div>

            </div>
        </body>
        </html>
        """

        with open(output_path, 'w') as f:
            f.write(html)

        if self.verbose:
            print(f"\n📄 Comprehensive report saved to: {output_path}")


# Convenience function
def quick_analyze(X, y, verbose: bool = True) -> Tuple[LinearRegressionAgent, AdvancedLinearRegression]:
    """
    Quick analysis and model creation in one step.

    Parameters:
    -----------
    X : array-like
        Feature matrix
    y : array-like
        Target values
    verbose : bool
        Print analysis details

    Returns:
    --------
    agent : LinearRegressionAgent
        Configured agent
    model : AdvancedLinearRegression
        Recommended model
    """
    agent = LinearRegressionAgent(verbose=verbose)
    agent.analyze(X, y)

    if verbose:
        print(agent.explain_recommendation())

    model = agent.create_model()

    return agent, model


# Export classes and functions
__all__ = [
    'LinearRegressionAgent',
    'DataCharacteristics',
    'AgentRecommendation',
    'quick_analyze'
]
