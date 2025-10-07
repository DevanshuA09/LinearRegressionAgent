#!/usr/bin/env python3
"""
AI Regression Agent - Interactive Demo

Demonstrates the intelligent agent's capabilities including:
- Automatic data analysis
- Smart recommendations with reasoning
- Interactive Q&A
- Report generation

Author: Advanced ML Team
Version: 1.0.0
"""

import numpy as np
from sklearn.datasets import load_diabetes, make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from regression_agent import LinearRegressionAgent, quick_analyze


def demo_basic_usage():
    """Demonstrate basic agent usage"""

    print("\n" + "="*90)
    print(" DEMO 1: BASIC AGENT USAGE ".center(90, "="))
    print("="*90)

    # Load dataset
    data = load_diabetes()
    X, y = data.data, data.target

    print(f"\n📦 Loaded Diabetes dataset: {X.shape[0]} samples, {X.shape[1]} features")

    # Create and run agent
    agent = LinearRegressionAgent(verbose=True)
    agent.analyze(X, y)

    # Get explanation
    explanation = agent.explain_recommendation()
    print(explanation)

    # Create model
    model = agent.create_model()

    print("✅ Demo 1 Complete!\n")


def demo_interactive_qa():
    """Demonstrate interactive Q&A capabilities"""

    print("\n" + "="*90)
    print(" DEMO 2: INTERACTIVE Q&A ".center(90, "="))
    print("="*90)

    # Create synthetic dataset with specific characteristics
    X, y = make_regression(n_samples=500, n_features=50,
                          n_informative=20, noise=10, random_state=42)

    # Make some features highly correlated (multicollinearity)
    X[:, 5] = X[:, 0] + np.random.normal(0, 0.1, X.shape[0])
    X[:, 10] = X[:, 1] + np.random.normal(0, 0.1, X.shape[0])

    agent = LinearRegressionAgent(verbose=False)
    agent.analyze(X, y)

    print("\n🤖 AI Agent is ready! Ask me questions about the recommendations.\n")

    # Simulate user questions
    questions = [
        "Why did you choose this optimizer?",
        "Why do I need regularization?",
        "Is there multicollinearity in my data?",
        "Are there outliers in my dataset?",
        "What's your confidence level?",
        "Which features correlate most with the target?"
    ]

    for question in questions:
        print(f"\n{'─'*90}")
        print(f"❓ User: {question}")
        print(f"{'─'*90}")
        answer = agent.answer_question(question)
        print(answer)

    print("\n✅ Demo 2 Complete!\n")


def demo_quick_analyze():
    """Demonstrate quick_analyze convenience function"""

    print("\n" + "="*90)
    print(" DEMO 3: QUICK ANALYZE (ONE-LINER) ".center(90, "="))
    print("="*90)

    # Generate small dataset
    X, y = make_regression(n_samples=100, n_features=5, noise=5, random_state=42)

    print("\n📊 Using quick_analyze() for rapid prototyping...")

    # One-liner analysis + model creation
    agent, model = quick_analyze(X, y, verbose=True)

    # Train model
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model.fit(X_train, y_train, verbose=False)
    score = model.score(X_test, y_test)

    print(f"\n🎯 Model trained! Test R² Score: {score:.4f}")
    print("✅ Demo 3 Complete!\n")


def demo_visualization():
    """Demonstrate data visualization capabilities"""

    print("\n" + "="*90)
    print(" DEMO 4: DATA VISUALIZATION ".center(90, "="))
    print("="*90)

    # Load real dataset
    data = load_diabetes()
    X, y = data.data, data.target

    agent = LinearRegressionAgent(verbose=False)
    agent.analyze(X, y)

    print("\n📊 Generating comprehensive data visualization...")
    agent.visualize_data_characteristics(save_path='results/agent_analysis.png')

    print("✅ Demo 4 Complete!\n")


def demo_report_generation():
    """Demonstrate HTML report generation"""

    print("\n" + "="*90)
    print(" DEMO 5: AUTOMATED REPORT GENERATION ".center(90, "="))
    print("="*90)

    # Create dataset with interesting characteristics
    X, y = make_regression(n_samples=2000, n_features=30,
                          n_informative=15, noise=20, random_state=42)

    # Add some outliers
    outlier_indices = np.random.choice(len(X), size=100, replace=False)
    X[outlier_indices] *= 5

    # Add sparsity
    sparse_mask = np.random.random(X.shape) < 0.3
    X[sparse_mask] = 0

    agent = LinearRegressionAgent(verbose=False)
    agent.analyze(X, y)

    print("\n📄 Generating HTML report with full analysis...")
    agent.generate_report(X, y, output_path='regression_agent_report.html')

    print("✅ Demo 5 Complete!\n")


def demo_complete_workflow():
    """Demonstrate complete end-to-end workflow"""

    print("\n" + "="*90)
    print(" DEMO 6: COMPLETE WORKFLOW ".center(90, "="))
    print("="*90)

    # Load data
    data = load_diabetes()
    X, y = data.data, data.target

    print("\n📦 Step 1: Load Data")
    print(f"   Dataset: {X.shape[0]} samples, {X.shape[1]} features")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

    # Standardize
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    print(f"   Split: Train={len(X_train_scaled)}, Val={len(X_val_scaled)}, Test={len(X_test_scaled)}")

    # Create and analyze with agent
    print("\n🤖 Step 2: AI Agent Analysis")
    agent = LinearRegressionAgent(verbose=True)
    agent.analyze(X_train_scaled, y_train)

    # Get recommendation
    print("\n💡 Step 3: Get Recommendation")
    print(agent.explain_recommendation(detailed=True))

    # Ask questions
    print("❓ Step 4: Interactive Q&A")
    print("\nQuestion: Why this optimizer?")
    print(agent.answer_question("Why did you choose this optimizer?"))

    # Create model
    print("\n🚀 Step 5: Create and Train Model")
    model = agent.create_model()

    model.fit(X_train_scaled, y_train, X_val_scaled, y_val, verbose=False)

    # Evaluate
    print("\n📊 Step 6: Evaluate Performance")
    train_score = model.score(X_train_scaled, y_train)
    val_score = model.score(X_val_scaled, y_val)
    test_score = model.score(X_test_scaled, y_test)

    print(f"   Train R²: {train_score:.4f}")
    print(f"   Val R²:   {val_score:.4f}")
    print(f"   Test R²:  {test_score:.4f}")

    # Generate reports
    print("\n📄 Step 7: Generate Reports")
    agent.generate_report(X_train_scaled, y_train, output_path='complete_workflow_report.html')

    print("\n✅ Complete Workflow Finished!")
    print("="*90)


def demo_comparison_scenarios():
    """Demonstrate agent behavior across different data scenarios"""

    print("\n" + "="*90)
    print(" DEMO 7: AGENT BEHAVIOR ACROSS SCENARIOS ".center(90, "="))
    print("="*90)

    scenarios = [
        {
            'name': 'Small Clean Dataset',
            'params': {'n_samples': 50, 'n_features': 5, 'noise': 1}
        },
        {
            'name': 'Large Dataset',
            'params': {'n_samples': 10000, 'n_features': 20, 'noise': 10}
        },
        {
            'name': 'High-Dimensional (p > n)',
            'params': {'n_samples': 100, 'n_features': 200, 'noise': 5}
        },
        {
            'name': 'Noisy Dataset',
            'params': {'n_samples': 500, 'n_features': 10, 'noise': 50}
        }
    ]

    results = []

    for scenario in scenarios:
        print(f"\n{'─'*90}")
        print(f"📊 Scenario: {scenario['name']}")
        print(f"{'─'*90}")

        # Generate data
        X, y = make_regression(**scenario['params'], random_state=42)

        # Analyze
        agent = LinearRegressionAgent(verbose=False)
        agent.analyze(X, y)
        rec = agent.get_recommendation()

        # Display
        print(f"   Recommended Optimizer:    {rec.optimizer.upper()}")
        print(f"   Recommended Regularization: {rec.regularization.upper()}")
        print(f"   Learning Rate:            {rec.learning_rate}")
        print(f"   Alpha:                    {rec.alpha}")
        print(f"   Confidence:               {rec.confidence_score*100:.0f}%")

        if rec.warnings:
            print(f"\n   ⚠️  Warnings:")
            for warning in rec.warnings:
                print(f"      {warning}")

        results.append({
            'scenario': scenario['name'],
            'optimizer': rec.optimizer,
            'regularization': rec.regularization,
            'confidence': rec.confidence_score
        })

    # Summary table
    print("\n" + "="*90)
    print(" SCENARIO COMPARISON SUMMARY ".center(90))
    print("="*90)
    print(f"{'Scenario':<30} {'Optimizer':<15} {'Regularization':<15} {'Confidence':<10}")
    print("─"*90)

    for result in results:
        print(f"{result['scenario']:<30} {result['optimizer'].upper():<15} "
              f"{result['regularization'].upper():<15} {result['confidence']*100:.0f}%")

    print("\n✅ Demo 7 Complete!\n")


if __name__ == "__main__":
    """Run all demonstrations"""

    print("""
    ╔══════════════════════════════════════════════════════════════════════════════╗
    ║                    🤖 AI REGRESSION AGENT - DEMO SUITE                       ║
    ║                                                                              ║
    ║  This demo showcases the intelligent capabilities of the AI Regression Agent ║
    ╚══════════════════════════════════════════════════════════════════════════════╝
    """)

    try:
        # Run all demos
        demo_basic_usage()
        input("\nPress Enter to continue to Demo 2...")

        demo_interactive_qa()
        input("\nPress Enter to continue to Demo 3...")

        demo_quick_analyze()
        input("\nPress Enter to continue to Demo 4...")

        demo_visualization()
        input("\nPress Enter to continue to Demo 5...")

        demo_report_generation()
        input("\nPress Enter to continue to Demo 6...")

        demo_complete_workflow()
        input("\nPress Enter to continue to Demo 7...")

        demo_comparison_scenarios()

        # Final summary
        print("\n" + "="*90)
        print(" ALL DEMOS COMPLETE! ".center(90, "="))
        print("="*90)
        print("""
        🎉 You've seen the AI Regression Agent's capabilities:

        ✓ Automatic data analysis and characteristic detection
        ✓ Intelligent optimizer and regularization recommendations
        ✓ Natural language explanations for all decisions
        ✓ Interactive Q&A about recommendations
        ✓ Automated visualization generation
        ✓ Comprehensive HTML report generation
        ✓ Adaptive behavior across different data scenarios

        🚀 Ready to use in your projects!

        Import with:
            from regression_agent import LinearRegressionAgent, quick_analyze

        Quick start:
            agent, model = quick_analyze(X, y)
            model.fit(X_train, y_train)
        """)
        print("="*90 + "\n")

    except KeyboardInterrupt:
        print("\n\n⚠️  Demo interrupted by user. Exiting gracefully...")
    except Exception as e:
        print(f"\n\n❌ Error during demo: {e}")
        raise
