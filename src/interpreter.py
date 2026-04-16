import shap
import matplotlib.pyplot as plt

def explain_model(model, X_test):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    # Generate Summary Plot
    plt.figure()
    shap.summary_plot(shap_values, X_test, show=False)
    plt.savefig('models/feature_importance.png')
    print("SHAP Plot saved to models/feature_importance.png")