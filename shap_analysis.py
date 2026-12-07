import pickle 
import shap
from sklearn_preprocessing import get_processed_data
import matplotlib.pyplot as plt

#saved model and preproccessing loaded
with open('best_xgb_model.pkl','rb') as f:
    best_xgb=pickle.load(f)

with open('preprocessor.pkl','rb') as f:
    preprocessor=pickle.load(f)

#processed data load 
x_train_transformed, x_test_transformed, y_train, y_test, preprocessor = get_processed_data()

#feature name 
feature_names=preprocessor.get_feature_names_out()


#SHAP explainer
explainer=shap.TreeExplainer(best_xgb)
shap_values=explainer.shap_values(x_test_transformed)

#summary plot
shap.summary_plot(shap_values,x_test_transformed,feature_names=feature_names, plot_type='bar', show=False)
plt.savefig('shap_feature_interpretation.png', bbox_inches='tight', dpi=300)


