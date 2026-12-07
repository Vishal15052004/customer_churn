from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn_preprocessing import get_processed_data
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV

x_train_transformed, x_test_transformed, y_train, y_test, preprocessor = get_processed_data()

# print(x_test_transformed)

#model taining using logistic regression
model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(x_train_transformed,y_train)

#predictions
y_pred= model.predict(x_test_transformed)
y_pred_proba= model.predict_proba(x_test_transformed)[:,1]

#evaluation 
print(classification_report(y_test, y_pred))
print("ROC_AUC_score", roc_auc_score(y_test,y_pred_proba))
print("\n confussionn matrix:")
print(confusion_matrix(y_test,y_pred))

#random forest claassifier
rf_model= RandomForestClassifier(
    n_estimators=200,
    class_weight='balanced',
    random_state=42
)
rf_model.fit(x_train_transformed,y_train)

#prediction
rf_y_pred=rf_model.predict(x_test_transformed)
rf_y_pred_proba=rf_model.predict_proba(x_test_transformed)[:,1]

#evaluation
print("----Random Forest Classifier Results-----")
print(classification_report(y_test, rf_y_pred))
print("ROC-AUC Score:",roc_auc_score(y_test,rf_y_pred_proba))
print("\nConfusion matrix:")
print(confusion_matrix(y_test,rf_y_pred))


#xgboost imbalance counter technique
#scale_pos_weigth =(majority class count)/(minority class count)
scale_pos_weigth=(y_train==0).sum()/(y_train==1).sum()

xgb_model=XGBClassifier(
    n_estimators=200,
    scale_pos_weigth=scale_pos_weigth,
    eval_metric='logloss',
    random_state=42
)
xgb_model.fit(x_train_transformed,y_train)

#predictions
xgb_y_pred=xgb_model.predict(x_test_transformed)
xgb_y_pred_proba=xgb_model.predict_proba(x_test_transformed)[:,1]

#evaluations
print("-----xgboost model results----")
print(classification_report(y_test,xgb_y_pred))
print("ROC-AUC Score ",roc_auc_score(y_test,xgb_y_pred_proba))
print("\n confusion matrix:")
print(confusion_matrix(y_test,xgb_y_pred))

#hyper parameter 
param_grid={
    'n_estimators':[100,200,300],
    'max_depth':[3,5,7],
    'learning_rate':[0.01,0.1,0.2],
    'scale_pos_weight':[scale_pos_weigth]
}

xgb_base= XGBClassifier(eval_metric='logloss',random_state=42)

grid_search=GridSearchCV(
    estimator=xgb_base,
    param_grid=param_grid,
    scoring='roc_auc',
    cv=5,
    n_jobs=-1,
    verbose=1
)

grid_search.fit(x_train_transformed,y_train)

print("best parameters:", grid_search.best_params_)
print("best ROC-AUC( cross validation):",grid_search.best_score_)

#best model se predict karte hai
best_xgb=grid_search.best_estimator_
best_xgb_pred = best_xgb.predict(x_test_transformed)
best_xgb_proba = best_xgb.predict_proba(x_test_transformed)[:, 1]

print("\n=== Tuned XGBoost Results ===")
print(classification_report(y_test, best_xgb_pred))
print("ROC-AUC Score:", roc_auc_score(y_test, best_xgb_proba))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, best_xgb_pred))

import pickle

with open('best_xgb_model.pkl','wb') as f:
    pickle.dump(best_xgb, f)

with open('preprocessor.pkl','wb')as f:
    pickle.dump(preprocessor , f)

print("model and preprocessor saved")