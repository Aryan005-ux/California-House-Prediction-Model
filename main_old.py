import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

#1.Load the Data
housing=pd.read_csv("housing.csv")

#2.Create a stratified test set based on income category
housing["income_cat"]=pd.cut(housing["median_income"],
                             bins=[0.,1.5,3.0,4.5,6.0,np.inf],
                             labels=[1,2,3,4,5])

split=StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)
for train_index,test_index in split.split(housing,housing["income_cat"]):
    strat_train_set=housing.loc[train_index].drop("income_cat",axis=1)
    strat_test_set=housing.loc[test_index].drop("income_cat",axis=1)


#We will work on the copy of training data
housing=strat_train_set.copy()

#3.Separate predictors and labels
housing_labels=housing["median_house_value"].copy()
housing=housing.drop("median_house_value",axis=1)

#4.Separate numerical and categorical columns
num_attribs=housing.drop("ocean_proximity",axis=1).columns.tolist()
cat_attribs=["ocean_proximity"]

#5.Pipelines
#Numerical pipeline
num_pipeline=Pipeline([
    ("imputer",SimpleImputer(strategy="median")),
    ("scaler",StandardScaler())
])

#Categorical pipeline
cat_pipeline=Pipeline([
    ("onehot",OneHotEncoder(handle_unknown="ignore"))
])

#Full pipeline
full_pipeline=ColumnTransformer([
    ("num",num_pipeline,num_attribs),
    ("cat",cat_pipeline,cat_attribs)
])

#6.Tranform the data
housing_prepared=full_pipeline.fit_transform(housing)
print(housing_prepared)

#7.Train the model

#Linear Regression Model
lin_reg=LinearRegression()
lin_reg.fit(housing_prepared,housing_labels)
lin_preds=lin_reg.predict(housing_prepared)
# lin_rmse=root_mean_squared_error(housing_labels,lin_preds)
# print(f"The root mean square error for Linear Regression is :{lin_rmse}")
lin_rmses=-cross_val_score(
    lin_reg,
    housing_prepared,
    housing_labels,
    scoring="neg_root_mean_squared_error",
    cv=10
)
print(pd.Series(lin_rmses).describe())


#Decision Tree Model
tree_reg=DecisionTreeRegressor()
tree_reg.fit(housing_prepared,housing_labels)
tree_preds=tree_reg.predict(housing_prepared)
# tree_rmse=root_mean_squared_error(housing_labels,tree_preds)
dec_rmses=-cross_val_score(
    tree_reg,
    housing_prepared,
    housing_labels,
    scoring="neg_root_mean_squared_error",
    cv=10
)
# print(f"The root mean square error for Decision Tree is :{tree_rmse}")
print(pd.Series(dec_rmses).describe())


#Random Forest Model
forest_reg=RandomForestRegressor()
forest_reg.fit(housing_prepared,housing_labels)
forest_preds=forest_reg.predict(housing_prepared)
# forest_rmse=root_mean_squared_error(housing_labels,forest_preds)
# print(f"The root mean square error for Random Forest is :{forest_rmse}")
forest_rmses=-cross_val_score(
    forest_reg,
    housing_prepared,
    housing_labels,
    scoring="neg_root_mean_squared_error",
    cv=10
)
print(pd.Series(forest_rmses).describe())

