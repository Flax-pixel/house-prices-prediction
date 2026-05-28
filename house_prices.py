import pandas as pd 
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_squared_error


df = pd.read_csv('train.csv')
df = df.drop(['Id' , 'PoolQC', 'MiscFeature', 'Alley'], axis = 1)
# fill numerical nulls with median
num_cols = df.select_dtypes(include='number').columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

# fill categorical nulls with 'None'
cat_cols = df.select_dtypes(include=['object', 'str']).columns
df[cat_cols] = df[cat_cols].fillna('None')
df['TotalSF'] = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']
df['TotalBathrooms'] = df['FullBath'] + df['HalfBath'] + df['BsmtFullBath'] + df['BsmtHalfBath']
df['HouseAge'] = df['YrSold'] - df['YearBuilt']
df['RemodAge'] = df['YrSold'] - df['YearRemodAdd']
df['Qual_SF'] = df['OverallQual'] * df['TotalSF']
#------convert categorical to numerical
df = pd.get_dummies(df, drop_first=True)
df = df.dropna()

#-------splitting----
X = df.drop('SalePrice', axis = 1)
y = df['SalePrice']

X_train, X_test , y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

#---------scaling------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#---------model training----
model = XGBRegressor(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    random_state=42
)
model.fit(X_train, y_train)
print("Model trained.")

#-------evaluation--------
predictions = model.predict(X_test)
print(f'\nR2 Score: {r2_score(y_test, predictions):.2f}')
print(f'\nMSE: {mean_squared_error(y_test, predictions):.2f}')
print(f'RMSE: ${np.sqrt(mean_squared_error(y_test, predictions)):,.0f}')

