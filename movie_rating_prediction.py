import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import pickle


df = pd.read_csv("IMDb Movies India.csv", encoding='latin1')

print(df.head())

print(df.info())

print(df.isnull().sum())


df = df.dropna(subset=['Rating'])

df['Genre'] = df['Genre'].fillna('Unknown')
df['Director'] = df['Director'].fillna('Unknown')
df['Actor 1'] = df['Actor 1'].fillna('Unknown')
df['Actor 2'] = df['Actor 2'].fillna('Unknown')
df['Actor 3'] = df['Actor 3'].fillna('Unknown')


features = ['Genre', 'Director', 'Actor 1', 'Actor 2', 'Actor 3']

X = df[features]
y = df['Rating']


label_encoders = {}

for column in X.columns:
    le = LabelEncoder()
    X[column] = le.fit_transform(X[column].astype(str))
    label_encoders[column] = le


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)


y_pred = model.predict(X_test)


mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)


print("\nModel Evaluation - movie_rating_prediction.py:71")

print("MAE : - movie_rating_prediction.py:73", mae)
print("MSE : - movie_rating_prediction.py:74", mse)
print("RMSE : - movie_rating_prediction.py:75", rmse)
print("R2 Score : - movie_rating_prediction.py:76", r2)


sample_movie = pd.DataFrame({
    'Genre': ['Action'],
    'Director': ['Rajkumar Hirani'],
    'Actor 1': ['Aamir Khan'],
    'Actor 2': ['Kareena Kapoor'],
    'Actor 3': ['R. Madhavan']
})


for column in sample_movie.columns:

    encoder = label_encoders[column]

    value = sample_movie[column][0]

    if value in encoder.classes_:
        sample_movie[column] = encoder.transform(sample_movie[column])
    else:
        sample_movie[column] = 0


predicted_rating = model.predict(sample_movie)

print("\nPredicted Movie Rating : - movie_rating_prediction.py:102", predicted_rating[0])


with open("movie_rating_model.pkl", "wb") as file:
    pickle.dump(model, file)


print("\nModel Saved Successfully - movie_rating_prediction.py:109")