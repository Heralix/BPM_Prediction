import matplotlib.pyplot as plt
import numpy as np 
import pandas as pd 
import seaborn as sns 
from sklearn import manifold
import plotly.express as px
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import PolynomialFeatures
#visualizing using tsne
df = pd.read_csv("../input/train_kfold.csv")
df.columns

features = [f for f in df.drop(["BeatsPerMinute"], axis =1 ).columns.tolist() if f not in ("id","fold","bins")]
features
X =df[features]
y=df["bins"]

tsne = manifold.TSNE(n_components=2, random_state=42)
transformed_data = tsne.fit_transform(X[:10000])

tsne_df = pd.DataFrame(
    np.column_stack( (transformed_data, y[:10000])),
    columns = ["X" , "y" , "bins"]
)

tsne_df["bins"] = tsne_df["bins"].astype(str)

tsne_df

grid = sns.FacetGrid(tsne_df , hue = "bins" , height  =8)
grid .map(plt.scatter , "X" , "y").add_legend()

px.scatter(tsne_df , x="X" , y="y" , color = "bins")

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df[features])

scaled_df = pd.DataFrame(scaled_data , columns=features)
scaled_df["BeatsPerMinute"] = df["BeatsPerMinute"]
scaled_df["bins"] = df["bins"]

scaled_df

scaled_df[features].var()

for col in features :
    sns.histplot(scaled_df , x = col )
    plt.title(col)
    plt.show()


for col in features :
    sns.boxplot(scaled_df , x = col )
    plt.title(col)
    plt.show()
    
scaled_df.corr()
sample_df = scaled_df.sample(frac = .1).reset_index(drop=True)

for col in features:
    sns.scatterplot(sample_df , x=col ,y = sample_df["BeatsPerMinute"],hue = "bins")
    plt.title(f"{col} vs BeatsPerMinute")
    plt.show()

df.describe()



#exploring polynomial features
poly = PolynomialFeatures(degree =2 , include_bias=False)
X_poly = poly.fit_transform(df [features])

poly.get_feature_names_out(features)
poly_df = pd.DataFrame(
    data = X_poly,
    columns=poly.get_feature_names_out(features)
)

poly_df["BeatsPerMinute"] = df["BeatsPerMinute"]
poly_df["bins"] = df["bins"]
corr_matrix=poly_df.corr()

top_10_features = corr_matrix["BeatsPerMinute"].abs().sort_values(ascending=False) .head(21)
top_10_features