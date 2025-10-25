import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


df = pd.read_csv("mall_customer.csv")


X = df[['Annual Income (k$)', 'Spending Score (1-100)']]


kmeans = KMeans(n_clusters=3, random_state=0)
kmeans.fit(X)


df['Cluster'] = kmeans.labels_


plt.scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'], 
            c=df['Cluster'], cmap='viridis')


centers = kmeans.cluster_centers_
plt.scatter(centers[:, 0], centers[:, 1], 
            c='red', s=200, alpha=0.7, marker='X', label='Centroids')

plt.title('Simple K-Means Clustering')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1–100)')
plt.legend()
plt.show()
