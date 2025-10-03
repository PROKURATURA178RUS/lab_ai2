
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
  

data = pd.DataFrame({
    "friends_meetings": [2, 1, 4, 3, 5, 4, 1, 0, 2, 3],
    "study_hours"     : [3, 1, 5, 6, 14, 8, 3, 5, 1, 0],
    "labels"          : ["успел","успел","не успел","успел","не успел","успел","успел","не успел","успел","успел"]
})

print("Таблица данных:")
print(data)


X = data[["friends_meetings", "study_hours"]].values
y = data["labels"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# KNN
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_test)
print("KNN Accuracy:", accuracy_score(y_test, y_pred_knn))

# Decision Tree
tree = DecisionTreeClassifier()
tree.fit(X_train, y_train)
y_pred_tree = tree.predict(X_test)
print("Decision Tree Accuracy:", accuracy_score(y_test, y_pred_tree))

# Сравнение разных k
print("\nСравнение точности при разных k:")
for k in [1, 3, 5, 7]:
    knn_loop = KNeighborsClassifier(n_neighbors=k)
    knn_loop.fit(X_train, y_train)
    y_pred_loop = knn_loop.predict(X_test)
    print(f"K={k}, accuracy={accuracy_score(y_test, y_pred_loop):.2f}")


X_vis = data[["friends_meetings", "study_hours"]].values
y_vis = data["labels"].map({'успел': 0, 'не успел': 1}).values

# Рисуем scatter 
for grade, color in [(0, "green"), (1, "red")]:
    mask = y_vis == grade
    plt.scatter(
        X_vis[mask, 0],
        X_vis[mask, 1],
        c=color,
        s=150,               
        label="Успел" if grade == 0 else "Не успел",
        edgecolors="k"
    )

plt.xlabel("Встречи с друзьями")
plt.ylabel("Часы учебы")
plt.title("Распределение студентов: успел / не успел")
plt.legend()
plt.grid(True)
plt.show()
