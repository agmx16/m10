import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import *

iris = load_iris()
X, y = iris.data, iris.target

a, b, c, d = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
sc = StandardScaler()
a, b = sc.fit_transform(a), sc.transform(b)

m = SVC(kernel='rbf', C=1, gamma='auto', random_state=42).fit(a, c)
p = m.predict(b)

print("Accuracy:", accuracy_score(d, p)*100, "%")
print("Confusion Matrix:\n", confusion_matrix(d, p))
print(classification_report(d, p, target_names=iris.target_names))

sns.heatmap(confusion_matrix(d, p), annot=True, fmt='d', cmap='Blues')
plt.show()

# Decision boundary
X = iris.data[:, :2]
a, b, c, d = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
sc = StandardScaler()
a, b = sc.fit_transform(a), sc.transform(b)

m = SVC(kernel='rbf', C=1, gamma='auto').fit(a, c)
x, z = np.meshgrid(np.arange(a[:,0].min()-1, a[:,0].max()+1, .02),
                   np.arange(a[:,1].min()-1, a[:,1].max()+1, .02))
Z = m.predict(np.c_[x.ravel(), z.ravel()]).reshape(x.shape)

plt.contourf(x, z, Z, alpha=.3, cmap='coolwarm')
plt.scatter(a[:,0], a[:,1], c=c, cmap='coolwarm')
plt.title("SVM Decision Boundary")
plt.show()
