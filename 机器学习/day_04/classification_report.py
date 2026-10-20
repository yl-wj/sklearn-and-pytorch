from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification


X,y = make_classification(n_samples=1000,n_features=20,n_classes=2,random_state=42)

x_train,x_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

model = LogisticRegression()
model.fit(x_train,y_train)

y_pred = model.predict(x_test)

report = classification_report(y_test,y_pred,target_names=None)
print(report)
