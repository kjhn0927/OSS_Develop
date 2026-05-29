import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("데이터셋을 로드합니다...")
data = load_breast_cancer()
X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"데이터 분리 완료: 학습용 {len(X_train)}개, 테스트용 {len(X_test)}개")

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
print("모델 학습이 완료되었습니다.")

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"모델 예측 정확도: {accuracy * 100:.2f}%")