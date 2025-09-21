# apps/iris/iris_model.py
# 모델 준비 (최초 1회 실행) --> 1회 실행을 통한 iris/model.pkl 생성 및 model.pkl 추론 활용 
#from sklearn.datasets import load_iris
#from sklearn.linear_model import LogisticRegression
#import pickle
#iris = load_iris()
#model = LogisticRegression(max_iter=200)
#model.fit(iris.data, iris.target)
#with open('apps/iris/model.pkl', 'wb') as f:
#    pickle.dump(model, f)
# 함수화를 통한 model.pkl 수시 생성
import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import os
def train_and_save_model():
    # 데이터 로드
    iris = load_iris()
    X = iris.data
    y = iris.target
    # 데이터 분할
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    # 모델 학습
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    # 모델 저장
    if not os.path.exists('apps/iris'):
        os.makedirs('apps/iris')
    joblib.dump(model, 'apps/iris/model.pkl')
    print("Iris model trained and saved to apps/iris/model.pkl")
if __name__ == '__main__':
    train_and_save_model()
