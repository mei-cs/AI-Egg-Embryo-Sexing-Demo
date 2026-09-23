# -*- coding: utf-8 -*-
"""
分类器封装：StandardScaler + SVM(RBF)
配置与 CSDN 文献一致（RBF 核），通过网格搜索确定 C 与 gamma；
class_weight='balanced' 应对公母样本量不均衡；probability=True 输出后验概率。
"""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class EggSexClassifier:
    """鸡蛋胚胎性别分类器（1=母胚F, 0=公胚M）。"""

    def __init__(self, C: float = 10, gamma="scale", probability: bool = True,
                 kernel: str = "rbf"):
        self.C = C
        self.gamma = gamma
        self.probability = probability
        self.kernel = kernel
        self.model = self._build()

    def _build(self) -> Pipeline:
        extra = {"degree": 3} if self.kernel == "poly" else {}
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel=self.kernel, C=self.C, gamma=self.gamma,
                        class_weight="balanced", probability=self.probability,
                        random_state=42, **extra)),
        ])

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)
