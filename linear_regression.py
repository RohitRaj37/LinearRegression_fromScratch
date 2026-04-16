import numpy as np

class LinearRegression:
    def __init__(self, lr=0.01, epochs=1000):
        self.lr = lr
        self.epochs = epochs
    
    def fit(self, X, y):
        n, m = X.shape
        self.w = np.zeros(m)
        self.b = 0
        self.losses = []
        
        for _ in range(self.epochs):
            y_pred = np.dot(X, self.w) + self.b
            
            loss = np.mean((y - y_pred) ** 2)
            self.losses.append(loss)
            
            dw = (1/n) * np.dot(X.T, (y_pred - y))
            db = (1/n) * np.sum(y_pred - y)
            
            self.w -= self.lr * dw
            self.b -= self.lr * db
    
    def predict(self, X):
        return np.dot(X, self.w) + self.b