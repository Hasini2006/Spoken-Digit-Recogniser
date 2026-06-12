import numpy as np
from utils import KMeans

class GaussianMixtureModel:
    def __init__(self, n_components=2, max_iter=100, tol=1e-6, random_state=42):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

        self.pi = None
        self.mu = None
        self.sigma = None
        self.log_likelihood_history = []

    def _ensure_2d(self, X):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X

    def _initialize_parameters(self, X):
        X = self._ensure_2d(X)
        n_samples, n_features = X.shape
        kmeans = KMeans(n_clusters=self.n_components, max_iter=20, random_state=self.random_state)
        kmeans.fit(X)
        
        self.mu = kmeans.centroids.copy()
        self.pi = np.ones(self.n_components) / self.n_components
        labels = kmeans.predict(X)
        self.sigma = np.zeros((self.n_components, n_features, n_features))
        
        for k in range(self.n_components):
            cluster_points = X[labels == k]
            if len(cluster_points) > 1:
                self.sigma[k] = np.cov(cluster_points, rowvar=False) + 1e-3 * np.eye(n_features)
            else:
                self.sigma[k] = np.cov(X, rowvar=False) + 1e-3 * np.eye(n_features)

    def _log_gaussian_pdf(self, X, mu, sigma):
        n_features = X.shape[1]
        
        sign, log_det = np.linalg.slogdet(sigma)
        if sign <= 0:
            sigma = sigma + 1e-3 * np.eye(n_features)
            sign, log_det = np.linalg.slogdet(sigma)
            
        inv = np.linalg.inv(sigma)
        diff = X - mu
        mahal = np.sum(diff @ inv * diff, axis=1)
        return -0.5 * (n_features * np.log(2 * np.pi) + log_det + mahal)

    def _e_step(self, X):
        X = self._ensure_2d(X)
        n_samples = X.shape[0]
        log_gamma = np.zeros((n_samples, self.n_components))
        
        for k in range(self.n_components):
            log_gamma[:, k] = np.log(self.pi[k] + 1e-12) + self._log_gaussian_pdf(X, self.mu[k], self.sigma[k])
            
        log_gamma_max = log_gamma.max(axis=1, keepdims=True)
        shifted = np.exp(log_gamma - log_gamma_max)
        responsibilities = shifted / (shifted.sum(axis=1, keepdims=True) + 1e-12)
        
        return responsibilities

    def _m_step(self, X, responsibilities):
        n_samples, n_features = X.shape
        Nk = responsibilities.sum(axis=0) + 1e-12
        
        self.pi = Nk / n_samples
        self.mu = (responsibilities.T @ X) / Nk[:, None]
        
        self.sigma = np.zeros((self.n_components, n_features, n_features))
        for k in range(self.n_components):
            diff = X - self.mu[k]
            weighted = responsibilities[:, k][:, None] * diff
            self.sigma[k] = (weighted.T @ diff) / Nk[k]
            self.sigma[k] += 1e-3 * np.eye(n_features)

    def _compute_log_likelihood(self, X):
        X = self._ensure_2d(X)
        n_samples = X.shape[0]
        log_probs = np.zeros((n_samples, self.n_components))

        for k in range(self.n_components):
            log_probs[:, k] = np.log(self.pi[k] + 1e-12) + self._log_gaussian_pdf(X, self.mu[k], self.sigma[k])

        log_max = log_probs.max(axis=1, keepdims=True)
        return np.sum(log_max.squeeze() + np.log(np.exp(log_probs - log_max).sum(axis=1) + 1e-12))

    def fit(self, X):
        X = self._ensure_2d(X)
        self._initialize_parameters(X)
        prev_log_likelihood = None

        for _ in range(self.max_iter):
            responsibilities = self._e_step(X)
            self._m_step(X, responsibilities)
            log_likelihood = self._compute_log_likelihood(X)
            self.log_likelihood_history.append(log_likelihood)
            
            if prev_log_likelihood is not None and abs(log_likelihood - prev_log_likelihood) < self.tol:
                break
            prev_log_likelihood = log_likelihood

        return self

    def score(self, X):
        X = self._ensure_2d(X)
        return self._compute_log_likelihood(X) / X.shape[0]