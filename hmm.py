import numpy as np

class DiscreteHiddenMarkovModel:
    def __init__(self, n_states, n_observations, max_iter=50, tol=1e-4):
        self.n_states = n_states
        self.n_observations = n_observations
        self.max_iter = max_iter
        self.tol = tol

        self.log_pi = None
        self.log_A = None
        self.log_B = None

    def _logsumexp(self, a, axis=None):
        a_max = np.max(a, axis=axis, keepdims=True)
        a_max[~np.isfinite(a_max)] = 0
        out = np.log(np.sum(np.exp(a - a_max), axis=axis, keepdims=True)) + a_max
        return np.squeeze(out, axis=axis) if axis is not None else np.squeeze(out)

    def _initialize_parameters(self):
        self.log_pi = np.full(self.n_states, -np.inf)
        self.log_pi[0] = 0.0 
        self.log_A = np.full((self.n_states, self.n_states), -np.inf)
        for i in range(self.n_states):
            if i == self.n_states - 1:
                self.log_A[i, i] = 0.0
            else:
                self.log_A[i, i] = np.log(0.5)
                self.log_A[i, i + 1] = np.log(0.5)
        B = np.random.rand(self.n_states, self.n_observations) + 0.1
        B /= B.sum(axis=1, keepdims=True)
        self.log_B = np.log(B)

    def _forward(self, obs):
        T = len(obs)
        log_alpha = np.full((T, self.n_states), -np.inf)
        
        log_alpha[0] = self.log_pi + self.log_B[:, obs[0]]
        for t in range(1, T):
            for j in range(self.n_states):
                log_alpha[t, j] = self._logsumexp(log_alpha[t - 1] + self.log_A[:, j]) + self.log_B[j, obs[t]]
        return log_alpha

    def _backward(self, obs):
        T = len(obs)
        log_beta = np.full((T, self.n_states), -np.inf)
        log_beta[-1] = 0.0
        for t in range(T - 2, -1, -1):
            for i in range(self.n_states):
                log_beta[t, i] = self._logsumexp(self.log_A[i, :] + self.log_B[:, obs[t + 1]] + log_beta[t + 1, :])
        return log_beta

    def viterbi(self, obs):
        """Finds the most likely sequence of hidden states (Viterbi path)."""
        T = len(obs)
        log_delta = np.full((T, self.n_states), -np.inf)
        psi = np.zeros((T, self.n_states), dtype=int)

        log_delta[0] = self.log_pi + self.log_B[:, obs[0]]

        for t in range(1, T):
            for j in range(self.n_states):
                trans_probs = log_delta[t - 1] + self.log_A[:, j]
                best_prev_state = np.argmax(trans_probs)
                psi[t, j] = best_prev_state
                log_delta[t, j] = trans_probs[best_prev_state] + self.log_B[j, obs[t]]

        best_path = np.zeros(T, dtype=int)
        best_path[-1] = np.argmax(log_delta[-1])

        for t in range(T - 2, -1, -1):
            best_path[t] = psi[t + 1, best_path[t + 1]]

        return best_path, np.max(log_delta[-1])

    def fit(self, X_list):
        self._initialize_parameters()
        prev_ll = None

        for iteration in range(self.max_iter):
            sum_gamma = np.zeros(self.n_states)
            sum_gamma_obs = np.zeros((self.n_states, self.n_observations))
            sum_xi = np.full((self.n_states, self.n_states), -np.inf)
            total_ll = 0.0

            for obs in X_list:
                T = len(obs)
                if T == 0:
                    continue
                
                log_alpha = self._forward(obs)
                log_beta = self._backward(obs)
                seq_ll = self._logsumexp(log_alpha[-1])
                total_ll += seq_ll

                gamma = np.exp(log_alpha + log_beta - seq_ll)
                sum_gamma += np.sum(gamma, axis=0)
                np.add.at(sum_gamma_obs, (slice(None), obs), gamma.T)

                if T > 1:
                    log_xi = (log_alpha[:-1, :, np.newaxis] + 
                              self.log_A[np.newaxis, :, :] + 
                              self.log_B[:, obs[1:]].T[:, np.newaxis, :] + 
                              log_beta[1:, np.newaxis, :]) - seq_ll

                    seq_sum_xi = self._logsumexp(log_xi, axis=0)
                    sum_xi = np.logaddexp(sum_xi, seq_sum_xi)
            for i in range(self.n_states):
                if i == self.n_states - 1:
                    self.log_A[i, :] = -np.inf
                    self.log_A[i, i] = 0.0 
                else:
                    row_sum = self._logsumexp(sum_xi[i, i:i+2])
                    self.log_A[i, :] = -np.inf
                    
                    if np.isfinite(row_sum):
                        self.log_A[i, i:i+2] = sum_xi[i, i:i+2] - row_sum
                    else:
                        self.log_A[i, i] = np.log(0.5)
                        self.log_A[i, i+1] = np.log(0.5)
            for j in range(self.n_states):
                smoothed_obs = sum_gamma_obs[j, :] + 1e-6
                smoothed_gamma = sum_gamma[j] + 1e-6 * self.n_observations
                self.log_B[j, :] = np.log(smoothed_obs / smoothed_gamma)

            if prev_ll is not None and abs(total_ll - prev_ll) < self.tol:
                break
            prev_ll = total_ll
            
        return self

    def score(self, obs):
        log_alpha = self._forward(obs)
        return self._logsumexp(log_alpha[-1])