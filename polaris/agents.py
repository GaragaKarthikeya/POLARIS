"""POLARIS and the policies that it is compared with. Every policy picks one setting per kernel type and decode step:

    choose(kernel)                                       -> setting for all launches of this kernel type in this step
    update(kernel, setting, latency, alone, weight)      after each launch
    end_step()                                           after the last kernel of the step

`alone` has one value per application: the time that the application would have needed without PIM for the instructions that
it executed during the launch. Its slowdown is therefore 1 - alone / latency. `weight` is the number of launches of this
kernel type per token."""
import math

import numpy as np

from .settings import INDEX, LEVELS, NUMERIC, ONE_HOT, QUADRATIC, SETTINGS

MAX_KERNELS = 16     # room for the offsets of the kernel types


class Policy:
    def __init__(self, n_apps, budgets, seed):
        self.n = n_apps
        self.budgets = np.array(np.broadcast_to(np.asarray(budgets, float), (n_apps,)))    # as fractions, 0.02 = 2%
        self.rng = np.random.default_rng(seed)
        self.sums = np.zeros(n_apps + 1)      # weighted latency and times alone of the current step
        self.step = 0

    def choose(self, kernel):
        raise NotImplementedError

    def update(self, kernel, setting, latency, alone, weight):
        self.sums += weight * np.array([latency] + list(alone))

    def end_step(self):
        self.learn(self.sums[0], 1 - self.sums[1:] / self.sums[0])
        self.sums[:] = 0
        self.step += 1

    def restart_step(self):
        """Forgets the launches of an unfinished step, because another application took over."""
        self.sums[:] = 0

    def learn(self, latency, slowdowns):
        """End of a step, with its latency and the mean slowdown of each application."""

    def save(self):
        """Model to store when the application leaves, or None."""


class Static(Policy):
    """One setting for all kernels."""
    def __init__(self, n_apps, budgets, seed, setting):
        super().__init__(n_apps, budgets, seed)
        self.setting = setting

    def choose(self, kernel):
        return self.setting


class Random(Policy):
    """A random setting for every launch: the data behind the models of analysis/."""
    def choose(self, kernel):
        return SETTINGS[int(self.rng.integers(405))]


class Polaris(Policy):
    """POLARIS: a constrained contextual bandit with Thompson sampling.

    Bayesian linear models predict the log latency and the slowdown of each application, from one weight per parameter value
    and one offset per kernel type. At every step and for every kernel type, POLARIS draws one sample of the weights and takes
    the setting with the lowest cost
        latency * (1 + sum_i mu_i * (slowdown_i - budget_i))
    among the settings whose predicted slowdown is at most (1 + cap) times the budget for every application. The multiplier
    mu_i is the price of slowdown for application i. It rises after each step over the budget and falls otherwise.

    saved          saved models of the applications that run now (see save), one per application. Together they are the
                   starting point for a pair: the latency model is the average of both, each slowdown model is kept, and all
                   become less certain by the typical change between running alone and in a pair.
    app_only       one setting per step for all kernel types
    fixed_penalty  value at which all multipliers stay
    quadratic      a linear and a quadratic feature per parameter instead of one weight per value"""
    SCALE = 0.3                     # spread of the samples relative to the posterior
    CAP = 1.0
    MU_START, MU_STEP, MU_MAX = 5.0, 1.0, 100.0
    PRIOR_SD = 0.3                  # of the weights
    NOISE = (0.10, 0.02)            # of the log latency and of the slowdowns
    WIDEN = ((0.1, 0.01), (0.3, 0.02))    # saved models: added spread of weights and offsets, for latency and slowdown

    def __init__(self, n_apps, budgets, seed, saved=None, app_only=False, fixed_penalty=None, quadratic=False):
        super().__init__(n_apps, budgets, seed)
        self.x = QUADRATIC if quadratic else ONE_HOT
        self.nx = self.x.shape[1]
        self.dim = self.nx + MAX_KERNELS
        self.noise = [self.NOISE[0]] + [self.NOISE[1]] * n_apps
        self.kernels = {}                                  # kernel type -> index of its offset
        self.weights = {}                                  # index -> launches per token
        self.mu = [self.MU_START if fixed_penalty is None else fixed_penalty] * n_apps
        self.fixed_penalty = fixed_penalty is not None
        self.app_only = app_only
        self.shared_choice, self.chosen_at = None, -1
        precision = np.full(self.dim, 1 / self.PRIOR_SD ** 2)
        precision[self.nx:] = 1e-4
        self.A = [np.diag(precision.copy()) for _ in range(n_apps + 1)]      # precision matrix, one per model
        self.B = [np.zeros(self.dim) for _ in range(n_apps + 1)]
        if saved is not None:
            self.start_from(saved)
        self.posterior()

    def start_from(self, saved):
        self.kernels = dict(saved[0]['k'])
        models = []
        for m in saved:
            models.append([])
            for A, B in ((m['A'][0], m['b'][0]), (m['A'][1], m['b'][1])):
                V = np.linalg.inv(np.array(A))
                models[-1].append((V @ np.array(B), V))
        latency = (np.mean([m[0][0] for m in models], 0), np.mean([m[0][1] for m in models], 0))
        for j, (mean, V) in enumerate([latency] + [m[1] for m in models]):
            weights, offsets = (self.WIDEN[0][min(j, 1)], self.WIDEN[1][min(j, 1)])
            V = V + np.diag([weights ** 2] * self.nx + [offsets ** 2] * MAX_KERNELS)
            self.A[j] = np.linalg.inv((V + V.T) / 2)
            self.B[j] = self.A[j] @ mean

    def posterior(self):
        self.mean, self.chol = [], []
        for A, B in zip(self.A, self.B):
            V = np.linalg.inv(A)
            V = (V + V.T) / 2
            self.mean.append(V @ B)
            self.chol.append(np.linalg.cholesky(V + 1e-12 * np.eye(self.dim)))

    def kernel_index(self, kernel):
        return self.kernels.setdefault(kernel, len(self.kernels))

    def choose(self, kernel):
        k = self.kernel_index(kernel)
        if not self.app_only:
            return self.pick([(k, 1.)])
        if self.chosen_at != self.step:
            self.chosen_at = self.step
            self.shared_choice = self.pick([(q, self.weights.get(q, 1.)) for q in self.kernels.values()] if self.weights else [(k, 1.)])
        return self.shared_choice

    def predict(self, w_latency, w_slowdowns, kernels):
        """Latency and slowdowns of all settings, summed over `kernels`: (index, launches per token)."""
        l = np.array([W * np.exp(self.x @ w_latency[:self.nx] + w_latency[self.nx + k]) for k, W in kernels])
        total = l.sum(0)
        return total, np.array([(l * np.array([self.x @ w[:self.nx] + w[self.nx + k] for k, _ in kernels])).sum(0) / total for w in w_slowdowns])

    def pick(self, kernels):
        sample = [m + self.SCALE * (L @ self.rng.standard_normal(self.dim)) for m, L in zip(self.mean, self.chol)]
        latency, slowdowns = self.predict(sample[0], sample[1:], kernels)
        expected = self.predict(self.mean[0], self.mean[1:], kernels)[1]
        cost = latency * (1. + sum(mu * (s - b) for mu, s, b in zip(self.mu, slowdowns, self.budgets)))
        allowed = (expected <= (1. + self.CAP) * self.budgets[:, None]).all(0)
        if allowed.any():
            return SETTINGS[int(np.argmin(np.where(allowed, cost, np.inf)))]
        return SETTINGS[int(np.argmin((slowdowns / self.budgets[:, None]).max(0)))]

    def update(self, kernel, setting, latency, alone, weight):
        super().update(kernel, setting, latency, alone, weight)
        k = self.kernel_index(kernel)
        self.weights[k] = weight
        phi = np.zeros(self.dim)
        phi[:self.nx] = self.x[INDEX[setting]]
        phi[self.nx + k] = 1.
        for j, y in enumerate([math.log(latency)] + [1. - a / latency for a in alone]):
            self.A[j] += np.outer(phi, phi) / self.noise[j] ** 2
            self.B[j] += phi * y / self.noise[j] ** 2

    def learn(self, latency, slowdowns):
        if not self.fixed_penalty:
            self.mu = [min(self.MU_MAX, max(0., mu + self.MU_STEP * (s - b) / b)) for mu, s, b in zip(self.mu, slowdowns, self.budgets)]
        self.posterior()

    def save(self):
        return dict(A=[A.tolist() for A in self.A], b=[B.tolist() for B in self.B], k=self.kernels, mu=list(self.mu))


class FeedbackController(Policy):
    """Integral controller on a list of settings that was ordered at design time, gentlest first; one setting per step."""
    def __init__(self, n_apps, budgets, seed, settings):
        super().__init__(n_apps, budgets, seed)
        self.list = settings
        self.position = .5 * (len(settings) - 1)
        self.pick()

    def pick(self):
        low = math.floor(self.position)
        self.setting = self.list[min(len(self.list) - 1, low + (self.rng.random() < self.position - low))]

    def choose(self, kernel):
        return self.setting

    def learn(self, latency, slowdowns):
        error = ((slowdowns - self.budgets) / self.budgets).max()
        self.position = min(len(self.list) - 1, max(0, self.position - len(self.list) / 10 * max(-1, min(1, error))))
        self.pick()


class HillClimbing(Policy):
    """Starts from COSM's default. Every other step, it moves one parameter by one value and keeps the change if POLARIS's
    cost, averaged over all steps with that setting, improves."""
    def __init__(self, n_apps, budgets, seed):
        super().__init__(n_apps, budgets, seed)
        self.mu = np.full(n_apps, 5.)
        self.current, self.trial = (3, 1, 2, 1, 0), None      # indices into LEVELS
        self.history, self.turn = {}, 0

    def choose(self, kernel):
        return ':'.join(str(LEVELS[j][i]) for j, i in enumerate(self.trial or self.current))

    def cost(self, setting):
        n, latency, slowdowns = self.history[setting]
        return latency / n * (1 + float(self.mu @ (slowdowns / n - self.budgets)))

    def learn(self, latency, slowdowns):
        h = self.history.setdefault(self.trial or self.current, [0, 0., np.zeros(self.n)])
        h[0] += 1
        h[1] += latency
        h[2] = h[2] + slowdowns
        self.mu = np.clip(self.mu + (slowdowns - self.budgets) / self.budgets, 0, 100)
        if self.trial is not None and self.cost(self.trial) < self.cost(self.current):
            self.current = self.trial
        self.turn += 1
        self.trial = None
        if self.turn % 2:
            j = int(self.rng.integers(5))
            i = self.current[j] + (1 if self.rng.random() < .5 else -1)
            if 0 <= i < len(LEVELS[j]):
                self.trial = self.current[:j] + (i,) + self.current[j + 1:]


class GaussianProcess(Policy):
    """Bayesian optimization with an exact Gaussian process on the numeric parameters, one offset per kernel type, and
    POLARIS's multipliers and limit. per_parameter: a sum of one covariance per parameter instead of a joint one."""
    def __init__(self, n_apps, budgets, seed, per_parameter=False):
        super().__init__(n_apps, budgets, seed)
        d = NUMERIC[:, None] - NUMERIC[None]
        self.K = .09 * np.mean(np.exp(-np.abs(d) / 3.), -1) if per_parameter else .09 * np.exp(-.5 * (d ** 2).sum(-1) / 2.4 ** 2)
        self.noise = (.1, .02)
        self.mu = np.full(n_apps, 5.)
        self.inputs, self.outputs, self.kernels, self.model = [], [], {}, None

    def choose(self, kernel):
        k = self.kernels.setdefault(kernel, len(self.kernels))
        if self.model is None:
            return SETTINGS[int(self.rng.integers(405))]
        settings, kernels, Li, alpha = self.model
        Ks = self.K[:, settings] + 10. * (kernels[None] == k)
        z = []
        for j in range(self.n + 1):
            V = Ks @ Li[min(j, 1)].T
            z.append((Ks @ alpha[j], np.sqrt(np.maximum(1e-9, .09 + 10 - (V ** 2).sum(1)))))
        latency = np.exp(z[0][0] - .3 * z[0][1] * abs(self.rng.standard_normal()))
        mean = np.array([m for m, _ in z[1:]])
        sample = np.array([m + .3 * v * self.rng.standard_normal(405) for m, v in z[1:]])
        cost = latency * (1 + (self.mu[:, None] * (sample - self.budgets[:, None])).sum(0))
        allowed = (mean <= 2. * self.budgets[:, None]).all(0)
        return SETTINGS[int(np.argmin(np.where(allowed, cost, np.inf)))] if allowed.any() else SETTINGS[int(np.argmin(mean.max(0)))]

    def update(self, kernel, setting, latency, alone, weight):
        super().update(kernel, setting, latency, alone, weight)
        self.inputs.append((INDEX[setting], self.kernels.setdefault(kernel, len(self.kernels))))
        self.outputs.append([math.log(latency)] + [1 - a / latency for a in alone])

    def learn(self, latency, slowdowns):
        self.mu = np.clip(self.mu + (slowdowns - self.budgets) / self.budgets, 0, 100)
        settings, kernels = np.array(self.inputs).T
        Y = np.array(self.outputs)
        K = self.K[np.ix_(settings, settings)] + 10. * (kernels[:, None] == kernels[None])
        Li = [np.linalg.inv(np.linalg.cholesky(K + v ** 2 * np.eye(len(settings)))) for v in self.noise]
        self.model = (settings, kernels, Li, [Li[min(j, 1)].T @ (Li[min(j, 1)] @ Y[:, j]) for j in range(self.n + 1)])


class Sarsa(Policy):
    """SARSA with linear function approximation on POLARIS's features. The reward of a launch is its negative latency,
    relative to the mean latency of its kernel type, times the penalty of POLARIS's cost. gamma is the discount factor."""
    ALPHA, EPSILON, DECAY = .1, .1, 20

    def __init__(self, n_apps, budgets, seed, gamma=0.):
        super().__init__(n_apps, budgets, seed)
        self.nx = ONE_HOT.shape[1]
        self.dim = self.nx + MAX_KERNELS
        self.gamma = gamma
        self.w, self.w_slowdown = np.zeros(self.dim), np.zeros((n_apps, self.dim))
        self.mu = np.full(n_apps, 5.)
        self.kernels, self.mean_latency, self.last = {}, {}, None

    def choose(self, kernel):
        i = self.nx + self.kernels.setdefault(kernel, len(self.kernels))
        value = ONE_HOT @ self.w[:self.nx] + self.w[i]
        slowdowns = np.array([ONE_HOT @ w[:self.nx] + w[i] for w in self.w_slowdown])
        allowed = (slowdowns <= 2. * self.budgets[:, None]).all(0)
        if not allowed.any():
            return SETTINGS[int(np.argmin((slowdowns / self.budgets[:, None]).max(0)))]
        if self.rng.random() < self.EPSILON / (1 + self.step / self.DECAY):
            return SETTINGS[int(self.rng.choice(np.flatnonzero(allowed)))]
        return SETTINGS[int(np.argmax(np.where(allowed, value, -np.inf)))]

    def update(self, kernel, setting, latency, alone, weight):
        super().update(kernel, setting, latency, alone, weight)
        phi = np.zeros(self.dim)
        phi[:self.nx] = ONE_HOT[INDEX[setting]]
        phi[self.nx + self.kernels[kernel]] = 1.
        m = self.mean_latency.setdefault(kernel, [0, 0.])
        m[0] += 1
        m[1] += latency
        slowdowns = np.array([1 - a / latency for a in alone])
        reward = -latency / (m[1] / m[0]) * (1 + float(self.mu @ (slowdowns - self.budgets)))
        if self.last is not None:
            previous, r = self.last
            self.w += self.ALPHA * (r + self.gamma * (self.w @ phi) - self.w @ previous) * previous
        self.last = (phi, reward)
        self.w_slowdown += .1 * (slowdowns - self.w_slowdown @ phi)[:, None] * phi

    def learn(self, latency, slowdowns):
        self.mu = np.clip(self.mu + (slowdowns - self.budgets) / self.budgets, 0, 100)
