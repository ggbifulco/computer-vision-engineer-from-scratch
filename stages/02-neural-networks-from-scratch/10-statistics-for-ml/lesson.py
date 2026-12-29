"""Statistics: telling a real result from luck

Mean and median, spread, correlation, confidence intervals. And the question you will always ask: is the new model really better, or was it lucky?
https://futureintelligence.space/academy/paths/computer-vision-engineer/statistics-for-ml
"""
import numpy as np
rng = np.random.default_rng(0)

salaries = np.array([1400, 1500, 1500, 1600, 1700, 1800, 9000])    # euros per month
print("mean", salaries.mean().round(0), "  median", np.median(salaries))
print("without the boss: mean", salaries[:-1].mean().round(0), "  median", np.median(salaries[:-1]))

steady = np.array([24, 25, 26, 25, 25])                            # delivery times in minutes
erratic = np.array([10, 45, 15, 40, 15])
for name, times in {"steady": steady, "erratic": erratic}.items():
    print(f"{name:8s} mean {times.mean():.0f}, standard deviation {times.std(ddof=1):.1f}")

ages, incomes = np.array([25, 40, 55]), np.array([1500, 2800, 2300])
standardised = (incomes - incomes.mean()) / incomes.std()
print("incomes on a common scale:", standardised.round(2))

hours = rng.uniform(0, 10, 200)
grade = 4 + 0.5 * hours + rng.normal(0, 0.8, 200)
shoes = rng.normal(41, 2, 200)
print("hours and grade:", np.corrcoef(hours, grade)[0, 1].round(2))
print("shoes and grade:", np.corrcoef(shoes, grade)[0, 1].round(2))

x = np.linspace(-3, 3, 200)
print("x and x squared:", abs(np.corrcoef(x, x ** 2)[0, 1].round(2)))

true_accuracy = 0.80
for n in (50, 200, 1000, 5000):
    measured = rng.binomial(n, true_accuracy, size=10_000) / n     # 10,000 test sets of size n
    low, high = np.quantile(measured, [0.025, 0.975])
    formula = np.sqrt(true_accuracy * (1 - true_accuracy) / n)
    print(f"n = {n:4d}: usually between {low:.3f} and {high:.3f}, "
          f"standard error {measured.std():.4f}, formula {formula:.4f}")

def bootstrap_interval(values, repeats=10_000):
    n = len(values)
    picks = rng.integers(0, n, size=(repeats, n))                  # draw n rows, with repetition
    means = values[picks].mean(axis=1)
    return np.quantile(means, [0.025, 0.975])

correct = rng.random(200) < 0.83                                   # one True or False per question
low, high = bootstrap_interval(correct)
print(f"accuracy {correct.mean():.3f}, 95% interval from {low:.3f} to {high:.3f}")

n = 300
hard = rng.random(n)                                               # how hard each question is
a_right = rng.random(n) < 0.95 - 0.3 * hard                        # model A
b_right = np.where(rng.random(n) < 0.8, a_right, rng.random(n) < 0.98 - 0.15 * hard)   # model B
print(f"A {a_right.mean():.3f}   B {b_right.mean():.3f}")

difference = b_right.astype(float) - a_right                       # +1, 0 or -1 for each question
low, high = bootstrap_interval(difference)
print(f"B - A = {difference.mean():+.3f}, 95% interval from {low:+.3f} to {high:+.3f}")

flips = rng.choice([-1, 1], size=(10_000, n))                      # swap the two models at random
by_chance = (flips * difference).mean(axis=1)
print("p-value:", (np.abs(by_chance) >= abs(difference.mean())).mean())

best = [(rng.random((20, 200)) < 0.5).mean(axis=1).max() for _ in range(2000)]
print(f"20 models that guess at random: the best one scores {np.mean(best):.3f} on average")
