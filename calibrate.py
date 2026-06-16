import numpy as np
from scipy.stats import shapiro, anderson

# Параметры
N_SIM = 10000          # число симуляций
n = 5                  # объём выборки
np.random.seed(123)    # воспроизводимость

print(f"Генерация {N_SIM} нормальных выборок (n={n})...")
samples = np.random.normal(0, 1, (N_SIM, n))

# Массивы для статистик
frosini_stats = np.zeros(N_SIM)
anderson_stats = np.zeros(N_SIM)
shapiro_pvals = np.zeros(N_SIM)

def frosini_stat(x):
    r = np.max(x) - np.min(x)
    s = np.std(x, ddof=0)
    return r / s if s > 0 else 0

print("Вычисление статистик...")
for i, sample in enumerate(samples):
    # Шапиро–Уилк (сохраняем p‑значение)
    _, shapiro_pvals[i] = shapiro(sample)
    # Фроцини
    frosini_stats[i] = frosini_stat(sample)
    # Андерсона–Дарлинга
    anderson_stats[i] = anderson(sample, dist='norm').statistic

# Для каждой симуляции получим p‑значения Фроцини и Андерсона (сравнение с собой)
print("Вычисление эмпирических p‑значений для симуляций...")
frosini_p = np.zeros(N_SIM)
anderson_p = np.zeros(N_SIM)
T_fisher = np.zeros(N_SIM)

for i in range(N_SIM):
    frosini_p[i] = np.sum(frosini_stats >= frosini_stats[i]) / N_SIM
    anderson_p[i] = np.sum(anderson_stats >= anderson_stats[i]) / N_SIM
    T_fisher[i] = -2 * (np.log(shapiro_pvals[i]) + np.log(frosini_p[i]) + np.log(anderson_p[i]))

# Сохраняем распределения
np.save('frosini_stats.npy', frosini_stats)
np.save('anderson_stats.npy', anderson_stats)
np.save('T_fisher_sim.npy', T_fisher)

# Квантиль для уровня значимости 0.05
alpha = 0.05
quantile_95 = np.quantile(T_fisher, 1 - alpha)
np.save('quantile_fisher_95.npy', quantile_95)

print(f"Калибровка завершена. Сохранены файлы:\n"
      "  - frosini_stats.npy\n"
      "  - anderson_stats.npy\n"
      "  - T_fisher_sim.npy\n"
      f"  - quantile_fisher_95.npy (значение = {quantile_95:.3f})")