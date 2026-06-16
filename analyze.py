import numpy as np
import pandas as pd
from scipy.stats import shapiro, anderson
import time

# ========== 1. Загрузка таблиц ==========
frosini_stats = np.load('frosini_stats.npy')
anderson_stats = np.load('anderson_stats.npy')
T_fisher_sim = np.load('T_fisher_sim.npy')
N_SIM = len(frosini_stats)

# Сортируем для бинарного поиска
frosini_sorted = np.sort(frosini_stats)
anderson_sorted = np.sort(anderson_stats)

# ========== 2. Функции для быстрого p‑value через таблицы ==========
def p_from_sorted(obs, sorted_stats):
    """Доля элементов в sorted_stats, которые >= obs"""
    n = len(sorted_stats)
    # Количество элементов < obs
    less = np.searchsorted(sorted_stats, obs, side='left')
    return (n - less) / n

def frosini_stat(x):
    r = np.max(x) - np.min(x)
    s = np.std(x, ddof=0)
    return r / s if s > 0 else 0

def fisher_combine_fast(sample):
    """Быстрая комбинация Фишера (Shapiro + Frosini + Anderson) с таблицами"""
    # p-значение Шапиро (можно тоже табличное, но используем встроенную функцию)
    _, p_shap = shapiro(sample)
    # p-значение Фроцини через таблицу
    stat_fr = frosini_stat(sample)
    p_fr = p_from_sorted(stat_fr, frosini_sorted)
    # p-значение Андерсона–Дарлинга через таблицу
    stat_ad = anderson(sample, dist='norm').statistic
    p_ad = p_from_sorted(stat_ad, anderson_sorted)
    # Статистика Фишера
    T = -2 * (np.log(p_shap) + np.log(p_fr) + np.log(p_ad))
    # p-значение комбинации: доля симулированных T_sim >= T
    p_comb = np.sum(T_fisher_sim >= T) / N_SIM
    return p_comb

# ========== 3. Загрузка реальных данных ==========
# Встроенная таблица (30 строк × 10 столбцов) из предыдущих сообщений
data_raw = [
    [14.7, 15.3, 16.5, 13.9, 15.2, 15.5, 14.3, 15.9, 15.3, 15.5],
    [15.0, 15.3, 16.5, 13.8, 14.1, 13.9, 13.9, 15.4, 15.1, 15.4],
    [15.2, 16.1, 15.7, 14.0, 14.1, 14.5, 13.7, 16.3, 15.3, 16.2],
    [15.2, 16.2, 16.3, 14.4, 13.6, 14.8, 14.1, 16.0, 15.5, 16.0],
    [14.8, 15.3, 16.5, 13.7, 14.8, 14.4, 13.9, 16.5, 14.0, 16.4],
    [15.3, 15.2, 15.5, 12.9, 14.3, 14.5, 14.0, 15.9, 15.8, 16.0],
    [15.4, 15.9, 16.0, 13.7, 14.7, 14.1, 14.8, 16.1, 15.2, 16.6],
    [14.6, 16.0, 15.9, 12.9, 13.7, 14.1, 13.0, 15.6, 14.4, 15.7],
    [15.4, 16.1, 16.1, 13.1, 15.0, 14.8, 13.7, 16.0, 14.7, 15.4],
    [15.1, 15.9, 15.0, 13.5, 14.7, 14.0, 14.2, 15.4, 15.4, 15.7],
    [14.4, 15.9, 16.1, 14.6, 14.7, 15.3, 13.7, 16.5, 14.5, 15.9],
    [14.7, 16.4, 15.8, 14.2, 14.7, 14.3, 13.9, 16.0, 15.4, 16.0],
    [15.6, 15.9, 16.3, 13.7, 14.5, 14.8, 14.0, 15.7, 13.6, 16.2],
    [13.9, 15.9, 14.8, 14.0, 14.3, 13.8, 14.6, 16.0, 14.9, 16.4],
    [15.6, 16.0, 15.9, 13.8, 14.0, 13.7, 13.8, 16.3, 15.0, 16.5],
    [14.0, 15.9, 16.7, 14.7, 14.3, 14.1, 13.8, 15.6, 15.1, 15.7],
    [14.2, 14.3, 15.3, 15.0, 14.6, 14.2, 13.5, 16.5, 15.0, 16.2],
    [15.7, 15.5, 16.4, 13.8, 15.4, 15.6, 14.7, 15.3, 14.8, 16.3],
    [14.7, 16.6, 16.1, 14.8, 14.1, 14.8, 14.7, 16.1, 14.4, 16.2],
    [14.6, 15.8, 14.6, 14.2, 14.3, 15.4, 14.2, 15.3, 14.5, 15.9],
    [15.3, 16.0, 15.5, 13.7, 15.6, 14.4, 13.9, 15.7, 15.0, 16.6],
    [15.1, 15.4, 15.9, 14.4, 13.6, 13.9, 14.3, 16.7, 14.8, 16.4],
    [15.6, 15.4, 15.9, 13.6, 15.0, 15.0, 14.6, 16.0, 14.6, 16.1],
    [14.7, 15.4, 16.8, 13.6, 13.8, 14.4, 13.8, 15.2, 15.3, 16.0],
    [15.6, 17.0, 17.1, 14.5, 13.2, 14.9, 14.0, 15.7, 15.6, 15.9],
    [15.6, 15.7, 15.6, 14.0, 15.0, 15.0, 13.7, 16.2, 14.9, 16.0],
    [14.7, 16.0, 17.2, 14.3, 14.0, 14.0, 14.2, 15.7, 13.8, 16.3],
    [15.6, 15.6, 16.2, 13.8, 14.1, 14.2, 13.9, 16.2, 14.6, 15.8],
    [15.3, 16.9, 15.1, 13.4, 14.3, 14.5, 13.5, 16.3, 16.5, 16.1],
    [14.9, 16.5, 17.3, 13.5, 14.3, 14.6, 14.9, 15.5, 14.3, 16.1]
]
data_matrix = np.array(data_raw)

# Формируем выборки (6 этапов × 10 деталей × 5 измерений)
n_stages = 6
n_parts = 10
n_meas = 5
samples = []
for stage in range(n_stages):
    start = stage * n_meas
    end = start + n_meas
    stage_data = data_matrix[start:end, :]
    for part in range(n_parts):
        samples.append(stage_data[:, part])
n_samples = len(samples)  # = 60

# ========== 4. Замер времени для Шапиро–Уилка ==========
start_shap = time.perf_counter()
shapiro_pvals = [shapiro(s)[1] for s in samples]
time_shap = time.perf_counter() - start_shap
print(f"Шапиро–Уилк (встроенная функция) – время на {n_samples} выборок: {time_shap:.3f} сек")

# ========== 5. Замер времени для комбинации Фишера с таблицами ==========
start_comb = time.perf_counter()
comb_pvals = [fisher_combine_fast(s) for s in samples]
time_comb = time.perf_counter() - start_comb
print(f"Мультипликативная комбинация (Фишер) с таблицами – время на {n_samples} выборок: {time_comb:.3f} сек")

# ========== 6. Вывод первых результатов и сохранение ==========
print("\nПервые 5 p-значений Шапиро:", [round(p, 4) for p in shapiro_pvals[:5]])
print("Первые 5 p-значений комбинации:", [round(p, 4) for p in comb_pvals[:5]])

df = pd.DataFrame({
    'shapiro_p': shapiro_pvals,
    'fisher_comb_p': comb_pvals
})
df.to_csv('analysis_results_table_based.csv', index=False)
print("\nРезультаты сохранены в 'analysis_results_table_based.csv'")