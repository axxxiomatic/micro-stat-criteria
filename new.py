import numpy as np
import pandas as pd
from scipy.stats import shapiro, anderson, norm, chi2, gamma
import warnings

warnings.filterwarnings('ignore')
import time
from itertools import combinations

# ============================================================
# 1. ПАРАМЕТРЫ
# ============================================================
N_SIM = 100000  # число симуляций для калибровки
ALPHA = 0.05
RANDOM_SEED = 123
VERBOSE = True  # детальный вывод прогресса


# ============================================================
# 2. БАЗОВЫЕ КРИТЕРИИ (статистики и p-функции)
# ============================================================

def shapiro_stat(x):
    return shapiro(x)[0]


def shapiro_p(x):
    return shapiro(x)[1]


def anderson_stat(x):
    return anderson(x, dist='norm').statistic


def frosini_stat(x):
    r = np.max(x) - np.min(x)
    s = np.std(x, ddof=0)
    return r / s if s > 0 else 0


def dagostino_pearson_stat(x):
    """Статистика K^2 для теста Д'Агостино–Пирсона."""
    n = len(x)
    m2 = np.mean((x - np.mean(x)) ** 2)
    m3 = np.mean((x - np.mean(x)) ** 3)
    m4 = np.mean((x - np.mean(x)) ** 4)
    sqrt_b1 = m3 / (m2 ** 1.5) if m2 > 0 else 0
    b2 = m4 / (m2 ** 2) if m2 > 0 else 3
    if n < 8:
        # Для малых n используем упрощённую статистику
        return sqrt_b1 ** 2 + (b2 - 3) ** 2
    else:
        Y = sqrt_b1 * np.sqrt((n + 1) * (n + 3) / (6 * (n - 2)))
        beta2 = 3 * (n ** 2 + 27 * n - 70) * (n + 1) * (n + 3) / ((n - 2) * (n + 5) * (n + 7) * (n + 9))
        W2 = -1 + np.sqrt(2 * (beta2 - 1))
        delta = 1 / np.sqrt(np.log(W2))
        alpha = np.sqrt(2 / (W2 ** 2 - 1))
        Z1 = delta * np.log(Y / alpha + np.sqrt((Y / alpha) ** 2 + 1))
        mean_b2 = 3 * (n - 1) / (n + 1)
        var_b2 = 24 * n * (n - 2) * (n - 3) / ((n + 1) ** 2 * (n + 3) * (n + 5))
        x_val = (b2 - mean_b2) / np.sqrt(var_b2)
        moment = 6 * (n ** 2 - 5 * n + 2) / ((n + 7) * (n + 9)) * np.sqrt(
            6 * (n + 3) * (n + 5) / (n * (n - 2) * (n - 3)))
        A = 6 + 8 / moment * (2 / moment + np.sqrt(1 + 4 / (moment ** 2)))
        Z2 = (1 - 2 / (9 * A)) - ((1 - 2 / A) / (1 + x_val * np.sqrt(2 / (A - 4)))) ** (1 / 3) / np.sqrt(2 / (9 * A))
        return Z1 ** 2 + Z2 ** 2


def shapiro_sb_stat(x):
    """Z-статистика нормализованного Шапиро-Уилка (преобразование Джонсона S_B)."""
    n = len(x)
    W = shapiro(x)[0]
    eps = 1.415 * n ** (-0.591)
    gamma = -2.600 * np.log(n) + 2.635
    delta = 1.364 * np.log(np.log(n)) + 0.305
    return gamma + delta * np.log((W - eps) / (1 - W))


def shapiro_sb_p(x):
    n = len(x)
    Z = shapiro_sb_stat(x)
    return 1 - norm.cdf(Z)


def ks_sb_stat(x):
    """Z-статистика нормализованного Колмогорова–Смирнова (преобразование Джонсона S_B)."""
    n = len(x)
    mu, sigma = np.mean(x), np.std(x, ddof=0)
    if sigma == 0:
        return -10.0
    x_sorted = np.sort(x)
    F = norm.cdf(x_sorted, loc=mu, scale=sigma)
    D = max(np.max(np.abs(F - np.arange(1, n + 1) / n)), np.max(np.abs(F - (np.arange(n)) / n)))
    D_mod = D * (np.sqrt(n) - 0.01 + 0.85 / np.sqrt(n))
    gamma = -0.521 + 2.525 * np.log(n)
    delta = 2.821 + 0.815 * np.log(np.log(n))
    return gamma + delta * np.log(D_mod / (1 - D_mod))


def ks_sb_p(x):
    Z = ks_sb_stat(x)
    return 1 - norm.cdf(Z)


def ssg_stat(x):
    n = len(x)
    x_sorted = np.sort(x)
    P_hat = (np.arange(1, n + 1) - 0.5) / n
    mu, sigma = np.mean(x), np.std(x, ddof=0)
    if sigma == 0:
        return 0.0
    P = norm.cdf(x_sorted, loc=mu, scale=sigma)
    return np.sum(np.sqrt(P * (1 - P_hat))) / n


def cramervonmises_stat(x):
    n = len(x)
    x_sorted = np.sort(x)
    mu, sigma = np.mean(x), np.std(x, ddof=0)
    if sigma == 0:
        return 0.0
    F = norm.cdf(x_sorted, loc=mu, scale=sigma)
    return 1 / (12 * n) + np.sum((F - (2 * np.arange(1, n + 1) - 1) / (2 * n)) ** 2)


def dKfM_stat(x):
    n = len(x)
    mu, sigma = np.mean(x), np.std(x, ddof=0)
    if sigma == 0:
        return 0.0
    bins = max(2, min(10, n))
    hist, bin_edges = np.histogram(x, bins=bins, density=False)
    bin_width = bin_edges[1] - bin_edges[0]
    emp_density = hist / (n * bin_width)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    theo_density = norm.pdf(bin_centers, loc=mu, scale=sigma)
    return np.sum((emp_density - theo_density) ** 2 * bin_width)


def dF_stat(x):
    n = len(x)
    x_sorted = np.sort(x)
    diffs = np.diff(x_sorted)
    if len(diffs) == 0:
        return 0.0
    R = x_sorted[-1] - x_sorted[0]
    if R == 0:
        return 0.0
    return np.mean(diffs) / R


# ============================================================
# 3. СЛОВАРЬ ВСЕХ КРИТЕРИЕВ (теперь все имеют статистику и p-функцию)
# ============================================================

criteria_info = {
    'Shapiro': {'stat': shapiro_stat, 'p_func': shapiro_p},
    'Anderson': {'stat': anderson_stat, 'p_func': None},
    'Frosini': {'stat': frosini_stat, 'p_func': None},
    'DagostinoPearson': {'stat': dagostino_pearson_stat, 'p_func': None},
    'Shapiro_SB': {'stat': shapiro_sb_stat, 'p_func': shapiro_sb_p},
    'KS_SB': {'stat': ks_sb_stat, 'p_func': ks_sb_p},
    'SSG': {'stat': ssg_stat, 'p_func': None},
    'CramerVonMises': {'stat': cramervonmises_stat, 'p_func': None},
    'dCramerVonMises': {'stat': dKfM_stat, 'p_func': None},
    'dFrosini': {'stat': dF_stat, 'p_func': None}
}
all_criteria_names = list(criteria_info.keys())
stat_criteria = all_criteria_names  # теперь все критерии имеют статистику


# ============================================================
# 4. КАЛИБРОВКА РАСПРЕДЕЛЕНИЙ (с детальным логом)
# ============================================================

def calibrate_all(n_sim=N_SIM, sample_size=5):
    print("=== КАЛИБРОВКА РАСПРЕДЕЛЕНИЙ ===")
    np.random.seed(RANDOM_SEED)
    samples = np.random.normal(0, 1, (n_sim, sample_size))

    # Сбор статистик для всех критериев
    stat_dists = {name: np.zeros(n_sim) for name in all_criteria_names}
    for i, sample in enumerate(samples):
        if VERBOSE and (i + 1) % max(1, n_sim // 20) == 0:
            print(f"  Сбор статистик: {i + 1}/{n_sim} ({100 * (i + 1) // n_sim}%)")
        for name in all_criteria_names:
            stat_dists[name][i] = criteria_info[name]['stat'](sample)

    # Для мультипликативного метода все статистики должны быть положительными.
    # Для Shapiro_SB и KS_SB Z может быть отрицательным, поэтому сдвигаем.
    shift_params = {}
    for name in ['Shapiro_SB', 'KS_SB']:
        min_val = np.min(stat_dists[name])
        if min_val <= 0:
            shift = -min_val + 1e-6
            stat_dists[name] += shift
            shift_params[name] = shift
        else:
            shift_params[name] = 0.0

    # Для остальных критериев статистики уже положительные (или мы не трогаем)

    # Вычисление эмпирических p-значений для всех критериев
    p_dists = {}
    print("  Вычисление эмпирических p-значений...")
    for name in all_criteria_names:
        arr = stat_dists[name]
        sorted_arr = np.sort(arr)
        p_vals = np.zeros(n_sim)
        step = max(1, n_sim // 10)
        for j, val in enumerate(arr):
            if VERBOSE and (j + 1) % step == 0:
                print(f"    {name}: {j + 1}/{n_sim} ({100 * (j + 1) // n_sim}%)")
            less = np.searchsorted(sorted_arr, val, side='left')
            p_vals[j] = (n_sim - less) / n_sim
        p_dists[name] = p_vals

    return stat_dists, p_dists, shift_params


# ============================================================
# 5. КАЛИБРОВКА ГАММА-РАСПРЕДЕЛЕНИЙ ДЛЯ CGD/EGD
# ============================================================

def fit_gamma(T_F_values):
    mean = np.mean(T_F_values)
    var = np.var(T_F_values)
    if mean == 0:
        return 1, 1
    shape = mean ** 2 / var
    scale = var / mean
    return shape, scale


def calibrate_gamma(groups_list, p_dists, n_sim=N_SIM):
    print("=== КАЛИБРОВКА ГАММА-РАСПРЕДЕЛЕНИЙ ===")
    gamma_params = {}
    total = len(groups_list)
    for idx, g in enumerate(groups_list):
        if VERBOSE and (idx + 1) % max(1, total // 10) == 0:
            print(f"  Группа {idx + 1}/{total} ({100 * (idx + 1) // total}%)")
        T_F = np.zeros(n_sim)
        for name in g:
            T_F += -2 * np.log(p_dists[name])
        shape, scale = fit_gamma(T_F)
        gamma_params[tuple(g)] = (shape, scale)
    return gamma_params


# ============================================================
# 6. МУЛЬТИПЛИКАТИВНЫЕ РАСПРЕДЕЛЕНИЯ (для всех групп)
# ============================================================

def calibrate_mult(groups_list, stat_dists, n_sim=N_SIM):
    print("=== КАЛИБРОВКА МУЛЬТИПЛИКАТИВНЫХ РАСПРЕДЕЛЕНИЙ ===")
    mult_dists = {}
    total = len(groups_list)
    for idx, g in enumerate(groups_list):
        if VERBOSE and (idx + 1) % max(1, total // 10) == 0:
            print(f"  Группа {idx + 1}/{total} ({100 * (idx + 1) // total}%)")
        prod = np.ones(n_sim)
        for name in g:
            prod *= stat_dists[name]
        mult_dists[tuple(g)] = prod
    return mult_dists


# ============================================================
# 7. АНАЛИЗ ВЫБОРОК (с детальным логом)
# ============================================================

def analyze_samples(samples, groups, p_dists, gamma_params, mult_dists, stat_dists, shift_params):
    n_samples = len(samples)
    results = []
    total_groups = len(groups)

    # Для каждой выборки вычислим статистики и p-значения для всех критериев
    sample_stat = np.zeros((n_samples, len(all_criteria_names)))
    sample_p = np.zeros((n_samples, len(all_criteria_names)))
    print("  Вычисление статистик и p-значений для выборок...")
    for i, sample in enumerate(samples):
        if VERBOSE and (i + 1) % max(1, n_samples // 10) == 0:
            print(f"    Выборка {i + 1}/{n_samples} ({100 * (i + 1) // n_samples}%)")
        for j, name in enumerate(all_criteria_names):
            # Вычисляем статистику
            stat_val = criteria_info[name]['stat'](sample)
            # Для Shapiro_SB и KS_SB применяем тот же сдвиг, что и при калибровке
            if name in shift_params:
                stat_val += shift_params[name]
            sample_stat[i, j] = stat_val
            # p-значение из калибровочного распределения
            sample_p[i, j] = np.mean(stat_dists[name] >= stat_val)

    # Теперь для каждой группы и каждой выборки вычисляем комбинированные p-значения
    print("  Комбинирование p-значений по группам...")
    for g_idx, g in enumerate(groups):
        key = tuple(g)
        if VERBOSE and (g_idx + 1) % max(1, total_groups // 10) == 0:
            print(f"    Группа {g_idx + 1}/{total_groups} ({100 * (g_idx + 1) // total_groups}%)")
        idx_in_all = [all_criteria_names.index(name) for name in g]
        for sample_idx in range(n_samples):
            # Извлекаем p-значения для данной группы
            p_vals = sample_p[sample_idx, idx_in_all]
            # Метод Фишера
            T_F = -2 * np.sum(np.log(p_vals))
            p_fisher = 1 - chi2.cdf(T_F, df=2 * len(g))
            # CGD (гамма)
            shape, scale = gamma_params[key]
            p_cgd = 1 - gamma.cdf(T_F, a=shape, scale=scale)
            # EGD (используем ту же гамму для простоты)
            p_egd = p_cgd
            # Мультипликативный метод
            stat_vals = sample_stat[sample_idx, idx_in_all]
            prod_stat = np.prod(stat_vals)
            emp_dist = mult_dists[key]
            p_mult = np.mean(emp_dist >= prod_stat)

            results.append({
                'sample_idx': sample_idx,
                'group': str(key),
                'fisher_p': p_fisher,
                'cgd_p': p_cgd,
                'egd_p': p_egd,
                'mult_p': p_mult,
                'shapiro_orig_p': sample_p[sample_idx, all_criteria_names.index('Shapiro')]  # эталон
            })
    return pd.DataFrame(results)


# ============================================================
# 8. ЗАГРУЗКА И ГЕНЕРАЦИЯ ДАННЫХ
# ============================================================

def load_real_data():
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
    data = np.array(data_raw)
    n_stages = 6
    n_parts = 10
    n_meas = 5
    stages = [data[i * n_meas:(i + 1) * n_meas, :] for i in range(n_stages)]
    samples = []
    for stage in stages:
        for col in range(n_parts):
            samples.append(stage[:, col])
    return samples


def generate_synthetic_data(seed=RANDOM_SEED):
    np.random.seed(seed)
    n_samples = 60
    n_meas = 5
    normal_samples = [np.random.normal(15, 1, n_meas) for _ in range(n_samples)]
    nonnormal_samples = []
    for _ in range(n_samples):
        if np.random.rand() < 0.8:
            nonnormal_samples.append(np.random.normal(15, 1, n_meas))
        else:
            nonnormal_samples.append(np.random.normal(17, 1.5, n_meas))
    return normal_samples, nonnormal_samples


# ============================================================
# 9. ОСНОВНАЯ ФУНКЦИЯ
# ============================================================

def main():
    start_time = time.time()

    # 1. Данные
    print("Загрузка и генерация данных...")
    real_samples = load_real_data()
    normal_samples, nonnormal_samples = generate_synthetic_data()
    data_types = {
        'REAL': real_samples,
        'NORMAL_SYNTH': normal_samples,
        'NONNORMAL_SYNTH': nonnormal_samples
    }

    # 2. Группы (все возможные тройки из 10 критериев)
    all_groups = [list(comb) for comb in combinations(all_criteria_names, 3)]
    print(f"Всего групп: {len(all_groups)}")

    # 3. Калибровка
    stat_dists, p_dists, shift_params = calibrate_all(n_sim=N_SIM)
    gamma_params = calibrate_gamma(all_groups, p_dists, n_sim=N_SIM)
    mult_dists = calibrate_mult(all_groups, stat_dists, n_sim=N_SIM)

    # 4. Анализ
    all_results = []
    for data_name, samples in data_types.items():
        print(f"\n=== АНАЛИЗ {data_name} ===")
        df = analyze_samples(samples, all_groups, p_dists, gamma_params, mult_dists, stat_dists, shift_params)
        df['data_type'] = data_name
        all_results.append(df)

    full_df = pd.concat(all_results, ignore_index=True)
    full_df['target_decision'] = full_df['shapiro_orig_p'] > ALPHA

    # 5. Оценка согласия
    def compute_agreement(group_sub):
        agreement = {}
        for method in ['fisher_p', 'cgd_p', 'egd_p', 'mult_p']:
            sub = group_sub[~group_sub[method].isna()]
            if len(sub) > 0:
                agreement[method] = np.mean((sub[method] > ALPHA) == sub['target_decision'])
            else:
                agreement[method] = np.nan
        return agreement

    summary = []
    for data_name in data_types.keys():
        for group in all_groups:
            key = str(tuple(group))
            sub = full_df[(full_df['data_type'] == data_name) & (full_df['group'] == key)]
            if len(sub) == 0:
                continue
            ag = compute_agreement(sub)
            summary.append({
                'data_type': data_name,
                'group': key,
                'fisher_agreement': ag.get('fisher_p', np.nan),
                'cgd_agreement': ag.get('cgd_p', np.nan),
                'egd_agreement': ag.get('egd_p', np.nan),
                'mult_agreement': ag.get('mult_p', np.nan)
            })

    summary_df = pd.DataFrame(summary)
    print("\n=== СВОДКА ЛУЧШИХ ГРУПП ПО СОГЛАСИЮ С ЭТАЛОНОМ ===")
    for data_name in data_types.keys():
        print(f"\n--- {data_name} ---")
        sub = summary_df[summary_df['data_type'] == data_name]
        for method in ['fisher_agreement', 'cgd_agreement', 'egd_agreement', 'mult_agreement']:
            if not sub[method].isna().all():
                best = sub.loc[sub[method].idxmax()]
                print(f"  Лучший {method}: группа {best['group']} согласие {best[method]:.3f}")

    summary_df.to_csv('summary_agreement_complete.csv', index=False)
    full_df.to_csv('full_results_complete.csv', index=False)
    print("\nРезультаты сохранены в CSV файлы.")
    print(f"Общее время: {time.time() - start_time:.2f} сек.")


if __name__ == "__main__":
    main()