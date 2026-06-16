import numpy as np
import pandas as pd
from scipy.stats import shapiro, anderson, chi2, norm, spearmanr
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# НАСТРАИВАЕМЫЕ ПАРАМЕТРЫ
# ============================================================
N_SIM = 10000          # число симуляций для Монте-Карло p-значений
TARGET_LEN = 25        # длина расширенной выборки (фрактальная интерполяция)
SIGMA_EPS = 0.15       # шум при фрактальной интерполяции
ALPHA = 0.05           # уровень значимости
RANDOM_SEED = 123      # для воспроизводимости синтетических данных

# ============================================================
# 1. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ДЛЯ БАЗОВЫХ КРИТЕРИЕВ (МОНТЕ-КАРЛО) С ВЫВОДОМ ПРОГРЕССА
# ============================================================
def anderson_pvalue_mc(x, n_sim=N_SIM):
    mu, sigma = np.mean(x), np.std(x, ddof=0)
    if sigma == 0:
        return 1.0
    stat_obs = anderson(x, dist='norm').statistic
    sim_stats = []
    step = max(1, n_sim // 10)
    print(f"      Anderson-Darling MC: 0/{n_sim}", end='')
    for i in range(n_sim):
        sim = np.random.normal(mu, sigma, len(x))
        sim_stats.append(anderson(sim, dist='norm').statistic)
        if (i+1) % step == 0:
            print(f"\r      Anderson-Darling MC: {i+1}/{n_sim}", end='')
    print()
    return np.mean(np.array(sim_stats) >= stat_obs)

def frosini_statistic(x):
    r = np.max(x) - np.min(x)
    s = np.std(x, ddof=0)
    return r / s if s > 0 else 0

def frosini_pvalue_mc(x, n_sim=N_SIM):
    mu, sigma = np.mean(x), np.std(x, ddof=0)
    if sigma == 0:
        return 1.0
    stat_obs = frosini_statistic(x)
    sim_stats = []
    step = max(1, n_sim // 10)
    print(f"      Frosini MC: 0/{n_sim}", end='')
    for i in range(n_sim):
        sim = np.random.normal(mu, sigma, len(x))
        r = np.max(sim) - np.min(sim)
        s = np.std(sim, ddof=0)
        val = r / s if s > 0 else 0
        sim_stats.append(val)
        if (i+1) % step == 0:
            print(f"\r      Frosini MC: {i+1}/{n_sim}", end='')
    print()
    return np.mean(np.array(sim_stats) >= stat_obs)

def murota_takeuchi_statistic(x):
    xs = np.sort(x)
    if xs[1] == xs[0]:
        return 0.0
    return (xs[-1] - xs[-2]) / (xs[1] - xs[0])

def murota_pvalue_mc(x, n_sim=N_SIM):
    mu, sigma = np.mean(x), np.std(x, ddof=0)
    if sigma == 0:
        return 1.0
    stat_obs = murota_takeuchi_statistic(x)
    sim_stats = []
    step = max(1, n_sim // 10)
    print(f"      Murota-Takeuchi MC: 0/{n_sim}", end='')
    for i in range(n_sim):
        sim = np.random.normal(mu, sigma, len(x))
        s = np.sort(sim)
        val = (s[-1] - s[-2]) / (s[1] - s[0]) if s[1] != s[0] else 0.0
        sim_stats.append(val)
        if (i+1) % step == 0:
            print(f"\r      Murota-Takeuchi MC: {i+1}/{n_sim}", end='')
    print()
    return np.mean(np.array(sim_stats) >= stat_obs)

def hurst_statistic(x):
    n = len(x)
    y = x - np.mean(x)
    z = np.cumsum(y)
    R = np.max(z) - np.min(z)
    S = np.std(x, ddof=0)
    if S == 0:
        return 0.5
    rs = R / S
    return np.log(rs) / np.log(n) if rs > 0 else 0.5

def hurst_pvalue_mc(x, n_sim=N_SIM):
    mu, sigma = np.mean(x), np.std(x, ddof=0)
    if sigma == 0:
        return 1.0
    H_obs = hurst_statistic(x)
    sim_H = []
    step = max(1, n_sim // 10)
    print(f"      Hurst MC: 0/{n_sim}", end='')
    for i in range(n_sim):
        sim = np.random.normal(mu, sigma, len(x))
        sim_H.append(hurst_statistic(sim))
        if (i+1) % step == 0:
            print(f"\r      Hurst MC: {i+1}/{n_sim}", end='')
    print()
    p = 2 * min(np.mean(np.array(sim_H) >= H_obs), np.mean(np.array(sim_H) <= H_obs))
    return p

# ============================================================
# 2. ФРАКТАЛЬНАЯ ИНТЕРПОЛЯЦИЯ (расширение выборки)
# ============================================================
def fractal_interpolate_to_len(series, target_len=TARGET_LEN, sigma_eps=SIGMA_EPS):
    n = len(series)
    if n >= target_len:
        return series[:target_len]
    m = int(np.ceil((target_len - n) / (n - 1)))
    k = np.array([series[i+1] / series[i] for i in range(n-1)])
    eps = np.random.normal(0, sigma_eps, size=n-1)
    k_noisy = k * np.exp(eps)
    new = [series[0]]
    for i in range(n-1):
        for j in range(1, m+1):
            t = j / (m+1)
            val = series[i] * (k_noisy[i] ** t)
            new.append(val)
        new.append(series[i+1])
    return np.array(new[:target_len])

# ============================================================
# 3. МЕТОДЫ ОБЪЕДИНЕНИЯ P-ЗНАЧЕНИЙ
# ============================================================
def fisher_combine(p_vals):
    stat = -2 * np.sum(np.log(p_vals))
    return chi2.sf(stat, df=2*len(p_vals))

def lippak_combine(p_vals, cov_matrix):
    k = len(p_vals)
    z = norm.ppf(1 - np.array(p_vals))
    cov = cov_matrix + np.eye(k) * 1e-8
    try:
        inv_cov = np.linalg.inv(cov)
        Q = z @ inv_cov @ z
        return chi2.sf(Q, df=k)
    except np.linalg.LinAlgError:
        return fisher_combine(p_vals)

def logistic_combine(p_vals, null_dist=None):
    logit_sum = np.sum(np.log(p_vals / (1 - p_vals)))
    if null_dist is not None:
        return np.mean(null_dist >= logit_sum)
    else:
        return logit_sum

# ============================================================
# 4. ГЕНЕРАЦИЯ СИНТЕТИЧЕСКИХ ДАННЫХ
# ============================================================
def generate_synthetic_data(seed=RANDOM_SEED):
    np.random.seed(seed)
    n_stages = 6
    n_parts = 10
    n_meas = 5
    mean_real = 15.0
    std_real = 1.0

    normal_stages = []
    for _ in range(n_stages):
        stage_data = []
        for _ in range(n_parts):
            sample = np.random.normal(mean_real, std_real, n_meas)
            stage_data.append(sample)
        normal_stages.append(np.array(stage_data).T)

    nonnormal_stages = []
    for _ in range(n_stages):
        stage_data = []
        for _ in range(n_parts):
            if np.random.rand() < 0.8:
                sample = np.random.normal(mean_real, std_real, n_meas)
            else:
                sample = np.random.normal(mean_real + 2.0, std_real * 1.5, n_meas)
            stage_data.append(sample)
        nonnormal_stages.append(np.array(stage_data).T)
    return normal_stages, nonnormal_stages

# ============================================================
# 5. ЗАГРУЗКА РЕАЛЬНЫХ ДАННЫХ
# ============================================================
def load_real_data(file_path='C:\\Users\\ankiw\\PycharmProjects\\MicroStatCriteria\\Исходные данные 26_01_2026.xlsx'):
    try:
        df = pd.read_excel(file_path, sheet_name='Лист1', header=None, skiprows=2, nrows=30, usecols='C:L')
        data = df.values.astype(float)
        data = np.where(data == '14,:', 14.0, data)
        data = data.astype(float)
        print("Реальные данные загружены из Excel-файла.")
    except Exception as e:
        print(f"Не удалось загрузить Excel-файл. Используем встроенную таблицу. {e}")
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
    return data

# ============================================================
# 6. ВЫЧИСЛЕНИЕ P-ЗНАЧЕНИЙ ПЯТИ ТЕСТОВ ДЛЯ ВСЕХ ВЫБОРОК (С ВЫВОДОМ ПРОГРЕССА)
# ============================================================
def compute_all_pvalues(stages_data, data_name=""):
    samples = []
    for stage_data in stages_data:
        for col in range(stage_data.shape[1]):
            samples.append(stage_data[:, col])
    n_samples = len(samples)
    pvals = np.zeros((n_samples, 5))
    for i, sample in enumerate(samples):
        print(f"  [{data_name}] Выборка {i+1}/{n_samples}: Шапиро (встроен)", end='')
        pvals[i, 0] = shapiro(sample)[1]
        print(f"\r  [{data_name}] Выборка {i+1}/{n_samples}: Фроцини", end='')
        pvals[i, 1] = frosini_pvalue_mc(sample, n_sim=N_SIM)
        print(f"\r  [{data_name}] Выборка {i+1}/{n_samples}: Андерсона-Дарлинга", end='')
        pvals[i, 2] = anderson_pvalue_mc(sample, n_sim=N_SIM)
        print(f"\r  [{data_name}] Выборка {i+1}/{n_samples}: Муроты-Такеучи", end='')
        pvals[i, 3] = murota_pvalue_mc(sample, n_sim=N_SIM)
        print(f"\r  [{data_name}] Выборка {i+1}/{n_samples}: Херста", end='')
        pvals[i, 4] = hurst_pvalue_mc(sample, n_sim=N_SIM)
        print(f"\r  [{data_name}] Выборка {i+1}/{n_samples} завершена          ")
    return pvals

def estimate_lippak_covariance(all_pvalues):
    z = norm.ppf(1 - all_pvalues)
    return np.cov(z, rowvar=False)

def generate_logistic_null(groups, n_sim=10000, sample_size=5, mu=15.0, sigma=1.0):
    print("Генерация нулевого распределения для логистического метода...")
    null_dist = {g: [] for g in groups}
    step = max(1, n_sim // 10)
    for i in range(n_sim):
        sim_sample = np.random.normal(mu, sigma, sample_size)
        p_sh = shapiro(sim_sample)[1]
        p_fr = frosini_pvalue_mc(sim_sample, n_sim=N_SIM//2)
        p_ad = anderson_pvalue_mc(sim_sample, n_sim=N_SIM//2)
        p_mt = murota_pvalue_mc(sim_sample, n_sim=N_SIM//2)
        p_h = hurst_pvalue_mc(sim_sample, n_sim=N_SIM//2)
        all_p = np.array([p_sh, p_fr, p_ad, p_mt, p_h])
        for gname, idx in groups.items():
            p_sub = all_p[idx]
            L = np.sum(np.log(p_sub / (1 - p_sub)))
            null_dist[gname].append(L)
        if (i+1) % step == 0:
            print(f"  Логистический: {i+1}/{n_sim}")
    return {g: np.array(v) for g, v in null_dist.items()}

# ============================================================
# 7. АНАЛИЗ ДЛЯ ОДНОГО ТИПА ДАННЫХ (С ВЫВОДОМ ПРОГРЕССА)
# ============================================================
def analyze_data(stages_orig, stages_fract, name, groups, logistic_null=None):
    print(f"\n=== АНАЛИЗ {name} ===")
    print("Вычисление p-значений для исходных выборок (n=5)...")
    p_orig = compute_all_pvalues(stages_orig, f"{name}_orig")
    print("Вычисление p-значений для фрактальных выборок (n=25)...")
    p_fract = compute_all_pvalues(stages_fract, f"{name}_fract")
    target_p = p_orig[:, 0]
    target_decision = target_p <= ALPHA

    results = []
    for data_type, p_matrix in [('orig', p_orig), ('fract', p_fract)]:
        print(f"  Оценка ковариационных матриц Липпака для {data_type}...")
        cov_mats = {}
        for gname, idx in groups.items():
            cov_mats[gname] = estimate_lippak_covariance(p_matrix[:, idx])
        print(f"  Комбинирование p-значений для {data_type}...")
        for i in range(p_matrix.shape[0]):
            if (i+1) % 10 == 0:
                print(f"    {data_type}: обработано {i+1}/{p_matrix.shape[0]} выборок")
            for gname, idx in groups.items():
                p_sub = p_matrix[i, idx]
                p_fisher = fisher_combine(p_sub)
                p_lippak = lippak_combine(p_sub, cov_mats[gname])
                if logistic_null is not None and gname in logistic_null:
                    L_obs = logistic_combine(p_sub)
                    p_logistic = np.mean(logistic_null[gname] >= L_obs)
                else:
                    p_logistic = np.nan
                results.append({
                    'data': name, 'type': data_type, 'sample_idx': i, 'group': gname,
                    'p_fisher': p_fisher, 'p_lippak': p_lippak, 'p_logistic': p_logistic,
                    'target_p': target_p[i], 'target_decision': target_decision[i]
                })
    df = pd.DataFrame(results)
    summary = []
    for data_type in ['orig', 'fract']:
        for method, col in [('fisher','p_fisher'), ('lippak','p_lippak'), ('logistic','p_logistic')]:
            for gname in groups:
                sub = df[(df['type']==data_type) & (df['group']==gname)]
                if sub.empty or sub[col].isna().all():
                    continue
                agreement = ((sub[col] <= ALPHA) == sub['target_decision']).mean()
                corr = spearmanr(sub['target_p'], sub[col])[0] if len(sub)>1 else np.nan
                summary.append({
                    'data': name, 'type': data_type, 'group': gname, 'method': method,
                    'agreement': agreement, 'correlation': corr
                })
    return df, pd.DataFrame(summary)

# ============================================================
# 8. ОСНОВНАЯ ФУНКЦИЯ
# ============================================================
def main():
    # Реальные данные
    real_data = load_real_data()
    n_stages = 6
    n_parts = 10
    n_meas = 5
    real_stages_orig = [real_data[i*n_meas:(i+1)*n_meas, :] for i in range(n_stages)]
    print("Фрактальное расширение реальных данных...")
    real_stages_fract = []
    for stage_idx, stage in enumerate(real_stages_orig):
        print(f"  Этап {stage_idx+1}/6")
        fract_stage = []
        for col in range(n_parts):
            sample = stage[:, col]
            fract_sample = fractal_interpolate_to_len(sample)
            fract_stage.append(fract_sample)
        real_stages_fract.append(np.array(fract_stage).T)

    # Синтетические данные
    print("Генерация синтетических нормальных и ненормальных данных...")
    normal_orig, nonnormal_orig = generate_synthetic_data()
    def expand(stages):
        expanded = []
        for stage_idx, stage in enumerate(stages):
            print(f"  Расширение этапа {stage_idx+1}/6")
            stage_exp = []
            for col in range(n_parts):
                sample = stage[:, col]
                stage_exp.append(fractal_interpolate_to_len(sample))
            expanded.append(np.array(stage_exp).T)
        return expanded
    normal_fract = expand(normal_orig)
    nonnormal_fract = expand(nonnormal_orig)

    # Группы (индексы: 0=Sh,1=Fr,2=AD,3=MT,4=H)
    groups = {
        'G1': [0,1,2], 'G2': [0,3,4], 'G3': [2,1,4], 'G4': [0,2,3], 'G5': [1,3,4],
        'G6': [0,1,2,4], 'G7': [0,1,2,3], 'G8': [0,2,3,4], 'G9': [1,2,3,4], 'G10': [0,1,2,3,4]
    }

    # Нулевое распределение для логистического метода (на основе реальных данных)
    all_real_samples = [sample for stage in real_stages_orig for col in range(n_parts) for sample in [stage[:, col]]]
    global_mean = np.mean([np.mean(s) for s in all_real_samples])
    global_std = np.mean([np.std(s, ddof=0) for s in all_real_samples])
    print(f"Глобальное среднее: {global_mean:.3f}, СКО: {global_std:.3f}")
    logistic_null = generate_logistic_null(groups, n_sim=10000, sample_size=5, mu=global_mean, sigma=global_std)

    # Анализ
    _, sum_real = analyze_data(real_stages_orig, real_stages_fract, 'REAL', groups, logistic_null)
    _, sum_norm = analyze_data(normal_orig, normal_fract, 'NORMAL_SYNTH', groups, logistic_null)
    _, sum_nonnorm = analyze_data(nonnormal_orig, nonnormal_fract, 'NONNORMAL_SYNTH', groups, logistic_null)

    final = pd.concat([sum_real, sum_norm, sum_nonnorm], ignore_index=True)
    print("\n=== СВОДКА РЕЗУЛЬТАТОВ ===")
    print(final.round(4))
    final.to_csv('experiment_summary.csv', index=False)
    print("Сохранено в experiment_summary.csv")

if __name__ == "__main__":
    main()