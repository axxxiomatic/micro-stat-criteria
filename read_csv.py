import pandas as pd
import numpy as np

# Настройки для полного вывода
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.max_rows', 20)

# Загружаем данные
df = pd.read_csv('full_results.csv')

# Параметры
alpha = 0.05
data_types = ['NORMAL_SYNTH', 'NONNORMAL_SYNTH']

# Функция для доли отвержений
def rejection_rate(p_vals):
    return np.mean(p_vals <= alpha) if len(p_vals) > 0 else np.nan

# Сбор сводки
summary = []
for data_type in data_types:
    for group in df['group'].unique():
        sub = df[(df['data_type'] == data_type) & (df['group'] == group)]
        if len(sub) == 0:
            continue
        shapiro_rej = rejection_rate(sub['shapiro_orig_p'])
        fisher_rej = rejection_rate(sub['fisher_p'])
        cgd_rej = rejection_rate(sub['cgd_p'])
        egd_rej = rejection_rate(sub['egd_p'])
        mult_rej = rejection_rate(sub['mult_p'])
        summary.append({
            'data_type': data_type,
            'group': group,
            'shapiro_rejection': shapiro_rej,
            'fisher_rejection': fisher_rej,
            'cgd_rejection': cgd_rej,
            'egd_rejection': egd_rej,
            'mult_rejection': mult_rej
        })

summary_df = pd.DataFrame(summary)
summary_df.to_csv('rejection_rates.csv', index=False)

# Разделяем по типам данных
normal_sub = summary_df[summary_df['data_type'] == 'NORMAL_SYNTH']
nonnormal_sub = summary_df[summary_df['data_type'] == 'NONNORMAL_SYNTH']

# Объединяем
merged = normal_sub.merge(nonnormal_sub, on='group', suffixes=('_normal', '_nonnormal'))

# Фильтр: ошибка первого рода <= 0.06 для всех трёх методов
filtered = merged[(merged['fisher_rejection_normal'] <= 0.06) &
                  (merged['cgd_rejection_normal'] <= 0.06) &
                  (merged['egd_rejection_normal'] <= 0.06)]

# Сортировка по мощности (fisher на ненормальных)
filtered_sorted = filtered.sort_values('fisher_rejection_nonnormal', ascending=False)

print(f"Всего групп: {len(merged)}")
print(f"Прошли фильтр: {len(filtered)}")

print("\n=== Лучшие группы по мощности (контроль ошибки первого рода) ===")
print(filtered_sorted[['group',
                       'fisher_rejection_normal', 'fisher_rejection_nonnormal',
                       'cgd_rejection_normal', 'cgd_rejection_nonnormal',
                       'egd_rejection_normal', 'egd_rejection_nonnormal',
                       'shapiro_rejection_normal', 'shapiro_rejection_nonnormal']].head(10))

print("\n=== Эталонный Шапиро на тех же группах ===")
print(filtered_sorted[['group', 'shapiro_rejection_normal', 'shapiro_rejection_nonnormal']].head(10))