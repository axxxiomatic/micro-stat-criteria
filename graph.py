import logging
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Импорт предварительно обработанных данных
try:
    from read_csv import filtered_sorted, merged
except ImportError:
    logging.error("Не удалось импортировать filtered_sorted и merged из read_csv.py")
    sys.exit(1)

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Конфигурация путей и параметров
CONFIG = {
    'data_dir': Path('.'),
    'output_dir': Path('.'),
    'rejection_file': 'rejection_rates.csv',
    'agreement_file': 'summary_agreement_complete.csv',
    'full_results_file': 'full_results.csv',
    'top_n': 10,
    'top_n_agreement': 20,
    'best_group': "('Shapiro', 'DagostinoPearson', 'Shapiro_SB')",
    'fig_dpi': 300,
    'show_plots': True,  # отображать ли графики после сохранения
}

# Параметры стиля графиков
PLOT_STYLE = {
    'figure.figsize': (14, 7),
    'font.size': 12,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
}


def setup_style():
    """Применяет глобальные настройки стиля matplotlib и seaborn."""
    sns.set_theme(style='darkgrid')
    plt.rcParams.update(PLOT_STYLE)


def load_data() -> dict:
    """
    Загружает все необходимые CSV-файлы и возвращает словарь с DataFrame.

    Returns:
        dict: Словарь с ключами 'rejection', 'agreement', 'full'.
        В случае ошибки логирует и завершает выполнение.
    """
    data = {}
    files = {
        'rejection': CONFIG['data_dir'] / CONFIG['rejection_file'],
        'agreement': CONFIG['data_dir'] / CONFIG['agreement_file'],
        'full': CONFIG['data_dir'] / CONFIG['full_results_file'],
    }
    for name, path in files.items():
        try:
            if not path.exists():
                raise FileNotFoundError(f"Файл {path} не найден")
            data[name] = pd.read_csv(path)
            logger.info(f"Загружен {name}: {len(data[name])} записей")
        except Exception as e:
            logger.error(f"Ошибка загрузки {name}: {e}")
            sys.exit(1)
    return data


def plot_power_comparison(top_groups: pd.DataFrame, save_path: Path) -> None:
    """
    Строит столбчатую диаграмму мощности для топ-N групп.

    Args:
        top_groups: DataFrame с колонками group, shapiro_rejection_nonnormal,
                    fisher_rejection_nonnormal, cgd_rejection_nonnormal,
                    egd_rejection_nonnormal, mult_rejection_nonnormal.
        save_path: Путь для сохранения графика.
    """
    if top_groups.empty:
        logger.warning("Нет данных для power_comparison")
        return

    plt.figure(figsize=CONFIG['figure_figsize'] if 'figure_figsize' in CONFIG else (14, 7))
    x = np.arange(len(top_groups))
    width = 0.15

    plt.bar(x - 2*width, top_groups['shapiro_rejection_nonnormal'], width,
            label='Критерий Шапиро-Уилка', color='gray')
    plt.bar(x - width, top_groups['fisher_rejection_nonnormal'], width,
            label='Метод Фишера', color='blue')
    plt.bar(x, top_groups['cgd_rejection_nonnormal'], width,
            label='CGD', color='green')
    plt.bar(x + width, top_groups['egd_rejection_nonnormal'], width,
            label='EGD', color='orange')
    plt.bar(x + 2*width, top_groups['mult_rejection_nonnormal'], width,
            label='Mult', color='red')

    plt.xlabel('Группа критериев')
    plt.ylabel('Мощность (доля отвержений)')
    plt.title('Сравнение мощности комбинированных критериев с эталоном')
    plt.xticks(x, top_groups['group'], rotation=45, ha='right', fontsize=8)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=CONFIG['fig_dpi'])
    logger.info(f"График сохранён: {save_path}")
    if CONFIG.get('show_plots', False):
        plt.show()
    plt.close()


def plot_error_power_tradeoff(all_groups: pd.DataFrame, save_path: Path) -> None:
    """
    Строит точечный график компромисса между ошибкой первого рода и мощностью.

    Args:
        all_groups: DataFrame с колонками fisher_rejection_normal,
                    fisher_rejection_nonnormal, cgd_rejection_normal,
                    cgd_rejection_nonnormal, egd_rejection_normal,
                    egd_rejection_nonnormal.
        save_path: Путь для сохранения.
    """
    if all_groups.empty:
        logger.warning("Нет данных для error_power_tradeoff")
        return

    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=all_groups, x='fisher_rejection_normal',
                    y='fisher_rejection_nonnormal', label='Метод Фишера', alpha=0.6)
    sns.scatterplot(data=all_groups, x='cgd_rejection_normal',
                    y='cgd_rejection_nonnormal', label='CGD', alpha=0.6)
    sns.scatterplot(data=all_groups, x='egd_rejection_normal',
                    y='egd_rejection_nonnormal', label='EGD', alpha=0.6)

    # Эталон (одна точка)
    plt.scatter([0.0333], [0.1], color='black', marker='*', s=200,
                label='Шапиро-Уилк')
    plt.axhline(y=0.1, color='gray', linestyle='--', alpha=0.5)
    plt.axvline(x=0.05, color='gray', linestyle='--', alpha=0.5)
    plt.xlabel('Ошибка первого рода (нормальные данные)')
    plt.ylabel('Мощность (ненормальные данные)')
    plt.title('Компромисс между ошибкой первого рода и мощностью')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=CONFIG['fig_dpi'])
    logger.info(f"График сохранён: {save_path}")
    if CONFIG.get('show_plots', False):
        plt.show()
    plt.close()


def plot_agreement_heatmap(agreement: pd.DataFrame, save_path: Path,
                           top_n: int = 20) -> None:
    """
    Строит тепловую карту согласия с эталоном для топ-N групп на реальных данных.

    Args:
        agreement: DataFrame с колонками data_type, group, fisher_agreement,
                   cgd_agreement, egd_agreement, mult_agreement.
        save_path: Путь для сохранения.
        top_n: Количество отображаемых групп.
    """
    if agreement.empty:
        logger.warning("Нет данных для agreement_heatmap")
        return

    agreement_real = agreement[agreement['data_type'] == 'REAL']
    if agreement_real.empty:
        logger.warning("Нет данных типа REAL для agreement_heatmap")
        return

    # Выбор топ-N групп по среднему согласию метода Фишера
    top_groups = (agreement_real.groupby('group')['fisher_agreement'].mean()
                  .sort_values(ascending=False).head(top_n).index)
    agreement_top = agreement_real[agreement_real['group'].isin(top_groups)]

    # Переформатирование для тепловой карты
    pivot = agreement_top.melt(
        id_vars=['group'],
        value_vars=['fisher_agreement', 'cgd_agreement',
                    'egd_agreement', 'mult_agreement'],
        var_name='method', value_name='agreement'
    )
    pivot['method'] = pivot['method'].str.replace('_agreement', '')
    pivot = pivot.pivot(index='group', columns='method', values='agreement')

    plt.figure(figsize=(12, 8))
    sns.heatmap(pivot, annot=True, cmap='RdYlGn', vmin=0.8, vmax=1.0, fmt='.3f')
    plt.title(f'Согласие с эталоном на реальных данных (топ-{top_n} групп)')
    plt.tight_layout()
    plt.savefig(save_path, dpi=CONFIG['fig_dpi'])
    logger.info(f"График сохранён: {save_path}")
    if CONFIG.get('show_plots', False):
        plt.show()
    plt.close()


def plot_qq_plot(full: pd.DataFrame, best_group: str, save_path: Path) -> None:
    """
    Строит Q-Q plot для p-значений лучшей группы на нормальных данных.

    Args:
        full: DataFrame с колонками group, data_type, fisher_p.
        best_group: Строка с названием группы.
        save_path: Путь для сохранения.
    """
    best_data = full[(full['group'] == best_group) &
                     (full['data_type'] == 'NORMAL_SYNTH')]
    if best_data.empty:
        logger.warning("Нет данных для qq_plot (best_group)")
        return

    p_vals = best_data['fisher_p'].dropna()
    if p_vals.empty:
        logger.warning("Нет p-значений для qq_plot")
        return

    p_sorted = np.sort(p_vals)
    n = len(p_sorted)
    theoretical = (np.arange(1, n+1) - 0.5) / n

    plt.figure(figsize=(8, 8))
    plt.scatter(theoretical, p_sorted, alpha=0.7, s=10)
    plt.plot([0, 1], [0, 1], 'r--')
    plt.xlabel('Теоретические квантили (равномерное)')
    plt.ylabel('Эмпирические квантили p-значений')
    plt.title('Q-Q plot для лучшей группы (метод комбинации Фишера) на нормальных данных')
    plt.tight_layout()
    plt.savefig(save_path, dpi=CONFIG['fig_dpi'])
    logger.info(f"График сохранён: {save_path}")
    if CONFIG.get('show_plots', False):
        plt.show()
    plt.close()


def plot_p_correlation(full: pd.DataFrame, best_group: str, save_path: Path) -> None:
    """
    Строит диаграмму рассеяния p-значений Шапиро vs комбинированного критерия
    на реальных данных для лучшей группы.

    Args:
        full: DataFrame с колонками group, data_type, shapiro_orig_p, fisher_p.
        best_group: Строка с названием группы.
        save_path: Путь для сохранения.
    """
    best_real = full[(full['group'] == best_group) &
                     (full['data_type'] == 'REAL')]
    if best_real.empty:
        logger.warning("Нет данных для p_correlation (best_group на REAL)")
        return

    plt.figure(figsize=(8, 8))
    plt.scatter(best_real['shapiro_orig_p'], best_real['fisher_p'], alpha=0.7)
    plt.plot([0, 1], [0, 1], 'r--')
    plt.xlabel('p-значение Шапиро-Уилка (эталон)')
    plt.ylabel('p-значение комбинированного критерия (методом Фишера)')
    plt.title('Корреляция эталонных и комбинированных p-значений (реальные данные)')
    plt.tight_layout()
    plt.savefig(save_path, dpi=CONFIG['fig_dpi'])
    logger.info(f"График сохранён: {save_path}")
    if CONFIG.get('show_plots', False):
        plt.show()
    plt.close()


def plot_p_distribution(p_vals: pd.Series, save_path: Path) -> None:
    """
    Строит гистограмму распределения p-значений.

    Args:
        p_vals: Серия p-значений.
        save_path: Путь для сохранения.
    """
    if p_vals.empty:
        logger.warning("Нет p-значений для p_distribution")
        return

    plt.figure(figsize=(8, 6))
    plt.hist(p_vals, bins=20, density=True, alpha=0.7, edgecolor='black')
    plt.axhline(y=1, color='r', linestyle='--', alpha=0.5,
                label='Равномерное распределение')
    plt.xlabel('p-значение')
    plt.ylabel('Плотность')
    plt.title('Распределение p-значений комбинированного критерия (методом Фишера) на нормальных данных')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=CONFIG['fig_dpi'])
    logger.info(f"График сохранён: {save_path}")
    if CONFIG.get('show_plots', False):
        plt.show()
    plt.close()


def plot_boxplot_errors_power(all_groups: pd.DataFrame, save_path: Path) -> None:
    """
    Строит boxplot распределения ошибки первого рода и мощности по методам.

    Args:
        all_groups: DataFrame с колонками fisher_rejection_normal,
                    fisher_rejection_nonnormal, cgd_rejection_normal,
                    cgd_rejection_nonnormal, egd_rejection_normal,
                    egd_rejection_nonnormal, mult_rejection_normal,
                    mult_rejection_nonnormal.
        save_path: Путь для сохранения.
    """
    if all_groups.empty:
        logger.warning("Нет данных для boxplot_errors_power")
        return

    methods = ['fisher', 'cgd', 'egd', 'mult']
    data = []
    for method in methods:
        rej_col = f'{method}_rejection_normal'
        pow_col = f'{method}_rejection_nonnormal'
        # Проверка наличия колонок
        if rej_col not in all_groups.columns or pow_col not in all_groups.columns:
            logger.warning(f"Колонки {rej_col} или {pow_col} отсутствуют")
            continue
        for _, row in all_groups.iterrows():
            data.append({'method': method.capitalize(), 'metric': 'Ошибка I рода',
                         'value': row[rej_col]})
            data.append({'method': method.capitalize(), 'metric': 'Мощность',
                         'value': row[pow_col]})
    if not data:
        logger.warning("Нет данных для boxplot")
        return

    df_plot = pd.DataFrame(data)
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=df_plot, x='method', y='value', hue='metric')
    plt.axhline(y=0.05, color='gray', linestyle='--', alpha=0.7)
    plt.xlabel('Метод объединения')
    plt.ylabel('Доля отвержений')
    plt.title('Распределение ошибки первого рода и мощности по методам')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=CONFIG['fig_dpi'])
    logger.info(f"График сохранён: {save_path}")
    if CONFIG.get('show_plots', False):
        plt.show()
    plt.close()


def plot_agreement_boxplot(agreement: pd.DataFrame, save_path: Path) -> None:
    """
    Строит boxplot согласия с эталоном на реальных данных по методам.

    Args:
        agreement: DataFrame с колонками data_type, group, fisher_agreement,
                   cgd_agreement, egd_agreement, mult_agreement.
        save_path: Путь для сохранения.
    """
    if agreement.empty:
        logger.warning("Нет данных для agreement_boxplot")
        return

    agreement_real = agreement[agreement['data_type'] == 'REAL']
    if agreement_real.empty:
        logger.warning("Нет данных типа REAL для agreement_boxplot")
        return

    melted = agreement_real.melt(
        id_vars=['group'],
        value_vars=['fisher_agreement', 'cgd_agreement',
                    'egd_agreement', 'mult_agreement'],
        var_name='method', value_name='agreement'
    )
    melted['method'] = melted['method'].str.replace('_agreement', '')

    plt.figure(figsize=(10, 6))
    sns.boxplot(data=melted, x='method', y='agreement', palette='Set2')
    plt.axhline(y=0.9, color='gray', linestyle='--', alpha=0.5)
    plt.xlabel('Метод объединения')
    plt.ylabel('Согласие с эталоном')
    plt.title('Сравнение согласия с эталоном на реальных данных')
    plt.tight_layout()
    plt.savefig(save_path, dpi=CONFIG['fig_dpi'])
    logger.info(f"График сохранён: {save_path}")
    if CONFIG.get('show_plots', False):
        plt.show()
    plt.close()


# Загрузка данных и построение всех графиков
setup_style()
logger.info("Начало построения графиков")

# Загрузка данных
data = load_data()
rejection = data['rejection']   # не используется, но загружено
agreement = data['agreement']
full = data['full']

# Данные из внешнего модуля
top_groups = filtered_sorted.head(CONFIG['top_n'])
all_groups = merged

# Проверка наличия данных
if top_groups.empty:
    logger.warning("top_groups пуст, график power_comparison не будет построен")
if all_groups.empty:
    logger.warning("all_groups пуст, некоторые графики могут быть пропущены")

# Создание выходной директории
output_dir = CONFIG['output_dir']
output_dir.mkdir(parents=True, exist_ok=True)

# Построение графиков
plot_power_comparison(
    top_groups,
    output_dir / 'power_comparison.png'
)

plot_error_power_tradeoff(
    all_groups,
    output_dir / 'error_power_tradeoff.png'
)

plot_agreement_heatmap(
    agreement,
    output_dir / 'agreement_heatmap.png',
    top_n=CONFIG['top_n_agreement']
)

# Для Q-Q plot и корреляции нужна лучшая группа
best_group = CONFIG['best_group']

# Проверка существования нужной группы в full
if best_group not in full['group'].unique():
    logger.warning(f"Группа {best_group} отсутствует в full_results.csv, "
                    "графики qq_plot и p_correlation пропущены")
else:
    plot_qq_plot(full, best_group, output_dir / 'qq_plot_best_group.png')
    plot_p_correlation(full, best_group, output_dir / 'p_correlation.png')

# Для распределения p-значений p_vals извлекаются из full для лучшей группы на нормальных данных
best_normal = full[(full['group'] == best_group) &
                    (full['data_type'] == 'NORMAL_SYNTH')]
if best_normal.empty:
    logger.warning("Нет данных для p_distribution (лучшая группа на NORMAL_SYNTH)")
else:
    p_vals = best_normal['fisher_p'].dropna()
    plot_p_distribution(p_vals, output_dir / 'p_distribution.png')

# Boxplot ошибок и мощности
plot_boxplot_errors_power(all_groups, output_dir / 'boxplot_errors_power.png')

# Boxplot согласия
plot_agreement_boxplot(agreement, output_dir / 'agreement_boxplot.png')

logger.info("Все графики успешно построены")
