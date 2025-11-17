"""
Лабораторна робота №1: Отримання та підготовка Time Series
Варіант 8: Закон зміни похибки – нормальний, експоненційний
Закон зміни тренду – квадратичний, лінійний
Автор: Мамченко Дмитро
Група: ІО-25
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import requests
from datetime import datetime, timedelta
import json
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10


class TimeSeriesAnalyzer:

  def __init__(self):
    self.parsed_data = None
    self.data_columns = []

  def parse_privatbank_data(self):
    currencies = ['USD', 'SEK']

    end_date = datetime.now()
    start_date = end_date - timedelta(days=180)

    all_data = {curr: {'dates': [], 'buy_rates': [], 'sale_rates': []}
                for curr in currencies}

    # API ПриватБанку для архівних курсів
    # https://api.privatbank.ua/p24api/exchange_rates?date=DD.MM.YYYY

    dates = pd.date_range(start=start_date, end=end_date, freq='D')

    print(f"\nПочаток парсингу за період:")
    print(f"Від: {start_date.strftime('%d.%m.%Y')}")
    print(f"До: {end_date.strftime('%d.%m.%Y')}")
    print(f"Всього днів: {len(dates)}")
    print(f"Валюти: {', '.join(currencies)}")

    success_count = 0
    fail_count = 0

    for i, date in enumerate(dates):
      date_str = date.strftime('%d.%m.%Y')
      url = f'https://api.privatbank.ua/p24api/exchange_rates?date={date_str}'

      try:
        response = requests.get(url, timeout=10)

        if response.status_code == 200:
          data = response.json()

          if 'exchangeRate' in data:
            rates_dict = {}

            for rate_info in data['exchangeRate']:
              if 'currency' in rate_info and rate_info[
                'currency'] in currencies:
                curr = rate_info['currency']

                # ПриватБанк може повертати різні поля
                # Для готівкового курсу: purchaseRate, saleRate
                # Для безготівкового: purchaseRateNB, saleRateNB
                purchase = rate_info.get('purchaseRateNB') or rate_info.get(
                    'purchaseRate')
                sale = rate_info.get('saleRateNB') or rate_info.get('saleRate')

                if purchase and sale:
                  rates_dict[curr] = {
                    'purchase': float(purchase),
                    'sale': float(sale)
                  }

            if len(rates_dict) == len(currencies):
              for curr in currencies:
                all_data[curr]['dates'].append(date)
                all_data[curr]['buy_rates'].append(rates_dict[curr]['purchase'])
                all_data[curr]['sale_rates'].append(rates_dict[curr]['sale'])
              success_count += 1
            else:
              fail_count += 1
          else:
            fail_count += 1
        else:
          fail_count += 1

      except Exception as e:
        fail_count += 1
        if i % 100 == 0:
          print(f"Помилка для {date_str}: {str(e)[:50]}")

      if i % 10 == 0:
        import time
        time.sleep(0.05)  # щоб не перевантажувати API

    print(f"\nЗавантаження завершено:")
    print(f"Успішно: {success_count} днів")
    print(f"Помилок: {fail_count} днів")

    if success_count == 0:
      print("Не вдалося спарсити жодного запису.")
      return None

    df_data = {'Дата': all_data[currencies[0]]['dates']}

    for curr in currencies:
      avg_rates = [(buy + sale) / 2
                   for buy, sale in zip(all_data[curr]['buy_rates'],
                                        all_data[curr]['sale_rates'])]
      df_data[f'{curr}_Buy'] = all_data[curr]['buy_rates']
      df_data[f'{curr}_Sale'] = all_data[curr]['sale_rates']
      df_data[f'{curr}_Avg'] = avg_rates

    self.parsed_data = pd.DataFrame(df_data)
    self.data_columns = [f'{curr}_Avg' for curr in currencies]

    filename = 'parsed_privatbank_data.csv'
    self.parsed_data.to_csv(filename, index=False, encoding='utf-8')

    print("Парсинг завершено успішно:")
    print(f"Файл: {filename}")
    print(f"Кількість записів: {len(self.parsed_data)}")
    print(f"Період: {self.parsed_data['Дата'].iloc[0].strftime('%Y-%m-%d')} - "
          f"{self.parsed_data['Дата'].iloc[-1].strftime('%Y-%m-%d')}")

    print("\nСтатистика по валютах:")
    for curr in currencies:
      avg_col = f'{curr}_Avg'
      print(f"\n{curr}:")
      print(f"Min: {self.parsed_data[avg_col].min():.4f} UAH")
      print(f"Max: {self.parsed_data[avg_col].max():.4f} UAH")
      print(f"Avg: {self.parsed_data[avg_col].mean():.4f} UAH")
      print(
          f"Change: {((self.parsed_data[avg_col].iloc[-1] / self.parsed_data[avg_col].iloc[0] - 1) * 100):.2f}%")

    return self.parsed_data

  def calculate_statistics(self, data, name="Dataset"):
    return {
      'name': name,
      'mean': np.mean(data),
      'variance': np.var(data, ddof=1),
      'std': np.std(data, ddof=1),
      'min': np.min(data),
      'max': np.max(data),
      'median': np.median(data),
      'size': len(data)
    }

  def print_statistics(self, stats_dict):
    print(f"Статистичні характеристики: {stats_dict['name']}")
    print(f"Математичне сподівання (Mean):        {stats_dict['mean']:.4f}")
    print(f"Дисперсія (Variance):                 {stats_dict['variance']:.4f}")
    print(f"Середньоквадратичне відхилення (Std): {stats_dict['std']:.4f}")
    print(f"Мінімум:                              {stats_dict['min']:.4f}")
    print(f"Максимум:                             {stats_dict['max']:.4f}")
    print(f"Медіана:                              {stats_dict['median']:.4f}")
    print(f"Розмір вибірки:                       {stats_dict['size']}")

  # Нормальний закон розподілу
  def generate_normal_noise(self, n, mean=0, std=1):
    return np.random.normal(mean, std, n)

  # Експоненційний закон розподілу
  def generate_exponential_noise(self, n, scale=1):
    return np.random.exponential(scale, n)

  # Квадратичний тренд
  def quadratic_trend(self, x, a=1, b=0, c=0):
    return a * x ** 2 + b * x + c

  # Лінійний тренд
  def linear_trend(self, x, a=1, b=0):
    return a * x + b

  # Адитивна модель
  def create_additive_model(self, trend, noise):
    return trend + noise

  def level_1_analysis(self):
    print("Рівень І: Базові моделі та аналіз спарсених даних")

    n = 200
    x = np.linspace(0, 10, n)

    print("Генерація нормальної випадкової величини")
    normal_noise = self.generate_normal_noise(n, mean=0, std=2)
    stats_noise = self.calculate_statistics(normal_noise, "Нормальна похибка")
    self.print_statistics(stats_noise)

    print("Генерація квадратичного тренду")
    trend = self.quadratic_trend(x, a=1.5, b=2, c=5)
    print(f"Параметри тренду: a=1.5, b=2, c=5")
    print(f"Рівняння: y = 1.5x² + 2x + 5")

    print("Створення адитивної моделі")
    synthetic_series = self.create_additive_model(trend, normal_noise)
    stats_synthetic = self.calculate_statistics(synthetic_series,
                                                "Синтетичний часовий ряд")
    self.print_statistics(stats_synthetic)

    print("Аналіз спарсених реальних даних")
    real_stats = []

    usd_data = self.parsed_data['USD_Avg'].values
    sek_data = self.parsed_data['SEK_Avg'].values
    ratio_data = usd_data / sek_data

    self.parsed_data['USD_SEK_Ratio'] = ratio_data
    analysis_columns = ['USD_Avg', 'SEK_Avg', 'USD_SEK_Ratio']

    for col in analysis_columns:
      data = self.parsed_data[col].values
      stats = self.calculate_statistics(data, f"Спарсені дані: {col}")
      self.print_statistics(stats)
      real_stats.append((col, data, stats))

    plt.figure(figsize=(16, 12))

    ax1 = plt.subplot(3, 3, 1)
    ax1.plot(x, synthetic_series, 'b-', linewidth=1.5, label='Часовий ряд',
             alpha=0.7)
    ax1.plot(x, trend, 'r--', linewidth=2, label='Тренд')
    ax1.set_title('Синтетичний часовий ряд + тренд', fontweight='bold')
    ax1.set_xlabel('Час')
    ax1.set_ylabel('Значення')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2 = plt.subplot(3, 3, 2)
    ax2.hist(normal_noise, bins=30, density=True, alpha=0.7, edgecolor='black',
             color='skyblue')
    ax2.set_title('Розподіл похибки (нормальний)', fontweight='bold')
    ax2.set_xlabel('Значення')
    ax2.set_ylabel('Щільність')
    ax2.grid(True, alpha=0.3)

    ax3 = plt.subplot(3, 3, 3)
    ax3.hist(synthetic_series, bins=30, density=True, alpha=0.7,
             edgecolor='black', color='lightgreen')
    ax3.set_title('Розподіл часового ряду', fontweight='bold')
    ax3.set_xlabel('Значення')
    ax3.set_ylabel('Щільність')
    ax3.grid(True, alpha=0.3)

    ax4 = plt.subplot(3, 3, 4)
    ax4.plot(self.parsed_data['Дата'], self.parsed_data['USD_Avg'], 'b-',
             linewidth=1)
    ax4.set_title('USD/UAH (ПриватБанк)', fontweight='bold')
    ax4.set_xlabel('Дата')
    ax4.set_ylabel('Курс (UAH)')
    ax4.grid(True, alpha=0.3)
    ax4.tick_params(axis='x', rotation=45)

    ax5 = plt.subplot(3, 3, 5)
    ax5.hist(self.parsed_data['USD_Avg'], bins=30, alpha=0.7, edgecolor='black',
             color='dodgerblue')
    ax5.set_title('Розподіл USD/UAH', fontweight='bold')
    ax5.set_xlabel('Курс (UAH)')
    ax5.set_ylabel('Частота')
    ax5.grid(True, alpha=0.3)

    ax6 = plt.subplot(3, 3, 6)
    ax6.plot(self.parsed_data['Дата'], self.parsed_data['SEK_Avg'], 'g-',
             linewidth=1)
    ax6.set_title('SEK/UAH (ПриватБанк)', fontweight='bold')
    ax6.set_xlabel('Дата')
    ax6.set_ylabel('Курс (UAH)')
    ax6.grid(True, alpha=0.3)
    ax6.tick_params(axis='x', rotation=45)

    ax7 = plt.subplot(3, 3, 7)
    ax7.hist(self.parsed_data['SEK_Avg'], bins=30, alpha=0.7, edgecolor='black',
             color='mediumseagreen')
    ax7.set_title('Розподіл SEK/UAH', fontweight='bold')
    ax7.set_xlabel('Курс (UAH)')
    ax7.set_ylabel('Частота')
    ax7.grid(True, alpha=0.3)

    ax8 = plt.subplot(3, 3, 8)
    ax8.plot(self.parsed_data['Дата'], self.parsed_data['USD_SEK_Ratio'], 'r-',
             linewidth=1)
    ax8.set_title('Співвідношення USD/SEK', fontweight='bold')
    ax8.set_xlabel('Дата')
    ax8.set_ylabel('Співвідношення')
    ax8.grid(True, alpha=0.3)
    ax8.tick_params(axis='x', rotation=45)

    ax9 = plt.subplot(3, 3, 9)
    ax9.hist(self.parsed_data['USD_SEK_Ratio'], bins=30, alpha=0.7,
             edgecolor='black', color='coral')
    ax9.set_title('Розподіл USD/SEK', fontweight='bold')
    ax9.set_xlabel('Співвідношення')
    ax9.set_ylabel('Частота')
    ax9.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('level1_full_analysis.png', dpi=300, bbox_inches='tight')
    print("\nГрафіки рівня І збережено: level1_full_analysis.png")

  def level_2_analysis(self):
    print("РІВЕНЬ ІІ: Комбінаторний аналіз моделей")

    n = 200
    x = np.linspace(0, 10, n)

    usd_data = self.parsed_data['USD_Avg'].values
    usd_mean = np.mean(usd_data[:min(n, len(usd_data))])

    print("\nКомбінація 1: Квадратичний тренд + Нормальна похибка")
    trend1 = self.quadratic_trend(x, a=2, b=-5, c=usd_mean)
    noise1 = self.generate_normal_noise(n, mean=0, std=2)
    model1 = self.create_additive_model(trend1, noise1)
    stats1 = self.calculate_statistics(model1, "Квадратичний + Нормальний")
    self.print_statistics(stats1)

    print("\nКомбінація 2: Квадратичний тренд + Експоненційна похибка")
    trend2 = self.quadratic_trend(x, a=1.5, b=3, c=usd_mean - 5)
    noise2 = self.generate_exponential_noise(n, scale=1.5)
    model2 = self.create_additive_model(trend2, noise2)
    stats2 = self.calculate_statistics(model2, "Квадратичний + Експоненційний")
    self.print_statistics(stats2)

    print("\nКомбінація 3: Лінійний тренд + Нормальна похибка")
    trend3 = self.linear_trend(x, a=4, b=usd_mean - 20)
    noise3 = self.generate_normal_noise(n, mean=0, std=1.5)
    model3 = self.create_additive_model(trend3, noise3)
    stats3 = self.calculate_statistics(model3, "Лінійний + Нормальний")
    self.print_statistics(stats3)

    fig, axes = plt.subplots(3, 3, figsize=(16, 12))

    combinations = [
      (model1, noise1, trend1, "Квадратичний + Нормальний", 'blue'),
      (model2, noise2, trend2, "Квадратичний + Експоненційний", 'green'),
      (model3, noise3, trend3, "Лінійний + Нормальний", 'red')
    ]

    for idx, (model, noise, trend, name, color) in enumerate(combinations):
      axes[idx, 0].plot(x, model, color=color, linewidth=1, alpha=0.7,
                        label='Модель')
      axes[idx, 0].plot(x, trend, 'r--', linewidth=2, label='Тренд')
      axes[idx, 0].set_title(f'{name}: Часовий ряд', fontweight='bold')
      axes[idx, 0].set_xlabel('Час')
      axes[idx, 0].set_ylabel('Значення')
      axes[idx, 0].legend()
      axes[idx, 0].grid(True, alpha=0.3)

      axes[idx, 1].hist(noise, bins=30, density=True, alpha=0.7,
                        edgecolor='black', color=color)
      axes[idx, 1].set_title(f'{name}: Розподіл похибки', fontweight='bold')
      axes[idx, 1].set_xlabel('Похибка')
      axes[idx, 1].set_ylabel('Щільність')
      axes[idx, 1].grid(True, alpha=0.3)

      axes[idx, 2].hist(model, bins=30, alpha=0.7, edgecolor='black',
                        color=color)
      axes[idx, 2].set_title(f'{name}: Розподіл моделі', fontweight='bold')
      axes[idx, 2].set_xlabel('Значення')
      axes[idx, 2].set_ylabel('Частота')
      axes[idx, 2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('level2_combinations.png', dpi=300, bbox_inches='tight')
    print("\nГрафіки рівня ІІ збережено: level2_combinations.png")

  def analyze_trend_dynamics(self, data, name="Data"):
    print(f"Аналіз динаміки тренду: {name}")

    x = np.arange(len(data))

    # Лінійна регресія
    coeffs_linear = np.polyfit(x, data, 1)
    trend_linear = np.poly1d(coeffs_linear)

    # Квадратична регресія
    coeffs_quad = np.polyfit(x, data, 2)
    trend_quad = np.poly1d(coeffs_quad)

    # R² для оцінки якості
    ss_res_linear = np.sum((data - trend_linear(x)) ** 2)
    ss_tot = np.sum((data - np.mean(data)) ** 2)
    r2_linear = 1 - (ss_res_linear / ss_tot)

    ss_res_quad = np.sum((data - trend_quad(x)) ** 2)
    r2_quad = 1 - (ss_res_quad / ss_tot)

    print(f"Лінійний тренд:")
    print(f"y = {coeffs_linear[0]:.6f}x + {coeffs_linear[1]:.4f}")
    print(f"R² = {r2_linear:.4f}")
    print(f"\nКвадратичний тренд:")
    print(
      f"y = {coeffs_quad[0]:.8f}x² + {coeffs_quad[1]:.6f}x + {coeffs_quad[2]:.4f}")
    print(f"R² = {r2_quad:.4f}")

    if abs(coeffs_linear[0]) < 0.001:
      trend_type = "стаціонарний"
    elif coeffs_linear[0] > 0:
      trend_type = "зростаючий"
    else:
      trend_type = "спадаючий"

    print(f"\nТип тренду: {trend_type}")

    return trend_linear, trend_quad, r2_linear, r2_quad

  def synthesize_similar_model(self, original_data, name="Original"):
    print(f"Синтез подібної моделі для: {name}")

    n = len(original_data)
    x = np.arange(n)

    coeffs = np.polyfit(x, original_data, 2)
    trend = np.poly1d(coeffs)(x)

    noise = original_data - trend
    noise_std = np.std(noise)
    noise_mean = np.mean(noise)

    print(f"Параметри тренду:")
    print(f"a = {coeffs[0]:.8f}")
    print(f"b = {coeffs[1]:.6f}")
    print(f"c = {coeffs[2]:.4f}")
    print(f"\nПараметри шуму:")
    print(f"mean = {noise_mean:.4f}")
    print(f"std = {noise_std:.4f}")

    synthetic_noise = np.random.normal(noise_mean, noise_std, n)
    synthetic_data = trend + synthetic_noise

    print("\nВерифікація синтезованої моделі:")
    orig_stats = self.calculate_statistics(original_data, "Оригінальні")
    synth_stats = self.calculate_statistics(synthetic_data, "Синтезовані")

    diff_mean = abs(orig_stats['mean'] - synth_stats['mean']) / orig_stats[
      'mean'] * 100
    diff_std = abs(orig_stats['std'] - synth_stats['std']) / orig_stats[
      'std'] * 100

    print(f"Різниця у середньому: {diff_mean:.2f}%")
    print(f"Різниця у СКВ: {diff_std:.2f}%")

    if diff_mean < 5 and diff_std < 10:
      print(f"Модель синтезована успішно!")
    else:
      print(f"Є відхилення, але модель прийнятна")

    return synthetic_data, trend

  def level_3_analysis(self):
    print("РІВЕНЬ III: Поглиблений аналіз спарсених даних")

    print("\nОцінка динаміки тренду:")

    trends = {}
    analysis_columns = ['USD_Avg', 'SEK_Avg', 'USD_SEK_Ratio']

    for col in analysis_columns:
      data = self.parsed_data[col].values
      trend_lin, trend_quad, r2_lin, r2_quad = self.analyze_trend_dynamics(data,
                                                                           col)
      trends[col] = {
        'linear': trend_lin,
        'quadratic': trend_quad,
        'r2_linear': r2_lin,
        'r2_quadratic': r2_quad,
        'data': data
      }

    print("\nСтатистичні характеристики спарсених даних:")

    for col in analysis_columns:
      stats = self.calculate_statistics(self.parsed_data[col].values,
                                        f"Валюта {col}")
      self.print_statistics(stats)

    print("\nСинтез та верифікація подібних моделей:")

    synthetic_models = {}
    for col in analysis_columns:
      data = self.parsed_data[col].values
      synth_data, synth_trend = self.synthesize_similar_model(data, col)
      synthetic_models[col] = {
        'data': synth_data,
        'trend': synth_trend
      }

    plt.figure(figsize=(18, 14))

    for idx, col in enumerate(analysis_columns):
      original_data = trends[col]['data']
      x = np.arange(len(original_data))

      ax1 = plt.subplot(3, 3, idx * 3 + 1)
      ax1.plot(x, original_data, 'b.', alpha=0.4, markersize=3, label='Дані')
      ax1.plot(x, trends[col]['linear'](x), 'r-', linewidth=2,
               label=f"Лінійний R²={trends[col]['r2_linear']:.3f}")
      ax1.plot(x, trends[col]['quadratic'](x), 'g-', linewidth=2,
               label=f"Квадратичний R²={trends[col]['r2_quadratic']:.3f}")
      ax1.set_title(f'{col}: Оригінальні дані + тренди', fontweight='bold')
      ax1.legend(fontsize=8)
      ax1.grid(True, alpha=0.3)
      ax1.set_xlabel('Час (дні)')
      ax1.set_ylabel('Значення')

      ax2 = plt.subplot(3, 3, idx * 3 + 2)
      ax2.plot(x, original_data, 'b-', alpha=0.5, linewidth=1,
               label='Оригінальні')
      ax2.plot(x, synthetic_models[col]['data'], 'r-', alpha=0.5, linewidth=1,
               label='Синтезовані')
      ax2.set_title(f'{col}: Порівняння даних', fontweight='bold')
      ax2.legend(fontsize=8)
      ax2.grid(True, alpha=0.3)
      ax2.set_xlabel('Час (дні)')
      ax2.set_ylabel('Значення')

      ax3 = plt.subplot(3, 3, idx * 3 + 3)
      ax3.hist(original_data, bins=30, alpha=0.5, label='Оригінальні',
               edgecolor='black', color='blue')
      ax3.hist(synthetic_models[col]['data'], bins=30, alpha=0.5,
               label='Синтезовані', edgecolor='black', color='red')
      ax3.set_title(f'{col}: Порівняння розподілів', fontweight='bold')
      ax3.legend(fontsize=8)
      ax3.grid(True, alpha=0.3)
      ax3.set_xlabel('Значення')
      ax3.set_ylabel('Частота')

    plt.tight_layout()
    plt.savefig('level3_full_analysis.png', dpi=300, bbox_inches='tight')
    print("\nГрафіки рівня ІІІ збережено: level3_full_analysis.png")

    analysis_results = {
      'timestamp': datetime.now().isoformat(),
      'source': 'ПриватБанк API',
      'currencies': ['USD', 'SEK'],
      'base_currency': 'UAH',
      'analysis_columns': analysis_columns,
      'period': {
        'start': self.parsed_data['Дата'].iloc[0].strftime('%Y-%m-%d'),
        'end': self.parsed_data['Дата'].iloc[-1].strftime('%Y-%m-%d'),
        'days': len(self.parsed_data)
      },
      'trends': {
        col: {
          'r2_linear': float(trends[col]['r2_linear']),
          'r2_quadratic': float(trends[col]['r2_quadratic'])
        }
        for col in analysis_columns
      },
      'statistics': {}
    }

    for col in analysis_columns:
      stats = self.calculate_statistics(self.parsed_data[col].values, col)
      analysis_results['statistics'][col] = {
        key: float(value) if isinstance(value,
                                        (np.integer, np.floating)) else value
        for key, value in stats.items()
      }

    with open('analysis_results.json', 'w', encoding='utf-8') as f:
      json.dump(analysis_results, f, indent=2, ensure_ascii=False)

    print("\nРезультати аналізу збережено: analysis_results.json")


def main():
  analyzer = TimeSeriesAnalyzer()

  parsed_data = analyzer.parse_privatbank_data()

  if parsed_data is None or len(parsed_data) == 0:
    print("\nНе вдалося отримати дані.")
    return

  analyzer.level_1_analysis()

  analyzer.level_2_analysis()

  analyzer.level_3_analysis()


if __name__ == "__main__":
  main()
