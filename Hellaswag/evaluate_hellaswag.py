#!/usr/bin/env python3
"""
Скрипт для оценки модели на датасете HellaSwag (кыргызский)
Задача: выбрать правильное продолжение из 4 вариантов
"""

import json
import re
import logging
import time
from pathlib import Path
from typing import List, Dict
from datetime import datetime
import ollama
from tqdm import tqdm

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('hellaswag_evaluation.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)


def load_hellaswag_data(file_path: str) -> List[Dict]:
    """Загрузка данных HellaSwag из JSONL файла"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data


def create_prompt(item: Dict) -> str:
    """Создание промпта для модели"""
    context = item['ctx']
    endings = item['endings']
    
    prompt = f"""Төмөндөгү текстти окуп, эң логикалуу жана туура уландысын тандаңыз.

Контекст: {context}

Варианттар:
0) {endings[0]}
1) {endings[1]}
2) {endings[2]}
3) {endings[3]}

Жооп берүүдө гана санды жазыңыз (0, 1, 2 же 3). Башка эч нерсе жазбаңыз."""
    
    return prompt


def extract_answer(response: str) -> int:
    """Извлечение номера ответа из текста модели"""
    # Ищем первую цифру 0-3 в ответе
    match = re.search(r'\b([0-3])\b', response)
    if match:
        return int(match.group(1))
    
    # Если не нашли, пробуем найти в конце строки
    response_clean = response.strip().lower()
    if response_clean.endswith('0') or 'нөл' in response_clean:
        return 0
    elif response_clean.endswith('1') or 'бир' in response_clean:
        return 1
    elif response_clean.endswith('2') or 'эки' in response_clean:
        return 2
    elif response_clean.endswith('3') or 'үч' in response_clean:
        return 3
    
    # По умолчанию возвращаем -1 (ошибка парсинга)
    return -1


def call_ollama_with_retry(model_name: str, prompt: str, temperature: float, max_retries: int = 3, retry_delay: int = 5):
    """Вызов Ollama с повторными попытками при ошибках"""
    for attempt in range(max_retries):
        try:
            response = ollama.generate(
                model=model_name,
                prompt=prompt,
                options={
                    'temperature': temperature,
                    'num_predict': 10
                }
            )
            return response
        except Exception as e:
            if attempt < max_retries - 1:
                logging.warning(f"⚠️  Попытка {attempt + 1}/{max_retries} не удалась: {e}. Повтор через {retry_delay} сек...")
                time.sleep(retry_delay)
            else:
                raise e


def evaluate_model(
    model_name: str,
    data: List[Dict],
    max_samples: int = None,
    temperature: float = 0.0,
    verbose: bool = True
) -> Dict:
    """Оценка модели на датасете"""
    
    if max_samples:
        data = data[:max_samples]
    
    correct = 0
    total = 0
    parse_errors = 0
    connection_errors = 0
    
    # Для подсчета confusion matrix (4 класса: 0, 1, 2, 3)
    confusion_matrix = [[0 for _ in range(4)] for _ in range(4)]
    
    results = []
    
    logging.info(f"{'='*80}")
    logging.info(f"БАШТОО БААЛОО / STARTING EVALUATION")
    logging.info(f"{'='*80}")
    logging.info(f"Модель: {model_name}")
    logging.info(f"Үлгүлөрдүн саны / Number of samples: {len(data)}")
    logging.info(f"Температура / Temperature: {temperature}")
    logging.info(f"{'='*80}\n")
    
    for idx, item in enumerate(tqdm(data, desc="Прогресс"), 1):
        prompt = create_prompt(item)
        true_label = int(item['label'])
        
        # Логирование каждого запроса
        if verbose and (idx <= 5 or idx % 100 == 0):  # Первые 5 и каждый 100-й
            logging.info(f"\n{'─'*80}")
            logging.info(f"ПРИМЕР #{idx} (ind={item['ind']})")
            logging.info(f"{'─'*80}")
            logging.info(f"Активность: {item['activity_label']}")
            logging.info(f"Контекст: {item['ctx']}")
            logging.info(f"\nВарианты:")
            for i, ending in enumerate(item['endings']):
                marker = "✓" if i == true_label else " "
                logging.info(f"  [{marker}] {i}) {ending}")
            logging.info(f"\n>>> ПРОМПТ ОТПРАВЛЕННЫЙ МОДЕЛИ:")
            if verbose and idx <= 3:
                logging.info(f"{prompt}")
            logging.info(f"\n{'─'*40}")
        
        try:
            # Запрос к модели через Ollama с retry механизмом
            response = call_ollama_with_retry(model_name, prompt, temperature)
            
            response_text = response['response'].strip()
            predicted_label = extract_answer(response_text)
            
            # Логирование ответа
            if verbose and (idx <= 5 or idx % 100 == 0):
                logging.info(f"<<< ОТВЕТ МОДЕЛИ:")
                logging.info(f"Сырой ответ: '{response_text}'")
                logging.info(f"Извлечённый label: {predicted_label}")
                logging.info(f"Правильный label: {true_label}")
                logging.info(f"Результат: {'✓ ПРАВИЛЬНО' if predicted_label == true_label else '✗ ОШИБКА'}")
                if predicted_label == -1:
                    logging.warning(f"⚠️  ОШИБКА ПАРСИНГА! Не удалось извлечь ответ из: '{response_text}'")
            
            if predicted_label == -1:
                parse_errors += 1
                results.append({
                    'ind': item['ind'],
                    'context': item['ctx'][:100] + '...',
                    'activity': item['activity_label'],
                    'true_label': true_label,
                    'predicted_label': None,
                    'response': response_text,
                    'correct': False,
                    'error': 'parse_error'
                })
                
                # Всегда логируем ошибки парсинга
                if not (verbose and (idx <= 5 or idx % 100 == 0)):
                    logging.warning(f"⚠️  PARSE ERROR #{idx} (ind={item['ind']}): '{response_text}'")
            else:
                is_correct = (predicted_label == true_label)
                if is_correct:
                    correct += 1
                
                # Обновляем confusion matrix
                confusion_matrix[true_label][predicted_label] += 1
                
                results.append({
                    'ind': item['ind'],
                    'activity': item['activity_label'],
                    'true_label': true_label,
                    'predicted_label': predicted_label,
                    'correct': is_correct,
                    'response': response_text
                })
            
            total += 1
            
            # Промежуточная статистика каждые 100 примеров
            if idx % 100 == 0:
                current_accuracy = (correct / total * 100) if total > 0 else 0
                logging.info(f"\n📊 ПРОМЕЖУТОЧНАЯ СТАТИСТИКА после {idx} примеров:")
                logging.info(f"   Правильно: {correct}/{total} ({current_accuracy:.2f}%)")
                logging.info(f"   Ошибки парсинга: {parse_errors}\n")
            
        except Exception as e:
            logging.error(f"\n❌ ИСКЛЮЧЕНИЕ #{item['ind']}: {type(e).__name__}: {e}")
            connection_errors += 1
            total += 1
            
            results.append({
                'ind': item['ind'],
                'context': item['ctx'][:100] + '...',
                'activity': item['activity_label'],
                'true_label': true_label,
                'predicted_label': None,
                'response': None,
                'correct': False,
                'error': str(e)
            })
    
    # Подсчет метрик
    accuracy = (correct / total * 100) if total > 0 else 0
    
    # Подсчет метрик для каждого класса (Precision, Recall, F1)
    metrics_per_class = {}
    for label in range(4):
        true_positives = confusion_matrix[label][label]
        false_positives = sum(confusion_matrix[i][label] for i in range(4)) - true_positives
        false_negatives = sum(confusion_matrix[label]) - true_positives
        
        precision = (true_positives / (true_positives + false_positives) * 100) if (true_positives + false_positives) > 0 else 0
        recall = (true_positives / (true_positives + false_negatives) * 100) if (true_positives + false_negatives) > 0 else 0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0
        
        metrics_per_class[label] = {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'true_positives': true_positives,
            'false_positives': false_positives,
            'false_negatives': false_negatives
        }
    
    logging.info(f"\n{'='*80}")
    logging.info(f"ФИНАЛЬНАЯ СТАТИСТИКА")
    logging.info(f"{'='*80}")
    logging.info(f"Всего обработано: {total}")
    logging.info(f"Правильных ответов: {correct}")
    logging.info(f"Точность: {accuracy:.2f}%")
    logging.info(f"Ошибок парсинга: {parse_errors} ({(parse_errors/total*100):.2f}%)")
    logging.info(f"Ошибок подключения: {connection_errors} ({(connection_errors/total*100):.2f}%)")
    logging.info(f"{'='*80}\n")
    
    return {
        'model': model_name,
        'total_samples': total,
        'correct': correct,
        'accuracy': accuracy,
        'parse_errors': parse_errors,
        'parse_error_rate': (parse_errors / total * 100) if total > 0 else 0,
        'connection_errors': connection_errors,
        'connection_error_rate': (connection_errors / total * 100) if total > 0 else 0,
        'confusion_matrix': confusion_matrix,
        'metrics_per_class': metrics_per_class,
        'results': results
    }


def save_results(results: Dict, output_file: str):
    """Сохранение результатов в JSON файл"""
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nЖыйынтыктар сакталды: {output_file}")


def analyze_errors(results: Dict):
    """Детальный анализ ошибок"""
    errors = [r for r in results['results'] if not r['correct']]
    parse_errors_list = [r for r in results['results'] if r.get('error') == 'parse_error']
    connection_errors_list = [r for r in results['results'] if r.get('error') and r.get('error') != 'parse_error']
    
    logging.info(f"\n{'─'*80}")
    logging.info(f"📊 ДЕТАЛЬНЫЙ АНАЛИЗ ОШИБОК")
    logging.info(f"{'─'*80}")
    logging.info(f"Всего ошибок: {len(errors)}")
    logging.info(f"Из них ошибок парсинга: {len(parse_errors_list)}")
    logging.info(f"Ошибок подключения: {len(connection_errors_list)}")
    logging.info(f"Логических ошибок: {len(errors) - len(parse_errors_list) - len(connection_errors_list)}")
    
    # Confusion Matrix
    cm = results['confusion_matrix']
    logging.info(f"\n{'─'*80}")
    logging.info(f"CONFUSION MATRIX (Матрица ошибок)")
    logging.info(f"{'─'*80}")
    header = f"{'Факт/Пред':<12} {'0':<10} {'1':<10} {'2':<10} {'3':<10}"
    logging.info(header)
    logging.info(f"{'─'*52}")
    for i in range(4):
        row = f"Label {i:<6}"
        for j in range(4):
            row += f"{cm[i][j]:<10}"
        logging.info(row)
    
    # Метрики качества для каждого класса
    metrics = results['metrics_per_class']
    logging.info(f"\n{'─'*80}")
    logging.info(f"МЕТРИКИ КАЧЕСТВА ПО КЛАССАМ")
    logging.info(f"{'─'*80}")
    for label in range(4):
        m = metrics[label]
        logging.info(f"\nКласс {label}:")
        logging.info(f"  Precision: {m['precision']:.2f}%")
        logging.info(f"  Recall:    {m['recall']:.2f}%")
        logging.info(f"  F1-Score:  {m['f1_score']:.2f}%")
    
    # Средние метрики (macro average)
    avg_precision = sum(metrics[i]['precision'] for i in range(4)) / 4
    avg_recall = sum(metrics[i]['recall'] for i in range(4)) / 4
    avg_f1 = sum(metrics[i]['f1_score'] for i in range(4)) / 4
    
    logging.info(f"\n{'─'*40}")
    logging.info(f"СРЕДНИЕ МЕТРИКИ (Macro Average):")
    logging.info(f"  Precision: {avg_precision:.2f}%")
    logging.info(f"  Recall:    {avg_recall:.2f}%")
    logging.info(f"  F1-Score:  {avg_f1:.2f}%")
    
    # Примеры ошибок (только логические, без connection errors)
    logical_errors = [e for e in errors if e.get('predicted_label') is not None]
    
    if logical_errors:
        logging.info(f"\n{'─'*80}")
        logging.info(f"ПРИМЕРЫ ЛОГИЧЕСКИХ ОШИБОК (первые 10):")
        logging.info(f"{'─'*80}")
        for i, error in enumerate(logical_errors[:10], 1):
            logging.info(f"\n{i}. Индекс: {error['ind']}")
            if 'activity' in error and error['activity']:
                logging.info(f"   Активность: {error['activity']}")
            logging.info(f"   Правильный ответ: {error['true_label']}")
            logging.info(f"   Ответ модели: {error['predicted_label']}")
            if 'response' in error and error['response']:
                logging.info(f"   Сырой ответ: '{error['response']}'")
    
    # Распределение предсказаний
    pred_distribution = {}
    for r in results['results']:
        pred = r.get('predicted_label')
        if pred is not None:
            pred_distribution[pred] = pred_distribution.get(pred, 0) + 1
    
    true_distribution = {}
    for r in results['results']:
        true = r.get('true_label')
        if true is not None:
            true_distribution[true] = true_distribution.get(true, 0) + 1
    
    logging.info(f"\n{'─'*80}")
    logging.info(f"РАСПРЕДЕЛЕНИЕ ОТВЕТОВ")
    logging.info(f"{'─'*80}")
    logging.info(f"Фактическое распределение (Ground Truth):")
    for label in sorted(true_distribution.keys()):
        count = true_distribution[label]
        percentage = (count / results['total_samples'] * 100)
        logging.info(f"  Label {label}: {count} ({percentage:.1f}%)")
    
    logging.info(f"\nПредсказания модели:")
    for label in sorted(pred_distribution.keys()):
        count = pred_distribution[label]
        percentage = (count / results['total_samples'] * 100)
        logging.info(f"  Label {label}: {count} ({percentage:.1f}%)")
    
    # Информация об ошибках подключения
    if connection_errors_list:
        logging.info(f"\n{'─'*80}")
        logging.info(f"⚠️  ОШИБКИ ПОДКЛЮЧЕНИЯ:")
        logging.info(f"{'─'*80}")
        logging.info(f"Всего ошибок подключения: {len(connection_errors_list)}")
        logging.info(f"Первая ошибка на индексе: {connection_errors_list[0]['ind']}")
        logging.info(f"Последняя ошибка на индексе: {connection_errors_list[-1]['ind']}")
        if connection_errors_list:
            logging.info(f"Тип ошибки: {connection_errors_list[0].get('error', 'Unknown')}")


def main():
    # Параметры
    MODEL_NAME = "deepseek-r1:32b"  # Измените на ваше имя модели
    DATA_FILE = "/mnt/data/benchmarks/Hellaswag/HellaSwag/hellaswag_kyrgyz_validation.jsonl"
    OUTPUT_FILE = "deepseek_results_hellaswag.json"
    MAX_SAMPLES = None  # None = все данные, или укажите число для тестирования
    VERBOSE = True  # Подробные логи (первые 5 и каждый 50-й пример)
    
    start_time = datetime.now()
    
    logging.info(f"\n{'#'*80}")
    logging.info(f"# HELLASWAG EVALUATION - КЫРГЫЗСКИЙ")
    logging.info(f"{'#'*80}")
    logging.info(f"Время начала: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logging.info(f"Модель: {MODEL_NAME}")
    logging.info(f"Датасет: {DATA_FILE}")
    logging.info(f"Файл результатов: {OUTPUT_FILE}")
    logging.info(f"Макс. примеров: {MAX_SAMPLES if MAX_SAMPLES else 'ВСЕ'}")
    logging.info(f"Файл логов: hellaswag_evaluation.log")
    logging.info(f"{'#'*80}\n")
    
    # Загрузка данных
    logging.info(f"📂 Загрузка данных из {DATA_FILE}...")
    data = load_hellaswag_data(DATA_FILE)
    logging.info(f"✓ Жүктөлдү: {len(data)} үлгү\n")
    
    # Оценка модели
    results = evaluate_model(
        model_name=MODEL_NAME,
        data=data,
        max_samples=MAX_SAMPLES,
        temperature=0.0,
        verbose=VERBOSE
    )
    
    # Вывод результатов
    end_time = datetime.now()
    duration = end_time - start_time
    
    logging.info(f"\n{'='*80}")
    logging.info(f"ФИНАЛЬНЫЕ РЕЗУЛЬТАТЫ / FINAL RESULTS")
    logging.info(f"{'='*80}")
    logging.info(f"Модель: {results['model']}")
    logging.info(f"Бардыгы үлгүлөр / Total: {results['total_samples']}")
    logging.info(f"Туура жооптор / Correct: {results['correct']}")
    logging.info(f"Тактык / Accuracy: {results['accuracy']:.2f}%")
    logging.info(f"Парсинг каталары / Parse errors: {results['parse_errors']} ({results['parse_error_rate']:.2f}%)")
    logging.info(f"Время выполнения: {duration}")
    logging.info(f"{'='*80}\n")
    
    # Сохранение результатов
    save_results(results, OUTPUT_FILE)
    
    # Детальный анализ ошибок
    analyze_errors(results)
    
    logging.info(f"\n{'='*80}")
    logging.info(f"Оценка завершена! Время окончания: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logging.info(f"{'='*80}\n")


if __name__ == "__main__":
    main()

