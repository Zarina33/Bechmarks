#!/usr/bin/env python3
"""
Скрипт для оценки модели на датасете PIQA (кыргызский)
Задача: выбрать правильный способ достижения цели из 2 вариантов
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
        logging.FileHandler('piqa_evaluation.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)


def load_piqa_data(file_path: str) -> List[Dict]:
    """Загрузка данных PIQA из JSONL файла"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            item = json.loads(line.strip())
            item['ind'] = idx  # Добавляем индекс
            data.append(item)
    return data


def load_labels(label_file: str) -> List[int]:
    """Загрузка правильных ответов (если есть отдельный файл с метками)"""
    if label_file is None:
        return None
    try:
        with open(label_file, 'r', encoding='utf-8') as f:
            labels = [int(line.strip()) for line in f]
        return labels
    except FileNotFoundError:
        print(f"⚠️  Файл с метками не найден: {label_file}")
        print("Продолжаем без проверки правильности...")
        return None


def create_prompt(item: Dict) -> str:
    """Создание промпта для модели"""
    goal = item['goal']
    sol1 = item['sol1']
    sol2 = item['sol2']
    
    prompt = f"""Төмөндөгү максатка жетүү үчүн эң туура жана логикалуу ыкманы тандаңыз.

Максат: {goal}

Вариант 1: {sol1}

Вариант 2: {sol2}

Кайсы вариант туура? Жооп берүүдө гана санды жазыңыз (1 же 2). Башка эч нерсе жазбаңыз."""
    
    return prompt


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


def extract_answer(response: str) -> int:
    """Извлечение номера ответа из текста модели (1 или 2)"""
    # Ищем цифру 1 или 2 в ответе
    match = re.search(r'\b([1-2])\b', response)
    if match:
        return int(match.group(1))
    
    # Проверяем ключевые слова
    response_clean = response.strip().lower()
    
    # Ищем в конце
    if response_clean.endswith('1') or response_clean.endswith('бир'):
        return 1
    elif response_clean.endswith('2') or response_clean.endswith('эки'):
        return 2
    
    # Ищем упоминания "вариант 1" или "вариант 2"
    if 'вариант 1' in response_clean or 'биринчи' in response_clean:
        return 1
    elif 'вариант 2' in response_clean or 'экинчи' in response_clean:
        return 2
    
    # По умолчанию возвращаем -1 (ошибка парсинга)
    return -1


def evaluate_model(
    model_name: str,
    data: List[Dict],
    labels: List[int] = None,
    max_samples: int = None,
    temperature: float = 0.0,
    verbose: bool = True
) -> Dict:
    """Оценка модели на датасете"""
    
    if max_samples:
        data = data[:max_samples]
        if labels:
            labels = labels[:max_samples]
    
    correct = 0
    total = 0
    parse_errors = 0
    skipped = 0
    connection_errors = 0
    
    # Confusion matrix для 2 классов (0: вариант 1, 1: вариант 2)
    # В датасете: 0 = вариант 1, 1 = вариант 2
    # Модель отвечает: 1 или 2, конвертируем в 0 или 1
    confusion_matrix = [[0, 0], [0, 0]]  # [true_label][predicted_label]
    
    results = []
    
    logging.info(f"{'='*80}")
    logging.info(f"БАШТОО БААЛОО / STARTING EVALUATION")
    logging.info(f"{'='*80}")
    logging.info(f"Модель: {model_name}")
    logging.info(f"Үлгүлөрдүн саны / Number of samples: {len(data)}")
    logging.info(f"Температура / Temperature: {temperature}")
    logging.info(f"Метки: {'✓ Жүктөлдү' if labels else '✗ Жок'}")
    logging.info(f"{'='*80}\n")
    
    for idx, item in enumerate(tqdm(data, desc="Прогресс"), 1):
        prompt = create_prompt(item)
        
        # Получаем правильный ответ из labels или из самого датасета (поле 'answer')
        if labels:
            true_label = labels[idx-1]
        elif 'answer' in item:
            true_label = item['answer']  # Ответ уже в датасете (0 или 1)
        else:
            true_label = None
        
        # Логирование каждого запроса
        if verbose and (idx <= 5 or idx % 50 == 0):  # Первые 5 и каждый 50-й
            logging.info(f"\n{'─'*80}")
            logging.info(f"ПРИМЕР #{idx} (ind={item['ind']})")
            logging.info(f"{'─'*80}")
            logging.info(f"Максат: {item['goal']}")
            logging.info(f"\nВариант 1: {item['sol1']}")
            logging.info(f"Вариант 2: {item['sol2']}")
            if true_label is not None:
                logging.info(f"\nПравильный ответ: {true_label + 1} (метка: {true_label})")
            logging.info(f"\n>>> ПРОМПТ ОТПРАВЛЕННЫЙ МОДЕЛИ:")
            logging.info(f"{prompt}")
            logging.info(f"\n{'─'*40}")
        
        try:
            # Запрос к модели через Ollama с retry
            response = call_ollama_with_retry(model_name, prompt, temperature)
            
            response_text = response['response'].strip()
            predicted_label = extract_answer(response_text)
            
            # Логирование ответа
            if verbose and (idx <= 5 or idx % 50 == 0):
                logging.info(f"<<< ОТВЕТ МОДЕЛИ:")
                logging.info(f"Сырой ответ: '{response_text}'")
                logging.info(f"Извлечённый label: {predicted_label}")
                if true_label is not None:
                    logging.info(f"Правильный label: {true_label + 1}")
                    is_correct_display = (predicted_label == true_label + 1)
                    logging.info(f"Результат: {'✓ ПРАВИЛЬНО' if is_correct_display else '✗ ОШИБКА'}")
                if predicted_label == -1:
                    logging.warning(f"⚠️  ОШИБКА ПАРСИНГА! Не удалось извлечь ответ из: '{response_text}'")
            
            if predicted_label == -1:
                parse_errors += 1
                results.append({
                    'ind': item['ind'],
                    'goal': item['goal'][:100] + '...' if len(item['goal']) > 100 else item['goal'],
                    'sol1': item['sol1'][:80] + '...' if len(item['sol1']) > 80 else item['sol1'],
                    'sol2': item['sol2'][:80] + '...' if len(item['sol2']) > 80 else item['sol2'],
                    'true_label': true_label,
                    'predicted_label': None,
                    'response': response_text,
                    'correct': None,
                    'error': 'parse_error'
                })
                
                # Всегда логируем ошибки парсинга
                if not (verbose and (idx <= 5 or idx % 50 == 0)):
                    logging.warning(f"⚠️  PARSE ERROR #{idx} (ind={item['ind']}): '{response_text}'")
            else:
                is_correct = None
                if true_label is not None:
                    # Конвертируем: наши ответы 1,2 -> метки обычно 0,1
                    true_label_converted = true_label + 1 if true_label in [0, 1] else true_label
                    is_correct = (predicted_label == true_label_converted)
                    if is_correct:
                        correct += 1
                    
                    # Обновляем confusion matrix
                    # true_label: 0 или 1 (из датасета)
                    # predicted_label: 1 или 2 (от модели) -> конвертируем в 0 или 1
                    predicted_label_idx = predicted_label - 1  # 1->0, 2->1
                    if 0 <= true_label <= 1 and 0 <= predicted_label_idx <= 1:
                        confusion_matrix[true_label][predicted_label_idx] += 1
                
                results.append({
                    'ind': item['ind'],
                    'goal': item['goal'][:80] + '...' if len(item['goal']) > 80 else item['goal'],
                    'true_label': true_label,
                    'predicted_label': predicted_label,
                    'correct': is_correct,
                    'response': response_text
                })
            
            total += 1
            
            # Промежуточная статистика каждые 100 примеров
            if idx % 100 == 0 and true_label is not None:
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
                'goal': item['goal'][:100] + '...' if len(item['goal']) > 100 else item['goal'],
                'true_label': true_label,
                'predicted_label': None,
                'response': None,
                'correct': None,
                'error': str(e)
            })
    
    # Проверяем, есть ли хотя бы один элемент с true_label
    has_labels = any(r.get('true_label') is not None for r in results)
    accuracy = (correct / total * 100) if (total > 0 and has_labels) else None
    
    # Подсчет метрик для каждого класса
    metrics_per_class = {}
    if has_labels:
        for label in range(2):  # 0 и 1 (варианты 1 и 2)
            true_positives = confusion_matrix[label][label]
            false_positives = sum(confusion_matrix[i][label] for i in range(2)) - true_positives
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
    if has_labels:
        logging.info(f"Правильных ответов: {correct}")
        logging.info(f"Точность: {accuracy:.2f}%")
    else:
        logging.info(f"Точность: не вычислена (нет меток)")
    logging.info(f"Ошибок парсинга: {parse_errors} ({(parse_errors/total*100):.2f}%)")
    logging.info(f"Ошибок подключения: {connection_errors} ({(connection_errors/total*100):.2f}%)")
    logging.info(f"{'='*80}\n")
    
    return {
        'model': model_name,
        'total_samples': total,
        'correct': correct if has_labels else None,
        'accuracy': accuracy,
        'parse_errors': parse_errors,
        'parse_error_rate': (parse_errors / total * 100) if total > 0 else 0,
        'connection_errors': connection_errors,
        'connection_error_rate': (connection_errors / total * 100) if total > 0 else 0,
        'confusion_matrix': confusion_matrix if has_labels else None,
        'metrics_per_class': metrics_per_class if has_labels else None,
        'results': results
    }


def analyze_errors(results: Dict):
    """Детальный анализ ошибок и метрик"""
    
    total_errors = sum(1 for r in results['results'] if r.get('correct') == False)
    parse_errors = results['parse_errors']
    connection_errors = results.get('connection_errors', 0)
    logical_errors = total_errors - parse_errors
    
    logging.info(f"\n{'─'*80}")
    logging.info(f"📊 ДЕТАЛЬНЫЙ АНАЛИЗ")
    logging.info(f"{'─'*80}")
    logging.info(f"Всего ошибок: {total_errors}")
    logging.info(f"  - Ошибок парсинга: {parse_errors}")
    logging.info(f"  - Ошибок подключения: {connection_errors}")
    logging.info(f"  - Логических ошибок: {logical_errors}")
    
    # Confusion Matrix
    if results.get('confusion_matrix'):
        confusion = results['confusion_matrix']
        logging.info(f"\n{'─'*80}")
        logging.info(f"📈 CONFUSION MATRIX (Матрица ошибок)")
        logging.info(f"{'─'*80}")
        
        header = "Факт/Пред"
        logging.info(f"{header:<15} {'Вариант 1':<15} {'Вариант 2':<15}")
        logging.info(f"{'─'*45}")
        logging.info(f"{'Вариант 1':<15} {confusion[0][0]:<15} {confusion[0][1]:<15}")
        logging.info(f"{'Вариант 2':<15} {confusion[1][0]:<15} {confusion[1][1]:<15}")
    
    # Метрики по классам
    if results.get('metrics_per_class'):
        metrics = results['metrics_per_class']
        logging.info(f"\n{'─'*80}")
        logging.info(f"📊 МЕТРИКИ ПО КЛАССАМ")
        logging.info(f"{'─'*80}")
        
        total_precision = 0
        total_recall = 0
        total_f1 = 0
        
        for label in range(2):
            variant_name = f"Вариант {label + 1}"
            logging.info(f"\n{variant_name}:")
            logging.info(f"  Precision: {metrics[label]['precision']:.2f}%")
            logging.info(f"  Recall:    {metrics[label]['recall']:.2f}%")
            logging.info(f"  F1-Score:  {metrics[label]['f1_score']:.2f}%")
            
            total_precision += metrics[label]['precision']
            total_recall += metrics[label]['recall']
            total_f1 += metrics[label]['f1_score']
        
        # Macro Average
        logging.info(f"\n{'─'*40}")
        logging.info(f"Macro Average:")
        logging.info(f"  Precision: {total_precision / 2:.2f}%")
        logging.info(f"  Recall:    {total_recall / 2:.2f}%")
        logging.info(f"  F1-Score:  {total_f1 / 2:.2f}%")
    
    # Примеры логических ошибок
    logical_error_examples = [r for r in results['results'] if r.get('correct') == False and r.get('predicted_label') is not None]
    if logical_error_examples:
        logging.info(f"\n{'─'*80}")
        logging.info(f"ПРИМЕРЫ ЛОГИЧЕСКИХ ОШИБОК (первые 5):")
        logging.info(f"{'─'*80}")
        
        for i, error in enumerate(logical_error_examples[:5], 1):
            logging.info(f"\n{i}. Индекс: {error['ind']}")
            logging.info(f"   Максат: {error['goal']}")
            logging.info(f"   Правильный ответ: Вариант {error.get('true_label', 0) + 1}")
            logging.info(f"   Ответ модели: Вариант {error['predicted_label']}")
            logging.info(f"   Сырой ответ: '{error.get('response', 'N/A')}'")
    
    # Распределение ответов
    pred_distribution = {}
    for r in results['results']:
        pred = r.get('predicted_label')
        if pred is not None:
            pred_distribution[pred] = pred_distribution.get(pred, 0) + 1
    
    logging.info(f"\n{'─'*80}")
    logging.info(f"РАСПРЕДЕЛЕНИЕ ПРЕДСКАЗАНИЙ МОДЕЛИ:")
    logging.info(f"{'─'*80}")
    for variant in sorted(pred_distribution.keys()):
        count = pred_distribution[variant]
        percentage = (count / len([r for r in results['results'] if r.get('predicted_label') is not None]) * 100)
        logging.info(f"   Вариант {variant}: {count} ({percentage:.1f}%)")
    
    # Распределение фактических ответов
    if any(r.get('true_label') is not None for r in results['results']):
        true_distribution = {}
        for r in results['results']:
            true_label = r.get('true_label')
            if true_label is not None:
                variant = true_label + 1  # Конвертируем 0->1, 1->2
                true_distribution[variant] = true_distribution.get(variant, 0) + 1
        
        logging.info(f"\nРАСПРЕДЕЛЕНИЕ ПРАВИЛЬНЫХ ОТВЕТОВ:")
        for variant in sorted(true_distribution.keys()):
            count = true_distribution[variant]
            percentage = (count / len([r for r in results['results'] if r.get('true_label') is not None]) * 100)
            logging.info(f"   Вариант {variant}: {count} ({percentage:.1f}%)")
    
    # Информация об ошибках подключения
    if connection_errors > 0:
        logging.info(f"\n{'─'*80}")
        logging.info(f"⚠️  ОШИБКИ ПОДКЛЮЧЕНИЯ")
        logging.info(f"{'─'*80}")
        logging.info(f"Всего ошибок подключения: {connection_errors}")
        logging.info(f"Процент: {results.get('connection_error_rate', 0):.2f}%")
        logging.info(f"\nРекомендация: Проверьте, что Ollama запущен и доступен.")


def save_results(results: Dict, output_file: str):
    """Сохранение результатов в JSON файл"""
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nЖыйынтыктар сакталды: {output_file}")


def main():
    # Параметры
    MODEL_NAME = "gemma3:27b"  # Измените на ваше имя модели
    DATA_FILE = "/mnt/data/benchmarks/PIQA/piqa/valid_with_answers_kyrgyz.jsonl"  # Кыргызский датасет с ответами
    LABEL_FILE = None  # Ответы уже в датасете
    OUTPUT_FILE = "results_piqa.json"
    MAX_SAMPLES = None  # None = все данные, или укажите число для тестирования
    VERBOSE = True  # Подробные логи (первые 5 и каждый 100-й пример)
    
    start_time = datetime.now()
    
    logging.info(f"\n{'#'*80}")
    logging.info(f"# PIQA EVALUATION - КЫРГЫЗСКИЙ")
    logging.info(f"{'#'*80}")
    logging.info(f"Время начала: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logging.info(f"Модель: {MODEL_NAME}")
    logging.info(f"Датасет: {DATA_FILE}")
    logging.info(f"Файл меток: {LABEL_FILE}")
    logging.info(f"Файл результатов: {OUTPUT_FILE}")
    logging.info(f"Макс. примеров: {MAX_SAMPLES if MAX_SAMPLES else 'ВСЕ'}")
    logging.info(f"Файл логов: piqa_evaluation.log")
    logging.info(f"{'#'*80}\n")
    
    # Загрузка данных
    logging.info(f"📂 Загрузка данных из {DATA_FILE}...")
    data = load_piqa_data(DATA_FILE)
    logging.info(f"✓ Жүктөлдү: {len(data)} үлгү")
    
    # Загрузка меток (если есть)
    labels = load_labels(LABEL_FILE)
    if labels:
        logging.info(f"✓ Метки жүктөлдү: {len(labels)} үлгү\n")
    else:
        logging.warning(f"⚠️  Метки не найдены\n")
    
    # Оценка модели
    results = evaluate_model(
        model_name=MODEL_NAME,
        data=data,
        labels=labels,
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
    
    if results['accuracy'] is not None:
        logging.info(f"Туура жооптор / Correct: {results['correct']}")
        logging.info(f"Тактык / Accuracy: {results['accuracy']:.2f}%")
    else:
        logging.info("Тактык эсептелген жок (метки жок)")
    
    logging.info(f"Парсинг каталары / Parse errors: {results['parse_errors']} ({results['parse_error_rate']:.2f}%)")
    if results.get('connection_errors'):
        logging.info(f"Ошибок подключения: {results['connection_errors']} ({results['connection_error_rate']:.2f}%)")
    logging.info(f"Время выполнения: {duration}")
    logging.info(f"{'='*80}\n")
    
    # Сохранение результатов
    save_results(results, OUTPUT_FILE)
    
    # Детальный анализ
    if results['accuracy'] is not None:
        analyze_errors(results)
    
    logging.info(f"\n{'='*80}")
    logging.info(f"Оценка завершена! Время окончания: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logging.info(f"{'='*80}\n")


if __name__ == "__main__":
    main()

