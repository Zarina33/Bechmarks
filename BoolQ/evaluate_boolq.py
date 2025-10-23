#!/usr/bin/env python3
"""
Скрипт для оценки модели на датасете BoolQ (кыргызский)
Задача: ответить на вопрос типа Да/Нет (True/False) на основе текстового отрывка
"""

import json
import re
import logging
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime
import ollama
from tqdm import tqdm

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('boolq_evaluation.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)


def load_boolq_data(file_path: str) -> List[Dict]:
    """Загрузка данных BoolQ из JSONL файла"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data


def create_prompt(item: Dict) -> str:
    """Создание промпта для модели"""
    question = item['question_ky']
    passage = item['passage_ky']
    
    prompt = f"""Төмөндөгү текстти окуп, суроого "ооба" же "жок" деп жооп берүүңүз керек.

Текст: {passage}

Суроо: {question}

Жооп берүүдө гана "ооба" же "жок" деп жазыңыз. Башка эч нерсе жазбаңыз."""
    
    return prompt


def extract_answer(response: str) -> Optional[bool]:
    """Извлечение ответа (True/False) из текста модели"""
    response_clean = response.strip().lower()
    
    # Варианты для "да" / True
    yes_patterns = [
        r'\bооба\b', r'\bиә\b', r'\bжок эмес\b',
        r'\bтуура\b', r'\bжарайт\b', r'\bмакул\b',
        r'\byes\b', r'\btrue\b', r'\b1\b'
    ]
    
    # Варианты для "нет" / False
    no_patterns = [
        r'\bжок\b', r'\bжокко\b', r'\bэмес\b',
        r'\bтуура эмес\b', r'\bжаңылыш\b',
        r'\bno\b', r'\bfalse\b', r'\b0\b'
    ]
    
    # Проверяем "да" паттерны
    for pattern in yes_patterns:
        if re.search(pattern, response_clean):
            # Но проверяем, что нет отрицания
            if not any(re.search(p, response_clean) for p in no_patterns):
                return True
    
    # Проверяем "нет" паттерны
    for pattern in no_patterns:
        if re.search(pattern, response_clean):
            return False
    
    # Если ничего не нашли, возвращаем None (ошибка парсинга)
    return None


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
    
    true_positives = 0  # Правильно предсказал True
    true_negatives = 0  # Правильно предсказал False
    false_positives = 0  # Неправильно предсказал True (должно быть False)
    false_negatives = 0  # Неправильно предсказал False (должно быть True)
    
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
        true_answer = item['answer']
        
        # Логирование каждого запроса
        if verbose and (idx <= 5 or idx % 100 == 0):  # Первые 5 и каждый 100-й
            logging.info(f"\n{'─'*80}")
            logging.info(f"ПРИМЕР #{idx}")
            logging.info(f"{'─'*80}")
            logging.info(f"Суроо: {item['question_ky']}")
            logging.info(f"Текст (первые 200 символов): {item['passage_ky'][:200]}...")
            logging.info(f"Правильный ответ: {'ООБа' if true_answer else 'ЖОК'}")
            logging.info(f"\n>>> ПРОМПТ ОТПРАВЛЕННЫЙ МОДЕЛИ:")
            if verbose and idx <= 3:  # Полный промпт только для первых 3
                logging.info(f"{prompt}")
            logging.info(f"{'─'*40}")
        
        try:
            # Запрос к модели через Ollama
            response = ollama.generate(
                model=model_name,
                prompt=prompt,
                options={
                    'temperature': temperature,
                    'num_predict': 20
                }
            )
            
            response_text = response['response'].strip()
            predicted_answer = extract_answer(response_text)
            
            # Логирование ответа
            if verbose and (idx <= 5 or idx % 100 == 0):
                logging.info(f"<<< ОТВЕТ МОДЕЛИ:")
                logging.info(f"Сырой ответ: '{response_text}'")
                logging.info(f"Извлечённый ответ: {predicted_answer}")
                logging.info(f"Правильный ответ: {true_answer}")
                if predicted_answer is not None:
                    logging.info(f"Результат: {'✓ ПРАВИЛЬНО' if predicted_answer == true_answer else '✗ ОШИБКА'}")
                else:
                    logging.warning(f"⚠️  ОШИБКА ПАРСИНГА!")
            
            if predicted_answer is None:
                parse_errors += 1
                results.append({
                    'question': item['question_ky'][:100],
                    'true_answer': true_answer,
                    'predicted_answer': None,
                    'response': response_text,
                    'correct': False,
                    'error': 'parse_error'
                })
                
                # Всегда логируем ошибки парсинга
                if not (verbose and (idx <= 5 or idx % 100 == 0)):
                    logging.warning(f"⚠️  PARSE ERROR #{idx}: '{response_text}'")
            else:
                is_correct = (predicted_answer == true_answer)
                if is_correct:
                    correct += 1
                    if true_answer:
                        true_positives += 1
                    else:
                        true_negatives += 1
                else:
                    if predicted_answer and not true_answer:
                        false_positives += 1
                    elif not predicted_answer and true_answer:
                        false_negatives += 1
                
                results.append({
                    'question': item['question_ky'],
                    'title': item.get('title_ky', ''),
                    'true_answer': true_answer,
                    'predicted_answer': predicted_answer,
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
            logging.error(f"\n❌ ИСКЛЮЧЕНИЕ #{idx}: {type(e).__name__}: {e}")
            parse_errors += 1
            total += 1
            
            results.append({
                'question': item['question_ky'][:100],
                'true_answer': true_answer,
                'predicted_answer': None,
                'response': None,
                'correct': False,
                'error': str(e)
            })
    
    accuracy = (correct / total * 100) if total > 0 else 0
    
    # Подсчет метрик
    precision_true = (true_positives / (true_positives + false_positives) * 100) if (true_positives + false_positives) > 0 else 0
    recall_true = (true_positives / (true_positives + false_negatives) * 100) if (true_positives + false_negatives) > 0 else 0
    f1_true = (2 * precision_true * recall_true / (precision_true + recall_true)) if (precision_true + recall_true) > 0 else 0
    
    precision_false = (true_negatives / (true_negatives + false_negatives) * 100) if (true_negatives + false_negatives) > 0 else 0
    recall_false = (true_negatives / (true_negatives + false_positives) * 100) if (true_negatives + false_positives) > 0 else 0
    f1_false = (2 * precision_false * recall_false / (precision_false + recall_false)) if (precision_false + recall_false) > 0 else 0
    
    logging.info(f"\n{'='*80}")
    logging.info(f"ФИНАЛЬНАЯ СТАТИСТИКА")
    logging.info(f"{'='*80}")
    logging.info(f"Всего обработано: {total}")
    logging.info(f"Правильных ответов: {correct}")
    logging.info(f"Точность: {accuracy:.2f}%")
    logging.info(f"Ошибок парсинга: {parse_errors} ({(parse_errors/total*100):.2f}%)")
    logging.info(f"{'='*80}\n")
    
    return {
        'model': model_name,
        'total_samples': total,
        'correct': correct,
        'accuracy': accuracy,
        'parse_errors': parse_errors,
        'parse_error_rate': (parse_errors / total * 100) if total > 0 else 0,
        'confusion_matrix': {
            'true_positives': true_positives,
            'true_negatives': true_negatives,
            'false_positives': false_positives,
            'false_negatives': false_negatives
        },
        'metrics': {
            'precision_true': precision_true,
            'recall_true': recall_true,
            'f1_score_true': f1_true,
            'precision_false': precision_false,
            'recall_false': recall_false,
            'f1_score_false': f1_false
        },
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
    parse_errors_list = [r for r in results['results'] if r.get('error') in ['parse_error', None] and r.get('predicted_answer') is None]
    
    logging.info(f"\n{'─'*80}")
    logging.info(f"📊 ДЕТАЛЬНЫЙ АНАЛИЗ ОШИБОК")
    logging.info(f"{'─'*80}")
    logging.info(f"Всего ошибок: {len(errors)}")
    logging.info(f"Из них ошибок парсинга: {len(parse_errors_list)}")
    logging.info(f"Логических ошибок: {len(errors) - len(parse_errors_list)}")
    
    # Confusion Matrix
    cm = results['confusion_matrix']
    logging.info(f"\n{'─'*80}")
    logging.info(f"CONFUSION MATRIX (Матрица ошибок)")
    logging.info(f"{'─'*80}")
    logging.info(f"True Positives (правильно 'ооба'):  {cm['true_positives']}")
    logging.info(f"True Negatives (правильно 'жок'):   {cm['true_negatives']}")
    logging.info(f"False Positives (ошибочно 'ооба'): {cm['false_positives']}")
    logging.info(f"False Negatives (ошибочно 'жок'):  {cm['false_negatives']}")
    
    # Метрики
    metrics = results['metrics']
    logging.info(f"\n{'─'*80}")
    logging.info(f"МЕТРИКИ КАЧЕСТВА")
    logging.info(f"{'─'*80}")
    logging.info(f"Для класса 'ООБа' (True):")
    logging.info(f"  Precision: {metrics['precision_true']:.2f}%")
    logging.info(f"  Recall:    {metrics['recall_true']:.2f}%")
    logging.info(f"  F1-Score:  {metrics['f1_score_true']:.2f}%")
    logging.info(f"\nДля класса 'ЖОК' (False):")
    logging.info(f"  Precision: {metrics['precision_false']:.2f}%")
    logging.info(f"  Recall:    {metrics['recall_false']:.2f}%")
    logging.info(f"  F1-Score:  {metrics['f1_score_false']:.2f}%")
    
    # Примеры ошибок
    if errors:
        logical_errors = [e for e in errors if e.get('predicted_answer') is not None]
        
        logging.info(f"\n{'─'*80}")
        logging.info(f"ПРИМЕРЫ ЛОГИЧЕСКИХ ОШИБОК (первые 10):")
        logging.info(f"{'─'*80}")
        for i, error in enumerate(logical_errors[:10], 1):
            logging.info(f"\n{i}. Суроо: {error['question'][:150]}{'...' if len(error['question']) > 150 else ''}")
            if 'title' in error and error['title']:
                logging.info(f"   Тема: {error['title']}")
            logging.info(f"   Правильный ответ: {'ООБа' if error['true_answer'] else 'ЖОК'}")
            logging.info(f"   Ответ модели: {'ООБа' if error['predicted_answer'] else 'ЖОК'}")
            logging.info(f"   Сырой ответ: '{error['response']}'")
    
    # Распределение предсказаний
    pred_true = sum(1 for r in results['results'] if r.get('predicted_answer') == True)
    pred_false = sum(1 for r in results['results'] if r.get('predicted_answer') == False)
    pred_none = sum(1 for r in results['results'] if r.get('predicted_answer') is None)
    
    actual_true = sum(1 for r in results['results'] if r.get('true_answer') == True)
    actual_false = sum(1 for r in results['results'] if r.get('true_answer') == False)
    
    logging.info(f"\n{'─'*80}")
    logging.info(f"РАСПРЕДЕЛЕНИЕ ОТВЕТОВ")
    logging.info(f"{'─'*80}")
    logging.info(f"Фактическое распределение (Ground Truth):")
    logging.info(f"  ООБа (True):  {actual_true} ({actual_true/results['total_samples']*100:.1f}%)")
    logging.info(f"  ЖОК (False):  {actual_false} ({actual_false/results['total_samples']*100:.1f}%)")
    logging.info(f"\nПредсказания модели:")
    logging.info(f"  ООБа (True):  {pred_true} ({pred_true/results['total_samples']*100:.1f}%)")
    logging.info(f"  ЖОК (False):  {pred_false} ({pred_false/results['total_samples']*100:.1f}%)")
    logging.info(f"  Ошибки:       {pred_none} ({pred_none/results['total_samples']*100:.1f}%)")


def evaluate_dataset(model_name: str, data_file: str, output_file: str, max_samples: int, verbose: bool):
    """Оценка одного датасета"""
    start_time = datetime.now()
    
    logging.info(f"\n{'#'*80}")
    logging.info(f"# BOOLQ EVALUATION - КЫРГЫЗСКИЙ")
    logging.info(f"{'#'*80}")
    logging.info(f"Время начала: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logging.info(f"Модель: {model_name}")
    logging.info(f"Датасет: {data_file}")
    logging.info(f"Файл результатов: {output_file}")
    logging.info(f"Макс. примеров: {max_samples if max_samples else 'ВСЕ'}")
    logging.info(f"Файл логов: boolq_evaluation.log")
    logging.info(f"{'#'*80}\n")
    
    # Загрузка данных
    logging.info(f"📂 Загрузка данных из {data_file}...")
    data = load_boolq_data(data_file)
    logging.info(f"✓ Жүктөлдү: {len(data)} үлгү\n")
    
    # Оценка модели
    results = evaluate_model(
        model_name=model_name,
        data=data,
        max_samples=max_samples,
        temperature=0.0,
        verbose=verbose
    )
    
    # Добавляем информацию о датасете
    results['dataset_file'] = data_file
    
    # Вывод результатов
    end_time = datetime.now()
    duration = end_time - start_time
    
    logging.info(f"\n{'='*80}")
    logging.info(f"ФИНАЛЬНЫЕ РЕЗУЛЬТАТЫ / FINAL RESULTS")
    logging.info(f"{'='*80}")
    logging.info(f"Модель: {results['model']}")
    logging.info(f"Датасет: {data_file}")
    logging.info(f"Бардыгы үлгүлөр / Total: {results['total_samples']}")
    logging.info(f"Туура жооптор / Correct: {results['correct']}")
    logging.info(f"Тактык / Accuracy: {results['accuracy']:.2f}%")
    logging.info(f"Парсинг каталары / Parse errors: {results['parse_errors']} ({results['parse_error_rate']:.2f}%)")
    logging.info(f"Время выполнения: {duration}")
    logging.info(f"{'='*80}\n")
    
    # Сохранение результатов
    save_results(results, output_file)
    
    # Детальный анализ ошибок
    analyze_errors(results)
    
    logging.info(f"\n{'='*80}")
    logging.info(f"Оценка завершена! Время окончания: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logging.info(f"{'='*80}\n")
    
    return results


def main():
    # Параметры
    MODEL_NAME = "gemma3:27b"  # Измените на ваше имя модели
    MAX_SAMPLES = None  # None = все данные, или укажите число для тестирования
    VERBOSE = True  # Подробные логи (первые 5 и каждый 100-й пример)
    
    # Список датасетов для оценки
    datasets = [
        {
            'file': 'boolq/dev.jsonl',
            'output': 'results_boolq_dev.json',
            'name': 'Development Set'
        },
        {
            'file': 'boolq/train.jsonl',
            'output': 'results_boolq_train.json',
            'name': 'Training Set'
        }
    ]
    
    all_results = []
    total_start_time = datetime.now()
    
    # Оценка каждого датасета
    for idx, dataset in enumerate(datasets, 1):
        logging.info(f"\n{'█'*80}")
        logging.info(f"█ ДАТАСЕТ {idx}/{len(datasets)}: {dataset['name']}")
        logging.info(f"█ Файл: {dataset['file']}")
        logging.info(f"{'█'*80}\n")
        
        try:
            results = evaluate_dataset(
                model_name=MODEL_NAME,
                data_file=dataset['file'],
                output_file=dataset['output'],
                max_samples=MAX_SAMPLES,
                verbose=VERBOSE
            )
            all_results.append(results)
            
            logging.info(f"✓ Датасет {dataset['name']} успешно обработан!\n")
            
        except FileNotFoundError:
            logging.error(f"❌ ОШИБКА: Файл {dataset['file']} не найден!")
            logging.info(f"⏩ Пропускаем этот датасет и переходим к следующему...\n")
            continue
        except Exception as e:
            logging.error(f"❌ КРИТИЧЕСКАЯ ОШИБКА при обработке {dataset['file']}: {e}")
            logging.info(f"⏩ Пропускаем этот датасет и переходим к следующему...\n")
            continue
    
    # Итоговая сводка
    total_end_time = datetime.now()
    total_duration = total_end_time - total_start_time
    
    logging.info(f"\n{'='*80}")
    logging.info(f"📊 ИТОГОВАЯ СВОДКА ПО ВСЕМ ДАТАСЕТАМ")
    logging.info(f"{'='*80}")
    logging.info(f"Модель: {MODEL_NAME}")
    logging.info(f"Обработано датасетов: {len(all_results)}/{len(datasets)}")
    logging.info(f"Общее время выполнения: {total_duration}")
    logging.info(f"{'='*80}\n")
    
    for idx, result in enumerate(all_results, 1):
        dataset_name = datasets[idx-1]['name']
        logging.info(f"{idx}. {dataset_name} ({result['dataset_file']}):")
        logging.info(f"   Всего: {result['total_samples']}")
        logging.info(f"   Правильно: {result['correct']}")
        logging.info(f"   Точность: {result['accuracy']:.2f}%")
        logging.info(f"   Ошибки парсинга: {result['parse_errors']} ({result['parse_error_rate']:.2f}%)")
        logging.info("")
    
    # Общая статистика
    if all_results:
        total_samples = sum(r['total_samples'] for r in all_results)
        total_correct = sum(r['correct'] for r in all_results)
        overall_accuracy = (total_correct / total_samples * 100) if total_samples > 0 else 0
        
        logging.info(f"{'─'*80}")
        logging.info(f"ОБЩАЯ СТАТИСТИКА:")
        logging.info(f"   Всего примеров: {total_samples}")
        logging.info(f"   Правильных ответов: {total_correct}")
        logging.info(f"   Общая точность: {overall_accuracy:.2f}%")
        logging.info(f"{'='*80}\n")
        
        # Сохранение общей сводки
        summary = {
            'model': MODEL_NAME,
            'total_datasets': len(all_results),
            'total_samples': total_samples,
            'total_correct': total_correct,
            'overall_accuracy': overall_accuracy,
            'total_duration': str(total_duration),
            'datasets': all_results
        }
        save_results(summary, 'results_boolq_summary.json')
        logging.info("📊 Общая сводка сохранена в: results_boolq_summary.json\n")


if __name__ == "__main__":
    main()


