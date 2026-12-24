import os
import json
import re
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import yaml
from .npb_params import (
    NPB_COVERAGE_FILE, NPB_DIRECTORY, is_npb_program, normalize_npb_params, npb_param_dir,
)
from .utils import run_command

logger = logging.getLogger(__name__)


class DVMHStatsAggregator:
    """Класс для агрегации статистики покрытия и результатов параллельных запусков"""
    
    def __init__(self, config_path: str = "config/data_config.yaml"):
        """
        Инициализация агрегатора статистики
        
        Args:
            config_path: Путь к конфигурационному файлу
        """
        self.logger = logging.getLogger(f"dvmh_predictor.{__name__}")
        self.config = self._load_config(config_path)
        
        # Извлекаем пути из конфига
        aggregation_config = self.config.get('data_aggregation', {})
        self.cover_path = aggregation_config.get('cover_directory', "./data/raw")
        self.results_path = aggregation_config.get('results_directory', "./data/parallel_results")
        self.output_path = aggregation_config.get('output_directory', "./data/processed")
        
        # Регулярные выражения для парсинга файлов статистики.
        # Total time — сумма по процессорам, Threads amount — потоки всей системы.
        # Для ускорения нужны Execution time и потоки на процесс из первого блока.
        self.processor_pattern = r'Processor system=(.+)'
        self.main_block_pattern = (
            r'--- The main characteristics ---\s*\n(.*?)--- The comparative'
        )
        # LEVEL>0 — явный INTERVAL вокруг измеряемого фрагмента.
        # Внешний интервал программы остаётся LEVEL=0 и включает всё подряд.
        self.interval_block_pattern = (
            r'INTERVAL\s+\([^)]*\)\s+LEVEL=(\d+).*?'
            r'--- The main characteristics ---\s*\n(.*?)--- The comparative'
        )
        self.execution_time_pattern = r'Execution time\s+([\d.]+)'
        self.threads_pattern = r'Threads amount\s+(\d+)'
        self.processors_pattern = r'Processors\s+(\d+)'
        self.time_pattern = r'Total time\s+([\d.]+)'
        
        self.logger.info("DVMHStatsAggregator инициализирован")

    def _parse_param_dir(self, param_dir: str, npb: bool = False) -> Dict[str, object]:
        """Парсинг параметров из имени директории param_*"""
        params = {}
        if not param_dir.startswith("param_"):
            return params

        tokens = [token for token in param_dir[len("param_"):].split("_") if token]
        for token in tokens:
            # AN1=128 записывается как AN1128: индекс остаётся в имени, не в значении.
            indexed = re.match(r"^((?:AN|BN)\d)(\d+)$", token)
            match = indexed or re.match(r"^([A-Za-z]+)([-\d\.]+)$", token)
            if not match:
                params[token] = True
                continue
            key, value_str = match.groups()
            if value_str.isdigit() or (value_str.startswith("-") and value_str[1:].isdigit()):
                value = int(value_str)
            else:
                try:
                    value = float(value_str)
                except ValueError:
                    value = value_str
            params[key] = value
        return normalize_npb_params(params) if npb else params

    def _extract_params_from_path(self, stat_file_path: str, program_results_root: str, npb: bool = False) -> Dict[str, object]:
        """Извлекает параметры из части пути, содержащей директорию param_*"""
        rel_path = os.path.relpath(os.path.dirname(stat_file_path), program_results_root)
        for part in rel_path.split(os.sep):
            if part.startswith("param_"):
                return self._parse_param_dir(part, npb)
        return {}
    
    def _load_config(self, config_path: str) -> Dict:
        """Загрузка конфигурации из YAML файла"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            return config
        except FileNotFoundError:
            self.logger.error(f"Конфигурационный файл не найден: {config_path}")
            # Возвращаем конфигурацию по умолчанию
            return {
                'data_collection': {
                    'dimensions': ['1d', '2d', '3d', '4d']
                },
                'data_aggregation': {
                    'cover_directory': './data/raw',
                    'results_directory': './data/parallel_results', 
                    'output_directory': './data/processed'
                }
            }
    
    def aggregate_all_statistics(self) -> Dict[str, Dict]:
        """
        Агрегация всей статистики: результаты запусков и покрытие, если оно есть
        
        Returns:
            Dict: Словарь с агрегированными данными по всем программам
        """
        self.logger.info("Начало агрегации статистики")

        coverage_by_name = self._index_coverage_by_program_name()
        program_names = self._discover_result_programs()
        if not program_names:
            self.logger.error("Не найдены программы в директории результатов")
            return {}

        processed_programs = {}
        deleted_programs = []

        for program_name in program_names:
            try:
                processed_program = self._process_single_program(
                    program_name,
                    coverage_by_name.get(program_name),
                )
                if processed_program:
                    processed_programs[program_name] = processed_program
                else:
                    deleted_programs.append(program_name)
            except Exception as e:
                self.logger.error(f"Ошибка при обработке программы {program_name}: {str(e)}")
                deleted_programs.append(program_name)

        self.logger.info(f"Успешно обработано программ: {len(processed_programs)}")
        self.logger.info(f"Программы с ошибками: {len(deleted_programs)}")
        covered = sum(
            1 for program in processed_programs.values() if self._program_has_coverage(program)
        )
        self.logger.info(f"Программ с данными покрытия: {covered}")

        if deleted_programs:
            self.logger.warning(f"Проблемные программы: {deleted_programs}")

        return processed_programs

    def _discover_result_programs(self) -> List[str]:
        """Имена программ — непосредственные подкаталоги results_directory"""
        if not os.path.isdir(self.results_path):
            self.logger.error(f"Директория результатов не найдена: {self.results_path}")
            return []

        program_names = [
            name for name in sorted(os.listdir(self.results_path))
            if os.path.isdir(os.path.join(self.results_path, name))
        ]
        self.logger.info(f"Найдено программ в результатах: {len(program_names)}")
        return program_names

    def _index_coverage_by_program_name(self) -> Dict[str, Dict]:
        """Индекс info.json по имени программы, включая путь размерность/имя"""
        indexed = {}
        for program_key, program_data in self._load_coverage_data().items():
            program_name = os.path.basename(str(program_key).rstrip(os.sep))
            if not program_name or program_name == '.':
                continue
            if program_name in indexed:
                self.logger.warning(
                    f"Несколько файлов покрытия для {program_name}, используется первый"
                )
                continue
            indexed[program_name] = program_data
        return indexed

    def _program_has_coverage(self, program_data: Dict) -> bool:
        if 'coverage_by_params' in program_data:
            return any(case['gcov'] == 'ok' for case in program_data['coverage_by_params'].values())
        program_info = program_data.get('program_info', {})
        return any(key != 'launches' for key in program_info)
    
    def _load_coverage_data(self) -> Dict[str, Dict]:
        """Загрузка данных покрытия из файлов info.json"""
        self.logger.info(f"Загрузка данных покрытия из {self.cover_path}")
        
        programs = {}
        
        if not os.path.exists(self.cover_path):
            self.logger.warning(f"Директория покрытия не найдена: {self.cover_path}")
            return programs

        # Новая иерархия: рекурсивный поиск info.json внутри cover_directory
        for root, directories, files in os.walk(self.cover_path):
            if root == os.fspath(self.cover_path) and NPB_DIRECTORY in directories:
                directories.remove(NPB_DIRECTORY)
            if 'info.json' not in files:
                continue

            program_info_path = os.path.join(root, 'info.json')
            rel_dir = os.path.relpath(root, self.cover_path)
            if rel_dir == '.':
                rel_dir = ''

            try:
                with open(program_info_path, 'r', encoding='utf-8') as f:
                    program_data = json.load(f)
                    program_key = rel_dir if rel_dir else os.path.basename(root)
                    programs[program_key] = program_data
                    self.logger.debug(f"Загружены данные покрытия: {program_key}")
            except json.JSONDecodeError as e:
                self.logger.error(f"Ошибка при парсинге JSON {program_info_path}: {str(e)}")
            except Exception as e:
                self.logger.error(f"Неожиданная ошибка при загрузке {program_info_path}: {str(e)}")
        
        self.logger.info(f"Загружено программ с данными покрытия: {len(programs)}")
        return programs
    
    def _coverage_shell(self, program_name: str, program_data: Optional[object]) -> Dict:
        """Покрытие программы или пустая оболочка, если info.json нет"""
        if not program_data:
            self.logger.info(f"Покрытие не найдено для {program_name}")
            return {'cluster_info': {}, 'program_info': {}}

        if not isinstance(program_data, list) or len(program_data) < 2:
            self.logger.warning(f"Некорректный формат данных покрытия для {program_name}")
            return {'cluster_info': {}, 'program_info': {}}

        cluster_source = program_data[0] if isinstance(program_data[0], dict) else {}
        info_source = program_data[1] if isinstance(program_data[1], dict) else {}
        program_info = info_source.get('program_info', {}).copy()
        program_info.pop('launch_grid', None)
        return {
            'cluster_info': cluster_source.get('cluster_info', {}),
            'program_info': program_info,
        }

    def _load_npb_coverage(self, program_name: str, param_dir: str) -> Dict:
        case_dir = Path(self.cover_path) / NPB_DIRECTORY / program_name / param_dir
        try:
            with (case_dir / NPB_COVERAGE_FILE).open(encoding='utf-8') as file:
                coverage = json.load(file)
            if not isinstance(coverage, dict) or 'gcov' not in coverage or 'sapfor' not in coverage:
                raise ValueError("нет статусов gcov и SAPFOR")
        except FileNotFoundError:
            return {'gcov': 'missing', 'sapfor': 'missing'}
        except (OSError, ValueError) as error:
            self.logger.warning("Ошибка чтения покрытия NPB из %s: %s", case_dir, error)
            return {'gcov': 'failed', 'sapfor': 'missing'}

        if coverage['gcov'] == 'ok':
            executed = coverage.get('executed_lines')
            executable = coverage.get('executable_lines')
            if not isinstance(executed, int) or not isinstance(executable, int) or not (
                executable > 0 and 0 <= executed <= executable
            ):
                self.logger.warning("Некорректные счётчики gcov в %s", case_dir)
                coverage['gcov'] = 'failed'

        if coverage['sapfor'] == 'ok':
            try:
                with (case_dir / 'info.json').open(encoding='utf-8') as file:
                    info = self._coverage_shell(program_name, json.load(file))
                if not info['program_info']:
                    raise ValueError("нет program_info")
                coverage.update(info)
            except (OSError, ValueError, AttributeError, TypeError) as error:
                self.logger.warning("Ошибка чтения отчёта SAPFOR из %s: %s", case_dir, error)
                coverage['sapfor'] = 'failed'
        return coverage

    def _extract_ppn(self, stat_file_path: str) -> Optional[int]:
        """ppn из каталога запуска p<ppn>_t<threads>_<сетка>"""
        launch_dir = os.path.basename(os.path.dirname(stat_file_path))
        match = re.match(r'^p(\d+)_t\d+_', launch_dir)
        if not match:
            self.logger.warning(f"Не удалось извлечь ppn из каталога запуска: {launch_dir}")
            return None
        return int(match.group(1))

    def _process_single_program(self, program_name: str, program_data: Optional[object]) -> Optional[Dict]:
        """
        Обработка одной программы: результаты запусков и покрытие, если оно есть
        
        Args:
            program_name: Имя программы, совпадающее с каталогом в results
            program_data: Данные покрытия или None
            
        Returns:
            Dict или None: Обработанные данные программы
        """
        self.logger.debug(f"Обработка программы: {program_name}")

        npb = is_npb_program(program_name)
        if npb:
            coverage_by_params = {}
            processed_program = {
                'cluster_info': {},
                'program_info': {},
                'coverage_by_params': coverage_by_params,
            }
        else:
            processed_program = self._coverage_shell(program_name, program_data)
        processed_program['program_info']['launches'] = []

        results_root = os.path.join(self.results_path, program_name)
        if not os.path.isdir(results_root):
            self.logger.warning(
                f"Директория с результатами не найдена для программы {program_name}: {results_root}"
            )
            return None

        self.logger.debug(f"Поиск результатов запусков в: {results_root}")

        for root, _, files in os.walk(results_root):
            if 'stat.txt' not in files:
                continue

            run_stat_file = os.path.join(root, 'stat.txt')

            try:
                run_info = self._parse_run_statistics(run_stat_file, whole_program=npb)
                if not run_info:
                    continue

                params = self._extract_params_from_path(run_stat_file, results_root, npb)
                launch_data = {
                    'grid': run_info['grid'],
                    'threads': run_info['threads'],
                    'execution_time': run_info['execution_time'],
                    'total_time': run_info['total_time'],
                    'params': params,
                }
                ppn = self._extract_ppn(run_stat_file)
                if ppn is not None:
                    launch_data['ppn'] = ppn
                processed_program['program_info']['launches'].append(launch_data)
                if npb:
                    param_dir = npb_param_dir(params)
                    if param_dir not in coverage_by_params:
                        coverage_by_params[param_dir] = self._load_npb_coverage(program_name, param_dir)
                self.logger.debug(
                    f"Добавлен запуск: grid={run_info['grid']}, threads={run_info['threads']}, ppn={ppn}"
                )

            except Exception as e:
                self.logger.warning(f"Ошибка при обработке запуска {run_stat_file}: {str(e)}")
                continue

        if not processed_program['program_info']['launches']:
            self.logger.warning(f"Не найдено параллельных запусков для {program_name}")
            return None

        self.logger.debug(
            f"Программа {program_name} обработана успешно. "
            f"Запусков: {len(processed_program['program_info']['launches'])}"
        )
        return processed_program
    
    def _parse_run_statistics(self, stat_file_path: str, whole_program: bool = False) -> Optional[Dict]:
        """
        Парсинг файла статистики одного запуска
        
        Args:
            stat_file_path: Путь к файлу stat.txt
            
        Returns:
            Dict или None: Сетка, потоки на процесс, Execution time и сырой Total time
        """
        if not os.path.exists(stat_file_path):
            self.logger.debug(f"Файл статистики не найден: {stat_file_path}")
            return None
        
        try:
            with open(stat_file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Сетка процессоров — из заголовка. Время — из вложенного INTERVAL,
            # если он есть, иначе из внешнего блока main characteristics.
            processor_match = re.search(self.processor_pattern, content)
            main_block = self._select_main_block(content, whole_program)
            if not processor_match or main_block is None:
                self.logger.warning(f"Не все данные найдены в файле: {stat_file_path}")
                return None
            execution_match = re.search(self.execution_time_pattern, main_block)
            threads_match = re.search(self.threads_pattern, main_block)
            processors_match = re.search(self.processors_pattern, main_block)
            time_match = re.search(self.time_pattern, main_block)

            if not all([execution_match, threads_match, processors_match, time_match]):
                self.logger.warning(f"Не все данные найдены в файле: {stat_file_path}")
                return None

            processor_system = processor_match.group(1).strip()
            grid = list(map(int, processor_system.split('*')))
            processor_count = 1
            for size in grid:
                processor_count *= size

            reported_processors = int(processors_match.group(1))
            if reported_processors != processor_count:
                self.logger.warning(
                    f"Число процессоров {reported_processors} не совпадает с сеткой "
                    f"{processor_system} в файле: {stat_file_path}"
                )
                return None

            threads_amount = int(threads_match.group(1))
            if processor_count == 0 or threads_amount % processor_count != 0:
                self.logger.warning(
                    f"Threads amount {threads_amount} не делится на число процессоров "
                    f"{processor_count} в файле: {stat_file_path}"
                )
                return None

            return {
                'grid': grid,
                'threads': threads_amount // processor_count,
                'execution_time': float(execution_match.group(1)),
                'total_time': float(time_match.group(1)),
            }
            
        except (IOError, ValueError, AttributeError) as e:
            self.logger.error(f"Ошибка при парсинге файла {stat_file_path}: {str(e)}")
            return None

    def _select_main_block(self, content: str, whole_program: bool = False) -> Optional[str]:
        """Блок main characteristics, по которому считается ускорение.

        Для NPB нужен внешний интервал. Остальные программы используют первый
        явно отмеченный фрагмент с LEVEL>0 или внешний интервал.
        """
        if whole_program:
            interval = re.search(
                r'^INTERVAL[^\n]*\bLEVEL=0\b[^\n]*\n(.*?)(?=^INTERVAL\b|\Z)',
                content, re.M | re.S,
            )
            main_match = re.search(self.main_block_pattern, interval[1], re.S) if interval else None
            return main_match[1] if main_match else None

        intervals = list(re.finditer(self.interval_block_pattern, content, re.S))
        for interval in intervals:
            if int(interval.group(1)) > 0:
                return interval.group(2)
        if intervals:
            return intervals[0].group(2)

        main_match = re.search(self.main_block_pattern, content, re.S)
        if not main_match:
            return None
        return main_match.group(1)
    
    def save_aggregated_data(self, data: Dict[str, Dict], filename: str = "aggregated_data.json") -> bool:
        """
        Сохранение агрегированных данных в файл
        
        Args:
            data: Агрегированные данные
            filename: Имя файла для сохранения
            
        Returns:
            bool: True если сохранение прошло успешно
        """
        # Создаем выходную директорию
        os.makedirs(self.output_path, exist_ok=True)
        
        output_file = os.path.join(self.output_path, filename)
        
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Агрегированные данные сохранены в: {output_file}")
            self.logger.info(f"Всего программ в файле: {len(data)}")
            return True
            
        except Exception as e:
            self.logger.error(f"Ошибка при сохранении данных в {output_file}: {str(e)}")
            return False
    
    def load_aggregated_data(self, filename: str = "aggregated_data.json") -> Optional[Dict[str, Dict]]:
        """
        Загрузка агрегированных данных из файла
        
        Args:
            filename: Имя файла для загрузки
            
        Returns:
            Dict или None: Загруженные данные
        """
        input_file = os.path.join(self.output_path, filename)
        
        if not os.path.exists(input_file):
            self.logger.warning(f"Файл агрегированных данных не найден: {input_file}")
            return None
        
        try:
            with open(input_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            self.logger.info(f"Агрегированные данные загружены из: {input_file}")
            self.logger.info(f"Загружено программ: {len(data)}")
            return data
            
        except Exception as e:
            self.logger.error(f"Ошибка при загрузке данных из {input_file}: {str(e)}")
            return None
    
    def generate_statistics_report(self, data: Dict[str, Dict]) -> Dict[str, any]:
        """
        Генерация отчета по агрегированным данным
        
        Args:
            data: Агрегированные данные
            
        Returns:
            Dict: Статистический отчет
        """
        total_programs = len(data)
        total_launches = sum(len(prog['program_info']['launches']) for prog in data.values())
        programs_with_coverage = sum(1 for prog in data.values() if self._program_has_coverage(prog))
        programs_with_sequential_time = 0

        for program_name, program_data in data.items():
            if any(launch.get('threads') == 1 for launch in program_data['program_info']['launches']):
                programs_with_sequential_time += 1

        report = {
            'total_programs': total_programs,
            'total_parallel_launches': total_launches,
            'programs_with_sequential_time': programs_with_sequential_time,
            'average_launches_per_program': total_launches / total_programs if total_programs > 0 else 0,
            'data_completeness': {
                'coverage_data': programs_with_coverage,
                'parallel_results': sum(1 for prog in data.values() if prog['program_info']['launches']),
                'sequential_timing': programs_with_sequential_time
            }
        }
        
        self.logger.info("Сгенерирован статистический отчет:")
        self.logger.info(f"  Всего программ: {report['total_programs']}")
        self.logger.info(f"  Всего параллельных запусков: {report['total_parallel_launches']}")
        self.logger.info(f"  Программ с последовательным временем: {report['programs_with_sequential_time']}")
        
        return report
