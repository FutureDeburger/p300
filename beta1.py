import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.signal import hilbert, argrelextrema
import warnings
import re
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure



# Убираем все предупреждения
warnings.filterwarnings('ignore')


class DatParser:
    """Парсер .dat файлов для данных ЭЭГ P300"""

    @staticmethod
    def parse_dat_file(file_path: str):
        """
        Парсит .dat файл с данными ЭЭГ
        """
        try:
            # Пробуем разные кодировки
            encodings = ['utf-8', 'cp1251', 'latin-1', 'windows-1251']
            content = ""

            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding, errors='ignore') as file:
                        content = file.read()
                    if content:
                        break
                except:
                    continue

            if not content:
                raise ValueError("Не удалось прочитать файл")

            lines = content.split('\n')

            # Ищем заголовок
            header_line = ""
            for line in lines[:10]:
                if 'Частота дискретизации' in line or 'частота дискретизации' in line.lower():
                    header_line = line
                    break

            # Извлекаем метаданные
            metadata = DatParser._parse_header(header_line)
            sfreq = metadata.get('sfreq', 1000)

            # Парсим данные
            data = DatParser._parse_data_lines(lines)

            if data.size == 0:
                data = DatParser._parse_alternative(lines)

            if data.size == 0:
                raise ValueError("Не удалось извлечь данные")

            return data, sfreq, metadata

        except Exception as e:
            raise ValueError(f"Ошибка чтения файла: {str(e)}")

    @staticmethod
    def _parse_header(header_line: str):
        """Парсит заголовок файла"""
        metadata = {}

        if not header_line:
            metadata['sfreq'] = 1000
            return metadata

        # Частота дискретизации
        sfreq_match = re.search(r'Частота дискретизации:\s*(\d+)', header_line, re.IGNORECASE)
        if not sfreq_match:
            sfreq_match = re.search(r'частота[:\s]*(\d+)', header_line, re.IGNORECASE)
        if not sfreq_match:
            sfreq_match = re.search(r'Sampling rate:\s*(\d+)', header_line, re.IGNORECASE)
        if not sfreq_match:
            sfreq_match = re.search(r'Fs?[=:\s]*(\d+)', header_line, re.IGNORECASE)

        if sfreq_match:
            metadata['sfreq'] = int(sfreq_match.group(1))
        else:
            metadata['sfreq'] = 1000

        # Время начала
        time_match = re.search(r'Время начала:\s*([\d\.:,-]+)', header_line)
        if time_match:
            metadata['start_time'] = time_match.group(1)

        metadata['original_header'] = header_line[:100] + "..." if len(header_line) > 100 else header_line
        return metadata

    @staticmethod
    def _parse_data_lines(lines: list):
        """Парсит строки с данными"""
        data_list = []

        for line in lines:
            line = line.strip()

            if not line or len(line) < 5:
                continue

            if line.count(' ') < 2 and line.count('\t') < 2:
                continue

            try:
                parts = re.split(r'\s+', line)
                parts = [p for p in parts if p]

                if len(parts) < 3:
                    continue

                nums = []
                valid_count = 0
                for part in parts:
                    try:
                        num = int(part)
                        nums.append(num)
                        valid_count += 1
                    except ValueError:
                        try:
                            num = float(part)
                            nums.append(num)
                            valid_count += 1
                        except:
                            nums.append(0)

                if valid_count >= len(parts) * 0.7:
                    data_list.append(nums)

            except Exception:
                continue

        if data_list:
            max_len = max(len(row) for row in data_list)
            aligned_data = []
            for row in data_list:
                if len(row) < max_len:
                    row = row + [0] * (max_len - len(row))
                aligned_data.append(row)

            return np.array(aligned_data)
        else:
            return np.array([])

    @staticmethod
    def _parse_alternative(lines: list):
        """Альтернативный метод парсинга"""
        all_numbers = []

        for line in lines:
            numbers = re.findall(r'-?\d+\.?\d*', line)
            for num_str in numbers:
                try:
                    num = int(num_str)
                    all_numbers.append(num)
                except ValueError:
                    try:
                        num = float(num_str)
                        all_numbers.append(num)
                    except:
                        continue

        if len(all_numbers) < 100:
            return np.array([])

        for num_channels in [8, 16, 24, 32, 20, 22, 30]:
            if len(all_numbers) % num_channels == 0:
                return np.array(all_numbers).reshape(-1, num_channels)

        return np.array(all_numbers).reshape(1, -1)

    @staticmethod
    def preprocess_eeg_data(data: np.ndarray, sfreq: int = 1000):
        """Предобработка данных ЭЭГ"""
        if data.size == 0:
            return np.array([])

        try:
            if data.shape[0] > data.shape[1]:
                data = data.T

            # Фильтрация: bandpass 0.5-30 Hz
            nyquist = sfreq / 2
            low = 0.5 / nyquist
            high = 30.0 / nyquist

            if low < high < 1.0:
                b, a = signal.butter(4, [low, high], btype='band')

                filtered_data = np.zeros_like(data, dtype=np.float64)
                for i in range(data.shape[0]):
                    filtered_data[i] = signal.filtfilt(b, a, data[i].astype(np.float64))

                return filtered_data
            else:
                return data.astype(np.float64)

        except Exception:
            return data.astype(np.float64)


class P300Analyzer:
    """Анализатор P300 с использованием преобразования Гильберта-Хуанга"""

    def __init__(self, sfreq: int = 1000):
        self.sfreq = sfreq

    def detect_stimuli_from_data(self, signal: np.ndarray):
        """Определение стимулов из данных"""
        stimulus_indices = []
        threshold = 30000

        for i in range(len(signal)):
            if abs(signal[i]) > threshold:
                stimulus_indices.append(i)

        if not stimulus_indices:
            duration = len(signal) / self.sfreq
            stimulus_interval = 0.5
            num_stimuli = int(duration / stimulus_interval)
            stimulus_indices = [int(i * stimulus_interval * self.sfreq) for i in range(num_stimuli)]

        unique_indices = []
        for idx in stimulus_indices:
            if not unique_indices or idx - unique_indices[-1] > self.sfreq * 0.1:
                unique_indices.append(idx)

        stimulus_times = [idx / self.sfreq for idx in unique_indices]
        return stimulus_times, unique_indices

    def extract_epochs(self, signal: np.ndarray, stimulus_indices: list):
        """Выделение эпох после каждого стимула"""
        epochs = []
        pre_samples = int(0.1 * self.sfreq)
        post_samples = int(0.8 * self.sfreq)

        for stim_idx in stimulus_indices:
            start_idx = max(0, stim_idx - pre_samples)
            end_idx = min(len(signal), stim_idx + post_samples)

            if end_idx - start_idx == pre_samples + post_samples:
                epoch = signal[start_idx:end_idx]
                epochs.append(epoch)

        return np.array(epochs)

    def average_epochs(self, epochs: np.ndarray):
        """Усреднение эпох"""
        if len(epochs) == 0:
            return np.array([])
        return np.mean(epochs, axis=0)

    def emd_decomposition(self, signal: np.ndarray):
        """Эмпирическая модовая декомпозиция"""
        if len(signal) < 50:
            return np.array([signal])

        try:
            imfs = []
            residue = signal.copy().astype(np.float64)
            max_imfs = min(8, len(signal) // 10)

            for imf_count in range(max_imfs):
                if len(residue) < 20 or np.std(residue) < 1e-10:
                    break

                h = residue.copy()
                prev_h = h.copy()

                for iteration in range(100):
                    maxima = argrelextrema(h, np.greater)[0]
                    minima = argrelextrema(h, np.less)[0]

                    if len(maxima) < 2 or len(minima) < 2:
                        break

                    t = np.arange(len(h))

                    if len(maxima) > 1:
                        upper_env = np.interp(t, maxima, h[maxima])
                    else:
                        upper_env = h[maxima[0]] * np.ones_like(h) if maxima.size > 0 else h

                    if len(minima) > 1:
                        lower_env = np.interp(t, minima, h[minima])
                    else:
                        lower_env = h[minima[0]] * np.ones_like(h) if minima.size > 0 else h

                    mean_env = (upper_env + lower_env) / 2
                    h = h - mean_env

                    if np.std(h - prev_h) < 0.001 * np.std(residue):
                        break
                    prev_h = h.copy()

                if len(h) > 0 and np.std(h) > 0.05 * np.std(residue):
                    imfs.append(h.copy())
                    residue = residue - h
                else:
                    break

            if len(residue) > 0:
                imfs.append(residue)

            return np.array(imfs) if imfs else np.array([signal])

        except Exception:
            return np.array([signal])

    def analyze_p300_in_imfs(self, imfs: np.ndarray, stimulus_time: float = 0.0):
        """Анализ P300 в IMF компонентах"""
        results = []
        p300_window_start = 0.25
        p300_window_end = 0.5

        stimulus_offset = 0.1

        for imf_idx, imf in enumerate(imfs[:4]):
            try:
                analytic_signal = hilbert(imf)
                instantaneous_amplitude = np.abs(analytic_signal)

                start_sample = int((stimulus_offset + p300_window_start) * self.sfreq)
                end_sample = int((stimulus_offset + p300_window_end) * self.sfreq)

                if end_sample < len(instantaneous_amplitude):
                    window_amplitude = instantaneous_amplitude[start_sample:end_sample]

                    if len(window_amplitude) > 0:
                        max_amp_idx = np.argmax(window_amplitude)
                        p300_latency = (max_amp_idx / self.sfreq + p300_window_start) * 1000
                        p300_amplitude = window_amplitude[max_amp_idx]

                        baseline_start = 0
                        baseline_end = int(stimulus_offset * self.sfreq)
                        baseline_amplitude = np.mean(instantaneous_amplitude[baseline_start:baseline_end])

                        snr = p300_amplitude / baseline_amplitude if baseline_amplitude > 0 else 0
                        detected = snr > 1.5

                        results.append({
                            'imf_index': imf_idx,
                            'p300_latency': p300_latency,
                            'p300_amplitude': p300_amplitude,
                            'baseline_amplitude': baseline_amplitude,
                            'snr': snr,
                            'detected': detected,
                            'instantaneous_amplitude': instantaneous_amplitude
                        })

            except Exception:
                continue

        return results


class MatplotlibCanvas(FigureCanvas):
    """Кастомный виджет для matplotlib"""

    def __init__(self, parent=None, width=10, height=6, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)

        # Настройки шрифтов для русского языка
        plt.rcParams['font.family'] = 'DejaVu Sans'
        plt.rcParams['axes.unicode_minus'] = False

    def plot_eeg_signals(self, data, sfreq, title="Сигналы ЭЭГ"):
        """Отрисовка сигналов ЭЭГ"""
        self.axes.clear()

        time_axis = np.arange(data.shape[1]) / sfreq
        num_channels_to_show = min(8, data.shape[0])

        colors = plt.cm.tab10(np.linspace(0, 1, num_channels_to_show))

        for i in range(num_channels_to_show):
            offset = i * np.std(data) * 3
            self.axes.plot(time_axis, data[i] + offset, color=colors[i],
                           label=f'Канал {i + 1}', linewidth=0.8)

        self.axes.set_xlabel('Время (секунды)', fontsize=10)
        self.axes.set_ylabel('Амплитуда (со сдвигом)', fontsize=10)
        self.axes.set_title(title, fontsize=12, fontweight='bold')
        self.axes.legend(loc='upper right', fontsize=8)
        self.axes.grid(True, alpha=0.3)
        self.fig.tight_layout()
        self.draw()

    def plot_emd_decomposition(self, signal, imfs, sfreq, stimulus_time=0.1):
        """Отрисовка EMD декомпозиции"""
        self.fig.clear()

        time_axis = np.arange(len(signal)) / sfreq
        num_plots = len(imfs) + 1

        for i in range(num_plots):
            ax = self.fig.add_subplot(num_plots, 1, i + 1)

            if i == 0:
                ax.plot(time_axis, signal, 'b', linewidth=1)
                ax.axvline(x=stimulus_time, color='r', linestyle='--', alpha=0.5, label='Стимул')
                ax.axvspan(stimulus_time + 0.25, stimulus_time + 0.5, alpha=0.2,
                           color='yellow', label='Окно P300')
                ax.set_title('Усредненный сигнал ЭЭГ', fontsize=10)
                ax.legend(fontsize=8)
            else:
                ax.plot(time_axis, imfs[i - 1], 'g', linewidth=1)
                ax.axvline(x=stimulus_time, color='r', linestyle='--', alpha=0.5)
                ax.axvspan(stimulus_time + 0.25, stimulus_time + 0.5, alpha=0.2, color='yellow')
                ax.set_title(f'IMF {i}', fontsize=10)

            ax.set_ylabel('Амплитуда', fontsize=8)
            ax.grid(True, alpha=0.3)
            ax.tick_params(labelsize=8)

        self.fig.suptitle('EMD декомпозиция сигнала', fontsize=12, fontweight='bold')
        self.fig.tight_layout()
        self.draw()

    def plot_p300_analysis(self, imfs, p300_results, sfreq, stimulus_time=0.1):
        """Отрисовка анализа P300"""
        self.fig.clear()

        if not p300_results:
            ax = self.fig.add_subplot(111)
            ax.text(0.5, 0.5, 'P300 не обнаружен в IMF компонентах',
                    ha='center', va='center', transform=ax.transAxes, fontsize=12)
            ax.axis('off')
            self.fig.tight_layout()
            self.draw()
            return

        num_results = len(p300_results)
        rows = (num_results + 1) // 2
        cols = 2 if num_results > 1 else 1

        for i, result in enumerate(p300_results):
            ax = self.fig.add_subplot(rows, cols, i + 1)

            amp_data = result['instantaneous_amplitude']
            time_for_amp = np.arange(len(amp_data)) / sfreq

            ax.plot(time_for_amp, amp_data, 'purple', linewidth=1.5,
                    label='Мгновенная амплитуда')
            ax.axvline(x=stimulus_time, color='r', linestyle='--', alpha=0.5, label='Стимул')
            ax.axvspan(stimulus_time + 0.25, stimulus_time + 0.5,
                       alpha=0.2, color='yellow', label='Окно P300')

            if result['detected']:
                p300_time = stimulus_time + result['p300_latency'] / 1000
                ax.plot(p300_time, result['p300_amplitude'], 'ro', markersize=6,
                        label=f'P300 ({result["p300_latency"]:.0f} мс)')

            ax.set_title(f'IMF {result["imf_index"] + 1} - SNR: {result["snr"]:.2f}',
                         fontsize=10, fontweight='bold')
            ax.set_xlabel('Время после стимула (секунды)', fontsize=8)
            ax.set_ylabel('Амплитуда', fontsize=8)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
            ax.tick_params(labelsize=7)

        self.fig.suptitle('Анализ P300 в IMF компонентах', fontsize=12, fontweight='bold')
        self.fig.tight_layout()
        self.draw()


class MainWindow(QMainWindow):
    """Главное окно приложения"""

    def __init__(self):
        super().__init__()
        self.data = None
        self.sfreq = 1000
        self.metadata = {}
        self.processed_data = None
        self.current_channel = 0
        self.p300_results = None

        self.init_ui()

    def init_ui(self):
        """Инициализация интерфейса"""
        self.setWindowTitle("🧠 P300 Analyzer - Преобразование Гильберта-Хуанга")
        self.setGeometry(100, 100, 1400, 900)

        # Центральный виджет
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # Главный layout
        main_layout = QVBoxLayout(central_widget)

        # Верхняя панель с кнопками
        top_panel = QHBoxLayout()

        # Кнопка загрузки файла
        self.load_btn = QPushButton("📁 Загрузить .dat файл")
        self.load_btn.clicked.connect(self.load_file)
        self.load_btn.setFixedHeight(40)
        top_panel.addWidget(self.load_btn)

        # Информация о файле
        self.file_label = QLabel("Файл не загружен")
        self.file_label.setStyleSheet("padding: 5px;")
        top_panel.addWidget(self.file_label)

        top_panel.addStretch()

        # Кнопка анализа
        self.analyze_btn = QPushButton("🚀 Анализировать P300")
        self.analyze_btn.clicked.connect(self.analyze_p300)
        self.analyze_btn.setEnabled(False)
        self.analyze_btn.setFixedHeight(40)
        self.analyze_btn.setStyleSheet("background-color: #4CAF50; color: white;")
        top_panel.addWidget(self.analyze_btn)

        main_layout.addLayout(top_panel)

        # Панель настроек
        settings_panel = QHBoxLayout()

        # Выбор канала
        settings_panel.addWidget(QLabel("Канал:"))
        self.channel_combo = QComboBox()
        self.channel_combo.setFixedWidth(100)
        self.channel_combo.currentIndexChanged.connect(self.on_channel_changed)
        settings_panel.addWidget(self.channel_combo)

        settings_panel.addSpacing(20)

        # Информация о данных
        self.info_label = QLabel("")
        self.info_label.setStyleSheet("color: #666; font-style: italic;")
        settings_panel.addWidget(self.info_label)

        settings_panel.addStretch()

        main_layout.addLayout(settings_panel)

        # Разделитель
        main_layout.addWidget(QFrame(frameShape=QFrame.HLine, frameShadow=QFrame.Sunken))

        # Вкладки для графиков
        self.tab_widget = QTabWidget()

        # Вкладка 1: Исходные данные
        self.raw_tab = QWidget()
        self.raw_layout = QVBoxLayout(self.raw_tab)
        self.raw_canvas = MatplotlibCanvas(self, width=12, height=6)
        self.raw_toolbar = NavigationToolbar(self.raw_canvas, self)
        self.raw_layout.addWidget(self.raw_toolbar)
        self.raw_layout.addWidget(self.raw_canvas)
        self.tab_widget.addTab(self.raw_tab, "📊 Исходные данные")

        # Вкладка 2: EMD декомпозиция
        self.emd_tab = QWidget()
        self.emd_layout = QVBoxLayout(self.emd_tab)
        self.emd_canvas = MatplotlibCanvas(self, width=12, height=8)
        self.emd_toolbar = NavigationToolbar(self.emd_canvas, self)
        self.emd_layout.addWidget(self.emd_toolbar)
        self.emd_layout.addWidget(self.emd_canvas)
        self.tab_widget.addTab(self.emd_tab, "🔬 EMD декомпозиция")

        # Вкладка 3: Анализ P300
        self.p300_tab = QWidget()
        self.p300_layout = QVBoxLayout(self.p300_tab)
        self.p300_canvas = MatplotlibCanvas(self, width=12, height=8)
        self.p300_toolbar = NavigationToolbar(self.p300_canvas, self)
        self.p300_layout.addWidget(self.p300_toolbar)
        self.p300_layout.addWidget(self.p300_canvas)
        self.tab_widget.addTab(self.p300_tab, "🎯 Анализ P300")

        # Вкладка 4: Результаты
        self.results_tab = QWidget()
        self.results_layout = QVBoxLayout(self.results_tab)
        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        self.results_text.setFont(QFont("Courier", 10))
        self.results_layout.addWidget(self.results_text)
        self.tab_widget.addTab(self.results_tab, "📈 Результаты")

        main_layout.addWidget(self.tab_widget)

        # Статус бар
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Готов к работе")

    def load_file(self):
        """Загрузка файла .dat"""
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Выберите файл .dat", "", "DAT files (*.dat);;All files (*.*)"
        )

        if file_name:
            try:
                self.status_bar.showMessage(f"Загрузка файла: {os.path.basename(file_name)}...")
                QApplication.processEvents()

                # Парсим файл
                self.data, self.sfreq, self.metadata = DatParser.parse_dat_file(file_name)

                if self.data.size == 0:
                    QMessageBox.critical(self, "Ошибка", "Не удалось загрузить данные из файла")
                    return

                # Предобработка
                self.processed_data = DatParser.preprocess_eeg_data(self.data, self.sfreq)

                # Обновляем интерфейс
                self.file_label.setText(f"📁 {os.path.basename(file_name)} | "
                                        f"Каналов: {self.processed_data.shape[0]} | "
                                        f"Fs: {self.sfreq} Гц")

                # Заполняем выбор каналов
                self.channel_combo.clear()
                for i in range(self.processed_data.shape[0]):
                    self.channel_combo.addItem(f"Канал {i + 1}")

                # Включаем кнопку анализа
                self.analyze_btn.setEnabled(True)

                # Показываем исходные данные
                self.show_raw_data()

                # Очищаем остальные вкладки
                self.emd_canvas.fig.clear()
                self.emd_canvas.draw()
                self.p300_canvas.fig.clear()
                self.p300_canvas.draw()
                self.results_text.clear()

                self.status_bar.showMessage(f"Файл успешно загружен: {os.path.basename(file_name)}")

            except Exception as e:
                QMessageBox.critical(self, "Ошибка", f"Ошибка при загрузке файла:\n{str(e)}")
                self.status_bar.showMessage("Ошибка загрузки файла")

    def show_raw_data(self):
        """Отображение исходных данных"""
        if self.processed_data is not None:
            self.raw_canvas.plot_eeg_signals(self.processed_data, self.sfreq)

            # Обновляем информацию
            duration = self.processed_data.shape[1] / self.sfreq
            self.info_label.setText(
                f"📏 Время: {duration:.1f} сек | "
                f"📊 Отсчетов: {self.processed_data.shape[1]} | "
                f"📈 Диапазон: [{self.processed_data.min():.1f}, {self.processed_data.max():.1f}]"
            )

    def on_channel_changed(self, index):
        """Обработка изменения канала"""
        self.current_channel = index
        if self.processed_data is not None:
            self.show_raw_data()

    def analyze_p300(self):
        """Анализ P300"""
        if self.processed_data is None:
            return

        try:
            self.status_bar.showMessage("Анализ P300...")
            QApplication.processEvents()

            # Выбираем канал
            signal = self.processed_data[self.current_channel]

            # Создаем анализатор
            analyzer = P300Analyzer(self.sfreq)

            # Находим стимулы
            stimulus_times, stimulus_indices = analyzer.detect_stimuli_from_data(signal)

            # Выделяем и усредняем эпохи
            epochs = analyzer.extract_epochs(signal, stimulus_indices)

            if len(epochs) == 0:
                QMessageBox.warning(self, "Предупреждение",
                                    "Не удалось выделить эпохи. Проверьте маркеры стимулов.")
                return

            averaged_signal = analyzer.average_epochs(epochs)

            # EMD декомпозиция
            imfs = analyzer.emd_decomposition(averaged_signal)

            # Анализ P300
            stimulus_offset = 0.1
            self.p300_results = analyzer.analyze_p300_in_imfs(imfs, stimulus_offset)

            # Показываем результаты
            self.show_emd_results(averaged_signal, imfs, stimulus_offset)
            self.show_p300_results(imfs, stimulus_offset)
            self.show_statistics(stimulus_times, epochs)

            self.status_bar.showMessage("Анализ завершен успешно")

        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Ошибка при анализе:\n{str(e)}")
            self.status_bar.showMessage("Ошибка анализа")

    def show_emd_results(self, signal, imfs, stimulus_time):
        """Показ результатов EMD"""
        self.emd_canvas.plot_emd_decomposition(signal, imfs, self.sfreq, stimulus_time)
        self.tab_widget.setCurrentIndex(1)  # Переключаем на вкладку EMD

    def show_p300_results(self, imfs, stimulus_time):
        """Показ результатов анализа P300"""
        self.p300_canvas.plot_p300_analysis(imfs, self.p300_results, self.sfreq, stimulus_time)
        self.tab_widget.setCurrentIndex(2)  # Переключаем на вкладку P300

    def show_statistics(self, stimulus_times, epochs):
        """Показ статистики"""
        text = "=" * 60 + "\n"
        text += "🧠 РЕЗУЛЬТАТЫ АНАЛИЗА P300\n"
        text += "=" * 60 + "\n\n"

        text += "📊 ИНФОРМАЦИЯ О ДАННЫХ:\n"
        text += f"   • Канал анализа: {self.current_channel + 1}\n"
        text += f"   • Частота дискретизации: {self.sfreq} Гц\n"
        text += f"   • Обнаружено стимулов: {len(stimulus_times)}\n"
        text += f"   • Выделено эпох: {len(epochs)}\n"
        text += f"   • Длина усредненного сигнала: {len(epochs[0]) / self.sfreq:.3f} сек\n\n"

        text += "🎯 РЕЗУЛЬТАТЫ ОБНАРУЖЕНИЯ P300:\n"
        text += "=" * 60 + "\n"

        if not self.p300_results:
            text += "❌ P300 не обнаружен в IMF компонентах\n"
        else:
            text += f"{'IMF':<5} {'Латентность':<12} {'Амплитуда':<10} {'SNR':<8} {'Обнаружен':<10}\n"
            text += "-" * 60 + "\n"

            detected_count = 0
            best_snr = 0
            best_imf = -1

            for result in self.p300_results:
                detected_str = "✅ ДА" if result['detected'] else "❌ НЕТ"
                text += f"{result['imf_index'] + 1:<5} {result['p300_latency']:<12.1f} мс "
                text += f"{result['p300_amplitude']:<10.3f} {result['snr']:<8.2f} {detected_str:<10}\n"

                if result['detected']:
                    detected_count += 1
                    if result['snr'] > best_snr:
                        best_snr = result['snr']
                        best_imf = result['imf_index'] + 1

            text += "-" * 60 + "\n"
            text += f"📊 ИТОГО: Обнаружено P300 в {detected_count}/{len(self.p300_results)} IMF компонентах\n\n"

            if best_imf > 0:
                text += f"🎯 НАИЛУЧШИЙ КОМПОНЕНТ: IMF {best_imf} (SNR = {best_snr:.2f})\n\n"

        text += "📋 КРИТЕРИИ ИЗ ЛЕКЦИИ ПО НКИ:\n"
        text += "=" * 60 + "\n"
        text += "   • Оптимальное окно P300: 250-500 мс после стимула\n"
        text += "   • Желаемое отношение сигнал/шум: > 5:1\n"
        text += "   • Типичная амплитуда ЭЭГ: 30-40 мкВ\n"
        text += "   • Для SNR 5:1 нужно ~100 накоплений стимулов\n"
        text += "   • Вероятность нужной плашки: 1/8 или 1/6\n"
        text += "=" * 60

        self.results_text.setText(text)
        self.tab_widget.setCurrentIndex(3)  # Переключаем на вкладку результатов


def main():
    """Запуск приложения"""
    app = QApplication(sys.argv)

    # Настройка стиля
    app.setStyle('Fusion')

    # Создание и показ главного окна
    window = MainWindow()
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()