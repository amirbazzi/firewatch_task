from __future__ import annotations

from argparse import Namespace
from collections import deque
from datetime import datetime
from pathlib import Path
from threading import Event, Lock
from time import perf_counter, sleep

import cv2
import numpy as np
from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtGui import QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from firewatch_yolo.model import ConfirmedRegion, EvidenceTracker, FireDetector, available_devices, draw_monitoring_overlay


class VideoWorker(QObject):
    frame_ready = Signal(object)
    status_changed = Signal(str)
    error = Signal(str)
    finished = Signal()

    def __init__(
        self,
        *,
        model_id: str,
        model_path: Path | None,
        camera_index: int,
        confidence: float,
        iou: float,
        image_size: int,
        device: str,
        max_fps: float,
        flip_horizontal: bool,
        show_grid: bool,
        evidence_decay: float,
        evidence_high: float,
        evidence_low: float,
        evidence_gain: float,
        evidence_spread: int,
        evidence_min_area: int,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.model_path = model_path
        self.camera_index = camera_index
        self.confidence = confidence
        self.iou = iou
        self.image_size = image_size
        self.device = device
        self.max_fps = max_fps
        self.flip_horizontal = flip_horizontal
        self.show_grid = show_grid
        self.evidence_decay = evidence_decay
        self.evidence_high = evidence_high
        self.evidence_low = min(evidence_low, evidence_high - 0.05)
        self.evidence_gain = evidence_gain
        self.evidence_spread = evidence_spread
        self.evidence_min_area = evidence_min_area
        self._stop_requested = Event()
        self._settings_lock = Lock()

    @Slot()
    def run(self) -> None:
        self._stop_requested.clear()
        capture: cv2.VideoCapture | None = None
        try:
            self.status_changed.emit("Loading model")
            detector = FireDetector(
                model_id=self.model_id,
                model_path=self.model_path,
                confidence=self.confidence,
                iou=self.iou,
                image_size=self.image_size,
                device=self.device,
            )
            self.status_changed.emit(f"Opening camera {self.camera_index} on {detector.device}")
            capture = cv2.VideoCapture(self.camera_index)
            if not capture.isOpened():
                raise RuntimeError(f"Could not open camera index {self.camera_index}")

            tracker = EvidenceTracker()
            events: deque[str] = deque(maxlen=8)
            previous_counts: dict[str, int] = {}
            min_frame_seconds = 1.0 / max(self.max_fps, 1.0)
            last_frame_started = perf_counter()
            while not self._stop_requested.is_set():
                loop_started = perf_counter()
                ok, frame = capture.read()
                if not ok or frame is None:
                    raise RuntimeError("Camera returned no frame")
                settings = self.current_settings()
                detector.confidence = settings["confidence"]
                tracker.configure(
                    decay=settings["evidence_decay"],
                    high_threshold=settings["evidence_high"],
                    low_threshold=settings["evidence_low"],
                    deposit_gain=settings["evidence_gain"],
                    dilation_iterations=settings["evidence_spread"],
                    blur_kernel=self._spread_to_blur_kernel(settings["evidence_spread"]),
                    min_component_area=settings["evidence_min_area"],
                )

                if settings["flip_horizontal"]:
                    frame = cv2.flip(frame, 1)

                prediction = detector.predict(frame)
                confirmed_regions = tracker.update(prediction.detections, frame.shape)
                previous_counts = self._update_events(events, previous_counts, confirmed_regions)
                elapsed = perf_counter() - loop_started
                fps = 1.0 / elapsed if elapsed > 0 else 0.0
                annotated = draw_monitoring_overlay(
                    frame,
                    detections=prediction.detections,
                    confirmed_regions=confirmed_regions,
                    model_name=detector.model_path.name,
                    device=detector.device,
                    display_fps=fps,
                    inference_ms=prediction.inference_ms,
                    image_size=self.image_size,
                    confidence_threshold=settings["confidence"],
                    evidence_high=tracker.high_threshold,
                    evidence_low=tracker.low_threshold,
                    events=list(events),
                    show_grid=settings["show_grid"],
                )
                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                self.frame_ready.emit(
                    {
                        "frame": rgb,
                        "fps": fps,
                        "inference_ms": prediction.inference_ms,
                        "detections": prediction.detections,
                        "confirmed_regions": confirmed_regions,
                        "device": detector.device,
                        "model_path": str(detector.model_path),
                    }
                )

                frame_elapsed = perf_counter() - last_frame_started
                if frame_elapsed < min_frame_seconds:
                    sleep(min_frame_seconds - frame_elapsed)
                last_frame_started = perf_counter()
        except Exception as exc:
            self.error.emit(str(exc))
        finally:
            if capture is not None:
                capture.release()
            self.finished.emit()

    @Slot()
    def stop(self) -> None:
        self._stop_requested.set()

    def current_settings(self) -> dict[str, object]:
        with self._settings_lock:
            return {
                "confidence": self.confidence,
                "flip_horizontal": self.flip_horizontal,
                "show_grid": self.show_grid,
                "evidence_decay": self.evidence_decay,
                "evidence_high": self.evidence_high,
                "evidence_low": self.evidence_low,
                "evidence_gain": self.evidence_gain,
                "evidence_spread": self.evidence_spread,
                "evidence_min_area": self.evidence_min_area,
            }

    def update_runtime_settings(
        self,
        *,
        confidence: float,
        flip_horizontal: bool,
        show_grid: bool,
        evidence_decay: float,
        evidence_high: float,
        evidence_low: float,
        evidence_gain: float,
        evidence_spread: int,
        evidence_min_area: int,
    ) -> None:
        with self._settings_lock:
            self.confidence = confidence
            self.flip_horizontal = flip_horizontal
            self.show_grid = show_grid
            self.evidence_decay = evidence_decay
            self.evidence_high = evidence_high
            self.evidence_low = min(evidence_low, evidence_high - 0.05)
            self.evidence_gain = evidence_gain
            self.evidence_spread = evidence_spread
            self.evidence_min_area = evidence_min_area

    @staticmethod
    def _spread_to_blur_kernel(spread: int) -> int:
        return 1 if spread <= 0 else 2 * spread + 5

    def _update_events(
        self,
        events: deque[str],
        previous_counts: dict[str, int],
        confirmed_regions: list[ConfirmedRegion],
    ) -> dict[str, int]:
        current_counts: dict[str, int] = {}
        for region in confirmed_regions:
            label = str(getattr(region, "label", "region"))
            current_counts[label] = current_counts.get(label, 0) + 1
        for label, count in current_counts.items():
            previous = previous_counts.get(label, 0)
            for region_index in range(previous + 1, count + 1):
                timestamp = datetime.now().strftime("%H:%M:%S")
                events.append(f"{timestamp} {label.upper()} REGION {region_index} CONFIRMED")
        return current_counts


class MainWindow(QMainWindow):
    def __init__(self, args: Namespace) -> None:
        super().__init__()
        self.args = args
        self.worker: VideoWorker | None = None
        self.worker_thread: QThread | None = None
        self.model_path: Path | None = args.model_path
        self.setWindowTitle("FireWatch YOLO")
        self._build_ui()
        self._apply_style()
        self._sync_model_label()

    def _build_ui(self) -> None:
        root = QWidget()
        layout = QGridLayout(root)
        layout.setContentsMargins(22, 22, 22, 22)
        layout.setHorizontalSpacing(18)
        layout.setVerticalSpacing(18)

        header = self._build_header()
        layout.addWidget(header, 0, 0, 1, 2)

        self.video_label = QLabel("Camera idle")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(720, 480)
        self.video_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.video_label.setObjectName("videoSurface")
        layout.addWidget(self.video_label, 1, 0)

        side = self._build_side_panel()
        layout.addWidget(side, 1, 1)
        layout.setColumnStretch(0, 1)
        layout.setColumnStretch(1, 0)
        self.setCentralWidget(root)

    def _build_header(self) -> QWidget:
        header = QWidget()
        layout = QHBoxLayout(header)
        layout.setContentsMargins(0, 0, 0, 0)

        title_box = QVBoxLayout()
        title = QLabel("FireWatch YOLO")
        title.setObjectName("appTitle")
        subtitle = QLabel("Live fire localization")
        subtitle.setObjectName("appSubtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        layout.addLayout(title_box)
        layout.addStretch(1)

        self.start_button = QPushButton("Start")
        self.start_button.setObjectName("primaryButton")
        self.start_button.clicked.connect(self.start_camera)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_camera)
        layout.addWidget(self.start_button)
        layout.addWidget(self.stop_button)
        return header

    def _build_side_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("sidePanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(14)

        self.status_label = QLabel("Ready")
        self.status_label.setObjectName("statusPill")
        layout.addWidget(self.status_label)

        self.detection_count_label = QLabel("0")
        self.detection_count_label.setObjectName("metricValue")
        self.fps_label = QLabel("0.0")
        self.fps_label.setObjectName("metricValue")
        self.latency_label = QLabel("0 ms")
        self.latency_label.setObjectName("metricValue")

        metrics = QGridLayout()
        metrics.setHorizontalSpacing(14)
        metrics.setVerticalSpacing(12)
        self._add_metric(metrics, 0, "Active", self.detection_count_label)
        self._add_metric(metrics, 1, "FPS", self.fps_label)
        self._add_metric(metrics, 2, "Latency", self.latency_label)
        layout.addLayout(metrics)

        layout.addWidget(self._section_label("Controls"))
        self.camera_spin = QSpinBox()
        self.camera_spin.setRange(0, 8)
        self.camera_spin.setValue(int(self.args.camera))
        self._add_labeled_widget(layout, "Camera", self.camera_spin)

        self.device_combo = QComboBox()
        self.device_combo.addItems(available_devices())
        if self.device_combo.findText(self.args.device) < 0:
            self.device_combo.addItem(self.args.device)
        self.device_combo.setCurrentText(self.args.device)
        self._add_labeled_widget(layout, "Device", self.device_combo)

        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setRange(5, 95)
        self.conf_slider.setValue(round(float(self.args.conf) * 100))
        self.conf_value = QLabel()
        self.conf_slider.valueChanged.connect(self._update_conf_label)
        self._update_conf_label(self.conf_slider.value())
        self._add_labeled_widget(layout, "Confidence", self.conf_slider, self.conf_value)

        self.imgsz_spin = QSpinBox()
        self.imgsz_spin.setRange(320, 1280)
        self.imgsz_spin.setSingleStep(32)
        self.imgsz_spin.setValue(int(self.args.imgsz))
        self._add_labeled_widget(layout, "Image size", self.imgsz_spin)

        self.flip_horizontal_check = QCheckBox("Flip horizontal")
        self.flip_horizontal_check.setChecked(bool(getattr(self.args, "flip_horizontal", True)))
        self.flip_horizontal_check.toggled.connect(lambda _checked: self._push_runtime_settings())
        layout.addWidget(self.flip_horizontal_check)

        self.grid_overlay_check = QCheckBox("Grid overlay")
        self.grid_overlay_check.setChecked(True)
        self.grid_overlay_check.toggled.connect(lambda _checked: self._push_runtime_settings())
        layout.addWidget(self.grid_overlay_check)

        layout.addWidget(self._section_label("Evidence"))
        self.evidence_decay_slider, self.evidence_decay_value = self._add_evidence_slider(
            layout,
            "Evidence decay",
            80,
            98,
            80,
            "How quickly old evidence fades. Higher = steadier boxes, lower = faster clearing.",
        )
        self.evidence_high_slider, self.evidence_high_value = self._add_evidence_slider(
            layout,
            "Confirm threshold",
            30,
            95,
            70,
            "Evidence level needed before a region becomes confirmed.",
        )
        self.evidence_low_slider, self.evidence_low_value = self._add_evidence_slider(
            layout,
            "Clear threshold",
            5,
            55,
            50,
            "Evidence level below which a confirmed region disappears.",
        )
        self.evidence_gain_slider, self.evidence_gain_value = self._add_evidence_slider(
            layout,
            "Evidence gain",
            10,
            100,
            100,
            "How strongly each raw detection reinforces its area.",
        )
        self.evidence_spread_spin = QSpinBox()
        self.evidence_spread_spin.setRange(0, 5)
        self.evidence_spread_spin.setValue(5)
        self.evidence_spread_spin.valueChanged.connect(lambda _value: self._push_runtime_settings())
        self._add_labeled_widget(
            layout,
            "Spatial spread",
            self.evidence_spread_spin,
            hint="How much nearby motion or box jitter reinforces the same region.",
        )
        self.evidence_min_area_spin = QSpinBox()
        self.evidence_min_area_spin.setRange(1, 200)
        self.evidence_min_area_spin.setValue(10)
        self.evidence_min_area_spin.valueChanged.connect(lambda _value: self._push_runtime_settings())
        self._add_labeled_widget(
            layout,
            "Min region size",
            self.evidence_min_area_spin,
            hint="Small evidence blobs below this size are ignored.",
        )
        self._sync_evidence_labels()

        layout.addWidget(self._section_label("Model"))
        self.model_label = QLabel()
        self.model_label.setWordWrap(True)
        self.model_label.setObjectName("modelLabel")
        self.choose_model_button = QPushButton("Choose .pt")
        self.choose_model_button.clicked.connect(self.choose_model)
        self.default_model_button = QPushButton("Use default")
        self.default_model_button.clicked.connect(self.use_default_model)
        layout.addWidget(self.model_label)
        buttons = QHBoxLayout()
        buttons.addWidget(self.choose_model_button)
        buttons.addWidget(self.default_model_button)
        layout.addLayout(buttons)
        layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setFixedWidth(370)
        scroll.setWidget(panel)
        return scroll

    def _add_metric(self, layout: QGridLayout, row: int, label: str, value: QLabel) -> None:
        name = QLabel(label)
        name.setObjectName("metricLabel")
        layout.addWidget(name, row, 0)
        layout.addWidget(value, row, 1, alignment=Qt.AlignmentFlag.AlignRight)

    def _add_labeled_widget(
        self,
        layout: QVBoxLayout,
        label: str,
        widget: QWidget,
        value: QLabel | None = None,
        hint: str | None = None,
    ) -> None:
        row = QHBoxLayout()
        text = QLabel(label)
        text.setObjectName("fieldLabel")
        row.addWidget(text)
        if value is not None:
            value.setObjectName("fieldValue")
            row.addStretch(1)
            row.addWidget(value)
        layout.addLayout(row)
        layout.addWidget(widget)
        if hint:
            hint_label = QLabel(hint)
            hint_label.setWordWrap(True)
            hint_label.setObjectName("hintLabel")
            layout.addWidget(hint_label)

    def _add_evidence_slider(
        self,
        layout: QVBoxLayout,
        label: str,
        minimum: int,
        maximum: int,
        value: int,
        hint: str,
    ) -> tuple[QSlider, QLabel]:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(value)
        value_label = QLabel()
        slider.valueChanged.connect(lambda _value: self._sync_evidence_labels())
        self._add_labeled_widget(layout, label, slider, value_label, hint=hint)
        return slider, value_label

    def _section_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("sectionLabel")
        return label

    def _apply_style(self) -> None:
        self.setFont(QFont("Inter", 13))
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background: #101317;
                color: #f6f3ee;
            }
            QLabel#appTitle {
                font-size: 30px;
                font-weight: 760;
            }
            QLabel#appSubtitle {
                color: #a8b1ba;
                font-size: 14px;
            }
            QLabel#videoSurface {
                background: #050608;
                border: 1px solid #272d35;
                border-radius: 8px;
                color: #69737e;
                font-size: 22px;
            }
            QFrame#sidePanel {
                background: #181d23;
                border: 1px solid #303842;
                border-radius: 8px;
            }
            QLabel#statusPill {
                background: #223328;
                color: #bff2cf;
                border: 1px solid #376344;
                border-radius: 6px;
                padding: 8px 10px;
                font-weight: 650;
            }
            QLabel#sectionLabel {
                color: #ffb15c;
                font-size: 13px;
                font-weight: 760;
                margin-top: 6px;
            }
            QLabel#metricLabel, QLabel#fieldLabel {
                color: #a8b1ba;
                font-size: 13px;
            }
            QLabel#metricValue {
                color: #ffffff;
                font-size: 22px;
                font-weight: 760;
            }
            QLabel#fieldValue, QLabel#modelLabel {
                color: #c9d0d7;
                font-size: 12px;
            }
            QLabel#hintLabel {
                color: #85909b;
                font-size: 11px;
                margin-bottom: 4px;
            }
            QCheckBox {
                color: #d8dee5;
                spacing: 8px;
                font-weight: 600;
            }
            QScrollArea {
                border: none;
                background: transparent;
            }
            QScrollBar:vertical {
                background: #101317;
                width: 8px;
            }
            QScrollBar::handle:vertical {
                background: #3d4652;
                border-radius: 4px;
            }
            QPushButton {
                background: #252c35;
                border: 1px solid #3d4652;
                border-radius: 6px;
                color: #f6f3ee;
                padding: 9px 14px;
                font-weight: 650;
            }
            QPushButton:hover {
                background: #303946;
            }
            QPushButton:disabled {
                color: #727c86;
                background: #1b2026;
            }
            QPushButton#primaryButton {
                background: #f05a28;
                border-color: #ff774d;
                color: #fff7f2;
            }
            QComboBox, QSpinBox {
                background: #101317;
                border: 1px solid #3d4652;
                border-radius: 6px;
                padding: 7px 9px;
                color: #f6f3ee;
            }
            QSlider::groove:horizontal {
                background: #303842;
                height: 6px;
                border-radius: 3px;
            }
            QSlider::sub-page:horizontal {
                background: #f05a28;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #fff4ec;
                border: 2px solid #f05a28;
                width: 16px;
                height: 16px;
                margin: -6px 0;
                border-radius: 8px;
            }
            """
        )

    @Slot()
    def choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose YOLO weights", str(Path.home()), "YOLO weights (*.pt)")
        if path:
            self.model_path = Path(path)
            self._sync_model_label()

    @Slot()
    def use_default_model(self) -> None:
        self.model_path = None
        self._sync_model_label()

    @Slot(int)
    def _update_conf_label(self, value: int) -> None:
        self.conf_value.setText(f"{value / 100:.2f}")
        self._push_runtime_settings()

    def _sync_evidence_labels(self) -> None:
        high = self.evidence_high_slider.value()
        low = self.evidence_low_slider.value()
        if low >= high:
            self.evidence_low_slider.setValue(max(self.evidence_low_slider.minimum(), high - 5))
            return

        self.evidence_decay_value.setText(f"{self.evidence_decay_slider.value() / 100:.2f}")
        self.evidence_high_value.setText(f"{high / 100:.2f}")
        self.evidence_low_value.setText(f"{self.evidence_low_slider.value() / 100:.2f}")
        self.evidence_gain_value.setText(f"{self.evidence_gain_slider.value() / 100:.2f}")
        self._push_runtime_settings()

    def _evidence_values(self) -> dict[str, int | float]:
        spread = self.evidence_spread_spin.value()
        return {
            "evidence_decay": self.evidence_decay_slider.value() / 100.0,
            "evidence_high": self.evidence_high_slider.value() / 100.0,
            "evidence_low": self.evidence_low_slider.value() / 100.0,
            "evidence_gain": self.evidence_gain_slider.value() / 100.0,
            "evidence_spread": spread,
            "evidence_min_area": self.evidence_min_area_spin.value(),
        }

    def _push_runtime_settings(self) -> None:
        if self.worker is None or not hasattr(self, "evidence_decay_slider"):
            return
        evidence = self._evidence_values()
        self.worker.update_runtime_settings(
            confidence=self.conf_slider.value() / 100.0,
            flip_horizontal=self.flip_horizontal_check.isChecked(),
            show_grid=self.grid_overlay_check.isChecked(),
            evidence_decay=float(evidence["evidence_decay"]),
            evidence_high=float(evidence["evidence_high"]),
            evidence_low=float(evidence["evidence_low"]),
            evidence_gain=float(evidence["evidence_gain"]),
            evidence_spread=int(evidence["evidence_spread"]),
            evidence_min_area=int(evidence["evidence_min_area"]),
        )

    @Slot()
    def start_camera(self) -> None:
        if self.worker_thread is not None:
            return

        self._set_controls_enabled(False)
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.status_label.setText("Starting")

        self.worker_thread = QThread(self)
        self.worker = VideoWorker(
            model_id=self.args.model_id,
            model_path=self.model_path,
            camera_index=self.camera_spin.value(),
            confidence=self.conf_slider.value() / 100.0,
            iou=float(self.args.iou),
            image_size=self.imgsz_spin.value(),
            device=self.device_combo.currentText(),
            max_fps=30.0,
            flip_horizontal=self.flip_horizontal_check.isChecked(),
            show_grid=self.grid_overlay_check.isChecked(),
            evidence_decay=float(self._evidence_values()["evidence_decay"]),
            evidence_high=float(self._evidence_values()["evidence_high"]),
            evidence_low=float(self._evidence_values()["evidence_low"]),
            evidence_gain=float(self._evidence_values()["evidence_gain"]),
            evidence_spread=int(self._evidence_values()["evidence_spread"]),
            evidence_min_area=int(self._evidence_values()["evidence_min_area"]),
        )
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.worker.run)
        self.worker.frame_ready.connect(self._update_frame)
        self.worker.status_changed.connect(self.status_label.setText)
        self.worker.error.connect(self._show_error)
        self.worker.finished.connect(self._worker_finished)
        self.worker.finished.connect(self.worker_thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker_thread.finished.connect(self.worker_thread.deleteLater)
        self.worker_thread.start()

    @Slot()
    def stop_camera(self) -> None:
        self.status_label.setText("Stopping")
        self.stop_button.setEnabled(False)
        if self.worker is not None:
            self.worker.stop()

    @Slot(object)
    def _update_frame(self, packet: dict[str, object]) -> None:
        frame = packet["frame"]
        assert isinstance(frame, np.ndarray)
        height, width, channels = frame.shape
        bytes_per_line = channels * width
        image = QImage(frame.data, width, height, bytes_per_line, QImage.Format.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(image).scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.video_label.setPixmap(pixmap)

        detections = packet["detections"]
        confirmed_regions = packet.get("confirmed_regions", [])
        self.detection_count_label.setText(str(len(confirmed_regions)))
        self.fps_label.setText(f"{float(packet['fps']):.1f}")
        self.latency_label.setText(f"{float(packet['inference_ms']):.0f} ms")
        if len(confirmed_regions) > 0:
            self.status_label.setText(f"Alert: {len(confirmed_regions)} active")
        elif len(detections) > 0:
            self.status_label.setText(f"Tentative: {len(detections)} raw")
        else:
            self.status_label.setText(f"Live on {packet['device']}")

    @Slot(str)
    def _show_error(self, message: str) -> None:
        QMessageBox.warning(self, "FireWatch YOLO", message)
        self.status_label.setText("Error")

    @Slot()
    def _worker_finished(self) -> None:
        self.worker = None
        self.worker_thread = None
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self._set_controls_enabled(True)
        if self.status_label.text() not in {"Error"}:
            self.status_label.setText("Ready")

    def _set_controls_enabled(self, enabled: bool) -> None:
        for widget in (
            self.camera_spin,
            self.device_combo,
            self.imgsz_spin,
            self.choose_model_button,
            self.default_model_button,
        ):
            widget.setEnabled(enabled)

    def _sync_model_label(self) -> None:
        if self.model_path is None:
            self.model_label.setText(self.args.model_id)
        else:
            self.model_label.setText(str(self.model_path))

    def closeEvent(self, event: object) -> None:
        if self.worker_thread is not None:
            self.stop_camera()
            self.worker_thread.quit()
            self.worker_thread.wait(2500)
        super().closeEvent(event)
