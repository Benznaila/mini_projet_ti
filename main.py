#yuv ou hsv
import numpy as np
import sys
import cv2
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QPushButton, QLabel, QFileDialog,
    QVBoxLayout, QHBoxLayout, QFrame, QMessageBox, QComboBox
)
from PyQt5.QtGui import QPixmap, QImage, QFont
from PyQt5.QtCore import Qt
import Point_to_point
import filtrage_spatial
import Morphologie
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


class CustomIPT(QMainWindow):
    def __init__(self):
        super().__init__()

        self.pt1 = None
        self.pt2 = None

        self.setWindowTitle("Custom IPT Studio")
        self.setGeometry(100, 100, 1400, 800)

        self.image = None
        self.original = None
        self.figure_orig = Figure()
        self.canvas_orig = FigureCanvas(self.figure_orig)
        self.figure_result = Figure()
        self.canvas_result = FigureCanvas(self.figure_result)
       

        self.setStyleSheet("""
            QMainWindow {
                background-color: #1e1e2f;
            }

            QLabel {
                color: white;
                font-size: 14px;
            }

            QPushButton {
                background-color: #4a90e2;
                color: white;
                border: none;
                padding: 12px;
                border-radius: 8px;
                font-size: 14px;
            }

            QPushButton:hover {
                background-color: #357ABD;
            }

            QFrame {
                background-color: #2c2c3c;
                border-radius: 10px;
            }

            QComboBox {
                background-color: #4a90e2;
                color: white;
                border: none;
                padding: 8px 12px;
                border-radius: 8px;
                font-size: 13px;
            }

            QComboBox:hover {
                background-color: #357ABD;
            }

            QComboBox::drop-down {
                border: none;
                width: 20px;
            }

            QComboBox::down-arrow {
                image: none;
                border-left: 5px solid transparent;
                border-right: 5px solid transparent;
                border-top: 6px solid white;
                width: 0;
                height: 0;
                margin-right: 6px;
            }

            QComboBox QAbstractItemView {
                background-color: #2c3e6a;
                color: white;
                selection-background-color: #357ABD;
                border: 1px solid #4a90e2;
                border-radius: 4px;
                outline: none;
            }
        """)

        self.init_ui()

    
    def init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)

        main_layout = QHBoxLayout()

        
        sidebar = QFrame()
        sidebar.setFixedWidth(250)
        side_layout = QVBoxLayout()

        title = QLabel("Custom IPT")
        title.setFont(QFont("Arial", 18, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)

        self.btn_open = QPushButton("📂 Ouvrir")
        self.btn_save = QPushButton("💾 Sauvegarder")
        self.btn_reset = QPushButton("🔄 Reset")
        self.btn_histogram = QPushButton("📊 Histogramme")
        self.combo_point = QComboBox()
        self.combo_point.addItem("choisir transformation")
        self.combo_point.addItem("gris")
        self.combo_point.addItem("négatif")
        self.combo_point.addItem("luminosité")
        self.combo_point.addItem("contraste")
        self.combo_point.addItem("egalisation histogramme")
        self.combo_point.addItem("otsu")
        self.combo_patial = QComboBox()
        self.combo_patial.addItem("choix de filtre")
        self.combo_patial.addItem("moyenneur")
        self.combo_patial.addItem("median")
        self.combo_patial.addItem("gaussien")
        self.combo_patial.addItem("sobel")
        self.combo_patial.addItem("prewitt")
        self.combo_patial.addItem("laplacien")
        self.combo_patial.addItem("Sharpen")
        self.combo_point.addItem("squellette")
        self.combo_morpho = QComboBox()
        self.combo_morpho.addItem("morphologie")
        self.combo_morpho.addItem("érosion")
        self.combo_morpho.addItem("dilatation")
        self.combo_morpho.addItem("ouverture")
        self.combo_morpho.addItem("fermeture")


        
        

        self.btn_open.clicked.connect(self.open_image)
        self.btn_save.clicked.connect(self.save_image)
        self.btn_reset.clicked.connect(self.reset_image)
        self.btn_histogram.clicked.connect(self.show_histograms)
        self.combo_point.currentTextChanged.connect(self.apply_point_filter)
        self.combo_patial.currentTextChanged.connect(self.apply_spatial_filter)
        self.combo_morpho.currentTextChanged.connect(self.apply_morpho_filter)
        

        side_layout.addWidget(title)
        side_layout.addSpacing(20)
        side_layout.addWidget(self.btn_open)
        side_layout.addWidget(self.btn_save)
        side_layout.addWidget(self.btn_reset)
        side_layout.addWidget(self.btn_histogram)
        side_layout.addWidget(self.combo_point)
        side_layout.addWidget(self.combo_patial)
        side_layout.addWidget(self.combo_morpho)
        side_layout.addStretch()

        sidebar.setLayout(side_layout)

        
        content = QVBoxLayout()

        header = QLabel("Mini Photoshop - Traitement d'image")
        header.setFont(QFont("Arial", 20, QFont.Bold))
        header.setAlignment(Qt.AlignCenter)

        images_layout = QHBoxLayout()

        self.label_original = QLabel("Image Originale")
        self.label_result = QLabel("Image Traitée")

        for label in [self.label_original, self.label_result]:
            label.setFixedSize(500, 550)
            label.setAlignment(Qt.AlignCenter)
            label.setStyleSheet("""
                background-color: #ffffff;
                color:black;
                border-radius:10px;
                border:2px solid #4a90e2;
            """)

        self.label_original.mousePressEvent = self.get_points

        images_layout.addWidget(self.label_original)
        images_layout.addWidget(self.label_result)

        content.addWidget(header)
        content.addSpacing(20)
        content.addLayout(images_layout)
        hist_layout = QHBoxLayout()

        hist_layout.addWidget(self.canvas_orig)
        hist_layout.addWidget(self.canvas_result)

        content.addLayout(hist_layout)

        main_layout.addWidget(sidebar)
        main_layout.addLayout(content)

        main_widget.setLayout(main_layout)

    
    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "", "Images (*.png *.jpg *.jpeg)"
        )

        if path:
            self.image = cv2.imread(path)

            if self.image is None:
                QMessageBox.critical(self, "Erreur", "Impossible de charger l'image")
                return

            self.original = self.image.copy()

            self.display_image(self.original, self.label_original)
            self.display_image(self.image, self.label_result)

    
    def display_image(self, img, label):
        if len(img.shape) == 2:
            img = np.ascontiguousarray(img)
            qimg = QImage(
                img.tobytes(),
                img.shape[1],
                img.shape[0],
                img.strides[0],
                QImage.Format_Grayscale8
            )
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = np.ascontiguousarray(img)
            h, w, ch = img.shape
            bytes_per_line = ch * w
            qimg = QImage(
                img.tobytes(),
                w,
                h,
                bytes_per_line,
                QImage.Format_RGB888
            )

        pixmap = QPixmap.fromImage(qimg)
        pixmap = pixmap.scaled(
            label.width(),
            label.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )

        label.setPixmap(pixmap)

    
    def save_image(self):
        if self.image is not None:
            path, _ = QFileDialog.getSaveFileName(
                self, "Save Image", "", "PNG (*.png);;JPG (*.jpg)"
            )

            if path:
                cv2.imwrite(path, self.image)

    
    def reset_image(self):
        if self.original is not None:
            self.image = self.original.copy()
            self.display_image(self.image, self.label_result)

   
    def show_histograms(self):

        if self.image is None or self.original is None:
            return

        img_o = Point_to_point.to_gray(self.original) 
        img_r = Point_to_point.to_gray(self.image)

        hist_o = Point_to_point.histogram(img_o)
        hist_r = Point_to_point.histogram(img_r)

        self.figure_orig.clear()
        ax1 = self.figure_orig.add_subplot(111)
        ax1.plot(hist_o)
        ax1.set_title("Original")
        ax1.set_xlim([0, 255])
        self.canvas_orig.draw()

        self.figure_result.clear()
        ax2 = self.figure_result.add_subplot(111)
        ax2.plot(hist_r, color="red")
        ax2.set_title("Modifié")
        ax2.set_xlim([0, 255])
        self.canvas_result.draw()

    def update_histogram(self):
        if self.image is None or self.original is None:
            return
        img_o = self.original
        img_r = self.image

        if len(img_o.shape) == 3:
            img_o = Point_to_point.to_gray(img_o)
        
        if len(img_r.shape) == 3:
            img_r = Point_to_point.to_gray(img_r)

        hist_o = Point_to_point.histogram(img_o)
        hist_r = Point_to_point.histogram(img_r)

        self.figure_orig.clear()
        ax1 = self.figure_orig.add_subplot(111)
        ax1.plot(hist_o)
        ax1.set_title("Original")
        ax1.set_xlim([0, 255])
        self.canvas_orig.draw()

        self.figure_result.clear()
        ax2 = self.figure_result.add_subplot(111)
        ax2.plot(hist_r, color="red")
        ax2.set_title("Modifié")
        ax2.set_xlim([0, 255])
        self.canvas_result.draw()
    
    def apply_point_filter(self, text):
        if self.image is None:
            return

        if text == "gris":
            self.image = Point_to_point.to_gray(self.image)
        elif text == "négatif":
            self.image = Point_to_point.negative(self.image)
        elif text == "luminosité":
            self.image = Point_to_point.brightness(self.image)
        elif text == "contraste":
            self.image = Point_to_point.contrast(self.image)
        elif text == "egalisation histogramme":
            self.image = Point_to_point.equalize_histogram(self.image)
        elif text == "otsu":
            self.image = Point_to_point.otsu(self.image)
        elif text == "squellette":
            self.image = Point_to_point.skeleton(self.image)

        self.display_image(self.image, self.label_result)
        self.update_histogram()

    def apply_spatial_filter(self, text):
        if self.image is None:
            return

        if text == "moyenneur":
            self.image = filtrage_spatial.mean_filter(self.image)
        elif text == "median":
            self.image = filtrage_spatial.median_filter(self.image)
        elif text == "gaussien":
            self.image = filtrage_spatial.gaussian_filter(self.image)
        elif text == "sobel":
            self.image = filtrage_spatial.sobel(self.image)
        elif text == "prewitt":
            self.image = filtrage_spatial.prewitt(self.image)
        elif text == "laplacien":
            self.image = filtrage_spatial.laplacian(self.image)
        elif text == "Sharpen":
            self.image = filtrage_spatial.unsharp_masking(self.image)

        self.display_image(self.image, self.label_result)
        self.update_histogram()

    def apply_morpho_filter(self, text):
        if self.image is None:
            return

        if text == "érosion":
            self.image = Morphologie.erosion(self.image)
        elif text == "dilatation":
            self.image = Morphologie.dilation(self.image)
        elif text == "ouverture":
            self.image = Morphologie.opening(self.image)
        elif text == "fermeture":
            self.image = Morphologie.closing(self.image)
        else:
            return

        self.display_image(self.image, self.label_result)
        self.update_histogram()

    def get_points(self, event):
        if self.image is None:
            return

        x = event.pos().x()
        y = event.pos().y()

        if self.pt1 is None:
            self.pt1 = (x, y)
        else:
            self.pt2 = (x, y)
            self.plot_profile()
            self.pt1 = None
            self.pt2 = None

    def plot_profile(self):
        x1, y1 = self.pt1
        x2, y2 = self.pt2

        img = Point_to_point.to_gray(self.image)
        length = int(np.hypot(x2 - x1, y2 - y1))
        x = np.linspace(x1, x2, length).astype(np.int32)
        y = np.linspace(y1, y2, length).astype(np.int32)

        values = img[y, x]

        self.figure_result.clear()
        ax = self.figure_result.add_subplot(111)
        ax.plot(values, color="green")
        ax.set_title("Profil de l'intensité")
        self.canvas_result.draw()


app = QApplication(sys.argv)
window = CustomIPT()
window.show()
sys.exit(app.exec_())