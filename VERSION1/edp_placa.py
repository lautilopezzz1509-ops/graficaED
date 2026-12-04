import sys
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

A = 1.0
B = 2.0


def impares_primeros(k: int) -> list[int]:
  return [2 * i + 1 for i in range(k)]


def termino_n(n: int, x, y):
  denominador = np.sinh(-2.0 * n * np.pi) * (np.pi**2) * (n**2)
  return (
      (4.0 / denominador)
      * np.cos(n * np.pi * x)
      * np.sinh(n * np.pi * (y - 2.0))
  )


def T_acumulada(x, y, k_impares: int):
  total = (2.0 - y) / 4.0
  for n in impares_primeros(k_impares):
    total = total + termino_n(n, x, y)
  return total


class VentanaEDP(QMainWindow):

  def __init__(self):
    super().__init__()
    self.setWindowTitle("Visualizador EDP — Placa Rectangular")
    self.resize(1050, 680)

    central = QWidget()
    self.setCentralWidget(central)
    layout_principal = QVBoxLayout(central)

    # Barra superior de control
    barra = QHBoxLayout()
    barra.addWidget(QLabel("Cantidad de términos impares:"))

    self.spin_terminos = QSpinBox()
    self.spin_terminos.setRange(1, 50)
    self.spin_terminos.setValue(5)
    barra.addWidget(self.spin_terminos)

    self.btn_actualizar = QPushButton("Actualizar gráficos")
    self.btn_actualizar.clicked.connect(self.redibujar_todo)
    barra.addWidget(self.btn_actualizar)
    barra.addStretch()
    layout_principal.addLayout(barra)

    # Páginas / pestañas
    self.tabs = QTabWidget()
    layout_principal.addWidget(self.tabs)

    # Página 1: Cortes 1D y suma de armónicos
    self.fig_1d = Figure(figsize=(8, 5))
    self.canvas_1d = FigureCanvasQTAgg(self.fig_1d)
    self.tabs.addTab(self.crear_pagina(self.canvas_1d), "1. Cortes 1D")

    # Página 2: Mapa de calor 2D
    self.fig_2d = Figure(figsize=(8, 5))
    self.canvas_2d = FigureCanvasQTAgg(self.fig_2d)
    self.tabs.addTab(self.crear_pagina(self.canvas_2d), "2. Mapa 2D")

    # Página 3: Superficie 3D
    self.fig_3d = Figure(figsize=(8, 5))
    self.canvas_3d = FigureCanvasQTAgg(self.fig_3d)
    self.tabs.addTab(self.crear_pagina(self.canvas_3d), "3. Superficie 3D")

    self.redibujar_todo()

  def crear_pagina(self, canvas: FigureCanvasQTAgg) -> QWidget:
    pagina = QWidget()
    layout = QVBoxLayout(pagina)
    layout.addWidget(canvas)
    return pagina

  def redibujar_todo(self):
    k = self.spin_terminos.value()
    x = np.linspace(0.0, A, 400)

    # --- Pestaña 1: Cortes 1D ---
    self.fig_1d.clear()
    ax1 = self.fig_1d.add_subplot(1, 2, 1)
    for idx in range(1, k + 1):
      ns = impares_primeros(idx)
      ax1.plot(x, T_acumulada(x, 0.0, idx), label=f"n={ns[-1]}")
    ax1.plot(x, x, "k--", linewidth=1.3, label="f(x)=x")
    ax1.set_title("Base T(x, 0) — Suma de armónicos")
    ax1.set_xlabel("x")
    ax1.set_ylabel("T(x, 0)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2 = self.fig_1d.add_subplot(1, 2, 2)
    ax2.plot(
        x,
        T_acumulada(x, B / 2.0, k),
        color="darkorange",
        linewidth=2,
        label=f"y = {B/2:.1f}",
    )
    ax2.set_title(f"Mitad de altura T(x, B/2) [y={B/2:.1f}]")
    ax2.set_xlabel("x")
    ax2.set_ylabel("T(x, B/2)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    self.fig_1d.tight_layout()
    self.canvas_1d.draw()

    # --- Pestaña 2: Mapa de calor 2D ---
    X, Y = np.meshgrid(np.linspace(0.0, A, 150), np.linspace(0.0, B, 150))
    Z = T_acumulada(X, Y, k)

    self.fig_2d.clear()
    ax_hm = self.fig_2d.add_subplot(1, 1, 1)
    pcm = ax_hm.pcolormesh(X, Y, Z, shading="auto", cmap="inferno")
    self.fig_2d.colorbar(pcm, ax=ax_hm, label="Temperatura T(x, y)")
    ax_hm.set_title(f"Mapa de calor 2D ({k} términos impares)")
    ax_hm.set_xlabel("x")
    ax_hm.set_ylabel("y")
    ax_hm.set_aspect("equal")
    self.fig_2d.tight_layout()
    self.canvas_2d.draw()

    # --- Pestaña 3: Superficie 3D ---
    self.fig_3d.clear()
    ax_s = self.fig_3d.add_subplot(1, 1, 1, projection="3d")
    surf = ax_s.plot_surface(
        X, Y, Z, cmap="inferno", edgecolor="none", antialiased=True
    )
    self.fig_3d.colorbar(
        surf, ax=ax_s, shrink=0.65, pad=0.1, label="Temperatura T(x, y)"
    )
    ax_s.set_title(f"Superficie 3D ({k} términos impares)")
    ax_s.set_xlabel("x")
    ax_s.set_ylabel("y")
    ax_s.set_zlabel("T(x, y)")
    self.fig_3d.tight_layout()
    self.canvas_3d.draw()


if __name__ == "__main__":
  app = QApplication(sys.argv)
  ventana = VentanaEDP()
  ventana.show()
  sys.exit(app.exec())