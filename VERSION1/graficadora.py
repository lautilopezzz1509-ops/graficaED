import os


os.environ.setdefault("QT_API", "pyside6")

import json
import math
import sys
from pathlib import Path

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D  

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


#configuracion guardada

CONFIG_FILE = Path(__file__).resolve().parent / "serie_guardada.json"

# aca esta la solución de la ecuación de onda con extremos fijos
DEFAULTS = {
    "expr": "2*L*(-1)**(n+1)/(n*pi) * sin(n*pi*x/L) * cos(n*pi*a*t/L)",
    "L": 2.0,
    "a": 2.0,
    "n_min": 1,
    "n_max": 10,
    "x_min": 0.0,
    "x_max": 2.0,
    "t_min": 0.0,
    "t_max": 4.0,
    "auto_ranges": True,
}


X_SYM = sp.Symbol("x", real=True)
T_SYM = sp.Symbol("t", real=True)
Y_SYM = sp.Symbol("y", real=True)
N_SYM = sp.Symbol("n", integer=True)
L_SYM = sp.Symbol("L", real=True)
A_SYM = sp.Symbol("a", real=True)

LOCALS = {
    "x": X_SYM, "t": T_SYM, "y": Y_SYM, "n": N_SYM, "L": L_SYM, "a": A_SYM,
    "pi": sp.pi, "e": sp.E, "E": sp.E, "I": sp.I,
}
ALLOWED = {X_SYM, T_SYM, N_SYM, L_SYM, A_SYM}
TRANSFORMS = standard_transformations + (convert_xor, implicit_multiplication_application)

_FACT = sp.Function("fact_")
_vec_lgamma = np.vectorize(math.lgamma, otypes=[float])


def _factorial(k):
    return np.exp(_vec_lgamma(np.asarray(k, dtype=float) + 1.0))


def compile_term(expr_str):
    """Texto -> (función numérica f(x, t, n, L, a), nombre de la 2.ª variable)."""
    if not expr_str.strip():
        raise ValueError("La expresión está vacía.")
    try:
        expr = parse_expr(expr_str, local_dict=LOCALS, transformations=TRANSFORMS)
    except Exception as exc:
        raise ValueError(f"No pude interpretar la expresión ({exc}).") from exc
    if not isinstance(expr, sp.Expr):
        raise ValueError("Escribe una única expresión matemática (sin '=' ni comas).")

    var2 = "y" if Y_SYM in expr.free_symbols else "t"
    expr = expr.subs(Y_SYM, T_SYM)

    unknown = expr.free_symbols - ALLOWED
    if unknown:
        names = ", ".join(sorted(str(s) for s in unknown))
        raise ValueError(f"Símbolos no reconocidos: {names}. Usa solo x, t (o y), n, L, a.")

    expr = expr.replace(sp.factorial, lambda arg: _FACT(arg))
    func = sp.lambdify(
        (X_SYM, T_SYM, N_SYM, L_SYM, A_SYM),
        expr,
        modules=[{"fact_": _factorial}, "numpy"],
    )
    return func, var2


def eval_series(func, X, T, L, a, n_min, n_max):
    """Suma el término general para n = n_min ... n_max (ambos incluidos)."""
    total = np.zeros(np.broadcast(X, T).shape)
    with np.errstate(all="ignore"):
        for n in range(n_min, n_max + 1):
            term = np.asarray(func(X, T, np.float64(n), L, a))
            if np.iscomplexobj(term):
                term = term.real  # series complejas
            total += term
    return total

# Ventana principal
class SeriesApp(QMainWindow):
    NX = 200            # puntos en x para la superficie
    NT = 120            # puntos en t para la superficie
    SLIDER_STEPS = 1000

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Serie de dos variables  u(x,t) = Σ Uₙ(x,t)")
        self.resize(1250, 900)

        self.func = None
        self.params = {} # parámetros usados en la ultima gráfica
        self.var2 = "t"
        self.line3d = None # linea roja para ver en un tiempo determinado
        self.line2d = None # perfil de la cuerda u en el gráfico 2D
        self.u_lim = (-1.0, 1.0) # limites fijos del eje Y del grafico 2D
        self._loading = False # evita ajustes automáticos mientras se carga la config

        self.setup_ui()
        self.setup_plot()
        self.apply_config(self.load_config())
        self.update_plot()

    # interfaz y boxes
    def make_dspin(self, step=0.1):
        box = QDoubleSpinBox()
        box.setRange(-1e6, 1e6)
        box.setDecimals(6)
        box.setSingleStep(step)
        box.setKeyboardTracking(False)
        return box

    def make_ispin(self, lo, hi):
        box = QSpinBox()
        box.setRange(lo, hi)
        box.setKeyboardTracking(False)
        return box

    def setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main = QHBoxLayout(central)

        panel = QGroupBox("Serie  u(x,t) = Σ Uₙ(x,t)")
        panel.setFixedWidth(410)
        form = QFormLayout()
        panel.setLayout(form)

        # termino general
        form.addRow(QLabel("Término general  U<sub>n</sub>(x, t):"))
        self.in_expr = QLineEdit()
        self.in_expr.setClearButtonEnabled(True)
        self.in_expr.setPlaceholderText("Ej: sin(n*pi*x/L)*exp(-n**2*t)/n")
        self.in_expr.returnPressed.connect(self.update_plot)
        form.addRow(self.in_expr)

        hint = QLabel(
            "Variables: <b>x</b>, <b>t</b> (o <b>y</b>), <b>n</b> &nbsp;|&nbsp; "
            "Parámetros: <b>L</b>, <b>a</b><br>"
            "Constantes: pi, E, I &nbsp;|&nbsp; Funciones: sin, cos, exp, sqrt, "
            "log, sinh, cosh, factorial…<br>Potencias con ** o ^"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray;")
        form.addRow(hint)

        # parametros numéricos
        self.spins = {
            "L": self.make_dspin(),
            "a": self.make_dspin(),
            "n_min": self.make_ispin(-1000, 1000),
            "n_max": self.make_ispin(-1000, 1000),
            "x_min": self.make_dspin(),
            "x_max": self.make_dspin(),
            "t_min": self.make_dspin(),
            "t_max": self.make_dspin(),
        }
        form.addRow("Longitud L:", self.spins["L"])
        form.addRow("Constante a:", self.spins["a"])

        # ajuste automatico de los rangos segun L y a
        self.chk_auto = QCheckBox("Ajustar rangos de x y t a L y a")
        self.chk_auto.setToolTip(
            "x: de x desde hasta L   |   t: de t desde hasta 4L/a (dos períodos)"
        )
        self.chk_auto.toggled.connect(self.sync_ranges)
        self.spins["L"].valueChanged.connect(self.sync_ranges)
        self.spins["a"].valueChanged.connect(self.sync_ranges)
        form.addRow(self.chk_auto)

        form.addRow("n desde:", self.spins["n_min"])
        form.addRow("n hasta (N):", self.spins["n_max"])
        form.addRow("x desde:", self.spins["x_min"])
        form.addRow("x hasta:", self.spins["x_max"])
        form.addRow("t desde:", self.spins["t_min"])
        form.addRow("t hasta:", self.spins["t_max"])

        # Botones
        buttons = QHBoxLayout()
        self.btn_plot = QPushButton("Graficar / Actualizar")
        self.btn_plot.clicked.connect(self.update_plot)
        self.btn_save = QPushButton("Guardar función")
        self.btn_save.clicked.connect(self.save_config)
        buttons.addWidget(self.btn_plot)
        buttons.addWidget(self.btn_save)
        form.addRow(buttons)

        # slider de la segunda variable
        self.slider_t = QSlider(Qt.Orientation.Horizontal)
        self.slider_t.setRange(0, self.SLIDER_STEPS)
        self.slider_t.setValue(0)
        self.slider_t.valueChanged.connect(self.update_time_line)
        self.label_t = QLabel("t = 0.000")
        form.addRow(self.label_t, self.slider_t)

        #mensajes
        self.status = QLabel("")
        self.status.setWordWrap(True)
        form.addRow(self.status)

        #grafico
        plot_panel = QWidget()
        plot_layout = QVBoxLayout(plot_panel)
        self.fig = Figure(figsize=(8, 8))
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, self)
        plot_layout.addWidget(self.toolbar)
        plot_layout.addWidget(self.canvas)

        main.addWidget(panel, 0, Qt.AlignmentFlag.AlignTop)
        main.addWidget(plot_panel, 1)

    def setup_plot(self):
        # dos graficos apilados 3D arriba 2D abajo
        gs = self.fig.add_gridspec(2, 1, height_ratios=[3, 2], hspace=0.3)
        self.ax = self.fig.add_subplot(gs[0], projection="3d")
        self.ax2 = self.fig.add_subplot(gs[1])
        self.fig.subplots_adjust(left=0.08, right=0.97, bottom=0.08, top=0.95)

    def set_status(self, msg, error=False):
        self.status.setStyleSheet("color: #c62828;" if error else "color: #2e7d32;")
        self.status.setText(msg)

    def sync_ranges(self, *_):
        """Si el ajuste automático está activo: x llega hasta L y t hasta 4L/a."""
        if self._loading or not self.chk_auto.isChecked():
            return
        L = self.spins["L"].value()
        a = abs(self.spins["a"].value())
        if L > self.spins["x_min"].value():
            self.spins["x_max"].setValue(L)
        if L > 0 and a > 0:
            t_end = 4.0 * L / a
            if t_end > self.spins["t_min"].value():
                self.spins["t_max"].setValue(t_end)

    #guardado de config
    def load_config(self):
        cfg = dict(DEFAULTS)
        try:
            if CONFIG_FILE.exists():
                data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    for key, default in DEFAULTS.items():
                        if key in data:
                            try:
                                cfg[key] = type(default)(data[key])
                            except (TypeError, ValueError):
                                pass
        except (OSError, ValueError):
            pass
        return cfg

    def apply_config(self, cfg):
        self._loading = True
        try:
            self.in_expr.setText(cfg["expr"])
            for key, box in self.spins.items():
                box.setValue(cfg[key])
            self.chk_auto.setChecked(cfg["auto_ranges"])
        finally:
            self._loading = False

    def save_config(self):
        try:
            compile_term(self.in_expr.text())
        except ValueError as exc:
            self.set_status(f"Corrige la expresión antes de guardar: {exc}", error=True)
            return
        cfg = {"expr": self.in_expr.text().strip()}
        cfg.update({key: box.value() for key, box in self.spins.items()})
        cfg["auto_ranges"] = self.chk_auto.isChecked()
        try:
            CONFIG_FILE.write_text(
                json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        except OSError as exc:
            self.set_status(f"No se pudo guardar: {exc}", error=True)
            return
        self.set_status(f"Función guardada en {CONFIG_FILE.name}")

   
    def read_params(self):
        p = {key: box.value() for key, box in self.spins.items()}
        if p["n_min"] > p["n_max"]:
            raise ValueError("'n desde' no puede ser mayor que 'n hasta'.")
        if p["x_min"] >= p["x_max"]:
            raise ValueError("'x desde' debe ser menor que 'x hasta'.")
        if p["t_min"] >= p["t_max"]:
            raise ValueError("'t desde' debe ser menor que 't hasta'.")
        return p

   
    def update_plot(self, *_):
        """Recalcula y dibuja toda la superficie (botón, Enter al escribir)."""
        try:
            params = self.read_params()
            func, var2 = compile_term(self.in_expr.text())
            xs = np.linspace(params["x_min"], params["x_max"], self.NX)
            ts = np.linspace(params["t_min"], params["t_max"], self.NT)
            X, T = np.meshgrid(xs, ts)
            U = eval_series(func, X, T, params["L"], params["a"],
                            params["n_min"], params["n_max"])
            if not np.all(np.isfinite(U)):
                raise ValueError(
                    "La serie produce valores infinitos o NaN (¿división por cero? "
                    "Por ejemplo 1/n con n = 0: prueba con 'n desde' = 1)."
                )
        except Exception as exc:
            self.set_status(f"Error: {exc}", error=True)
            return

        self.func, self.params, self.var2 = func, params, var2

        # grafico 3D
        elev, azim = self.ax.elev, self.ax.azim      # conserva la rotacion
        self.ax.clear()
        self.ax.view_init(elev=elev, azim=azim)
        self.ax.set_xlabel("x")
        self.ax.set_ylabel(var2)
        self.ax.set_zlabel(f"u(x,{var2})")
        n_terms = params["n_max"] - params["n_min"] + 1
        self.ax.set_title(
            f"n = {params['n_min']} … {params['n_max']}  ({n_terms} términos)"
        )
        self.ax.plot_surface(X, T, U, cmap="viridis", edgecolor="none", alpha=0.85,
                             rcount=self.NT, ccount=self.NX)

        # grafico 2D
        u_min, u_max = float(U.min()), float(U.max())
        span = u_max - u_min
        pad = 1.0 if span < 1e-12 else 0.08 * span
        self.u_lim = (u_min - pad, u_max + pad)

        self.ax2.clear()
        self.ax2.set_xlim(params["x_min"], params["x_max"])
        self.ax2.set_ylim(*self.u_lim)
        self.ax2.set_xlabel("x")
        self.ax2.set_ylabel(f"u(x,{var2})")
        self.ax2.grid(True, alpha=0.3)
        self.ax2.axhline(0, color="gray", linewidth=0.8)

        self.line3d = None
        self.line2d = None
        self.update_time_line()        # crea las lineas rojas y actualiza el canvas
        self.set_status(f"Graficado correctamente ({n_terms} términos).")

    def update_time_line(self, *_):
        """Mueve solo las líneas rojas (rápido: no recalcula la superficie)."""
        if self.func is None:
            return
        p = self.params
        t0 = p["t_min"] + (p["t_max"] - p["t_min"]) * self.slider_t.value() / self.SLIDER_STEPS
        self.label_t.setText(f"{self.var2} = {t0:.3f}")

        xs = np.linspace(p["x_min"], p["x_max"], self.NX)
        try:
            us = eval_series(self.func, xs, t0, p["L"], p["a"], p["n_min"], p["n_max"])
        except Exception as exc:
            self.set_status(f"Error: {exc}", error=True)
            return
        ys = np.full_like(xs, t0)

        # linea roja en el grafico 3D
        if self.line3d is None:
            (self.line3d,) = self.ax.plot(xs, ys, us, color="red", linewidth=3)
        else:
            self.line3d.set_data_3d(xs, ys, us)

        # perfil de la cuerda en el instante elegido (grafico 2D)
        if self.line2d is None:
            (self.line2d,) = self.ax2.plot(xs, us, color="red", linewidth=2)
        else:
            self.line2d.set_data(xs, us)
        self.ax2.set_title(f"Posición de la cuerda en {self.var2} = {t0:.3f}")

        self.canvas.draw_idle()

#ejecutar la interfaz
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SeriesApp()
    window.show()
    sys.exit(app.exec())