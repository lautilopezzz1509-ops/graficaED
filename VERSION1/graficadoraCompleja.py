"""
Graficadora de funciones reales / complejas
-------------------------------------------
Requisitos:  pip install PySide6 numpy sympy matplotlib

- Variable real     -> dominio 1D  [xmin, xmax]  (se grafica Re f, Im f y |f|)
- Variable compleja -> dominio 2D  [re_min, re_max] x [im_min, im_max]
                       (coloreado de dominio, |f|, Re f, Im f o superficie 3D de |f|)
- Escribis f(z) (o f(x)): usa z o x como variable, i/j = unidad imaginaria,
  pi, e, exp, log/ln, sin, cos, tan, sinh, cosh, sqrt, abs, conjugate, re, im, ^ para potencias.
- Podes agregar puntos escribiendolos (ej: 1+2i) o haciendo clic sobre el grafico 2D.
- "Mostrar singularidades" calcula simbolicamente polos / puntos de ramificacion.
"""
import sys
import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr, standard_transformations, implicit_multiplication, convert_xor,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.colors import hsv_to_rgb
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QFormLayout,
    QGroupBox, QLineEdit, QPushButton, QComboBox, QDoubleSpinBox, QRadioButton,
    QCheckBox, QListWidget, QLabel, QMessageBox, QPlainTextEdit,
)

VAR = sp.Symbol("z")
LOCAL = {"z": VAR, "x": VAR, "i": sp.I, "j": sp.I, "e": sp.E, "pi": sp.pi,
         "ln": sp.log, "conjugate": sp.conjugate, "re": sp.re, "im": sp.im}
TRANS = standard_transformations + (implicit_multiplication, convert_xor)


def parse_function(text):
    expr = parse_expr(text, local_dict=LOCAL, transformations=TRANS)
    f = sp.lambdify(VAR, expr, modules=[{"conjugate": np.conj, "re": np.real,
                                         "im": np.imag}, "numpy"])
    return expr, f


def parse_number(text):
    return complex(parse_expr(text, local_dict=LOCAL, transformations=TRANS).evalf())


def evaluate(f, Z):
    with np.errstate(all="ignore"):
        W = f(Z)
    return np.broadcast_to(np.asarray(W, dtype=complex), Z.shape)


# ----------------------------------------------------------------- singularidades
def _expand_set(s, nmax=30):
    """Convierte el resultado de solveset en una lista de numeros complejos."""
    out = []
    if isinstance(s, sp.FiniteSet):
        out += [complex(v.evalf()) for v in s]
    elif isinstance(s, sp.Union):
        for a in s.args:
            out += _expand_set(a, nmax)
    elif isinstance(s, sp.ImageSet):
        lam = s.lamda
        for n in range(-nmax, nmax + 1):
            try:
                out.append(complex(lam(n).evalf()))
            except Exception:
                pass
    return out


def find_singularities(expr):
    """Puntos donde el denominador se anula, ramas de log/raices, tan/cot/sec/csc."""
    cands = []
    num, den = sp.fraction(sp.together(expr))
    cands.append(den)
    for a in expr.atoms(sp.log):
        cands.append(a.args[0])
    for p in expr.atoms(sp.Pow):
        if p.exp.is_Rational and not p.exp.is_Integer:
            cands.append(p.base)
    for a in expr.atoms(sp.tan, sp.sec):
        cands.append(sp.cos(a.args[0]))
    for a in expr.atoms(sp.cot, sp.csc):
        cands.append(sp.sin(a.args[0]))
    for a in expr.atoms(sp.tanh, sp.sech):
        cands.append(sp.cosh(a.args[0]))
    pts = []
    for c in cands:
        if c.is_number or VAR not in c.free_symbols:
            continue
        try:
            sol = sp.solveset(sp.simplify(c), VAR, sp.S.Complexes)
            pts += _expand_set(sol)
        except Exception:
            pass
    uniq = []
    for p in pts:
        if all(abs(p - q) > 1e-8 for q in uniq):
            uniq.append(p)
    return uniq


# ----------------------------------------------------------------- coloreado
def domain_color(W):
    finite = np.isfinite(W)
    W0 = np.where(finite, W, 0)
    H = (np.angle(W0) / (2 * np.pi)) % 1
    with np.errstate(all="ignore"):
        L = np.log2(np.abs(W0))
    V = np.where(np.isfinite(L), 0.55 + 0.45 * (L - np.floor(L)), 0.0)
    S = np.full_like(H, 0.9)
    rgb = hsv_to_rgb(np.dstack([H, S, V]))
    rgb[~finite] = 1.0
    return rgb


# ----------------------------------------------------------------- ventana
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Graficadora de funciones complejas")
        self.resize(1250, 780)
        self.expr = None
        self.func = None
        self.points = []
        self.sings = []

        root = QWidget()
        self.setCentralWidget(root)
        lay = QHBoxLayout(root)

        # ---------- panel de control
        panel = QVBoxLayout()
        lay.addLayout(panel, 0)

        box = QGroupBox("Funcion")
        form = QFormLayout(box)
        self.edit_f = QLineEdit("(z^2 - 1)/(z^2 + 1)")
        self.edit_f.returnPressed.connect(self.plot)
        form.addRow("f(z) =", self.edit_f)
        self.rb_real = QRadioButton("Variable real")
        self.rb_cplx = QRadioButton("Variable compleja")
        self.rb_cplx.setChecked(True)
        self.rb_real.toggled.connect(self.update_mode)
        form.addRow(self.rb_real)
        form.addRow(self.rb_cplx)
        panel.addWidget(box)

        dom = QGroupBox("Dominio")
        dform = QFormLayout(dom)

        def spin(v):
            s = QDoubleSpinBox()
            s.setRange(-1e6, 1e6)
            s.setDecimals(4)
            s.setValue(v)
            return s
        self.xmin, self.xmax = spin(-3), spin(3)
        self.ymin, self.ymax = spin(-3), spin(3)
        dform.addRow("Re min / x min", self.xmin)
        dform.addRow("Re max / x max", self.xmax)
        dform.addRow("Im min", self.ymin)
        dform.addRow("Im max", self.ymax)
        panel.addWidget(dom)

        opt = QGroupBox("Visualizacion")
        oform = QFormLayout(opt)
        self.combo = QComboBox()
        self.combo.addItems(["Coloreado de dominio", "|f|", "Re f", "Im f",
                             "Superficie 3D de |f|"])
        oform.addRow("Grafico (complejo):", self.combo)
        self.chk_sing = QCheckBox("Mostrar singularidades")
        self.chk_sing.setChecked(True)
        oform.addRow(self.chk_sing)
        panel.addWidget(opt)

        pts = QGroupBox("Puntos")
        pl = QVBoxLayout(pts)
        row = QHBoxLayout()
        self.edit_pt = QLineEdit()
        self.edit_pt.setPlaceholderText("ej: 1+2i   o   pi/2")
        self.edit_pt.returnPressed.connect(self.add_point_from_text)
        btn_add = QPushButton("Agregar")
        btn_add.clicked.connect(self.add_point_from_text)
        row.addWidget(self.edit_pt)
        row.addWidget(btn_add)
        pl.addLayout(row)
        self.list_pts = QListWidget()
        pl.addWidget(self.list_pts)
        row2 = QHBoxLayout()
        b_del = QPushButton("Quitar seleccionado")
        b_del.clicked.connect(self.remove_point)
        b_clr = QPushButton("Borrar todos")
        b_clr.clicked.connect(self.clear_points)
        row2.addWidget(b_del)
        row2.addWidget(b_clr)
        pl.addLayout(row2)
        pl.addWidget(QLabel("Tambien: clic sobre el grafico 2D"))
        panel.addWidget(pts)

        btn = QPushButton("Graficar")
        btn.clicked.connect(self.plot)
        panel.addWidget(btn)

        self.info = QPlainTextEdit()
        self.info.setReadOnly(True)
        self.info.setMaximumHeight(120)
        panel.addWidget(self.info)
        panel.addStretch()

        # ---------- grafico
        right = QVBoxLayout()
        lay.addLayout(right, 1)
        self.fig = Figure(figsize=(7, 6), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        right.addWidget(self.toolbar)
        right.addWidget(self.canvas)
        self.canvas.mpl_connect("button_press_event", self.on_click)

        self.update_mode()
        self.plot()

    # ---------- utilidades
    def is_real(self):
        return self.rb_real.isChecked()

    def update_mode(self):
        real = self.is_real()
        self.ymin.setEnabled(not real)
        self.ymax.setEnabled(not real)
        self.combo.setEnabled(not real)
        if real:
            self.points = [p for p in self.points if abs(p.imag) < 1e-12]
            self.refresh_points()

    def refresh_points(self):
        self.list_pts.clear()
        for p in self.points:
            txt = f"{p.real:g}" if abs(p.imag) < 1e-12 else f"{p.real:g}{p.imag:+g}i"
            val = ""
            if self.func is not None:
                w = evaluate(self.func, np.array([p]))[0]
                val = f"  ->  f = {w.real:.5g}{w.imag:+.5g}i"
            self.list_pts.addItem(txt + val)

    def add_point(self, p):
        if self.is_real():
            p = complex(p.real, 0)
        self.points.append(p)
        self.refresh_points()
        self.plot()

    def add_point_from_text(self):
        try:
            self.add_point(parse_number(self.edit_pt.text()))
            self.edit_pt.clear()
        except Exception as e:
            QMessageBox.warning(self, "Punto invalido", str(e))

    def remove_point(self):
        r = self.list_pts.currentRow()
        if r >= 0:
            self.points.pop(r)
            self.refresh_points()
            self.plot()

    def clear_points(self):
        self.points.clear()
        self.refresh_points()
        self.plot()

    def on_click(self, ev):
        if self.toolbar.mode != "" or ev.inaxes is None:
            return
        if self.combo.currentText().startswith("Superficie") and not self.is_real():
            return
        if ev.xdata is None or ev.ydata is None:
            return
        if self.is_real():
            self.add_point(complex(ev.xdata, 0))
        else:
            self.add_point(complex(ev.xdata, ev.ydata))

    # ---------- graficacion
    def plot(self):
        try:
            self.expr, self.func = parse_function(self.edit_f.text())
        except Exception as e:
            QMessageBox.warning(self, "Funcion invalida", str(e))
            return
        self.sings = find_singularities(self.expr) if self.chk_sing.isChecked() else []
        self.refresh_points()
        self.fig.clear()
        if self.is_real():
            self.plot_real()
        else:
            self.plot_complex()
        self.canvas.draw_idle()
        self.write_info()

    def write_info(self):
        lines = [f"f(z) = {self.expr}"]
        if self.chk_sing.isChecked():
            if self.sings:
                lines.append("Singularidades / puntos de ramificacion:")
                for s in self.sings[:30]:
                    lines.append(f"  {s.real:.5g}{s.imag:+.5g}i")
            else:
                lines.append("No se encontraron singularidades (simbolicamente).")
        self.info.setPlainText("\n".join(lines))

    def plot_real(self):
        a, b = self.xmin.value(), self.xmax.value()
        if a >= b:
            return
        ax = self.fig.add_subplot(111)
        x = np.linspace(a, b, 6000)
        y = evaluate(self.func, x.astype(complex))
        ax.plot(x, y.real, label="Re f")
        if np.any(np.abs(y.imag) > 1e-12):
            ax.plot(x, y.imag, label="Im f")
            ax.plot(x, np.abs(y), "--", lw=0.8, label="|f|")
        allv = np.concatenate([y.real, y.imag])
        allv = allv[np.isfinite(allv)]
        if allv.size:
            lo, hi = np.percentile(allv, [2, 98])
            pad = 0.2 * (hi - lo if hi > lo else 1)
            ax.set_ylim(lo - pad, hi + pad)
        for s in self.sings:
            if abs(s.imag) < 1e-9 and a <= s.real <= b:
                ax.axvline(s.real, color="red", ls=":", lw=1)
        for p in self.points:
            w = evaluate(self.func, np.array([p]))[0]
            ax.plot(p.real, w.real, "ko")
            ax.annotate(f"({p.real:g}, {w.real:.3g})", (p.real, w.real),
                        textcoords="offset points", xytext=(5, 5), fontsize=8)
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_xlabel("x")
        ax.grid(alpha=0.3)
        ax.legend()
        ax.set_title("f(x), variable real")

    def plot_complex(self):
        x0, x1 = self.xmin.value(), self.xmax.value()
        y0, y1 = self.ymin.value(), self.ymax.value()
        if x0 >= x1 or y0 >= y1:
            return
        kind = self.combo.currentText()
        three_d = kind.startswith("Superficie")
        n = 220 if three_d else 700
        X, Y = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
        W = evaluate(self.func, X + 1j * Y)

        if three_d:
            ax = self.fig.add_subplot(111, projection="3d")
            M = np.abs(W)
            fin = M[np.isfinite(M)]
            cap = np.percentile(fin, 97) if fin.size else 1
            Z = np.clip(np.where(np.isfinite(M), M, cap), 0, cap)
            ax.plot_surface(X, Y, Z, facecolors=domain_color(W), rstride=1,
                            cstride=1, linewidth=0, antialiased=False, shade=False)
            for p in self.points:
                w = abs(evaluate(self.func, np.array([p]))[0])
                ax.scatter([p.real], [p.imag], [min(w, cap)], color="k", s=30)
            ax.set_xlabel("Re z"); ax.set_ylabel("Im z"); ax.set_zlabel("|f|")
            ax.set_title("|f(z)| (color = argumento)")
            return

        ax = self.fig.add_subplot(111)
        ext = [x0, x1, y0, y1]
        if kind == "Coloreado de dominio":
            ax.imshow(domain_color(W), extent=ext, origin="lower", aspect="equal")
        else:
            data = {"|f|": np.abs(W), "Re f": W.real, "Im f": W.imag}[kind]
            fin = data[np.isfinite(data)]
            vmin, vmax = (np.percentile(fin, [2, 98]) if fin.size else (0, 1))
            im = ax.imshow(data, extent=ext, origin="lower", aspect="equal",
                           cmap="viridis" if kind == "|f|" else "RdBu_r",
                           vmin=vmin, vmax=vmax)
            self.fig.colorbar(im, ax=ax)
        for s in self.sings:
            if x0 <= s.real <= x1 and y0 <= s.imag <= y1:
                ax.plot(s.real, s.imag, "x", color="red", ms=9, mew=2)
        for p in self.points:
            w = evaluate(self.func, np.array([p]))[0]
            ax.plot(p.real, p.imag, "o", mfc="white", mec="black", ms=7)
            ax.annotate(f"f={w.real:.3g}{w.imag:+.3g}i", (p.real, p.imag),
                        textcoords="offset points", xytext=(6, 6), fontsize=8,
                        color="black",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7))
        ax.set_xlabel("Re z")
        ax.set_ylabel("Im z")
        ax.set_title(kind)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())