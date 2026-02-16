import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# Использование темной темы для графиков
plt.style.use('dark_background')


# ==========================================
# 1. МАТЕМАТИЧЕСКОЕ ЯДРО (СТРОГО ПО МЕТОДИЧКЕ)
# ==========================================

def normalize(v):
    norm = np.linalg.norm(v)
    if norm == 0: return v
    return v / norm


def calculate_physics(data):
    try:
        # Распаковка данных
        P0 = np.array(data['P0'], dtype=float)
        P1 = np.array(data['P1'], dtype=float)
        P2 = np.array(data['P2'], dtype=float)
        local_points = data['points']
        V_pos = np.array(data['V'], dtype=float)

        K_rgb = np.array(data['mat_K'], dtype=float)
        kd = data['mat_kd']
        ks = data['mat_ks']
        ke = data['mat_ke']

        lights = []
        for l in data['lights']:
            lights.append({
                'pos': np.array(l['pos'], dtype=float),  # P_L
                'axis': normalize(np.array(l['dir'], dtype=float)),  # Вектор O (ось)
                'i0': np.array(l['i0'], dtype=float)  # I_0
            })

        # --- Формула 4: Вектор нормали ---
        # N = ((P2-P0) x (P1-P0)) / ||...||
        edge1 = P1 - P0
        edge2 = P2 - P0
        normal = normalize(np.cross(edge2, edge1))

        # Подготовка векторов ребер для Формулы 3
        vec_edge1_norm = normalize(edge1)
        vec_edge2_norm = normalize(edge2)

        results = []

        # Проход по каждой точке из задания
        for (x, y) in local_points:

            # --- Формула 3: Перевод локальных координат в глобальные ---
            # P_T = P0 + vec_edge1 * x + vec_edge2 * y
            P_T = P0 + (vec_edge1_norm * x) + (vec_edge2_norm * y)

            # Вектор v (направление наблюдения, нужен для Формулы 6)
            vec_v = normalize(V_pos - P_T)

            total_L = np.zeros(3)
            E_values = []

            for light in lights:
                # --- Формула 5: Вектор s (распространение света) ---
                # s = P_T - P_L (от источника к точке)
                vec_s = P_T - light['pos']

                # R^2 = ||s||^2
                dist_sq = np.dot(vec_s, vec_s)
                dist = np.sqrt(dist_sq)
                if dist == 0: dist = 0.0001

                # Нормированный вектор распространения (dir)
                dir_propagation = vec_s / dist

                # --- Формула 1: "Цветная" сила излучения I(RGB) ---
                # cos theta = (s . O) / ||s||. (Угол между лучом и осью лампы)
                cos_theta = np.dot(dir_propagation, light['axis'])

                # Если cos_theta <= 0, значит мы вне конуса света или сзади лампы
                if cos_theta <= 0:
                    I_rgb = np.zeros(3)
                else:
                    I_rgb = light['i0'] * cos_theta

                # --- Формула 2: "Цветная" освещенность E ---
                # Формула 6 определяет s_i как направление НА источник.
                # s_i = -dir_propagation (обратный вектору s)
                vec_s_i = -dir_propagation

                # cos alpha = (s_i . N). Угол падения света.
                cos_alpha = np.dot(vec_s_i, normal)

                if cos_alpha <= 0:
                    # Свет падает с обратной стороны или параллельно
                    E_i = np.zeros(3)
                else:
                    # E = (I * cos_alpha) / R^2
                    E_i = (I_rgb * cos_alpha) / dist_sq

                E_values.append(E_i)

                # --- Формулы 6, 7, 8: Яркость L и BRDF ---
                if np.all(E_i == 0):
                    L_contrib = np.zeros(3)
                else:
                    # Формула 8: Средний вектор h
                    vec_h = normalize(vec_v + vec_s_i)

                    # (h . N)
                    h_dot_n = np.dot(vec_h, normal)
                    h_dot_n = max(0.0, h_dot_n)

                    # Формула 7: BRDF f(...)
                    brdf = K_rgb * (kd + ks * (h_dot_n ** ke))

                    # Формула 6: L = (1/pi) * Sum(E * f)
                    L_contrib = (1 / np.pi) * E_i * brdf

                total_L += L_contrib

            results.append({
                'loc': (x, y),  # Локальные координаты для таблицы
                'global': P_T,  # Глобальные для отрисовки
                'E_list': E_values,  # E1, E2
                'L': total_L  # L
            })

        return results, normal, P0, P1, P2

    except Exception as e:
        raise ValueError(f"Ошибка в математике: {e}")


# ==========================================
# 2. GUI (ТАБЛИЦЫ-МАТРИЦЫ + STATIC VIEW)
# ==========================================

COLOR_BG = "#000000"
COLOR_PANEL = "#222222"
COLOR_ACCENT = "#00FF00"


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ЛР 1: Точный расчет по формулам")
        self.geometry("1400x900")
        self.configure(bg=COLOR_BG)

        style = ttk.Style()
        style.theme_use('clam')
        style.configure("TFrame", background=COLOR_BG)
        style.configure("TLabel", background=COLOR_PANEL, foreground="white")
        # Стиль таблиц (зеленый текст на черном фоне)
        style.configure("Treeview", background="#111", foreground="#00FF00", fieldbackground="#111",
                        font=("Consolas", 9))
        style.configure("Treeview.Heading", background="#444", foreground="white", font=("Arial", 10, "bold"))
        style.map("Treeview", background=[('selected', '#333')])

        main_container = tk.Frame(self, bg=COLOR_BG)
        main_container.pack(fill=tk.BOTH, expand=True)

        # Левая панель
        canvas = tk.Canvas(main_container, width=330, bg=COLOR_PANEL, highlightthickness=0)
        self.input_frame = tk.Frame(canvas, bg=COLOR_PANEL, padx=10, pady=10)
        canvas.create_window((0, 0), window=self.input_frame, anchor="nw")
        canvas.pack(side=tk.LEFT, fill=tk.Y)
        self.input_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

        # Правая панель
        right_panel = tk.Frame(main_container, bg=COLOR_BG)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.create_inputs()

        # График
        self.plot_frame = tk.Frame(right_panel, bg="black")
        self.plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.fig = plt.Figure(figsize=(5, 4), dpi=100, facecolor='black')
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.ax.set_facecolor('black')
        self.ax.set_axis_off()

        self.canvas_plot = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        widget = self.canvas_plot.get_tk_widget()
        widget.pack(fill=tk.BOTH, expand=True)

        # Блокировка мыши
        widget.unbind("<Button-1>");
        widget.unbind("<B1-Motion>")
        widget.unbind("<Button-3>");
        widget.unbind("<B3-Motion>")
        widget.unbind("<MouseWheel>")

        # Вкладки таблиц
        tabs_frame = tk.Frame(right_panel, bg=COLOR_BG)
        tabs_frame.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=False, pady=5)

        self.notebook = ttk.Notebook(tabs_frame, height=250)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.tab_e1 = tk.Frame(self.notebook, bg=COLOR_BG)
        self.tab_e2 = tk.Frame(self.notebook, bg=COLOR_BG)
        self.tab_L = tk.Frame(self.notebook, bg=COLOR_BG)

        self.notebook.add(self.tab_e1, text="E1 (Освещенность 1)")
        self.notebook.add(self.tab_e2, text="E2 (Освещенность 2)")
        self.notebook.add(self.tab_L, text="L (Яркость)")

        # Кнопка
        btn = tk.Button(self.input_frame, text="РАССЧИТАТЬ", bg=COLOR_ACCENT, fg="black",
                        font=("Arial", 12, "bold"), command=self.run_calculation)
        btn.pack(fill=tk.X, pady=20)

    def create_inputs(self):
        def make_entry(lbl, default):
            f = tk.Frame(self.input_frame, bg=COLOR_PANEL)
            f.pack(fill=tk.X, pady=2)
            tk.Label(f, text=lbl, width=15, anchor="w", bg=COLOR_PANEL, fg="#aaa").pack(side=tk.LEFT)
            e = tk.Entry(f, bg="#333", fg="white", insertbackground="white", relief="flat")
            e.insert(0, default)
            e.pack(side=tk.RIGHT, expand=True, fill=tk.X)
            return e

        tk.Label(self.input_frame, text="ТРЕУГОЛЬНИК", bg=COLOR_PANEL, fg=COLOR_ACCENT,
                 font=("Arial", 10, "bold")).pack(pady=5)
        self.in_p0 = make_entry("P0", "0, 0, 0")
        self.in_p1 = make_entry("P1", "5, 0, 0")
        self.in_p2 = make_entry("P2", "0, 5, 0")

        tk.Label(self.input_frame, text="СВЕТ (Pos, Dir, I0)", bg=COLOR_PANEL, fg="white",
                 font=("Arial", 10, "bold")).pack(pady=5)
        self.in_l1_pos = make_entry("L1 Pos", "10, 10, 10")
        self.in_l1_dir = make_entry("L1 Dir", "-1, -1, -1")
        self.in_l1_i0 = make_entry("L1 I0", "1000, 1000, 1000")
        self.in_l2_pos = make_entry("L2 Pos", "-10, 10, 10")
        self.in_l2_dir = make_entry("L2 Dir", "1, -1, -1")
        self.in_l2_i0 = make_entry("L2 I0", "800, 800, 800")

        tk.Label(self.input_frame, text="МАТЕРИАЛ", bg=COLOR_PANEL, fg="white", font=("Arial", 10, "bold")).pack(pady=5)
        self.in_k_rgb = make_entry("K(RGB)", "0.8, 0.2, 0.2")
        self.in_kd = make_entry("kd", "0.7")
        self.in_ks = make_entry("ks", "0.3")
        self.in_ke = make_entry("ke", "32.0")

        tk.Label(self.input_frame, text="КАМЕРА (V)", bg=COLOR_PANEL, fg="white", font=("Arial", 10, "bold")).pack(
            pady=5)
        self.in_v = make_entry("Pos V", "5, 5, 10")

        tk.Label(self.input_frame, text="ТОЧКИ (x, y)", bg=COLOR_PANEL, fg="white", font=("Arial", 10, "bold")).pack(
            pady=5)
        self.txt_pts = tk.Text(self.input_frame, height=10, bg="#333", fg="white", relief="flat", font=("Consolas", 10))
        # Сетка для примера
        default_pts = "0.5, 0.5\n1.0, 0.5\n1.5, 0.5\n0.5, 1.0\n1.0, 1.0\n1.5, 1.0"
        self.txt_pts.insert("1.0", default_pts)
        self.txt_pts.pack(fill=tk.X)

    def parse_vec(self, entry):
        return [float(x) for x in entry.get().replace(';', ',').split(',')]

    def build_matrix_table(self, parent_frame, results, data_type):
        # Строим заголовки матрицы из уникальных X и Y
        xs = sorted(list(set([r['loc'][0] for r in results])))
        ys = sorted(list(set([r['loc'][1] for r in results])))

        for widget in parent_frame.winfo_children(): widget.destroy()

        col_names = ["Y \\ X"] + [f"x={x}" for x in xs]
        tree = ttk.Treeview(parent_frame, columns=col_names, show="headings")

        for col in col_names:
            tree.heading(col, text=col)
            tree.column(col, width=140, anchor="center")

        vsb = ttk.Scrollbar(parent_frame, orient="vertical", command=tree.yview)
        hsb = ttk.Scrollbar(parent_frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        tree.grid(row=0, column=0, sticky='nsew')
        vsb.grid(row=0, column=1, sticky='ns')
        hsb.grid(row=1, column=0, sticky='ew')

        parent_frame.grid_rowconfigure(0, weight=1)
        parent_frame.grid_columnconfigure(0, weight=1)

        data_map = {}
        for r in results:
            key = (r['loc'][0], r['loc'][1])
            val = None
            if data_type == 'E1':
                val = r['E_list'][0]
            elif data_type == 'E2':
                val = r['E_list'][1]
            elif data_type == 'L':
                val = r['L']
            data_map[key] = val

        for y in ys:
            row_values = [f"y={y}"]
            for x in xs:
                if (x, y) in data_map:
                    v = data_map[(x, y)]
                    val_str = f"({v[0]:.2f}, {v[1]:.2f}, {v[2]:.2f})"
                    row_values.append(val_str)
                else:
                    row_values.append("-")
            tree.insert("", "end", values=row_values)

    def run_calculation(self):
        try:
            data = {
                'P0': self.parse_vec(self.in_p0),
                'P1': self.parse_vec(self.in_p1),
                'P2': self.parse_vec(self.in_p2),
                'lights': [
                    {'pos': self.parse_vec(self.in_l1_pos), 'dir': self.parse_vec(self.in_l1_dir),
                     'i0': self.parse_vec(self.in_l1_i0)},
                    {'pos': self.parse_vec(self.in_l2_pos), 'dir': self.parse_vec(self.in_l2_dir),
                     'i0': self.parse_vec(self.in_l2_i0)},
                ],
                'mat_K': self.parse_vec(self.in_k_rgb),
                'mat_kd': float(self.in_kd.get()),
                'mat_ks': float(self.in_ks.get()),
                'mat_ke': float(self.in_ke.get()),
                'V': self.parse_vec(self.in_v)
            }

            raw_pts = self.txt_pts.get("1.0", tk.END).strip().split('\n')
            pts = []
            for line in raw_pts:
                if line.strip():
                    parts = line.replace(';', ',').split(',')
                    pts.append((float(parts[0]), float(parts[1])))
            data['points'] = pts

            results, normal, P0, P1, P2 = calculate_physics(data)

            self.build_matrix_table(self.tab_e1, results, 'E1')
            self.build_matrix_table(self.tab_e2, results, 'E2')
            self.build_matrix_table(self.tab_L, results, 'L')

            self.update_plot(P0, P1, P2, normal, data['lights'], data['V'], results)

        except Exception as e:
            messagebox.showerror("Ошибка", str(e))

    def update_plot(self, P0, P1, P2, normal, lights, V, results):
        self.ax.clear()
        self.ax.set_axis_off()
        self.ax.mouse_init = lambda: None
        self.ax.drag_pan = lambda *args: None
        self.ax.can_zoom = lambda: None

        # Треугольник
        verts = [list(zip([P0[0], P1[0], P2[0]], [P0[1], P1[1], P2[1]], [P0[2], P1[2], P2[2]]))]
        poly = Poly3DCollection(verts, alpha=0.15, facecolor='#222', edgecolor='#00FF00', linewidths=0.5)
        self.ax.add_collection3d(poly)

        # Точки
        xs = [r['global'][0] for r in results]
        ys = [r['global'][1] for r in results]
        zs = [r['global'][2] for r in results]
        colors = [np.clip(r['L'], 0.0, 1.0) for r in results]

        self.ax.scatter(xs, ys, zs, c=colors, s=250, edgecolors='white', linewidth=0.5)

        # Камера
        V = np.array(V)
        center = (P0 + P1 + P2) / 3
        direction = center - V
        dist_xy = np.sqrt(direction[0] ** 2 + direction[1] ** 2)
        elev = np.degrees(np.arctan2(direction[2], dist_xy))
        azim = np.degrees(np.arctan2(direction[1], direction[0])) - 90

        self.ax.view_init(elev=elev, azim=azim)

        # Центрирование
        all_p = np.vstack([P0, P1, P2, V])
        mx = (np.max(all_p[:, 0]) + np.min(all_p[:, 0])) / 2
        my = (np.max(all_p[:, 1]) + np.min(all_p[:, 1])) / 2
        mz = (np.max(all_p[:, 2]) + np.min(all_p[:, 2])) / 2
        rng = np.max(np.max(all_p, axis=0) - np.min(all_p, axis=0)) / 1.5

        self.ax.set_xlim(mx - rng, mx + rng)
        self.ax.set_ylim(my - rng, my + rng)
        self.ax.set_zlim(mz - rng, mz + rng)

        self.canvas_plot.draw()


if __name__ == "__main__":
    app = App()
    app.mainloop()