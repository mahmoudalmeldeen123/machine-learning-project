"""
gui.py  –  Multi-page ML Pipeline GUI
Pages: Upload · Preprocess · Visualize · Model
Run:   python gui.py
"""

import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext, messagebox
import threading

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from ml_pipeline import MLPipeline, PIPELINE_STEPS, IMPUTE_STRATEGIES

# ── palette ──────────────────────────────────────────────────────────────────
C = {
    "bg"      : "#0d0d1a",
    "sidebar" : "#111122",
    "panel"   : "#16162a",
    "card"    : "#1e1e35",
    "border"  : "#2a2a45",
    "accent"  : "#7c3aed",
    "accent2" : "#5b21b6",
    "accent3" : "#ede9fe",
    "success" : "#10b981",
    "error"   : "#ef4444",
    "warn"    : "#f59e0b",
    "info"    : "#60a5fa",
    "text"    : "#e2e8f0",
    "muted"   : "#64748b",
    "dim"     : "#2d2d4a",
}

STEP_COLORS = {"pending": C["muted"], "running": C["warn"],
               "done": C["success"], "error": C["error"]}
STEP_ICONS  = {"pending": "○", "running": "◉", "done": "✓", "error": "✗"}

NAV_PAGES = [
    ("upload",     "📁", "Upload"),
    ("preprocess", "🔧", "Preprocess"),
    ("visualize",  "📊", "Visualize"),
    ("model",      "🤖", "Model"),
]


# ── tiny widget helpers ───────────────────────────────────────────────────────

def lbl(parent, text, **kw):
    d = dict(bg=C["panel"], fg=C["text"], font=("Segoe UI", 10))
    d.update(kw)
    return tk.Label(parent, text=text, **d)

def hsep(parent, color=None, pady=6, padx=8):
    tk.Frame(parent, bg=color or C["border"], height=1).pack(
        fill="x", padx=padx, pady=pady)

def section(parent, text, pady=(10, 2), padx=16):
    tk.Label(parent, text=text, bg=C["panel"], fg=C["muted"],
             font=("Segoe UI", 8, "bold")).pack(
        anchor="w", padx=padx, pady=pady)

def card(parent, **kw):
    f = tk.Frame(parent, bg=C["card"], padx=12, pady=10)
    f.pack(**kw)
    return f

def accent_btn(parent, text, cmd, **kw):
    d = dict(bg=C["accent"], fg="white", activebackground=C["accent2"],
             activeforeground="white", font=("Segoe UI", 11, "bold"),
             relief="flat", pady=9, cursor="hand2")
    d.update(kw)
    return tk.Button(parent, text=text, command=cmd, **d)

def ghost_btn(parent, text, cmd, **kw):
    d = dict(bg=C["card"], fg=C["text"], activebackground=C["border"],
             font=("Segoe UI", 10), relief="flat", pady=7, cursor="hand2")
    d.update(kw)
    return tk.Button(parent, text=text, command=cmd, **d)


# ─────────────────────────────────────────────────────────────────────────────
class App:

    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("ML Intelligent Pipeline")
        root.configure(bg=C["bg"])
        root.geometry("1540x900")
        root.minsize(1100, 720)

        # shared state
        self._file_path  = tk.StringVar()
        self._target_col = tk.StringVar()
        self._col_info   = []          # list of dicts from peek()
        self._plots      = []          # (fig, title)
        self._plot_idx   = 0
        self._running    = False
        self._step_w     = {}          # {key: widget dict}

        self._setup_styles()
        self._build_root()
        self._show_page("upload")

    # ── ttk styles ────────────────────────────────────────────────────────────

    def _setup_styles(self):
        s = ttk.Style(); s.theme_use("clam")
        s.configure("TNotebook",     background=C["bg"],    tabmargins=0, borderwidth=0)
        s.configure("TNotebook.Tab", background=C["card"],  foreground=C["muted"],
                    font=("Segoe UI", 10), padding=(16, 8), borderwidth=0)
        s.map("TNotebook.Tab",
              background=[("selected", C["panel"])],
              foreground=[("selected", C["text"])])
        s.configure("TProgressbar",
                    background=C["accent"], troughcolor=C["border"],
                    thickness=6, borderwidth=0)
        s.configure("Treeview",
                    background=C["card"], foreground=C["text"],
                    fieldbackground=C["card"], rowheight=26,
                    font=("Segoe UI", 10), borderwidth=0)
        s.configure("Treeview.Heading",
                    background=C["border"], foreground=C["muted"],
                    font=("Segoe UI", 9, "bold"), relief="flat")
        s.map("Treeview",
              background=[("selected", C["accent"])],
              foreground=[("selected", "white")])

    # ── root layout ───────────────────────────────────────────────────────────

    def _build_root(self):
        # top bar
        self._build_topbar()

        # body: left nav + main content
        body = tk.Frame(self.root, bg=C["bg"])
        body.pack(fill="both", expand=True)

        # left nav
        nav_frame = tk.Frame(body, bg=C["sidebar"], width=190)
        nav_frame.pack(side="left", fill="y")
        nav_frame.pack_propagate(False)
        self._build_nav(nav_frame)

        # main content area (pages stacked here)
        self._content = tk.Frame(body, bg=C["bg"])
        self._content.pack(side="left", fill="both", expand=True)

        # build all pages (hidden until selected)
        self._pages = {}
        self._pages["upload"]     = self._build_upload_page()
        self._pages["preprocess"] = self._build_preprocess_page()
        self._pages["visualize"]  = self._build_visualize_page()
        self._pages["model"]      = self._build_model_page()

    # ── top bar ───────────────────────────────────────────────────────────────

    def _build_topbar(self):
        bar = tk.Frame(self.root, bg=C["sidebar"], height=52)
        bar.pack(fill="x")
        bar.pack_propagate(False)

        tk.Label(bar, text="⚡", bg=C["sidebar"], fg=C["accent"],
                 font=("Segoe UI", 18)).pack(side="left", padx=(20, 4), pady=10)
        tk.Label(bar, text="ML Intelligent Pipeline",
                 bg=C["sidebar"], fg=C["text"],
                 font=("Segoe UI", 15, "bold")).pack(side="left")

        # file indicator
        self._file_indicator = tk.Label(
            bar, text="No file loaded",
            bg=C["sidebar"], fg=C["muted"], font=("Segoe UI", 9))
        self._file_indicator.pack(side="right", padx=20)

        tk.Frame(self.root, bg=C["border"], height=1).pack(fill="x")

    # ── left nav ─────────────────────────────────────────────────────────────

    def _build_nav(self, parent):
        self._nav_btns = {}

        tk.Frame(parent, bg=C["sidebar"], height=20).pack()

        for key, icon, label_text in NAV_PAGES:
            btn = tk.Button(
                parent,
                text=f"  {icon}   {label_text}",
                anchor="w",
                command=lambda k=key: self._show_page(k),
                bg=C["sidebar"], fg=C["muted"],
                activebackground=C["dim"],
                font=("Segoe UI", 11), relief="flat",
                pady=12, padx=16, cursor="hand2",
                width=18)
            btn.pack(fill="x")
            self._nav_btns[key] = btn

        # spacer + step tracker at bottom of nav
        tk.Frame(parent, bg=C["sidebar"]).pack(fill="both", expand=True)
        tk.Frame(parent, bg=C["border"], height=1).pack(fill="x", padx=8)

        tk.Label(parent, text="PIPELINE STEPS",
                 bg=C["sidebar"], fg=C["muted"],
                 font=("Segoe UI", 7, "bold")).pack(anchor="w", padx=12, pady=(8, 2))

        steps_frame = tk.Frame(parent, bg=C["sidebar"])
        steps_frame.pack(fill="x", padx=10, pady=(0, 10))

        for key, label_text, pct in PIPELINE_STEPS:
            row = tk.Frame(steps_frame, bg=C["sidebar"])
            row.pack(fill="x", pady=1)

            icon_l = tk.Label(row, text=STEP_ICONS["pending"],
                              bg=C["sidebar"], fg=STEP_COLORS["pending"],
                              font=("Segoe UI", 9, "bold"), width=2)
            icon_l.pack(side="left")

            name_l = tk.Label(row, text=label_text,
                              bg=C["sidebar"], fg=STEP_COLORS["pending"],
                              font=("Segoe UI", 8), anchor="w")
            name_l.pack(side="left", fill="x", expand=True)

            pct_l = tk.Label(row, text=f"{pct}%",
                             bg=C["sidebar"], fg=STEP_COLORS["pending"],
                             font=("Segoe UI", 8), width=4, anchor="e")
            pct_l.pack(side="right")

            self._step_w[key] = {"icon": icon_l, "name": name_l, "pct": pct_l,
                                  "state": "pending"}

        # overall progress
        prog_row = tk.Frame(parent, bg=C["sidebar"])
        prog_row.pack(fill="x", padx=10, pady=(4, 8))
        self._ovr_pct = tk.Label(prog_row, text="0%",
                                  bg=C["sidebar"], fg=C["text"],
                                  font=("Segoe UI", 9, "bold"), width=5)
        self._ovr_pct.pack(side="right")
        self._ovr_bar = ttk.Progressbar(prog_row, style="TProgressbar",
                                         mode="determinate", maximum=100)
        self._ovr_bar.pack(side="left", fill="x", expand=True)

    def _show_page(self, key: str):
        for k, frame in self._pages.items():
            frame.pack_forget()
        self._pages[key].pack(fill="both", expand=True)

        for k, btn in self._nav_btns.items():
            if k == key:
                btn.config(bg=C["dim"], fg=C["text"])
            else:
                btn.config(bg=C["sidebar"], fg=C["muted"])

    # ─────────────────────────────────────────────────────────────────────────
    # PAGE 1 – UPLOAD
    # ─────────────────────────────────────────────────────────────────────────

    def _build_upload_page(self):
        page = tk.Frame(self._content, bg=C["bg"])

        # header
        hdr = tk.Frame(page, bg=C["bg"], pady=20)
        hdr.pack(fill="x", padx=30)
        tk.Label(hdr, text="📁  Upload Dataset",
                 bg=C["bg"], fg=C["text"],
                 font=("Segoe UI", 18, "bold")).pack(anchor="w")
        tk.Label(hdr, text="Load a CSV or Excel file to begin",
                 bg=C["bg"], fg=C["muted"], font=("Segoe UI", 10)).pack(anchor="w")

        # drop zone card
        dz = tk.Frame(page, bg=C["card"], padx=30, pady=30,
                       relief="flat", bd=0)
        dz.pack(fill="x", padx=30, pady=(0, 20))

        tk.Label(dz, text="📂", bg=C["card"], fg=C["accent"],
                 font=("Segoe UI", 36)).pack()
        tk.Label(dz, text="Browse a CSV or Excel file",
                 bg=C["card"], fg=C["text"],
                 font=("Segoe UI", 13, "bold")).pack(pady=(4, 2))
        tk.Label(dz, text="Supports: .csv  .xlsx  .xls",
                 bg=C["card"], fg=C["muted"],
                 font=("Segoe UI", 9)).pack()

        accent_btn(dz, "  Browse File…", self._browse,
                   font=("Segoe UI", 11, "bold"), padx=20, pady=10
                   ).pack(pady=(18, 4))

        self._upload_path_lbl = tk.Label(
            dz, text="No file selected",
            bg=C["card"], fg=C["muted"], font=("Segoe UI", 9),
            wraplength=500)
        self._upload_path_lbl.pack(pady=(2, 0))

        # column table
        col_hdr = tk.Frame(page, bg=C["bg"])
        col_hdr.pack(fill="x", padx=30, pady=(0, 6))
        self._col_count_lbl = tk.Label(
            col_hdr, text="Column overview will appear here after loading a file",
            bg=C["bg"], fg=C["muted"], font=("Segoe UI", 10))
        self._col_count_lbl.pack(side="left")

        # ── TARGET COLUMN SELECTOR ──
        tgt_card = tk.Frame(page, bg=C["card"], padx=16, pady=12)
        tgt_card.pack(fill="x", padx=30, pady=(0, 16))

        left_tgt = tk.Frame(tgt_card, bg=C["card"])
        left_tgt.pack(side="left", fill="y", padx=(0, 20))

        tk.Label(left_tgt, text="🎯  Target Column",
                 bg=C["card"], fg=C["text"],
                 font=("Segoe UI", 11, "bold")).pack(anchor="w")
        tk.Label(left_tgt, text="Click a row in the table  •  Leave empty → Clustering",
                 bg=C["card"], fg=C["muted"], font=("Segoe UI", 8)).pack(anchor="w")

        search_row = tk.Frame(left_tgt, bg=C["card"])
        search_row.pack(fill="x", pady=(6, 2))
        tk.Label(search_row, text="🔍", bg=C["card"], fg=C["muted"],
                 font=("Segoe UI", 10)).pack(side="left")
        self._col_search = tk.StringVar()
        self._col_search.trace_add("write", self._filter_cols)
        tk.Entry(search_row, textvariable=self._col_search,
                 bg=C["border"], fg=C["text"], relief="flat",
                 font=("Segoe UI", 9), insertbackground=C["text"]
                 ).pack(side="left", fill="x", expand=True, ipady=5, padx=(4, 0))

        lb_wrap = tk.Frame(left_tgt, bg=C["border"], padx=1, pady=1)
        lb_wrap.pack(fill="x")
        lb_inner = tk.Frame(lb_wrap, bg=C["panel"])
        lb_inner.pack(fill="both")
        self._col_lb = tk.Listbox(
            lb_inner, bg=C["panel"], fg=C["text"],
            font=("Segoe UI", 10), relief="flat",
            selectbackground=C["accent"], selectforeground="white",
            activestyle="none", height=7, cursor="hand2",
            highlightthickness=0, borderwidth=0)
        lb_sc = tk.Scrollbar(lb_inner, orient="vertical",
                              command=self._col_lb.yview)
        self._col_lb.configure(yscrollcommand=lb_sc.set)
        lb_sc.pack(side="right", fill="y")
        self._col_lb.pack(side="left", fill="both", expand=True)
        self._col_lb.bind("<<ListboxSelect>>", self._on_col_select)
        self._col_lb.insert("end", "  ─  none (Clustering / Unsupervised)  ─")

        # right: selected + info
        right_tgt = tk.Frame(tgt_card, bg=C["card"])
        right_tgt.pack(side="left", fill="both", expand=True)

        tk.Label(right_tgt, text="Selected Target:",
                 bg=C["card"], fg=C["muted"],
                 font=("Segoe UI", 9)).pack(anchor="w")
        self._sel_tgt_lbl = tk.Label(
            right_tgt, textvariable=self._target_col,
            bg=C["card"], fg=C["accent"],
            font=("Segoe UI", 14, "bold"))
        self._sel_tgt_lbl.pack(anchor="w", pady=(2, 8))

        self._tgt_info_lbl = tk.Label(
            right_tgt, text="",
            bg=C["card"], fg=C["info"],
            font=("Segoe UI", 9), justify="left", wraplength=240)
        self._tgt_info_lbl.pack(anchor="w")

        # column treeview
        tree_frame = tk.Frame(page, bg=C["bg"])
        tree_frame.pack(fill="both", expand=True, padx=30, pady=(0, 16))

        cols_def = [("Column", 160), ("Dtype", 80), ("Unique", 70),
                    ("Null %", 70), ("Skewness", 80), ("Recommendation", 220)]
        self._col_tree = ttk.Treeview(
            tree_frame,
            columns=[c[0] for c in cols_def],
            show="headings", height=12)
        for col, w in cols_def:
            self._col_tree.heading(col, text=col)
            self._col_tree.column(col, width=w,
                                   anchor="w" if col in ("Column","Recommendation") else "center")
        vsb = tk.Scrollbar(tree_frame, orient="vertical",
                            command=self._col_tree.yview)
        self._col_tree.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        self._col_tree.pack(side="left", fill="both", expand=True)
        self._col_tree.bind("<<TreeviewSelect>>", self._on_tree_select)
        self._col_tree.tag_configure("even",    background=C["panel"])
        self._col_tree.tag_configure("target",  foreground=C["warn"])
        self._col_tree.tag_configure("highnull",foreground=C["error"])

        return page

    # ─────────────────────────────────────────────────────────────────────────
    # PAGE 2 – PREPROCESS
    # ─────────────────────────────────────────────────────────────────────────

    def _build_preprocess_page(self):
        page = tk.Frame(self._content, bg=C["bg"])

        # scrollable canvas
        canvas = tk.Canvas(page, bg=C["bg"], highlightthickness=0)
        scroll = tk.Scrollbar(page, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(canvas, bg=C["bg"])
        win = canvas.create_window((0, 0), window=inner, anchor="nw")

        def _resize(e): canvas.itemconfig(win, width=e.width)
        def _scroll(e): canvas.configure(scrollregion=canvas.bbox("all"))
        canvas.bind("<Configure>", _resize)
        inner.bind("<Configure>", _scroll)

        def _mw(e): canvas.yview_scroll(int(-1*(e.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _mw)

        # ── PAGE HEADER ──
        hdr = tk.Frame(inner, bg=C["bg"], pady=20)
        hdr.pack(fill="x", padx=30)
        tk.Label(hdr, text="🔧  Preprocessing Options",
                 bg=C["bg"], fg=C["text"],
                 font=("Segoe UI", 18, "bold")).pack(anchor="w")
        tk.Label(hdr, text="Select which steps to apply and configure each one",
                 bg=C["bg"], fg=C["muted"], font=("Segoe UI", 10)).pack(anchor="w")

        # helper to make a toggle card
        def toggle_card(parent, title, subtitle, var):
            f = tk.Frame(parent, bg=C["card"], padx=16, pady=10)
            f.pack(fill="x", padx=30, pady=(0, 10))
            top = tk.Frame(f, bg=C["card"])
            top.pack(fill="x")
            tk.Label(top, text=title, bg=C["card"], fg=C["text"],
                     font=("Segoe UI", 11, "bold")).pack(side="left")
            cb = tk.Checkbutton(top, variable=var, bg=C["card"],
                                 fg=C["accent"], activebackground=C["card"],
                                 selectcolor=C["accent2"],
                                 font=("Segoe UI", 11), cursor="hand2")
            cb.pack(side="right")
            tk.Label(f, text=subtitle, bg=C["card"], fg=C["muted"],
                     font=("Segoe UI", 9)).pack(anchor="w", pady=(2, 0))
            return f

        # ── 1. MISSING VALUE IMPUTATION ──
        self._do_impute = tk.BooleanVar(value=True)
        imp_card = toggle_card(inner, "1  Missing Value Imputation",
                                "Choose how to fill missing values per column type",
                                self._do_impute)

        tk.Frame(imp_card, bg=C["border"], height=1).pack(fill="x", pady=8)

        # drop high null
        self._drop_null = tk.BooleanVar(value=True)
        self._null_thresh = tk.IntVar(value=60)
        drop_row = tk.Frame(imp_card, bg=C["card"])
        drop_row.pack(fill="x", pady=2)
        tk.Checkbutton(drop_row, text="Drop columns with null >",
                       variable=self._drop_null,
                       bg=C["card"], fg=C["text"],
                       activebackground=C["card"], selectcolor=C["accent2"],
                       font=("Segoe UI", 10), cursor="hand2").pack(side="left")
        tk.Spinbox(drop_row, from_=10, to=99, textvariable=self._null_thresh,
                   width=5, font=("Segoe UI", 10),
                   bg=C["border"], fg=C["text"],
                   relief="flat", buttonbackground=C["dim"]
                   ).pack(side="left", padx=4)
        tk.Label(drop_row, text="%", bg=C["card"], fg=C["text"],
                 font=("Segoe UI", 10)).pack(side="left")

        tk.Frame(imp_card, bg=C["border"], height=1).pack(fill="x", pady=8)

        # numeric strategy
        num_row = tk.Frame(imp_card, bg=C["card"])
        num_row.pack(fill="x", pady=4)
        tk.Label(num_row, text="Numeric strategy:",
                 bg=C["card"], fg=C["text"],
                 font=("Segoe UI", 10), width=22, anchor="w").pack(side="left")
        self._num_strat = tk.StringVar(value="Auto (Smart)")
        num_cb = ttk.Combobox(num_row, textvariable=self._num_strat,
                               values=IMPUTE_STRATEGIES["numeric"],
                               state="readonly", font=("Segoe UI", 10), width=26)
        num_cb.pack(side="left", padx=6)
        # strategy descriptions
        self._num_desc = tk.Label(num_row, text="", bg=C["card"], fg=C["info"],
                                   font=("Segoe UI", 8), wraplength=250)
        self._num_desc.pack(side="left", padx=10)

        def _num_changed(*_):
            descs = {
                "Auto (Smart)"      : "Skewed → Median, Normal → Mean, >40% null → Iterative",
                "Mean"              : "Fill with column average – good for symmetric distributions",
                "Median"            : "Fill with median – robust to outliers & skewed data",
                "KNN"               : "Use k-nearest neighbors to estimate missing values",
                "Iterative (MICE)"  : "Model each column using others – highest accuracy",
                "Constant (0)"      : "Fill all missing numeric with 0",
                "Drop Column"       : "Remove entire column if it has any missing values",
            }
            self._num_desc.config(text=descs.get(self._num_strat.get(), ""))
        num_cb.bind("<<ComboboxSelected>>", _num_changed)
        _num_changed()

        # categorical strategy
        cat_row = tk.Frame(imp_card, bg=C["card"])
        cat_row.pack(fill="x", pady=4)
        tk.Label(cat_row, text="Categorical strategy:",
                 bg=C["card"], fg=C["text"],
                 font=("Segoe UI", 10), width=22, anchor="w").pack(side="left")
        self._cat_strat = tk.StringVar(value="Auto (Smart)")
        cat_cb = ttk.Combobox(cat_row, textvariable=self._cat_strat,
                               values=IMPUTE_STRATEGIES["categorical"],
                               state="readonly", font=("Segoe UI", 10), width=26)
        cat_cb.pack(side="left", padx=6)
        self._cat_desc = tk.Label(cat_row, text="", bg=C["card"], fg=C["info"],
                                   font=("Segoe UI", 8), wraplength=250)
        self._cat_desc.pack(side="left", padx=10)

        def _cat_changed(*_):
            descs = {
                "Auto (Smart)"          : "Low-cardinality → Mode, High-cardinality → 'Unknown'",
                "Mode"                  : "Fill with most frequent value",
                "Constant ('Unknown')"  : "Fill all missing with the string 'Unknown'",
                "Drop Column"           : "Remove column if it has any missing values",
            }
            self._cat_desc.config(text=descs.get(self._cat_strat.get(), ""))
        cat_cb.bind("<<ComboboxSelected>>", _cat_changed)
        _cat_changed()

        # ── 2. ENCODING ──
        self._do_encode = tk.BooleanVar(value=True)
        toggle_card(inner, "2  Categorical Encoding",
                    "Label-encode all object/string columns → required for ML models",
                    self._do_encode)

        # ── 3. CLASS BALANCING ──
        self._do_balance = tk.BooleanVar(value=True)
        toggle_card(inner, "3  Class Balancing",
                    "Auto SMOTE or undersampling when imbalance ratio < 0.5 (Classification only)",
                    self._do_balance)

        # ── 4. SCALING ──
        self._do_scale = tk.BooleanVar(value=True)
        scale_card = toggle_card(inner, "4  Feature Scaling",
                                  "Normalize features – RobustScaler if outliers > 5%, else StandardScaler",
                                  self._do_scale)

        # ── 5. FEATURE SELECTION ──
        self._do_select = tk.BooleanVar(value=True)
        toggle_card(inner, "5  Feature Selection",
                    "Random Forest importance → SelectFromModel (drops low-importance features)",
                    self._do_select)

        # ── RUN BUTTON ──
        tk.Frame(inner, bg=C["bg"], height=10).pack()
        run_row = tk.Frame(inner, bg=C["bg"])
        run_row.pack(fill="x", padx=30, pady=(0, 30))
        self._run_btn = accent_btn(run_row, "▶   Run Pipeline", self._run,
                                    font=("Segoe UI", 13, "bold"), padx=24, pady=12)
        self._run_btn.pack(side="left")
        self._status_lbl = tk.Label(
            run_row, text="● Idle",
            bg=C["bg"], fg=C["muted"],
            font=("Segoe UI", 11))
        self._status_lbl.pack(side="left", padx=20)

        return page

    # ─────────────────────────────────────────────────────────────────────────
    # PAGE 3 – VISUALIZE
    # ─────────────────────────────────────────────────────────────────────────

    def _build_visualize_page(self):
        page = tk.Frame(self._content, bg=C["bg"])

        # header + EDA button
        hdr = tk.Frame(page, bg=C["bg"], pady=16)
        hdr.pack(fill="x", padx=30)
        tk.Label(hdr, text="📊  Visualizations",
                 bg=C["bg"], fg=C["text"],
                 font=("Segoe UI", 18, "bold")).pack(side="left")
        ghost_btn(hdr, "⟳  Run EDA Now", self._run_eda,
                  font=("Segoe UI", 10)).pack(side="right", padx=(0, 4))

        # plot nav bar
        nav = tk.Frame(page, bg=C["card"], pady=8, padx=12)
        nav.pack(fill="x", padx=30, pady=(0, 8))

        ghost_btn(nav, "◀  Prev", self._prev_plot).pack(side="left")

        self._plot_title = tk.Label(nav, text="No plots yet",
                                    bg=C["card"], fg=C["text"],
                                    font=("Segoe UI", 11, "bold"))
        self._plot_title.pack(side="left", expand=True)
        self._plot_counter = tk.Label(nav, text="",
                                      bg=C["card"], fg=C["muted"],
                                      font=("Segoe UI", 9))
        self._plot_counter.pack(side="right", padx=8)
        ghost_btn(nav, "Next  ▶", self._next_plot).pack(side="right")

        # canvas
        self._canvas_frame = tk.Frame(page, bg=C["bg"])
        self._canvas_frame.pack(fill="both", expand=True, padx=30, pady=(0, 16))

        return page

    # ─────────────────────────────────────────────────────────────────────────
    # PAGE 4 – MODEL
    # ─────────────────────────────────────────────────────────────────────────

    def _build_model_page(self):
        page = tk.Frame(self._content, bg=C["bg"])

        # header
        hdr = tk.Frame(page, bg=C["bg"], pady=16)
        hdr.pack(fill="x", padx=30)
        tk.Label(hdr, text="🤖  Model Results",
                 bg=C["bg"], fg=C["text"],
                 font=("Segoe UI", 18, "bold")).pack(anchor="w")
        tk.Label(hdr, text="Results appear here after the pipeline runs",
                 bg=C["bg"], fg=C["muted"], font=("Segoe UI", 10)).pack(anchor="w")

        # metric cards row
        metrics_row = tk.Frame(page, bg=C["bg"])
        metrics_row.pack(fill="x", padx=30, pady=(0, 16))

        self._metric_cards = {}
        for key, label_text, icon in [
            ("task",    "Task Type",    "🎯"),
            ("metric1", "Primary",      "📈"),
            ("metric2", "Secondary",    "📉"),
            ("model",   "Best Model",   "🏆"),
        ]:
            c = tk.Frame(metrics_row, bg=C["card"], padx=16, pady=14)
            c.pack(side="left", fill="y", expand=True, padx=(0, 10))
            tk.Label(c, text=icon, bg=C["card"], fg=C["accent"],
                     font=("Segoe UI", 20)).pack()
            val_lbl = tk.Label(c, text="─",
                                bg=C["card"], fg=C["text"],
                                font=("Segoe UI", 13, "bold"))
            val_lbl.pack()
            tk.Label(c, text=label_text, bg=C["card"], fg=C["muted"],
                     font=("Segoe UI", 9)).pack()
            self._metric_cards[key] = val_lbl

        # log area
        log_hdr = tk.Frame(page, bg=C["bg"])
        log_hdr.pack(fill="x", padx=30, pady=(0, 4))
        tk.Label(log_hdr, text="Pipeline Log",
                 bg=C["bg"], fg=C["text"],
                 font=("Segoe UI", 11, "bold")).pack(side="left")
        ghost_btn(log_hdr, "🗑 Clear", self._clear_log,
                  font=("Segoe UI", 9), pady=4).pack(side="right")

        self._log_text = scrolledtext.ScrolledText(
            page, bg="#07071a", fg="#a8e6cf",
            font=("Consolas", 10),
            relief="flat", insertbackground=C["text"],
            padx=14, pady=12, wrap="word", state="disabled")
        self._log_text.pack(fill="both", expand=True, padx=30, pady=(0, 16))

        for tag, fg in [("success", C["success"]), ("error", C["error"]),
                        ("warn", C["warn"]),   ("info", C["info"]),
                        ("header", "#c084fc"), ("dim", C["muted"])]:
            self._log_text.tag_config(tag, foreground=fg)
        self._log_text.tag_config("header", font=("Consolas", 10, "bold"))

        self._log_msg("ML Intelligent Pipeline – ready.\n"
                      "1. Upload a dataset on the Upload page.\n"
                      "2. Configure preprocessing on the Preprocess page.\n"
                      "3. Click ▶ Run Pipeline.\n")
        return page

    # ── file browse ───────────────────────────────────────────────────────────

    def _browse(self):
        path = filedialog.askopenfilename(
            title="Select Dataset",
            filetypes=[("CSV", "*.csv"), ("Excel", "*.xlsx *.xls"), ("All", "*.*")])
        if not path:
            return
        self._file_path.set(path)
        self._upload_path_lbl.config(text=path, fg=C["success"])
        short = path.split("/")[-1].split("\\")[-1]
        self._file_indicator.config(text=f"📄  {short}", fg=C["success"])
        self._load_file_info(path)

    def _load_file_info(self, path):
        try:
            info_df, shape = MLPipeline.peek(path)
            self._col_info = info_df.to_dict("records")
            self._col_count_lbl.config(
                text=f"✅  {shape[0]:,} rows × {shape[1]} columns",
                fg=C["success"])
            self._refresh_listbox(self._col_info)
            self._refresh_tree(self._col_info)
            self._log_msg(f"📂 Loaded: {shape[0]:,} rows × {shape[1]} columns")
        except Exception as e:
            messagebox.showerror("File Error", str(e))

    def _refresh_listbox(self, col_list):
        self._col_lb.delete(0, "end")
        self._col_lb.insert("end", "  ─  none  (Clustering / Unsupervised)  ─")
        for info in col_list:
            col  = info["column"]
            dt   = info["dtype"]
            nu   = info["nunique"]
            nl   = info["null%"]
            self._col_lb.insert("end",
                f"  {col}   [{dt}  |  {nu} unique  |  {nl}% null]")

    def _filter_cols(self, *_):
        q = self._col_search.get().strip().lower()
        filtered = [c for c in self._col_info
                    if q in c["column"].lower()] if q else self._col_info
        self._refresh_listbox(filtered)

    def _refresh_tree(self, col_list):
        self._col_tree.delete(*self._col_tree.get_children())
        for i, info in enumerate(col_list):
            col  = info["column"]
            dt   = info["dtype"]
            nu   = info["nunique"]
            nl   = info["null%"]
            sk   = info["skewness"]
            rec  = info["rec"]
            tag  = "even" if i % 2 == 0 else ""
            if nl > 50: tag = "highnull"
            elif "target" in rec.lower() or "Good" in rec: tag = "target"
            self._col_tree.insert("", "end",
                values=(col, dt, nu, f"{nl}%", sk, rec), tags=(tag,))

    def _on_col_select(self, _):
        sel = self._col_lb.curselection()
        if not sel: return
        idx = sel[0]
        if idx == 0:
            self._target_col.set("")
            self._tgt_info_lbl.config(text="No target → Unsupervised clustering")
            return
        # filter may have reduced list, get current visible
        shown_text = self._col_lb.get(idx)
        col_name   = shown_text.strip().split("   ")[0].strip()
        self._target_col.set(col_name)
        # find info
        info = next((c for c in self._col_info if c["column"] == col_name), None)
        if info:
            nu, nl = info["nunique"], info["null%"]
            dt = info["dtype"]
            task_guess = ("Classification" if (dt == "object" or nu <= 10)
                          else "Regression")
            self._tgt_info_lbl.config(
                text=f"dtype={dt}  •  {nu} unique values  •  {nl}% null\n"
                     f"Suggested task: {task_guess}")

    def _on_tree_select(self, _):
        sel = self._col_tree.selection()
        if not sel: return
        vals = self._col_tree.item(sel[0], "values")
        col_name = vals[0]
        self._target_col.set(col_name)
        self._tgt_info_lbl.config(text=f"Selected from table: {col_name}")
        # also highlight in listbox
        for i in range(self._col_lb.size()):
            if self._col_lb.get(i).strip().startswith(col_name):
                self._col_lb.selection_clear(0, "end")
                self._col_lb.selection_set(i)
                self._col_lb.see(i)
                break

    # ── EDA ──────────────────────────────────────────────────────────────────

    def _run_eda(self):
        fp = self._file_path.get()
        if not fp:
            messagebox.showwarning("No File", "Upload a file first.")
            return
        self._plots.clear()
        self._plot_idx = 0
        self._clear_canvas()
        self._show_page("visualize")

        def _task():
            pl = MLPipeline(
                log_callback=lambda m: self.root.after(0, self._log_msg, m),
                plot_callback=lambda f, t: self.root.after(0, self._add_plot, f, t),
            )
            try:
                pl.run_eda(fp)
            except Exception as e:
                self.root.after(0, self._log_msg, f"❌ EDA error: {e}")

        threading.Thread(target=_task, daemon=True).start()

    # ── run pipeline ──────────────────────────────────────────────────────────

    def _run(self):
        if self._running: return
        fp = self._file_path.get().strip()
        if not fp:
            messagebox.showerror("No File",
                "Go to the Upload page and load a dataset first.")
            return
        self._running = True
        self._run_btn.config(state="disabled")
        self._plots.clear()
        self._plot_idx = 0
        self._clear_canvas()
        self._reset_steps()
        self._ovr_bar["value"] = 0
        self._ovr_pct.config(text="0%")
        self._status_lbl.config(text="● Running…", fg=C["warn"])
        self._show_page("model")

        cfg = {
            "do_impute"      : self._do_impute.get(),
            "num_strategy"   : self._num_strat.get(),
            "cat_strategy"   : self._cat_strat.get(),
            "do_encode"      : self._do_encode.get(),
            "do_balance"     : self._do_balance.get(),
            "do_scale"       : self._do_scale.get(),
            "do_select"      : self._do_select.get(),
            "drop_high_null" : self._drop_null.get(),
            "null_threshold" : self._null_thresh.get(),
        }
        tc = self._target_col.get().strip() or None

        def _task():
            pl = MLPipeline(
                log_callback=lambda m: self.root.after(0, self._log_msg, m),
                plot_callback=lambda f, t: self.root.after(0, self._add_plot, f, t),
                step_callback=lambda k, p: self.root.after(0, self._on_step, k, p),
            )
            pl.preprocess_cfg = cfg
            try:
                res = pl.run(fp, tc)
                self.root.after(0, self._on_done, res, pl.task_type)
            except Exception as e:
                self.root.after(0, self._on_error, str(e))

        threading.Thread(target=_task, daemon=True).start()

    # ── step tracker ──────────────────────────────────────────────────────────

    def _reset_steps(self):
        for key, w in self._step_w.items():
            w["state"] = "pending"
            w["icon"].config(text=STEP_ICONS["pending"], fg=STEP_COLORS["pending"])
            w["name"].config(fg=STEP_COLORS["pending"])
            w["pct"].config( fg=STEP_COLORS["pending"])

    def _on_step(self, key, pct):
        found = False
        for k, w in self._step_w.items():
            if k == key:
                found = True
                w["state"] = "running"
                w["icon"].config(text=STEP_ICONS["running"], fg=STEP_COLORS["running"])
                w["name"].config(fg=STEP_COLORS["running"])
                w["pct"].config( fg=STEP_COLORS["running"])
            elif not found:
                w["state"] = "done"
                w["icon"].config(text=STEP_ICONS["done"], fg=STEP_COLORS["done"])
                w["name"].config(fg=STEP_COLORS["done"])
                w["pct"].config( fg=STEP_COLORS["done"])
        self._ovr_bar["value"] = pct
        self._ovr_pct.config(text=f"{pct}%")

    # ── done / error ─────────────────────────────────────────────────────────

    def _on_done(self, results, task_type):
        self._running = False
        self._run_btn.config(state="normal")
        self._status_lbl.config(text="● Done", fg=C["success"])
        self._ovr_bar["value"] = 100
        self._ovr_pct.config(text="100%")

        for k, w in self._step_w.items():
            w["icon"].config(text=STEP_ICONS["done"], fg=STEP_COLORS["done"])
            w["name"].config(fg=STEP_COLORS["done"])
            w["pct"].config( fg=STEP_COLORS["done"])

        clr = {
            "Classification": C["success"],
            "Regression"    : C["info"],
            "Unsupervised"  : C["warn"],
        }.get(task_type, C["muted"])

        self._metric_cards["task"].config(text=task_type, fg=clr)

        if results.get("task") == "Classification":
            self._metric_cards["metric1"].config(
                text=f"{results['accuracy']:.4f}", fg=C["success"])
            self._metric_cards["metric2"].config(text="─")
            self._metric_cards["model"].config(
                text=type(self._bm()).__name__ if False else "See log")
        elif results.get("task") == "Regression":
            self._metric_cards["metric1"].config(
                text=f"R²={results['r2']:.4f}", fg=C["info"])
            self._metric_cards["metric2"].config(
                text=f"MAE={results['mae']:.4f}", fg=C["muted"])
        else:
            self._metric_cards["metric1"].config(
                text=f"Best K={results['best_k']}", fg=C["warn"])
            self._metric_cards["metric2"].config(
                text=f"Sil={results['silhouette']:.4f}", fg=C["muted"])

        messagebox.showinfo("✅ Complete",
                            f"Task: {task_type}\n\nSee the Model and Visualize pages.")

    def _bm(self): return None   # placeholder

    def _on_error(self, msg):
        self._running = False
        self._run_btn.config(state="normal")
        self._status_lbl.config(text="● Error", fg=C["error"])
        for k, w in self._step_w.items():
            if w["state"] == "running":
                w["icon"].config(text=STEP_ICONS["error"], fg=STEP_COLORS["error"])
                w["name"].config(fg=STEP_COLORS["error"])
        self._log_msg(f"\n❌ {msg}")
        messagebox.showerror("Pipeline Error", msg)

    # ── log ──────────────────────────────────────────────────────────────────

    def _log_msg(self, msg: str):
        self._log_text.config(state="normal")
        tag = "dim"
        if any(x in msg for x in ("✅","🎉")):        tag = "success"
        elif any(x in msg for x in ("❌","Error","Traceback")): tag = "error"
        elif "⚠️" in msg:                              tag = "warn"
        elif any(x in msg for x in ("📂","🔧","🤖","📈","🏆","🎯","⚙️","📊")):
            tag = "header"
        elif msg.strip().startswith(("CV=","K=","Best","Acc","MAE","MSE","R²","Feat")):
            tag = "info"
        self._log_text.insert("end", msg + "\n", tag)
        self._log_text.see("end")
        self._log_text.config(state="disabled")

    def _clear_log(self):
        self._log_text.config(state="normal")
        self._log_text.delete("1.0", "end")
        self._log_text.config(state="disabled")
        self._reset_steps()
        self._ovr_bar["value"] = 0
        self._ovr_pct.config(text="0%")

    # ── plots ────────────────────────────────────────────────────────────────

    def _add_plot(self, fig, title):
        self._plots.append((fig, title))
        self._plot_idx = len(self._plots) - 1
        self._show_current_plot()
        # also switch to visualize if not already there
        # (but don't forcibly switch during model run, user can navigate)

    def _show_current_plot(self):
        if not self._plots: return
        self._clear_canvas()
        fig, title = self._plots[self._plot_idx]
        self._plot_title.config(text=title)
        self._plot_counter.config(
            text=f"{self._plot_idx+1} / {len(self._plots)}")
        cv = FigureCanvasTkAgg(fig, master=self._canvas_frame)
        cv.draw()
        cv.get_tk_widget().pack(fill="both", expand=True)
        tb = NavigationToolbar2Tk(cv, self._canvas_frame)
        tb.update()

    def _clear_canvas(self):
        for w in self._canvas_frame.winfo_children():
            w.destroy()

    def _prev_plot(self):
        if self._plots and self._plot_idx > 0:
            self._plot_idx -= 1
            self._show_current_plot()

    def _next_plot(self):
        if self._plots and self._plot_idx < len(self._plots) - 1:
            self._plot_idx += 1
            self._show_current_plot()


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    root = tk.Tk()
    App(root)
    root.mainloop()

if __name__ == "__main__":
    main()
