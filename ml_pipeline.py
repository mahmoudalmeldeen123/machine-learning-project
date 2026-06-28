"""
ml_pipeline.py  –  Core ML logic
Smart per-column imputation + selectable preprocessing steps.
Callbacks: log_callback(str), plot_callback(fig,title), step_callback(key,pct)
"""

import warnings, traceback
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.model_selection   import train_test_split, cross_val_score, GridSearchCV, KFold
from sklearn.impute             import KNNImputer, SimpleImputer
from sklearn.experimental       import enable_iterative_imputer          # noqa
from sklearn.impute             import IterativeImputer
from sklearn.preprocessing      import LabelEncoder, StandardScaler, RobustScaler, OrdinalEncoder
from sklearn.ensemble           import (RandomForestClassifier, RandomForestRegressor,
                                        GradientBoostingClassifier, GradientBoostingRegressor)
from sklearn.feature_selection  import SelectFromModel
from sklearn.linear_model       import LogisticRegression, LinearRegression
from sklearn.neighbors          import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm                import SVC
from sklearn.naive_bayes        import GaussianNB
from sklearn.cluster            import KMeans
from sklearn.tree               import DecisionTreeClassifier
from sklearn.metrics            import (accuracy_score, classification_report,
                                        confusion_matrix, mean_squared_error,
                                        mean_absolute_error, r2_score, silhouette_score)
try:
    from imblearn.over_sampling  import SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    IMBLEARN_OK = True
except ImportError:
    IMBLEARN_OK = False


# ── step registry ────────────────────────────────────────────────────────────
PIPELINE_STEPS = [
    ("load",     "Load Dataset",        5),
    ("task",     "Detect Task Type",   10),
    ("impute",   "Smart Imputation",   25),
    ("encode",   "Encode Features",    38),
    ("balance",  "Balance Classes",    48),
    ("scale",    "Scale Features",     58),
    ("select",   "Feature Selection",  68),
    ("train_cv", "Cross-Validate",     82),
    ("tune",     "Tune Hyperparams",   92),
    ("evaluate", "Evaluate & Plot",   100),
]

# imputation strategy names
IMPUTE_STRATEGIES = {
    "numeric"     : ["Auto (Smart)", "Mean", "Median", "KNN", "Iterative (MICE)", "Constant (0)", "Drop Column"],
    "categorical" : ["Auto (Smart)", "Mode", "Constant ('Unknown')", "Drop Column"],
}


# ─────────────────────────────────────────────────────────────────────────────
class MLPipeline:

    def __init__(self, log_callback=None, plot_callback=None, step_callback=None):
        self._log  = log_callback  or print
        self._plot = plot_callback or (lambda f, t: plt.show())
        self._step = step_callback or (lambda k, p: None)

        self.df            = None
        self.task_type     = None
        self.target_col    = None
        self.X = self.y    = None
        self.X_selected    = None
        self.best_model    = None
        self.cv_results    = {}
        self.results       = {}
        # preprocessing config (set externally before run())
        self.preprocess_cfg = {
            "do_impute"       : True,
            "num_strategy"    : "Auto (Smart)",   # see IMPUTE_STRATEGIES
            "cat_strategy"    : "Auto (Smart)",
            "do_encode"       : True,
            "do_balance"      : True,
            "do_scale"        : True,
            "do_select"       : True,
            "drop_high_null"  : True,   # drop cols >60% missing
            "null_threshold"  : 60,
        }

    # ── public ───────────────────────────────────────────────────────────────

    def run(self, file_path: str, target_col) -> dict:
        try:
            self._load(file_path)
            self._detect_task(target_col)
            self._preprocess()
            self._train()
            self._step("evaluate", 100)
            self._log("\n🎉 Pipeline Completed Successfully!")
            return self.results
        except Exception as e:
            self._log(f"\n❌ Error: {e}")
            self._log(traceback.format_exc())
            raise

    @staticmethod
    def peek(file_path: str):
        """Read headers + 500 rows. Returns (info_df, shape, col_analysis)."""
        if file_path.lower().endswith(".csv"):
            df = pd.read_csv(file_path, nrows=500)
        else:
            df = pd.read_excel(file_path, nrows=500)

        rows = []
        for col in df.columns:
            s       = df[col]
            is_num  = pd.api.types.is_numeric_dtype(s)
            null_pct = round(s.isna().mean() * 100, 1)
            nuniq    = s.nunique()
            skew     = round(float(s.dropna().skew()), 2) if is_num and len(s.dropna()) > 2 else None

            # recommendation
            if null_pct > 60:
                rec = "⚠️ High nulls – consider drop"
            elif is_num and skew is not None and abs(skew) > 1:
                rec = "📐 Skewed → suggest Median"
            elif is_num:
                rec = "📊 Normal-ish → suggest Mean"
            elif nuniq <= 2:
                rec = "🔘 Binary categorical"
            elif nuniq <= 20:
                rec = "🏷️ Low-cardinality categorical"
            else:
                rec = "🔤 High-cardinality text"

            rows.append({
                "column"  : col,
                "dtype"   : str(s.dtype),
                "nunique" : nuniq,
                "null%"   : null_pct,
                "skewness": skew if skew is not None else "─",
                "rec"     : rec,
            })
        return pd.DataFrame(rows), df.shape

    # ── load ─────────────────────────────────────────────────────────────────

    def _load(self, fp):
        self._step("load", 2)
        self._log("📂 Loading dataset…")
        self.df = pd.read_csv(fp) if fp.lower().endswith(".csv") else pd.read_excel(fp)
        self._step("load", 5)
        self._log(f"✅ {self.df.shape[0]:,} rows × {self.df.shape[1]} columns")

    # ── task detection ────────────────────────────────────────────────────────

    def _detect_task(self, target_col):
        self._step("task", 7)
        self.target_col = target_col or None
        if self.target_col is None:
            self.task_type = "Unsupervised"
        elif (self.df[self.target_col].dtype == "object" or
              self.df[self.target_col].nunique() <= 10):
            self.task_type = "Classification"
        else:
            self.task_type = "Regression"
        self._step("task", 10)
        self._log(f"🎯 Task: {self.task_type}")

    # ── preprocessing ────────────────────────────────────────────────────────

    def _preprocess(self):
        cfg = self.preprocess_cfg
        df  = self.df.copy()
        self._log("\n🔧 Preprocessing…")

        # 0. Drop high-null columns
        if cfg["do_impute"] and cfg["drop_high_null"]:
            thresh = cfg["null_threshold"]
            bad = [c for c in df.columns
                   if c != self.target_col
                   and df[c].isna().mean() * 100 > thresh]
            if bad:
                df.drop(columns=bad, inplace=True)
                self._log(f"   🗑  Dropped {len(bad)} high-null column(s): {bad}")

        # 1. Smart imputation
        if cfg["do_impute"]:
            self._step("impute", 12)
            df = self._impute(df, cfg["num_strategy"], cfg["cat_strategy"])
            self._step("impute", 25)

        # 2. Encode
        if cfg["do_encode"]:
            self._step("encode", 28)
            df = self._encode(df)
            self._step("encode", 38)

        # 3. Split X/y
        X, y = self._split_xy(df)

        # 4. Balance
        if cfg["do_balance"] and self.task_type == "Classification":
            self._step("balance", 41)
            X, y = self._balance(X, y)
            self._step("balance", 48)

        # 5. Scale
        if cfg["do_scale"]:
            self._step("scale", 51)
            X = self._scale(X)
            self._step("scale", 58)
        else:
            X = pd.DataFrame(X, columns=X.columns) if isinstance(X, pd.DataFrame) else X

        # 6. Feature selection
        if cfg["do_select"] and self.task_type != "Unsupervised":
            self._step("select", 62)
            X_sel = self._select(X, y)
            self._step("select", 68)
        else:
            X_sel = X.values if isinstance(X, pd.DataFrame) else X

        self.X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.y = y
        self.X_selected = X_sel
        self._log("✅ Preprocessing done")

    # ── imputation ────────────────────────────────────────────────────────────

    def _impute(self, df: pd.DataFrame, num_strat: str, cat_strat: str) -> pd.DataFrame:
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        cat_cols = df.select_dtypes(include="object").columns.tolist()

        # ── numeric ──
        num_missing = [c for c in num_cols if df[c].isna().any()]
        for col in num_missing:
            s        = df[col]
            null_pct = s.isna().mean() * 100
            skew     = abs(float(s.dropna().skew())) if len(s.dropna()) > 2 else 0

            chosen = num_strat
            if chosen == "Auto (Smart)":
                if null_pct > 40:
                    chosen = "Iterative (MICE)"
                elif skew > 1.0:
                    chosen = "Median"
                else:
                    chosen = "Mean"

            if chosen == "Mean":
                df[col] = s.fillna(s.mean())
            elif chosen == "Median":
                df[col] = s.fillna(s.median())
            elif chosen == "KNN":
                df[[col]] = KNNImputer(n_neighbors=5).fit_transform(df[[col]])
            elif chosen == "Iterative (MICE)":
                num_block = df[num_cols].copy()
                imputed   = IterativeImputer(random_state=42, max_iter=10).fit_transform(num_block)
                df[num_cols] = imputed
                break   # imputed all numeric at once
            elif chosen == "Constant (0)":
                df[col] = s.fillna(0)
            elif chosen == "Drop Column":
                df.drop(columns=[col], inplace=True)
                self._log(f"   🗑  Dropped numeric column '{col}' (too many nulls)")
                continue

            self._log(f"   ✅ [{col}] numeric null={null_pct:.1f}% → {chosen}")

        # ── categorical ──
        cat_missing = [c for c in cat_cols if df[c].isna().any()]
        for col in cat_missing:
            s        = df[col]
            null_pct = s.isna().mean() * 100
            nuniq    = s.nunique()

            chosen = cat_strat
            if chosen == "Auto (Smart)":
                chosen = "Mode" if nuniq <= 20 else "Constant ('Unknown')"

            if chosen == "Mode":
                df[col] = s.fillna(s.mode()[0] if not s.mode().empty else "Unknown")
            elif chosen == "Constant ('Unknown')":
                df[col] = s.fillna("Unknown")
            elif chosen == "Drop Column":
                df.drop(columns=[col], inplace=True)
                self._log(f"   🗑  Dropped categorical column '{col}'")
                continue

            self._log(f"   ✅ [{col}] cat null={null_pct:.1f}% → {chosen}")

        return df

    # ── encoding ─────────────────────────────────────────────────────────────

    def _encode(self, df: pd.DataFrame) -> pd.DataFrame:
        cat_cols = df.select_dtypes(include="object").columns.tolist()
        self._label_encoders = {}
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self._label_encoders[col] = le
        if cat_cols:
            self._log(f"   ✅ Encoded {len(cat_cols)} categorical column(s)")
        return df

    # ── split ────────────────────────────────────────────────────────────────

    def _split_xy(self, df):
        tc = self.target_col
        if tc and tc in df.columns:
            return df.drop(columns=[tc]), df[tc]
        return df.copy(), None

    # ── balance ───────────────────────────────────────────────────────────────

    def _balance(self, X, y):
        counts = y.value_counts()
        ratio  = counts.min() / counts.max()
        self._log(f"   Imbalance ratio: {ratio:.3f}")
        if ratio < 0.5:
            self._log("   ⚠️  Imbalanced dataset")
            if IMBLEARN_OK:
                if len(y) < 1000:
                    X, y = SMOTE(random_state=42).fit_resample(X, y)
                    self._log("   ✅ SMOTE applied")
                else:
                    X, y = RandomUnderSampler(random_state=42).fit_resample(X, y)
                    self._log("   ✅ Undersampling applied")
            else:
                self._log("   ⚠️  imbalanced-learn not installed")
        return X, y

    # ── scale ────────────────────────────────────────────────────────────────

    def _scale(self, X):
        out_c = tot_c = 0
        for col in X.select_dtypes(include=np.number).columns:
            q1, q3 = X[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            out_c += ((X[col] < q1 - 1.5*iqr) | (X[col] > q3 + 1.5*iqr)).sum()
            tot_c += len(X[col])
        ratio = out_c / tot_c if tot_c else 0
        scaler = RobustScaler() if ratio > 0.05 else StandardScaler()
        self._log(f"   Using {type(scaler).__name__} (outlier ratio={ratio:.3f})")
        return pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    # ── feature selection ────────────────────────────────────────────────────

    def _select(self, X, y):
        ModelCls = (RandomForestClassifier if self.task_type == "Classification"
                    else RandomForestRegressor)
        m = ModelCls(n_estimators=150, random_state=42)
        m.fit(X, y)
        sel   = SelectFromModel(m, prefit=True)
        X_sel = sel.transform(X)
        self._log(f"   Features: {X.shape[1]} → {X_sel.shape[1]} selected")
        return X_sel

    # ── training ─────────────────────────────────────────────────────────────

    def _train(self):
        self._log("\n🤖 Training…")
        if self.task_type == "Unsupervised":
            self._unsupervised()
            return

        X_tr, X_te, y_tr, y_te = train_test_split(
            self.X_selected, self.y, test_size=0.2, random_state=42)
        kf     = KFold(n_splits=5, shuffle=True, random_state=42)
        models = self._models()

        self._step("train_cv", 72)
        cv = {}
        for name, model in models.items():
            sc = cross_val_score(model, X_tr, y_tr, cv=kf, n_jobs=-1)
            cv[name] = sc.mean()
            self._log(f"   {name:36s} CV={sc.mean():.4f} ±{sc.std():.4f}")

        self.cv_results = cv
        self._step("train_cv", 82)
        best_name = max(cv, key=cv.get)
        self._log(f"\n🏆 Best: {best_name}  (CV={cv[best_name]:.4f})")

        self._step("tune", 85)
        bm = self._tune(best_name, models[best_name], X_tr, y_tr)
        self._step("tune", 92)

        bm.fit(X_tr, y_tr)
        y_pred = bm.predict(X_te)
        self.best_model = bm

        self._step("evaluate", 95)
        self._evaluate(y_te, y_pred)
        self._plot_cv()
        self._plot_results(y_te, y_pred)
        self._plot_importance()

    def _models(self):
        if self.task_type == "Classification":
            return {
                "Logistic Regression" : LogisticRegression(max_iter=1000, random_state=42),
                "Decision Tree"       : DecisionTreeClassifier(random_state=42),
                "Random Forest"       : RandomForestClassifier(random_state=42),
                "KNN"                 : KNeighborsClassifier(),
                "SVM"                 : SVC(random_state=42),
                "Naive Bayes"         : GaussianNB(),
                "Gradient Boosting"   : GradientBoostingClassifier(random_state=42),
            }
        return {
            "Linear Regression"           : LinearRegression(),
            "Random Forest Regressor"     : RandomForestRegressor(random_state=42),
            "KNN Regressor"               : KNeighborsRegressor(),
            "Gradient Boosting Regressor" : GradientBoostingRegressor(random_state=42),
        }

    def _tune(self, name, model, X_tr, y_tr):
        grids = {
            "Random Forest"               : {"n_estimators":[100,200],"max_depth":[None,5,10]},
            "KNN"                         : {"n_neighbors":[3,5,7,9],"weights":["uniform","distance"]},
            "SVM"                         : {"C":[0.1,1,10],"kernel":["linear","rbf"]},
            "Gradient Boosting"           : {"n_estimators":[100,200],"learning_rate":[0.01,0.1,0.2]},
            "Random Forest Regressor"     : {"n_estimators":[100,200],"max_depth":[None,5,10]},
            "KNN Regressor"               : {"n_neighbors":[3,5,7]},
            "Gradient Boosting Regressor" : {"n_estimators":[100,200],"learning_rate":[0.01,0.1]},
        }
        pg = grids.get(name, {})
        if pg:
            self._log("   ⚙️  Tuning…")
            gs = GridSearchCV(model, pg, cv=5, n_jobs=-1)
            gs.fit(X_tr, y_tr)
            self._log(f"   Best params: {gs.best_params_}")
            return gs.best_estimator_
        return model

    def _unsupervised(self):
        X = self.X_selected
        self._step("train_cv", 70)
        sil = {}
        for k in range(2, 11):
            km    = KMeans(n_clusters=k, random_state=42, n_init=10)
            lbls  = km.fit_predict(X)
            score = silhouette_score(X, lbls)
            sil[k] = score
            self._log(f"   K={k:2d}  Silhouette={score:.4f}")

        best_k = max(sil, key=sil.get)
        self._step("train_cv", 82)
        self._log(f"\n🏆 Best K={best_k}")

        km_f  = KMeans(n_clusters=best_k, random_state=42, n_init=10)
        lbls  = km_f.fit_predict(X)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(list(sil.keys()), list(sil.values()), color="#7c3aed", edgecolor="white")
        ax.axvline(best_k, color="#f59e0b", lw=2, linestyle="--", label=f"Best K={best_k}")
        ax.set_xlabel("K"); ax.set_ylabel("Silhouette")
        ax.set_title("Silhouette Scores", fontsize=13, fontweight="bold")
        ax.legend(); plt.tight_layout()
        self._plot(fig, "Silhouette Scores")

        fig, ax = plt.subplots(figsize=(7, 5))
        sc = ax.scatter(X[:, 0], X[:, 1], c=lbls, cmap="tab10", alpha=0.7, s=20)
        plt.colorbar(sc, ax=ax, label="Cluster")
        ax.set_title(f"KMeans (K={best_k})", fontsize=13, fontweight="bold")
        plt.tight_layout()
        self._plot(fig, "Clustering Result")

        self.results = {"task":"Unsupervised","best_k":best_k,"silhouette":sil[best_k]}

    # ── evaluation & plots ────────────────────────────────────────────────────

    def _evaluate(self, y_test, y_pred):
        if self.task_type == "Classification":
            acc = accuracy_score(y_test, y_pred)
            self._log(f"\n📈 Accuracy: {acc:.4f}")
            self._log(f"\n{classification_report(y_test, y_pred)}")
            self.results = {"task":"Classification","accuracy":acc}
        else:
            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            r2  = r2_score(y_test, y_pred)
            self._log(f"\n📈 MAE={mae:.4f}  MSE={mse:.4f}  R²={r2:.4f}")
            self.results = {"task":"Regression","mae":mae,"mse":mse,"r2":r2}

    def _plot_cv(self):
        names  = list(self.cv_results.keys())
        scores = list(self.cv_results.values())
        best   = max(scores)
        colors = ["#10b981" if s == best else "#7c3aed" for s in scores]
        fig, ax = plt.subplots(figsize=(10, max(4, len(names)*0.6)))
        bars = ax.barh(names, scores, color=colors, edgecolor="white", height=0.55)
        for bar, s in zip(bars, scores):
            ax.text(bar.get_width()+0.002, bar.get_y()+bar.get_height()/2,
                    f"{s:.4f}", va="center", fontsize=9)
        ax.set_xlim(0, max(scores)*1.12)
        ax.set_xlabel("CV Score")
        ax.set_title("Model Comparison", fontsize=13, fontweight="bold")
        plt.tight_layout()
        self._plot(fig, "Model Comparison")

    def _plot_results(self, y_test, y_pred):
        if self.task_type == "Classification":
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, linewidths=0.5)
            ax.set_title("Confusion Matrix", fontsize=13, fontweight="bold")
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
            plt.tight_layout(); self._plot(fig, "Confusion Matrix")
        else:
            res = np.array(y_test) - np.array(y_pred)
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            sns.histplot(res, kde=True, ax=axes[0], color="#7c3aed")
            axes[0].set_title("Residuals Distribution")
            axes[1].scatter(y_pred, res, alpha=0.4, color="#7c3aed", s=15)
            axes[1].axhline(0, color="#ef4444", lw=1.5, ls="--")
            axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("Residual")
            axes[1].set_title("Residuals vs Predicted")
            fig.suptitle("Regression Diagnostics", fontsize=13, fontweight="bold")
            plt.tight_layout(); self._plot(fig, "Regression Diagnostics")

    def _plot_importance(self):
        if not hasattr(self.best_model, "feature_importances_"):
            return
        imp   = self.best_model.feature_importances_
        names = list(self.X.columns)[:len(imp)]
        order = np.argsort(imp)
        fig, ax = plt.subplots(figsize=(10, max(4, len(names)*0.38)))
        ax.barh([names[i] for i in order], [imp[i] for i in order],
                color="#7c3aed", edgecolor="white")
        ax.set_xlabel("Importance")
        ax.set_title("Feature Importance", fontsize=13, fontweight="bold")
        plt.tight_layout(); self._plot(fig, "Feature Importance")

    # ── EDA plots (called separately from GUI) ────────────────────────────────

    def run_eda(self, file_path: str):
        """Standalone EDA – call from Visualisation page."""
        if file_path.lower().endswith(".csv"):
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)

        num_df   = df.select_dtypes(include=np.number)
        num_cols = num_df.columns.tolist()

        # missing values
        mv = df.isna().sum()
        mv = mv[mv > 0]
        if len(mv):
            pct = (mv / len(df) * 100).sort_values()
            fig, ax = plt.subplots(figsize=(10, 4))
            pct.plot(kind="barh", ax=ax, color="#7c3aed")
            ax.set_title("Missing Values (%)", fontsize=13, fontweight="bold")
            plt.tight_layout(); self._plot(fig, "Missing Values")

        # correlation
        if num_df.shape[1] > 1:
            fig, ax = plt.subplots(figsize=(max(8, len(num_cols)),
                                            max(6, len(num_cols)-2)))
            sns.heatmap(num_df.corr(), annot=True, fmt=".2f",
                        cmap="coolwarm", linewidths=0.4, ax=ax)
            ax.set_title("Correlation Heatmap", fontsize=13, fontweight="bold")
            plt.tight_layout(); self._plot(fig, "Correlation Heatmap")

        # distributions
        if num_cols:
            n = len(num_cols); nc = min(3, n); nr = (n+nc-1)//nc
            fig, axes = plt.subplots(nr, nc, figsize=(5*nc, 3.5*nr), squeeze=False)
            flat = axes.flatten()
            for i, col in enumerate(num_cols):
                sns.histplot(df[col].dropna(), kde=True, ax=flat[i], color="#7c3aed")
                flat[i].set_title(col, fontsize=10)
            for j in range(i+1, len(flat)): flat[j].set_visible(False)
            fig.suptitle("Distributions", fontsize=13, fontweight="bold")
            plt.tight_layout(); self._plot(fig, "Distributions")

            # boxplots
            fig, axes = plt.subplots(nr, nc, figsize=(5*nc, 3.5*nr), squeeze=False)
            flat = axes.flatten()
            for i, col in enumerate(num_cols):
                sns.boxplot(x=df[col].dropna(), ax=flat[i], color="#7c3aed")
                flat[i].set_title(col, fontsize=10)
            for j in range(i+1, len(flat)): flat[j].set_visible(False)
            fig.suptitle("Boxplots", fontsize=13, fontweight="bold")
            plt.tight_layout(); self._plot(fig, "Boxplots")

        self._log("✅ EDA Complete")
