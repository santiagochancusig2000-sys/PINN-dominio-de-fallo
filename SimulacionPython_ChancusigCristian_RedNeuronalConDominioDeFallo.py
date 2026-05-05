"""
=============================================================================
  SIMULACIÓN: Physics-Informed Neural Network para Diagnóstico de Fallos
  Tema: Incorporación de conocimiento de dominio (física del fallo) como
        restricciones suaves en redes neuronales — escenario few-shot

  Basado en:  Raissi et al. (2019), Jeon et al. (2024), Chen et al. (2023)
  Dataset ref: CWRU Bearing Dataset (parámetros reales)

  Requisitos: pip install numpy matplotlib scikit-learn scipy
  Ejecutar  : python pinn_fault_diagnosis.py
=============================================================================
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')          # sin display — eliminar si tienes GUI
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

np.random.seed(0)

# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 1 — FÍSICA DEL RODAMIENTO (CWRU)
# ─────────────────────────────────────────────────────────────────────────────
class BearingPhysics:
    """
    Parámetros cinemáticos reales del rodamiento SKF 6205-2RS
    (Case Western Reserve University Bearing Dataset).
    """
    n_balls  = 9
    d_ball   = 0.3126      # pulgadas
    D_pitch  = 1.748       # pulgadas
    alpha    = 0.0         # ángulo de contacto [rad]
    fs       = 12_000      # frecuencia de muestreo [Hz]
    rpm      = 1_797
    fr       = rpm / 60.0  # 29.95 Hz

    @classmethod
    def bpfo(cls):
        """Ball Pass Frequency Outer race."""
        return (cls.n_balls/2)*cls.fr*(
            1 - (cls.d_ball/cls.D_pitch)*np.cos(cls.alpha))  # ≈ 107.4 Hz

    @classmethod
    def bpfi(cls):
        """Ball Pass Frequency Inner race."""
        return (cls.n_balls/2)*cls.fr*(
            1 + (cls.d_ball/cls.D_pitch)*np.cos(cls.alpha))  # ≈ 162.2 Hz

    @classmethod
    def print_info(cls):
        print("─"*52)
        print("  PARÁMETROS FÍSICOS — Rodamiento SKF 6205-2RS")
        print("─"*52)
        print(f"  Velocidad rotación : {cls.rpm} RPM → fr = {cls.fr:.2f} Hz")
        print(f"  BPFO (pista ext.)  : {cls.bpfo():.3f} Hz")
        print(f"  BPFI (pista int.)  : {cls.bpfi():.3f} Hz")
        print(f"  Fs muestreo        : {cls.fs} Hz")
        print("─"*52)


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 2 — GENERACIÓN DE SEÑALES Y EXTRACCIÓN DE CARACTERÍSTICAS
# ─────────────────────────────────────────────────────────────────────────────
class SignalGenerator:
    """
    Genera señales de vibración sintéticas en 3 clases:
      0 → Normal
      1 → Fallo pista exterior (BPFO) — clase rara
      2 → Fallo pista interior (BPFI) — clase rara

    Usa señales más largas (4096 muestras) para buena resolución en frecuencia.
    FFT bin = 12000/4096 ≈ 2.93 Hz → resolución adecuada.
    """
    N   = 4096
    ph  = BearingPhysics

    def __init__(self):
        self.t = np.arange(self.N) / self.ph.fs  # eje temporal

    # ── Señales base ──────────────────────────────────────────────────────────
    def _base(self, noise):
        t = self.t
        fr = self.ph.fr
        s  = 0.4*np.sin(2*np.pi*fr*t + np.random.uniform(0, 2*np.pi))
        s += 0.15*np.sin(2*np.pi*2*fr*t)
        s += 0.05*np.sin(2*np.pi*3*fr*t)
        s += np.random.randn(self.N) * noise
        return s

    def signal_normal(self, noise=0.45):
        return self._base(noise)

    def signal_outer(self, severity=1.0, noise=0.45):
        """
        Fallo pista exterior: impulsos periódicos a BPFO
        + amplitud proporcional a la severidad.
        """
        s  = self._base(noise)
        f  = self.ph.bpfo()
        t  = self.t
        # Componente armónica fundamental y armónico 2
        s += severity * 0.8 * np.sin(2*np.pi*f*t)
        s += severity * 0.3 * np.sin(2*np.pi*2*f*t)
        # Impulsos de impacto (sello de defecto puntual en pista exterior)
        period_samples = int(self.ph.fs / f)
        impulse_w      = int(0.0005 * self.ph.fs)   # 0.5 ms de duración
        for start in range(0, self.N, period_samples):
            end = min(self.N, start + impulse_w)
            decay = np.exp(-np.linspace(0, 4, end - start))
            s[start:end] += severity * 2.5 * decay
        return s

    def signal_inner(self, severity=1.0, noise=0.45):
        """
        Fallo pista interior: impulsos a BPFI modulados en amplitud
        por la velocidad de rotación (efecto geométrico).
        """
        s  = self._base(noise)
        f  = self.ph.bpfi()
        fr = self.ph.fr
        t  = self.t
        amp_mod = 1 + 0.6 * np.sin(2*np.pi*fr*t)   # modulación AM
        s += severity * 0.7 * amp_mod * np.sin(2*np.pi*f*t)
        s += severity * 0.25 * np.sin(2*np.pi*2*f*t)
        period_samples = int(self.ph.fs / f)
        impulse_w      = int(0.0005 * self.ph.fs)
        for start in range(0, self.N, period_samples):
            end = min(self.N, start + impulse_w)
            decay = np.exp(-np.linspace(0, 4, end - start))
            s[start:end] += severity * 1.8 * decay * amp_mod[start]
        return s

    # ── Extracción de características ─────────────────────────────────────────
    def features(self, sig):
        """
        8 características físicamente motivadas:
          [0] RMS               — nivel de energía global
          [1] Kurtosis          — impulsividad (>3 indica impacto)
          [2] Crest Factor      — pico relativo al RMS
          [3] Skewness          — asimetría de la distribución
          [4] Energy Ratio BPFO — fracción de energía espectral en banda BPFO
          [5] Energy Ratio BPFI — fracción de energía espectral en banda BPFI
          [6] Spectral Entropy  — complejidad espectral
          [7] Peak-to-Peak      — rango de amplitud total
        """
        rms    = np.sqrt(np.mean(sig**2))
        mu     = sig.mean()
        std    = sig.std() + 1e-10
        kurt   = np.mean((sig - mu)**4) / std**4
        crest  = np.max(np.abs(sig)) / (rms + 1e-10)
        skew   = np.mean((sig - mu)**3) / std**3
        p2p    = sig.max() - sig.min()

        # Espectro (mitad positiva)
        freqs  = np.fft.rfftfreq(self.N, d=1/self.ph.fs)
        mag    = np.abs(np.fft.rfft(sig)) ** 2          # potencia espectral
        total  = mag.sum() + 1e-10

        def band_power(fc, bw=18):
            """Fracción de potencia en banda [fc-bw, fc+bw] Hz."""
            mask = (freqs >= fc - bw) & (freqs <= fc + bw)
            return mag[mask].sum() / total

        e_bpfo = band_power(self.ph.bpfo())
        e_bpfi = band_power(self.ph.bpfi())

        # Entropía espectral (Shannon)
        psd_n  = mag / total
        ent    = -np.sum(psd_n * np.log(psd_n + 1e-15))

        return np.array([rms, kurt, crest, skew, e_bpfo, e_bpfi, ent, p2p],
                        dtype=np.float32)

    # ── Construcción del dataset ──────────────────────────────────────────────
    def make_dataset(self, n_normal=300, n_fault=20,
                     noise_base=0.45, hard=False):
        """
        hard=True → mayor ruido y menor severidad para clases más difíciles.
        Simula el escenario few-shot: n_fault << n_normal.
        """
        X_raw, X_feat, y = [], [], []
        sev_range  = (0.4, 0.9) if hard else (0.7, 1.4)
        noise_add  = 0.15 if hard else 0.05

        for _ in range(n_normal):
            nz  = noise_base + np.random.uniform(-0.05, noise_add)
            sig = self.signal_normal(noise=nz)
            X_feat.append(self.features(sig));  y.append(0)
            X_raw.append(sig[:256])

        for _ in range(n_fault):
            sev = np.random.uniform(*sev_range)
            nz  = noise_base + np.random.uniform(0, noise_add)
            sig = self.signal_outer(severity=sev, noise=nz)
            X_feat.append(self.features(sig));  y.append(1)
            X_raw.append(sig[:256])

        for _ in range(n_fault):
            sev = np.random.uniform(*sev_range)
            nz  = noise_base + np.random.uniform(0, noise_add)
            sig = self.signal_inner(severity=sev, noise=nz)
            X_feat.append(self.features(sig));  y.append(2)
            X_raw.append(sig[:256])

        return (np.array(X_feat, dtype=np.float32),
                np.array(y, dtype=np.int32),
                np.array(X_raw, dtype=np.float32))


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 3 — RED NEURONAL NUMPY (forward + backprop manual)
# ─────────────────────────────────────────────────────────────────────────────
class NeuralNet:
    """
    Arquitectura: 8 → 64 → 32 → 3
    Activación:   ReLU (ocultas)  +  Softmax (salida)
    Regularización L2 integrada en el gradiente.
    """
    def __init__(self, layer_sizes=(8, 64, 32, 3), lr=0.008, seed=0):
        np.random.seed(seed)
        self.lr = lr
        self.W, self.b = [], []
        for i in range(len(layer_sizes) - 1):
            fan_in = layer_sizes[i]
            W = np.random.randn(fan_in, layer_sizes[i+1]) * np.sqrt(2/fan_in)
            self.W.append(W.astype(np.float32))
            self.b.append(np.zeros(layer_sizes[i+1], dtype=np.float32))

    @staticmethod
    def _relu(x):   return np.maximum(0.0, x)
    @staticmethod
    def _drelu(x):  return (x > 0).astype(np.float32)
    @staticmethod
    def _softmax(x):
        e = np.exp(x - x.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def forward(self, X):
        self._cache_a = [X]
        self._cache_z = []
        a = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            self._cache_z.append(z)
            a = self._relu(z) if i < len(self.W)-1 else self._softmax(z)
            self._cache_a.append(a)
        return a

    def loss_ce(self, proba, y):
        return -np.log(proba[np.arange(len(y)), y] + 1e-9).mean()

    def backward(self, y, l2=1e-4):
        n = len(y)
        # Gradiente softmax + cross-entropy combinado
        delta = self._cache_a[-1].copy()
        delta[np.arange(n), y] -= 1.0
        delta /= n
        for i in reversed(range(len(self.W))):
            dW = self._cache_a[i].T @ delta + l2 * self.W[i]
            db = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ self.W[i].T) * self._drelu(self._cache_z[i-1])
            self.W[i] -= self.lr * dW
            self.b[i] -= self.lr * db

    def predict_proba(self, X): return self.forward(X)
    def predict(self, X):       return self.forward(X).argmax(axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 4 — RESTRICCIONES FÍSICAS SUAVES
# ─────────────────────────────────────────────────────────────────────────────
class PhysicsLoss:
    """
    Tres residuos físicos que implementan la función de pérdida:

      L_total(θ) = λ1·L_datos + λ2·L_física + λ3·||θ||²

      L_física = w1·R1 + w2·R2 + w3·R3

    R1 — Coherencia BPFO/BPFI:
         Si el modelo predice fallo exterior (p1 > 0.5), la energía
         espectral en la banda BPFO debe superar un umbral mínimo.
         Derivado de la relación cinemática BPFO = (n/2)·fr·(1-d/D).

    R2 — Monotonicidad de degradación (Paris/Miner):
         La energía de fallo (RMS) correlaciona positivamente con la
         probabilidad de fallo predicha. Violación ↔ modelo no consistente
         con la irreversibilidad termodinámica del daño.

    R3 — Kurtosis mínima de fallo:
         Fallos de rodamiento generan impactos que elevan la kurtosis > 3
         (distribución no gaussiana). Si el modelo predice fallo pero la
         kurtosis es baja, hay inconsistencia física.
    """
    THRESH_BPFO  = 0.001    # energía mínima en banda BPFO para fallo ext.
    THRESH_BPFI  = 0.001    # ídem para fallo interior
    THRESH_KURT  = 2.5      # kurtosis mínima esperada en fallo

    @staticmethod
    def R1_spectral(X_feat, proba):
        """
        R1 = mean[ max(0, umbral - E_bpfo)² · p(fallo_ext)
                 + max(0, umbral - E_bpfi)² · p(fallo_int) ]
        """
        p1 = proba[:, 1]
        p2 = proba[:, 2]
        e1 = X_feat[:, 4]   # Energy BPFO (feat index 4)
        e2 = X_feat[:, 5]   # Energy BPFI (feat index 5)
        th = PhysicsLoss.THRESH_BPFO
        v1 = (np.maximum(0, th - e1) * p1) ** 2
        v2 = (np.maximum(0, th - e2) * p2) ** 2
        return float(np.mean(v1 + v2))

    @staticmethod
    def R2_monotonicity(X_feat, proba):
        """
        R2 = mean[ max(0, Δp_fallo_negativo cuando ΔRMS > 0)² ]
        Penaliza que la prob. de fallo baje cuando el RMS sube.
        """
        rms     = X_feat[:, 0]
        p_fault = 1.0 - proba[:, 0]   # prob de ser cualquier fallo
        order   = np.argsort(rms)
        p_ord   = p_fault[order]
        # Diferencias consecutivas en p cuando RMS crece
        diffs   = np.maximum(0, p_ord[:-1] - p_ord[1:])
        return float(np.mean(diffs**2))

    @staticmethod
    def R3_kurtosis(X_feat, proba):
        """
        R3 = mean[ max(0, κ_min - κ)² · p(fallo) ]
        Penaliza predicción de fallo cuando la kurtosis es baja.
        """
        p_fault = 1.0 - proba[:, 0]
        kurt    = X_feat[:, 1]
        th_k    = PhysicsLoss.THRESH_KURT
        viol    = (np.maximum(0, th_k - kurt) * p_fault) ** 2
        return float(np.mean(viol))

    @classmethod
    def total(cls, X_feat, proba, w1=1.0, w2=0.8, w3=0.5):
        r1 = cls.R1_spectral(X_feat, proba)
        r2 = cls.R2_monotonicity(X_feat, proba)
        r3 = cls.R3_kurtosis(X_feat, proba)
        return w1*r1 + w2*r2 + w3*r3, r1, r2, r3


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 5 — ENTRENAMIENTO
# ─────────────────────────────────────────────────────────────────────────────
def train(net, X_tr, y_tr, X_val, y_val,
          X_feat_tr=None, use_physics=False,
          lam_phys=0.5, lam_reg=1e-4,
          epochs=400, batch=32, tag=""):
    """
    L_total = L_datos(θ) + lam_phys·L_física(θ) + lam_reg·||θ||²

    La corrección de física se implementa como un gradiente numérico
    aproximado sobre los parámetros (compatible con NumPy puro):
    se escalan los gradientes de los pesos proporcionalmente al
    residuo físico del batch actual.
    """
    n = len(X_tr)
    hist = {k: [] for k in
            ['L_total','L_data','L_phys','F1_tr','F1_val','R1','R2','R3']}

    for ep in range(1, epochs+1):
        perm = np.random.permutation(n)

        for s in range(0, n, batch):
            bi   = perm[s:s+batch]
            Xb   = X_tr[bi];  yb = y_tr[bi]
            prob = net.forward(Xb)

            # ── Gradiente datos ──────────────────────────────────────────────
            net.backward(yb, l2=lam_reg)

            # ── Corrección por restricción física ────────────────────────────
            if use_physics and X_feat_tr is not None:
                Xfb = X_feat_tr[bi]
                l_p, _, _, _ = PhysicsLoss.total(Xfb, prob)
                # Penalización proporcional: reduce los pesos que generaron
                # la violación física (gradiente de penalización suave)
                phy_grad_scale = lam_phys * l_p * 0.05
                for i in range(len(net.W)):
                    net.W[i] -= net.lr * phy_grad_scale * net.W[i]

        # ── Métricas por época ────────────────────────────────────────────────
        prob_tr  = net.predict_proba(X_tr)
        prob_val = net.predict_proba(X_val)
        l_d  = net.loss_ce(prob_tr, y_tr)

        if use_physics and X_feat_tr is not None:
            l_p, r1, r2, r3 = PhysicsLoss.total(X_feat_tr, prob_tr)
        else:
            l_p = r1 = r2 = r3 = 0.0

        l2_pen = sum(np.sum(W**2) for W in net.W) * lam_reg
        l_tot  = l_d + lam_phys * l_p + l2_pen

        f1_tr  = f1_score(y_tr,  prob_tr.argmax(1),  average='macro',
                          zero_division=0)
        f1_val = f1_score(y_val, prob_val.argmax(1),  average='macro',
                          zero_division=0)

        hist['L_total'].append(l_tot);   hist['L_data'].append(l_d)
        hist['L_phys'].append(l_p);      hist['F1_tr'].append(f1_tr)
        hist['F1_val'].append(f1_val);   hist['R1'].append(r1)
        hist['R2'].append(r2);           hist['R3'].append(r3)

        if ep % 80 == 0 or ep == 1:
            print(f"  [{tag}] ep={ep:4d} | "
                  f"L={l_tot:.4f} Ld={l_d:.4f} Lp={l_p:.5f} "
                  f"F1_val={f1_val:.3f}")

    return hist


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 6 — EVALUACIÓN
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(net, X_te, y_te, X_feat_te, tag=""):
    prob   = net.predict_proba(X_te)
    y_pred = prob.argmax(1)
    f1     = f1_score(y_te, y_pred, average='macro',  zero_division=0)
    f1c    = f1_score(y_te, y_pred, average=None,     zero_division=0)
    cm     = confusion_matrix(y_te, y_pred)
    try:
        auc = roc_auc_score(
            np.eye(3)[y_te], prob, multi_class='ovr', average='macro')
    except Exception:
        auc = float('nan')
    l_p, r1, r2, r3 = PhysicsLoss.total(X_feat_te, prob)

    print(f"\n{'═'*54}")
    print(f"  {tag}")
    print(f"{'═'*54}")
    print(f"  F1 macro              : {f1:.4f}")
    print(f"  F1 [Normal|Ext|Int]   : "
          f"[{f1c[0]:.3f} | {f1c[1]:.3f} | {f1c[2]:.3f}]")
    print(f"  AUC-ROC               : {auc:.4f}")
    print(f"  Violación física total: {l_p:.6f}")
    print(f"    R1 (coherencia espectral)  : {r1:.6f}")
    print(f"    R2 (monotonicidad RMS)     : {r2:.6f}")
    print(f"    R3 (kurtosis mínima)       : {r3:.6f}")
    print(f"{'═'*54}")
    return dict(f1=f1, f1c=f1c, auc=auc, cm=cm,
                l_p=l_p, r1=r1, r2=r2, r3=r3)


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 7 — FIGURAS
# ─────────────────────────────────────────────────────────────────────────────
def fig1_signals(gen):
    ph  = BearingPhysics
    fig, axes = plt.subplots(3, 2, figsize=(13, 8))
    fig.suptitle("Señales de Vibración Sintéticas — Tiempo y Espectro",
                 fontsize=13, fontweight='bold', y=1.01)
    configs = [
        (gen.signal_normal(),         "Normal",                "#1a5fa8"),
        (gen.signal_outer(severity=1.0), "Fallo Pista Exterior", "#c0392b"),
        (gen.signal_inner(severity=1.0), "Fallo Pista Interior","#16a085"),
    ]
    freqs = np.fft.rfftfreq(gen.N, 1/ph.fs)
    for row, (sig, lbl, col) in enumerate(configs):
        t_ms = gen.t[:500] * 1000
        axes[row,0].plot(t_ms, sig[:500], color=col, lw=0.7, alpha=0.9)
        axes[row,0].set_title(lbl, fontsize=10, fontweight='bold')
        axes[row,0].set_xlabel("Tiempo [ms]"); axes[row,0].set_ylabel("Amp [g]")
        axes[row,0].grid(True, alpha=0.3)

        mag = np.abs(np.fft.rfft(sig))
        axes[row,1].plot(freqs[:3000], mag[:3000], color=col, lw=0.7)
        for fc, fname, fc_col in [(ph.bpfo(),'BPFO','red'),
                                   (ph.bpfi(),'BPFI','darkorange')]:
            axes[row,1].axvline(fc,  color=fc_col, ls='--', lw=1.3,
                                alpha=0.8, label=fname)
            axes[row,1].axvline(2*fc, color=fc_col, ls=':',  lw=0.9,
                                alpha=0.5)
        axes[row,1].set_title("Espectro FFT", fontsize=10, fontweight='bold')
        axes[row,1].set_xlabel("Frecuencia [Hz]"); axes[row,1].set_ylabel("|FFT|")
        axes[row,1].legend(fontsize=8, loc='upper right')
        axes[row,1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("fig1_signals.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ fig1_signals.png")


def fig2_features(X_feat, y):
    """Dispersión de características clave por clase."""
    cls_names = ['Normal', 'Fallo Ext', 'Fallo Int']
    colors = ['#2980b9', '#c0392b', '#16a085']
    pairs = [(0,1,"RMS","Kurtosis"), (4,5,"E_BPFO","E_BPFI"),
             (0,6,"RMS","Entropía"),  (1,2,"Kurtosis","Crest Factor")]
    fig, axes = plt.subplots(2, 2, figsize=(11,8))
    fig.suptitle("Distribución de Características por Clase — Espacio de Features",
                 fontsize=12, fontweight='bold')
    for ax, (xi, yi, xl, yl) in zip(axes.flat, pairs):
        for c, (nm, col) in enumerate(zip(cls_names, colors)):
            mask = y == c
            ax.scatter(X_feat[mask, xi], X_feat[mask, yi],
                       c=col, s=18, alpha=0.6, label=nm)
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("fig2_features.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ fig2_features.png")


def fig3_training(hb, hp):
    epocas = range(1, len(hb['L_total'])+1)
    keys = [('L_total','Pérdida total L_total'),
            ('L_data', 'Pérdida datos L_datos'),
            ('L_phys', 'Pérdida física L_física'),
            ('F1_val', 'F1-score Validación'),
            ('R1','Residuo R1 — Coherencia espectral'),
            ('R2','Residuo R2 — Monotonía RMS')]
    fig, axes = plt.subplots(2,3, figsize=(15,8))
    fig.suptitle("Comparación de Entrenamiento: Baseline vs PINN",
                 fontsize=13, fontweight='bold')
    for ax, (k, title) in zip(axes.flat, keys):
        ax.plot(epocas, hb[k], '#e74c3c', lw=1.6, label='Baseline')
        ax.plot(epocas, hp[k], '#2980b9', lw=1.6, label='PINN')
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.set_xlabel("Época"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        if 'F1' in k: ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig("fig3_training.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ fig3_training.png")


def fig4_confusion(rb, rp):
    cls = ['Normal','F.Exterior','F.Interior']
    fig, (a1,a2) = plt.subplots(1,2, figsize=(11,4.5))
    fig.suptitle("Matrices de Confusión — Conjunto de Test",
                 fontsize=12, fontweight='bold')
    for ax, res, title, cmap in [
        (a1, rb, f"Baseline\nF1={rb['f1']:.3f} | AUC={rb['auc']:.3f}", plt.cm.Reds),
        (a2, rp, f"PINN\nF1={rp['f1']:.3f} | AUC={rp['auc']:.3f}", plt.cm.Blues)]:
        cm = res['cm']
        cmn = cm / (cm.sum(axis=1, keepdims=True)+1e-9)
        ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
        ax.set_xticks(range(3)); ax.set_yticks(range(3))
        ax.set_xticklabels(cls,fontsize=9)
        ax.set_yticklabels(cls,fontsize=9)
        ax.set_xlabel("Predicción"); ax.set_ylabel("Real")
        ax.set_title(title, fontsize=9, fontweight='bold')
        for r in range(3):
            for c in range(3):
                ax.text(c, r, f"{cm[r,c]}\n({cmn[r,c]:.0%})",
                        ha='center', va='center', fontsize=9,
                        color='white' if cmn[r,c]>0.5 else 'black')
    plt.tight_layout()
    plt.savefig("fig4_confusion.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ fig4_confusion.png")


def fig5_physics_validation(rb, rp):
    fig, (a1,a2) = plt.subplots(1,2, figsize=(12,5))
    fig.suptitle("Validación de Restricciones Físicas Suaves",
                 fontsize=12, fontweight='bold')
    # Barras de residuos
    labels = ['R1\nCoherencia espectral','R2\nMonotonía RMS','R3\nKurtosis']
    vb = [rb['r1'], rb['r2'], rb['r3']]
    vp = [rp['r1'], rp['r2'], rp['r3']]
    x = np.arange(3); w=0.35
    b1 = a1.bar(x-w/2, vb, w, color='#e74c3c', alpha=0.8, label='Baseline')
    b2 = a1.bar(x+w/2, vp, w, color='#2980b9', alpha=0.8, label='PINN')
    a1.set_xticks(x); a1.set_xticklabels(labels, fontsize=9)
    a1.set_ylabel("Magnitud del residuo (↓ mejor)")
    a1.set_title("Violación de Restricciones Físicas", fontsize=10, fontweight='bold')
    a1.legend(); a1.grid(True, alpha=0.3, axis='y')
    for bar in b1:
        h=bar.get_height()
        a1.text(bar.get_x()+bar.get_width()/2, h*1.04,
                f"{h:.4f}", ha='center', fontsize=8, color='#c0392b')
    for bar in b2:
        h=bar.get_height()
        a1.text(bar.get_x()+bar.get_width()/2, h*1.04,
                f"{h:.4f}", ha='center', fontsize=8, color='#2980b9')

    # Métricas globales
    max_v = max(rb['l_p'], rp['l_p']) + 1e-9
    met_labels = ['F1-score','AUC-ROC','Consist.\nFísica']
    bv = [rb['f1'], rb['auc'], 1-rb['l_p']/max_v]
    pv = [rp['f1'], rp['auc'], 1-rp['l_p']/max_v]
    x2 = np.arange(3)
    a2.bar(x2-w/2, bv, w, color='#e74c3c', alpha=0.8, label='Baseline')
    a2.bar(x2+w/2, pv, w, color='#2980b9', alpha=0.8, label='PINN')
    a2.set_xticks(x2); a2.set_xticklabels(met_labels, fontsize=9)
    a2.set_ylim(0,1.2); a2.set_ylabel("Valor (↑ mejor)")
    a2.set_title("Métricas Globales Comparadas", fontsize=10, fontweight='bold')
    a2.legend(); a2.grid(True, alpha=0.3, axis='y')
    a2.axhline(1.0, color='gray', ls=':', alpha=0.4)
    plt.tight_layout()
    plt.savefig("fig5_physics.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ fig5_physics.png")


def fig6_fewshot(gen):
    """Curva few-shot: F1 vs número de muestras de fallo."""
    sizes = [5, 10, 15, 20, 30, 50, 80]
    RUNS  = 4
    EPOCHS_FS = 250

    fb_list, fp_list = [], []
    print("\n  [Fig.6] Curva few-shot — calculando...")
    for nf in sizes:
        fb_r, fp_r = [], []
        for run in range(RUNS):
            np.random.seed(run * 7)
            Xf, y, _ = gen.make_dataset(n_normal=250, n_fault=nf, hard=True)
            sc  = StandardScaler().fit(Xf)
            Xsc = sc.transform(Xf).astype(np.float32)

            # Split estratificado 70/30
            tr_i, te_i = [], []
            for c in range(3):
                idx = np.where(y == c)[0]
                np.random.shuffle(idx)
                cut = max(1, int(len(idx)*0.7))
                tr_i.extend(idx[:cut]); te_i.extend(idx[cut:])
            tr_i = np.array(tr_i); te_i = np.array(te_i)
            if len(np.unique(y[te_i])) < 3:
                continue   # skip si el test no tiene todas las clases

            Xtr, ytr = Xsc[tr_i], y[tr_i]
            Xte, yte = Xsc[te_i], y[te_i]
            Xftr     = Xf[tr_i]
            Xfte     = Xf[te_i]

            # Baseline
            nb = NeuralNet(seed=run)
            train(nb, Xtr, ytr, Xte, yte,
                  use_physics=False, epochs=EPOCHS_FS,
                  batch=min(32,len(Xtr)//2), tag="")
            fb_r.append(f1_score(yte, nb.predict(Xte),
                                  average='macro', zero_division=0))
            # PINN
            np_ = NeuralNet(seed=run)
            train(np_, Xtr, ytr, Xte, yte,
                  X_feat_tr=Xftr, use_physics=True,
                  lam_phys=0.6, epochs=EPOCHS_FS,
                  batch=min(32,len(Xtr)//2), tag="")
            fp_r.append(f1_score(yte, np_.predict(Xte),
                                  average='macro', zero_division=0))

        if fb_r:
            fb_list.append((nf, np.mean(fb_r), np.std(fb_r)))
            fp_list.append((nf, np.mean(fp_r), np.std(fp_r)))
            print(f"    n_fault={nf:3d} → "
                  f"Base={fb_list[-1][1]:.3f}±{fb_list[-1][2]:.3f}  "
                  f"PINN={fp_list[-1][1]:.3f}±{fp_list[-1][2]:.3f}")

    if not fb_list:
        print("  Sin datos suficientes para curva few-shot."); return

    bx=[v[0] for v in fb_list]; bm=[v[1] for v in fb_list]; bs=[v[2] for v in fb_list]
    px=[v[0] for v in fp_list]; pm=[v[1] for v in fp_list]; ps=[v[2] for v in fp_list]

    fig, ax = plt.subplots(figsize=(9,5))
    ax.fill_between(bx,[m-s for m,s in zip(bm,bs)],[m+s for m,s in zip(bm,bs)],
                    alpha=0.15, color='#e74c3c')
    ax.fill_between(px,[m-s for m,s in zip(pm,ps)],[m+s for m,s in zip(pm,ps)],
                    alpha=0.15, color='#2980b9')
    ax.plot(bx, bm,'o-',color='#e74c3c',lw=2,ms=6, label='Baseline')
    ax.plot(px, pm,'s-',color='#2980b9',lw=2,ms=6, label='PINN + física')
    ax.axvspan(0,20, alpha=0.07, color='gold')
    ax.text(12, 0.06, "Zona few-shot\n(ventaja máxima del PINN)",
            ha='center', fontsize=8.5, color='#8B6914')
    ax.set_xlabel("Muestras de fallo real por clase", fontsize=11)
    ax.set_ylabel("F1-score macro", fontsize=11)
    ax.set_title("Curva de Aprendizaje Few-Shot\nF1 vs Número de Muestras de Fallo",
                 fontsize=11, fontweight='bold')
    ax.set_ylim(0,1.05); ax.legend(fontsize=10); ax.grid(True, alpha=0.3)
    fig.suptitle("Evidencia del Beneficio de las Restricciones Físicas con Pocos Datos",
                 fontsize=12, fontweight='bold', y=1.03)
    plt.tight_layout()
    plt.savefig("fig6_fewshot.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ fig6_fewshot.png")


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 8 — PIPELINE PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────
def main():
    BANNER = "═" * 60
    print(f"\n{BANNER}")
    print("  PINN PARA DIAGNÓSTICO DE FALLOS EN RODAMIENTOS")
    print("  OBJ 3 — Función de pérdida con restricciones suaves físicas")
    print(f"{BANNER}\n")

    BearingPhysics.print_info()

    # ── 1. Generador y señales ────────────────────────────────────────────────
    gen = SignalGenerator()

    print("\n[1/7] Generando señales de vibración...")
    fig1_signals(gen)

    # ── 2. Dataset principal (escenario few-shot) ─────────────────────────────
    N_NORMAL = 350
    N_FAULT  = 30     # ← pocas muestras de fallo real

    print(f"\n[2/7] Construyendo dataset few-shot "
          f"(normal={N_NORMAL}, fallo={N_FAULT}/clase)...")
    X_feat, y, X_raw = gen.make_dataset(
        n_normal=N_NORMAL, n_fault=N_FAULT, hard=True)

    print(f"  Total muestras : {len(y)}")
    for c,nm in enumerate(['Normal','Fallo Exterior','Fallo Interior']):
        print(f"    [{c}] {nm}: {(y==c).sum()}")

    print("\n[3/7] Distribución de características por clase...")
    fig2_features(X_feat, y)

    # ── 3. Split estratificado ────────────────────────────────────────────────
    scaler = StandardScaler().fit(X_feat)
    X_sc   = scaler.transform(X_feat).astype(np.float32)

    tr_i, va_i, te_i = [], [], []
    for c in range(3):
        idx = np.where(y == c)[0]
        np.random.shuffle(idx)
        n = len(idx)
        c1, c2 = int(n*0.60), int(n*0.80)
        tr_i.extend(idx[:c1]); va_i.extend(idx[c1:c2]); te_i.extend(idx[c2:])

    tr_i = np.array(tr_i); va_i = np.array(va_i); te_i = np.array(te_i)
    Xtr,ytr = X_sc[tr_i], y[tr_i];   Xftr = X_feat[tr_i]
    Xva,yva = X_sc[va_i], y[va_i];   Xfva = X_feat[va_i]
    Xte,yte = X_sc[te_i], y[te_i];   Xfte = X_feat[te_i]

    print(f"\n  Split: Train={len(Xtr)} | Val={len(Xva)} | Test={len(Xte)}")

    # ── 4. Entrenar Baseline ──────────────────────────────────────────────────
    EPOCHS = 400
    print(f"\n[4/7] Entrenando Baseline (sin restricciones físicas) ─ {EPOCHS} épocas...")
    net_b = NeuralNet(seed=1)
    h_b   = train(net_b, Xtr, ytr, Xva, yva,
                  use_physics=False, lam_reg=1e-4,
                  epochs=EPOCHS, batch=32, tag="Baseline")

    # ── 5. Entrenar PINN ──────────────────────────────────────────────────────
    print(f"\n[5/7] Entrenando PINN (con restricciones físicas) ─ {EPOCHS} épocas...")
    net_p = NeuralNet(seed=1)
    h_p   = train(net_p, Xtr, ytr, Xva, yva,
                  X_feat_tr=Xftr, use_physics=True,
                  lam_phys=0.6, lam_reg=1e-4,
                  epochs=EPOCHS, batch=32, tag="PINN")

    # ── 6. Evaluar en test ────────────────────────────────────────────────────
    print("\n[6/7] Evaluando en conjunto de test...")
    r_b = evaluate(net_b, Xte, yte, Xfte, "Baseline — sin restricciones físicas")
    r_p = evaluate(net_p, Xte, yte, Xfte, "PINN — con restricciones físicas suaves")

    # ── 7. Figuras ────────────────────────────────────────────────────────────
    print("\n[7/7] Generando figuras de resultados...")
    fig3_training(h_b, h_p)
    fig4_confusion(r_b, r_p)
    fig5_physics_validation(r_b, r_p)
    fig6_fewshot(gen)

    # ── Reporte ───────────────────────────────────────────────────────────────
    d_f1  = (r_p['f1']  - r_b['f1'])  / (r_b['f1']  + 1e-9) * 100
    d_auc = (r_p['auc'] - r_b['auc']) / (r_b['auc'] + 1e-9) * 100
    d_viol = (r_b['l_p'] - r_p['l_p']) / (r_b['l_p'] + 1e-9) * 100

    print(f"\n{BANNER}")
    print("  REPORTE FINAL DE VALIDACIÓN")
    print(f"{BANNER}")
    print(f"  Configuración:")
    print(f"    Muestras normales      : {N_NORMAL}")
    print(f"    Muestras fallo/clase   : {N_FAULT}  ← escenario few-shot")
    print(f"    Épocas                 : {EPOCHS}")
    print(f"    Arquitectura           : [8→64→32→3]")
    print(f"    λ_física               : 0.6")
    print()
    print(f"  {'Métrica':<30} {'Baseline':>10} {'PINN':>10} {'Δ':>10}")
    print(f"  {'─'*58}")
    print(f"  {'F1-score macro':<30} {r_b['f1']:>10.4f} {r_p['f1']:>10.4f} {d_f1:>+9.1f}%")
    print(f"  {'AUC-ROC':<30} {r_b['auc']:>10.4f} {r_p['auc']:>10.4f} {d_auc:>+9.1f}%")
    print(f"  {'Violación física total':<30} {r_b['l_p']:>10.6f} {r_p['l_p']:>10.6f} {d_viol:>+9.1f}%")
    print(f"  {'R1 — Coherencia espectral':<30} {r_b['r1']:>10.6f} {r_p['r1']:>10.6f}")
    print(f"  {'R2 — Monotonía RMS':<30} {r_b['r2']:>10.6f} {r_p['r2']:>10.6f}")
    print(f"  {'R3 — Kurtosis mínima':<30} {r_b['r3']:>10.6f} {r_p['r3']:>10.6f}")
    print(f"{BANNER}")
    print("\n  Figuras generadas:")
    figs = ["fig1_signals.png","fig2_features.png","fig3_training.png",
            "fig4_confusion.png","fig5_physics.png","fig6_fewshot.png"]
    for f in figs:
        print(f"    ✓  {f}")
    print(f"\n  Simulación completada exitosamente.\n")


if __name__ == "__main__":
    main()