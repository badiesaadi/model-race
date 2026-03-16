import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";

// ─── Math block renderer ──────────────────────────────────────────────────────
function Formula({ label, formula, description }) {
  return (
    <div className="rounded-xl bg-white/5 border border-white/10 p-4 space-y-2">
      <p className="text-xs uppercase tracking-widest text-cyan-400/70">{label}</p>
      <div className="font-mono text-sm text-cyan-300 bg-black/30 rounded-lg px-4 py-3 overflow-x-auto">
        {formula}
      </div>
      <p className="text-xs text-white/55 leading-relaxed">{description}</p>
    </div>
  );
}

function Section({ title, icon, children }) {
  const [open, setOpen] = useState(true);
  return (
    <div className="rounded-2xl border border-white/10 overflow-hidden">
      <button
        onClick={() => setOpen(!open)}
        className="w-full flex items-center justify-between px-5 py-4 bg-white/[0.03] hover:bg-white/5 transition-colors"
      >
        <div className="flex items-center gap-3">
          <span className="text-xl">{icon}</span>
          <span className="text-sm font-bold text-white/80">{title}</span>
        </div>
        <span className="text-white/30 text-xs">{open ? "▲" : "▼"}</span>
      </button>
      <AnimatePresence>
        {open && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2 }}
            className="px-5 pb-5 pt-3 space-y-3 border-t border-white/10"
          >
            {children}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

function Callout({ type = "info", children }) {
  const styles = {
    info:    { bg: "bg-cyan-500/10",   border: "border-cyan-500/25",  icon: "ℹ️" },
    tip:     { bg: "bg-green-500/10",  border: "border-green-500/25", icon: "💡" },
    warning: { bg: "bg-amber-500/10",  border: "border-amber-500/25", icon: "⚠️" },
  };
  const s = styles[type] || styles.info;
  return (
    <div className={`flex gap-3 rounded-xl p-3 border ${s.bg} ${s.border}`}>
      <span className="shrink-0 mt-0.5">{s.icon}</span>
      <p className="text-xs text-white/65 leading-relaxed">{children}</p>
    </div>
  );
}

// ─── Classification Manual ────────────────────────────────────────────────────
function ClassificationManual() {
  return (
    <div className="space-y-4">

      <Section title="The Confusion Matrix" icon="🧮">
        <p className="text-xs text-white/55 leading-relaxed">
          The confusion matrix is a 2D table that visualises the complete prediction performance. Each cell shows how often a predicted class matches the actual class.
        </p>
        <div className="font-mono text-xs bg-black/40 rounded-xl p-4 text-white/70 leading-7">
          <p className="text-white/40 mb-2">// For a binary classifier (Positive / Negative):</p>
          <p>┌─────────────┬──────────────┬──────────────┐</p>
          <p>│             │  Pred: POS   │  Pred: NEG   │</p>
          <p>├─────────────┼──────────────┼──────────────┤</p>
          <p>│ Actual: POS │  <span className="text-green-400">TP</span> (correct) │  <span className="text-red-400">FN</span> (missed)  │</p>
          <p>│ Actual: NEG │  <span className="text-red-400">FP</span> (false+)  │  <span className="text-green-400">TN</span> (correct) │</p>
          <p>└─────────────┴──────────────┴──────────────┘</p>
        </div>
        <Callout type="tip">
          A perfect model has all samples on the main diagonal (top-left → bottom-right). Off-diagonal cells represent errors.
        </Callout>
      </Section>

      <Section title="Accuracy, Precision & Recall" icon="🎯">
        <Formula
          label="Accuracy"
          formula="Accuracy = (TP + TN) / (TP + TN + FP + FN)"
          description="The fraction of all predictions that are correct. Simple but misleading on imbalanced datasets — a model predicting 'No' for 95% of a rare disease would score 95% accuracy while catching zero actual cases."
        />
        <Formula
          label="Precision"
          formula="Precision = TP / (TP + FP)"
          description="Of all samples predicted Positive, how many actually are? High precision = low false alarm rate. Critical for spam filters, where mislabelling legitimate email as spam has high cost."
        />
        <Formula
          label="Recall (Sensitivity)"
          formula="Recall = TP / (TP + FN)"
          description="Of all actual Positive samples, how many did we catch? High recall = low miss rate. Critical for medical diagnosis, where missing a disease (FN) is far more dangerous than a false alarm."
        />
        <Callout type="warning">
          There is always a Precision–Recall trade-off. Increasing the classification threshold raises Precision but lowers Recall. Choose based on whether false positives or false negatives are more costly in your domain.
        </Callout>
      </Section>

      <Section title="F1-Score — The Harmonic Mean" icon="⚖️">
        <Formula
          label="F1-Score"
          formula="F1 = 2 · (Precision · Recall) / (Precision + Recall)"
          description="The harmonic mean of Precision and Recall. Unlike the arithmetic mean, the harmonic mean penalises extreme imbalance between the two. An F1 of 0.90 requires both Precision and Recall to be high."
        />
        <div className="rounded-xl bg-white/5 border border-white/10 p-4">
          <p className="text-xs text-white/40 uppercase tracking-widest mb-2">Interpretation Scale</p>
          <div className="space-y-1.5">
            {[
              { range: "≥ 0.90", label: "Excellent",   color: "text-green-400" },
              { range: "0.75–0.90", label: "Good",      color: "text-cyan-400" },
              { range: "0.60–0.75", label: "Acceptable", color: "text-amber-400" },
              { range: "< 0.60",   label: "Poor",       color: "text-red-400" },
            ].map(t => (
              <div key={t.range} className="flex items-center gap-3 text-xs">
                <code className="font-mono text-white/50 w-20">{t.range}</code>
                <span className={`font-bold ${t.color}`}>{t.label}</span>
              </div>
            ))}
          </div>
        </div>
      </Section>

      <Section title="ROC-AUC — Threshold-Invariant Performance" icon="📈">
        <Formula
          label="ROC Curve"
          formula="Plots True Positive Rate (Recall) vs. False Positive Rate across all thresholds"
          description="The Receiver Operating Characteristic curve sweeps the classification threshold from 0 to 1, plotting the Recall (TPR) against the False Positive Rate (FPR = FP/(FP+TN)) at each point."
        />
        <Formula
          label="AUC (Area Under ROC Curve)"
          formula="AUC = ∫₀¹ TPR(FPR) d(FPR)  |  range: [0, 1]"
          description="The AUC is the probability that the model ranks a random positive sample higher than a random negative sample. AUC = 0.5 means random chance; AUC = 1.0 means perfect separation."
        />
        <Callout type="tip">
          AUC is class-imbalance robust because it evaluates ranking quality across all thresholds, not just at a fixed threshold. It is the gold standard for comparing classifiers on imbalanced datasets.
        </Callout>
      </Section>

    </div>
  );
}

// ─── Regression Manual ────────────────────────────────────────────────────────
function RegressionManual() {
  return (
    <div className="space-y-4">

      <Section title="R² — Coefficient of Determination" icon="📐">
        <Formula
          label="R² Score"
          formula="R² = 1 − (SS_res / SS_tot)   where SS_res = Σ(yᵢ − ŷᵢ)²,  SS_tot = Σ(yᵢ − ȳ)²"
          description="R² measures the proportion of variance in the target variable that is explained by the model. R²=1 means perfect prediction; R²=0 means the model is no better than simply predicting the mean; R²<0 means the model is actively worse than the mean."
        />
        <div className="rounded-xl bg-white/5 border border-white/10 p-4">
          <p className="text-xs text-white/40 uppercase tracking-widest mb-2">R² Interpretation by Domain</p>
          <div className="space-y-1.5 text-xs text-white/60">
            <p>• <b className="text-white/80">Physical sciences</b>: R² &gt; 0.99 expected — tight physical laws.</p>
            <p>• <b className="text-white/80">Engineering models</b>: R² &gt; 0.95 considered good.</p>
            <p>• <b className="text-white/80">Social sciences</b>: R² &gt; 0.60 is considered strong.</p>
            <p>• <b className="text-white/80">Financial markets</b>: R² &gt; 0.20 is often meaningful.</p>
          </div>
        </div>
        <Callout type="warning">
          R² can be artificially inflated by overfitting. Always evaluate on a held-out test set and compare train vs test R² to detect overfitting.
        </Callout>
      </Section>

      <Section title="MAE — Mean Absolute Error" icon="📏">
        <Formula
          label="MAE"
          formula="MAE = (1/n) · Σᵢ |yᵢ − ŷᵢ|"
          description="The average absolute deviation between predictions and true values, expressed in the original units of the target variable. MAE is robust to outliers and directly interpretable: an MAE of 5.0 means predictions are, on average, 5 units off."
        />
        <Callout type="tip">
          MAE is preferred when all errors should be weighted equally. Use it when outlier predictions are not more dangerous than typical errors.
        </Callout>
      </Section>

      <Section title="RMSE — Root Mean Squared Error" icon="📉">
        <Formula
          label="RMSE"
          formula="RMSE = √( (1/n) · Σᵢ (yᵢ − ŷᵢ)² )"
          description="RMSE squares each error before averaging, then takes the square root. Squaring gives more weight to large errors, making RMSE sensitive to outlier predictions. Like MAE, it is in the original units of the target."
        />
        <Formula
          label="RMSE vs MAE Diagnostic"
          formula="If RMSE/MAE > 1.5 → the model makes a few very large errors\nIf RMSE/MAE ≈ 1.0 → errors are uniformly distributed"
          description="The RMSE/MAE ratio is a useful diagnostic. A high ratio indicates a few outlier predictions are dominating the error. Investigate these specific samples — they may be data anomalies or a systematic model failure mode."
        />
        <Callout type="info">
          RMSE is preferred when large errors are disproportionately harmful (e.g., predicting energy demand for grid stability). It penalises extreme mispredictions more severely than MAE.
        </Callout>
      </Section>

      <Section title="Bias–Variance Trade-off" icon="⚖️">
        <div className="text-xs text-white/55 leading-relaxed space-y-3">
          <p>All supervised learning models suffer from the bias–variance dilemma:</p>
          <div className="font-mono bg-black/30 rounded-lg p-3 text-white/70 text-xs leading-6">
            Expected Error = Bias² + Variance + Irreducible Noise
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div className="rounded-xl bg-red-500/10 border border-red-500/20 p-3">
              <p className="text-red-400 font-bold text-xs mb-1">High Bias (Underfitting)</p>
              <p>Model is too simple. Fails to capture the true pattern. High train AND test error.</p>
              <p className="mt-1 text-white/40">Fix: more complex model, more features.</p>
            </div>
            <div className="rounded-xl bg-amber-500/10 border border-amber-500/20 p-3">
              <p className="text-amber-400 font-bold text-xs mb-1">High Variance (Overfitting)</p>
              <p>Model memorised training data. Low train error, high test error. Gap between both.</p>
              <p className="mt-1 text-white/40">Fix: regularisation, more data, simpler model.</p>
            </div>
          </div>
        </div>
      </Section>

    </div>
  );
}

// ─── Shared Preprocessing Manual ─────────────────────────────────────────────
function PreprocessingManual({ result }) {
  return (
    <div className="space-y-4">

      <Section title="Winsorization (Outlier Handling)" icon="✂️">
        <Formula
          label="Winsorize"
          formula="x_clipped = clip(x, Q1 − 1.5·IQR, Q3 + 1.5·IQR)\nwhere IQR = Q3 − Q1"
          description="Values beyond the 1st–99th percentile fence are clipped to the boundary. This prevents extreme outliers from distorting the learned weights without discarding the data point entirely."
        />
        <Callout type="tip">
          The 1.5×IQR fence is the Tukey fence — it flags roughly 0.7% of data from a normal distribution as outliers.
        </Callout>
      </Section>

      <Section title="Standardisation (Z-score Scaling)" icon="📊">
        <Formula
          label="StandardScaler"
          formula="z = (x − μ) / σ   →   Mean=0, Std=1"
          description="Applied to all numeric features before training. Ensures that features measured in different scales (e.g., age in years vs income in dollars) contribute equally to the model. Critical for distance-based models like SVC and neural networks."
        />
        <Callout type="warning">
          Scaling parameters (μ, σ) are computed only on the training set, then applied to the test set. This prevents data leakage from the test distribution into the model.
        </Callout>
      </Section>

      {result?.imbalanceStrategy?.includes("SMOTE") && (
        <Section title="SMOTE (Synthetic Minority Oversampling)" icon="⚗️">
          <Formula
            label="SMOTE"
            formula="x_new = x_i + λ · (x_nn − x_i)   where λ ∈ [0,1], x_nn = k-nearest neighbour"
            description="SMOTE creates synthetic minority samples by interpolating between real minority samples and their k nearest neighbours. This avoids simple duplication (which causes overfitting) by generating novel, plausible data points along the feature-space manifold."
          />
          <Callout type="info">
            SMOTE was applied to this dataset because the class imbalance ratio exceeded 3:1. SMOTE is applied only to the training set — the test set retains the original imbalanced distribution to reflect real production conditions.
          </Callout>
        </Section>
      )}

      {result?.columnTypes?.text?.length > 0 && (
        <Section title="TF-IDF (Text Feature Extraction)" icon="🔤">
          <Formula
            label="TF-IDF"
            formula="tfidf(t,d) = TF(t,d) × IDF(t)\n= (count(t,d)/|d|) × log(N / df(t) + 1)"
            description="TF (Term Frequency) measures how often a word appears in a document relative to document length. IDF (Inverse Document Frequency) downweights words that appear in many documents. TF-IDF produces a sparse numeric vector capturing the relative importance of each word."
          />
          <Callout type="tip">
            Text columns in this dataset were automatically detected (avg string length &gt; 50 chars) and vectorised using the top 100 TF-IDF features. This converts unstructured text into a numeric matrix that tree-based and linear models can consume.
          </Callout>
        </Section>
      )}

    </div>
  );
}

// ─── Main LabManual export ────────────────────────────────────────────────────
export default function LabManual({ result, dark }) {
  const [tab, setTab] = useState("metrics");
  const isClass = result?.taskType === "Classification";

  const tabs = [
    { key: "metrics", label: "📐 Evaluation Metrics" },
    { key: "preprocessing", label: "⚙️ Preprocessing" },
  ];

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      className="space-y-4"
    >
      {/* Intro */}
      <div className={`rounded-2xl border p-5 ${dark ? "border-white/10 bg-white/[0.02]" : "bg-white border-gray-200"}`}>
        <div className="flex items-start gap-4">
          <div className="text-4xl shrink-0">🔬</div>
          <div>
            <h2 className={`font-black text-lg ${dark ? "text-white" : "text-gray-900"}`}>The Lab Manual</h2>
            <p className={`text-xs mt-1 leading-relaxed ${dark ? "text-white/50" : "text-gray-500"}`}>
              A deep dive into the mathematics and methodology behind every metric used in this {result?.taskType ?? "ML"} race.
              {" "}This section is dynamically generated based on your current task type and applied preprocessing techniques.
            </p>
            <div className="flex gap-2 mt-3 flex-wrap">
              <span className={`text-[10px] px-2.5 py-1 rounded-full font-bold border ${isClass ? "text-cyan-400 border-cyan-400/30 bg-cyan-400/10" : "text-purple-400 border-purple-400/30 bg-purple-400/10"}`}>
                {result?.taskType ?? "Unknown"} Task
              </span>
              <span className="text-[10px] px-2.5 py-1 rounded-full font-bold border text-white/50 border-white/15 bg-white/5">
                {result?.rowCount?.toLocaleString() ?? "—"} rows
              </span>
              <span className="text-[10px] px-2.5 py-1 rounded-full font-bold border text-white/50 border-white/15 bg-white/5">
                {result?.featureCount ?? "—"} features
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Sub-tabs */}
      <div className={`flex gap-1 p-1.5 rounded-xl border ${dark ? "bg-white/[0.03] border-white/10" : "bg-gray-100 border-gray-200"}`}>
        {tabs.map(t => (
          <button key={t.key} onClick={() => setTab(t.key)}
            className={`flex-1 py-2 text-xs font-bold rounded-lg transition-all ${
              tab === t.key
                ? "bg-cyan-400/15 text-cyan-400 border border-cyan-400/25"
                : "text-white/40 hover:text-white/70"
            }`}>
            {t.label}
          </button>
        ))}
      </div>

      {/* Content */}
      <AnimatePresence mode="wait">
        {tab === "metrics" && (
          <motion.div key="metrics" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            {isClass ? <ClassificationManual /> : <RegressionManual />}
          </motion.div>
        )}
        {tab === "preprocessing" && (
          <motion.div key="preprocessing" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <PreprocessingManual result={result} />
          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>
  );
}
