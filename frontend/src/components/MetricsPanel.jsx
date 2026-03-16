import { useState, useRef, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Cell,
  LineChart, Line, ScatterChart, Scatter, Legend,
} from "recharts";

const MODEL_COLORS = {
  "Logistic Regression": "#00e5ff",
  "Random Forest":       "#00ff9d",
  SVC:                   "#ff6b35",
  "Linear Regression":   "#a78bfa",
  SVR:                   "#ffd60a",
  MLP:                   "#ff69b4",
};
const getColor = (n) => MODEL_COLORS[n] || "#888";

// ─── Tooltip popup ────────────────────────────────────────────────────────────
function JustificationTooltip({ justification }) {
  if (!justification) return null;
  return (
    <motion.div
      initial={{ opacity: 0, y: 4, scale: 0.97 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      exit={{ opacity: 0, y: 4, scale: 0.97 }}
      transition={{ duration: 0.15 }}
      className="absolute z-50 bottom-full left-1/2 -translate-x-1/2 mb-2 w-72 rounded-2xl border border-white/15 bg-[#0a1220]/95 backdrop-blur-md p-4 shadow-2xl pointer-events-none"
      style={{ boxShadow: "0 8px 40px rgba(0,0,0,0.6)" }}
    >
      <div className="space-y-2.5">
        <p className="text-xs text-white/50 leading-relaxed">{justification.why}</p>
        {justification.strengths?.length > 0 && (
          <div>
            <p className="text-[10px] uppercase tracking-widest text-green-400/70 mb-1">Strengths</p>
            {justification.strengths.map((s, i) => (
              <p key={i} className="text-[11px] text-green-400/80">✓ {s}</p>
            ))}
          </div>
        )}
        {justification.weaknesses?.length > 0 && (
          <div>
            <p className="text-[10px] uppercase tracking-widest text-red-400/70 mb-1">Weaknesses</p>
            {justification.weaknesses.map((w, i) => (
              <p key={i} className="text-[11px] text-red-400/70">✗ {w}</p>
            ))}
          </div>
        )}
        <div className="pt-1 border-t border-white/10">
          <p className="text-[10px] text-white/35">Best for: {justification.bestFor}</p>
          <p className="text-[10px] text-white/25 mt-0.5">Complexity: {justification.complexity}</p>
        </div>
      </div>
      {/* Arrow */}
      <div className="absolute -bottom-1.5 left-1/2 -translate-x-1/2 w-3 h-3 rotate-45 bg-[#0a1220] border-r border-b border-white/15" />
    </motion.div>
  );
}

// ─── Model card with justification hover ─────────────────────────────────────
function ModelJustificationCard({ model, isWinner, dark }) {
  const [showTooltip, setShowTooltip] = useState(false);
  const color = getColor(model.name);
  const justification = model.justification;
  const interpretation = model.interpretation;
  const isClass = model.metric === "Accuracy";

  return (
    <div className={`rounded-2xl border overflow-hidden ${dark ? "bg-white/[0.03]" : "bg-white"}`}
      style={{ borderColor: `${color}35` }}>

      {/* Header */}
      <div className="px-4 pt-4 pb-3 flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-sm font-black" style={{ color }}>{model.name}</span>
            {isWinner && <span className="text-[10px] px-2 py-0.5 rounded-full bg-yellow-400/15 text-yellow-400 font-bold border border-yellow-400/25">🏆 Winner</span>}
            {model.name === "MLP" && <span className="text-[10px] px-2 py-0.5 rounded-full bg-pink-400/15 text-pink-400 font-bold border border-pink-400/25">👾 Boss</span>}
          </div>
          <p className="text-[10px] text-white/30 mt-0.5">Rank #{model.rank} · {model.executionTime}ms</p>
        </div>

        {/* Info icon with tooltip */}
        {justification && (
          <div className="relative shrink-0">
            <button
              onMouseEnter={() => setShowTooltip(true)}
              onMouseLeave={() => setShowTooltip(false)}
              onFocus={() => setShowTooltip(true)}
              onBlur={() => setShowTooltip(false)}
              className="w-7 h-7 rounded-full border border-white/20 bg-white/5 hover:bg-white/10 text-white/40 hover:text-white/70 text-xs transition-colors flex items-center justify-center font-bold"
            >
              ℹ
            </button>
            <AnimatePresence>
              {showTooltip && <JustificationTooltip justification={justification} />}
            </AnimatePresence>
          </div>
        )}
      </div>

      {/* Score */}
      <div className="px-4 pb-3">
        <div className="flex items-end gap-2 mb-1">
          <span className="text-3xl font-black font-mono" style={{ color }}>
            {isClass ? `${(model.score * 100).toFixed(1)}%` : model.score.toFixed(4)}
          </span>
          <span className="text-xs text-white/40 pb-1">{model.metric}</span>
        </div>

        {/* Score bar */}
        <div className="h-1.5 bg-white/5 rounded-full overflow-hidden mb-3">
          <motion.div
            initial={{ width: 0 }}
            animate={{ width: `${Math.min(100, isClass ? model.score * 100 : Math.max(0, model.score) * 100)}%` }}
            transition={{ duration: 1, ease: [0.16, 1, 0.3, 1], delay: 0.2 }}
            className="h-full rounded-full"
            style={{ background: `linear-gradient(90deg, ${color}88, ${color})` }}
          />
        </div>

        {/* All metrics */}
        {model.metrics && (
          <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs">
            {Object.entries(model.metrics).map(([k, v]) => (
              <div key={k} className="flex justify-between">
                <span className="text-white/35 capitalize">{k.replace(/_/g, " ")}</span>
                <span className="font-mono text-white/65">{typeof v === "number" ? v.toFixed(3) : v}</span>
              </div>
            ))}
          </div>
        )}

        {/* Plain-English interpretation */}
        {interpretation && (
          <div className="mt-3 pt-3 border-t border-white/10 space-y-1.5">
            <p className="text-[10px] uppercase tracking-widest text-white/30">Interpretation</p>
            {Object.entries(interpretation).map(([k, text]) => (
              <p key={k} className="text-[11px] text-white/50 leading-relaxed">{text}</p>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

// ─── AI Recommendation card ────────────────────────────────────────────────────
function AiRecommendation({ rec, dark }) {
  if (!rec) return null;
  const confColor = rec.confidenceLevel === "High" ? "text-green-400" : rec.confidenceLevel === "Medium" ? "text-amber-400" : "text-red-400";

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      className={`rounded-2xl border overflow-hidden ${dark ? "bg-white/[0.02] border-cyan-500/25" : "bg-white border-cyan-300"}`}
      style={{ boxShadow: "0 0 40px rgba(0,229,255,0.05)" }}
    >
      <div className="px-5 pt-5 pb-2 flex items-center gap-3 border-b border-white/10">
        <span className="text-2xl">🤖</span>
        <div>
          <p className="text-sm font-black text-white/90">AI Production Recommendation</p>
          <p className={`text-xs ${confColor}`}>Confidence: <b>{rec.confidenceLevel}</b></p>
        </div>
      </div>
      <div className="px-5 py-4 space-y-3">
        <p className="text-sm text-white/80 font-semibold leading-relaxed">{rec.headline}</p>
        <p className="text-xs text-white/50 leading-relaxed italic">{rec.rationale}</p>
        {rec.notes?.length > 0 && (
          <div className="space-y-1.5">
            {rec.notes.map((n, i) => (
              <p key={i} className="text-xs text-white/55 leading-relaxed">{n}</p>
            ))}
          </div>
        )}
        {rec.monitoringAdvice && (
          <div className="p-3 rounded-xl bg-white/5 border border-white/10">
            <p className="text-[10px] uppercase tracking-widest text-cyan-400/60 mb-1">Monitoring Advice</p>
            <p className="text-xs text-white/50 leading-relaxed">{rec.monitoringAdvice}</p>
          </div>
        )}
      </div>
    </motion.div>
  );
}

// ─── Trade-off comparison ─────────────────────────────────────────────────────
function TradeoffPanel({ tradeoffs, dark }) {
  if (!tradeoffs?.length) return null;
  return (
    <div className="space-y-2">
      <p className="text-xs uppercase tracking-widest text-white/40 mb-3">⚡ Latency vs Accuracy Trade-offs</p>
      {tradeoffs.map((t, i) => (
        <div key={i} className={`rounded-xl border p-4 ${dark ? "bg-white/[0.03] border-white/10" : "bg-white border-gray-200"}`}>
          <div className="flex items-center justify-between mb-2">
            <span className="text-sm font-bold" style={{ color: getColor(t.model) }}>{t.model}</span>
            <div className="flex gap-2 text-xs">
              {t.scoreDiff < 2 && <span className="px-2 py-0.5 rounded-full bg-green-400/15 text-green-400 border border-green-400/25">≈ Same accuracy</span>}
              {t.scoreDiff >= 5 && <span className="px-2 py-0.5 rounded-full bg-red-400/15 text-red-400 border border-red-400/25">-{t.scoreDiff.toFixed(1)}% accuracy</span>}
            </div>
          </div>
          <p className="text-xs text-white/55 leading-relaxed">{t.summary}</p>
          <p className="text-xs text-cyan-400/70 mt-1.5 leading-relaxed">{t.recommendation}</p>
        </div>
      ))}
    </div>
  );
}

// ─── Performance bar chart ────────────────────────────────────────────────────
function PerformanceChart({ models, metric }) {
  const data = models.map(m => ({
    name: m.name.replace(" Regression", " Reg.").replace(" Forest", " RF"),
    score: parseFloat((m.score * 100).toFixed(2)),
    fill: getColor(m.name),
  }));
  return (
    <div>
      <p className="text-xs text-white/40 mb-3 uppercase tracking-widest">{metric} Comparison</p>
      <ResponsiveContainer width="100%" height={200}>
        <BarChart data={data} margin={{ top: 4, right: 8, left: -12, bottom: 4 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
          <XAxis dataKey="name" tick={{ fill: "#ffffff60", fontSize: 10 }} />
          <YAxis tick={{ fill: "#ffffff60", fontSize: 10 }} domain={[0, 100]} unit="%" />
          <Tooltip
            contentStyle={{ background: "#0d1420", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 8 }}
            labelStyle={{ color: "#fff" }}
            formatter={v => [`${v}%`, metric]}
          />
          <Bar dataKey="score" radius={[4, 4, 0, 0]}>
            {data.map((d, i) => <Cell key={i} fill={d.fill} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

// ─── Confusion matrix ─────────────────────────────────────────────────────────
function ConfusionMatrix({ cm }) {
  if (!cm?.matrix) return null;
  const { matrix, labels } = cm;
  const maxVal = Math.max(...matrix.flat());
  return (
    <div>
      <p className="text-xs text-white/40 mb-3 uppercase tracking-widest">Confusion Matrix (Winner)</p>
      <div className="overflow-auto">
        <table className="text-xs mx-auto">
          <thead>
            <tr>
              <th className="px-2 py-1 text-white/30">Actual ↓ / Pred →</th>
              {labels.map((l, i) => <th key={i} className="px-2 py-1 text-white/50 font-mono">{l.length > 8 ? l.slice(0,8)+"…" : l}</th>)}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, i) => (
              <tr key={i}>
                <td className="px-2 py-1 text-white/50 font-mono text-right pr-3">{labels[i]?.slice(0,8)}</td>
                {row.map((val, j) => {
                  const intensity = maxVal > 0 ? val / maxVal : 0;
                  const isCorrect = i === j;
                  const bg = isCorrect
                    ? `rgba(0,229,255,${0.12 + intensity * 0.65})`
                    : `rgba(255,107,53,${intensity * 0.55})`;
                  return (
                    <td key={j} className="px-3 py-2 text-center font-mono font-bold rounded"
                      style={{ background: bg, color: intensity > 0.3 ? "#fff" : "#ffffff60" }}>
                      {val}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
        <p className="text-center text-xs text-white/20 mt-2">🔵 Correct · 🔴 Incorrect</p>
      </div>
    </div>
  );
}

// ─── ROC Curve ────────────────────────────────────────────────────────────────
function RocCurve({ models }) {
  const withRoc = models.filter(m => m.rocCurve);
  if (!withRoc.length) return null;

  return (
    <div>
      <p className="text-xs text-white/40 mb-3 uppercase tracking-widest">ROC Curves</p>
      <ResponsiveContainer width="100%" height={200}>
        <LineChart margin={{ top: 4, right: 8, left: -12, bottom: 4 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
          <XAxis dataKey="fpr" type="number" domain={[0,1]} tick={{ fill:"#ffffff60",fontSize:10 }} label={{ value:"FPR",position:"insideRight",fill:"#ffffff40",fontSize:10 }} />
          <YAxis type="number" domain={[0,1]} tick={{ fill:"#ffffff60",fontSize:10 }} label={{ value:"TPR",position:"insideTop",fill:"#ffffff40",fontSize:10 }} />
          <Tooltip
            contentStyle={{ background:"#0d1420",border:"1px solid rgba(255,255,255,0.1)",borderRadius:8 }}
            formatter={(v,n) => [v.toFixed(3),n]}
          />
          {/* Diagonal baseline */}
          <Line data={[{fpr:0,tpr:0},{fpr:1,tpr:1}]} type="linear" dataKey="tpr" stroke="#ffffff20" strokeDasharray="4 4" dot={false} name="Random" />
          {withRoc.map(m => (
            <Line key={m.name}
              data={m.rocCurve.fpr.map((f, i) => ({ fpr: f, tpr: m.rocCurve.tpr[i] }))}
              type="linear" dataKey="tpr" dot={false}
              stroke={getColor(m.name)} strokeWidth={2}
              name={`${m.name} (AUC=${m.metrics?.roc_auc?.toFixed(3)})`}
            />
          ))}
          <Legend wrapperStyle={{ fontSize: 10 }} formatter={v => <span style={{ color:"#ffffff70" }}>{v}</span>} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

// ─── Feature importance ───────────────────────────────────────────────────────
function FeatureImportance({ features }) {
  if (!features?.length) return null;
  const max = features[0]?.importance || 1;
  return (
    <div>
      <p className="text-xs text-white/40 mb-3 uppercase tracking-widest">Top Feature Importances (Winner)</p>
      <div className="space-y-2">
        {features.slice(0,8).map((f, i) => (
          <div key={i} className="flex items-center gap-3">
            <span className="text-xs font-mono text-white/55 w-36 truncate">{f.feature}</span>
            <div className="flex-1 h-2 bg-white/5 rounded-full overflow-hidden">
              <motion.div
                initial={{ width: 0 }}
                animate={{ width: `${(f.importance/max)*100}%` }}
                transition={{ duration: 0.7, delay: i * 0.07 }}
                className="h-full rounded-full bg-gradient-to-r from-cyan-400/60 to-cyan-400"
              />
            </div>
            <span className="text-xs font-mono text-white/40 w-14 text-right">{(f.importance*100).toFixed(2)}%</span>
          </div>
        ))}
      </div>
    </div>
  );
}

// ─── EDA panel ────────────────────────────────────────────────────────────────
function EdaPanel({ eda }) {
  if (!eda) return null;
  return (
    <div className="space-y-5">
      <div className="grid grid-cols-3 gap-3">
        {[
          { label: "Total Cols", val: eda.dtypeSummary?.total },
          { label: "Numeric",    val: eda.dtypeSummary?.numeric },
          { label: "Categorical",val: eda.dtypeSummary?.categorical },
        ].map(s => (
          <div key={s.label} className="bg-white/5 rounded-xl p-3 text-center border border-white/10">
            <p className="text-xl font-black text-white">{s.val}</p>
            <p className="text-xs text-white/40 mt-0.5">{s.label}</p>
          </div>
        ))}
      </div>

      {eda.missingValues?.length > 0 && (
        <div>
          <p className="text-xs text-white/40 uppercase tracking-widest mb-2">Missing Values</p>
          <div className="space-y-1.5">
            {eda.missingValues.slice(0,8).map(m => (
              <div key={m.column} className="flex items-center gap-3">
                <span className="text-xs text-white/55 w-32 truncate font-mono">{m.column}</span>
                <div className="flex-1 bg-white/5 rounded-full h-2 overflow-hidden">
                  <div className="h-full rounded-full bg-amber-400/70" style={{ width:`${Math.min(m.pct,100)}%` }} />
                </div>
                <span className="text-xs text-amber-400 font-mono w-10 text-right">{m.pct}%</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {eda.topCorrelations?.length > 0 && (
        <div>
          <p className="text-xs text-white/40 uppercase tracking-widest mb-2">Top Feature Correlations with Target</p>
          <div className="space-y-1.5">
            {eda.topCorrelations.slice(0,6).map(c => {
              const pos = c.correlation >= 0;
              return (
                <div key={c.feature} className="flex items-center gap-3">
                  <span className="text-xs text-white/55 w-32 truncate font-mono">{c.feature}</span>
                  <div className="flex-1 bg-white/5 rounded-full h-2 overflow-hidden">
                    <div className={`h-full rounded-full ${pos?"bg-cyan-400/70":"bg-rose-400/70"}`} style={{ width:`${Math.abs(c.correlation)*100}%` }} />
                  </div>
                  <span className={`text-xs font-mono w-14 text-right ${pos?"text-cyan-400":"text-rose-400"}`}>{c.correlation>0?"+":""}{c.correlation}</span>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}

// ─── Main MetricsPanel ────────────────────────────────────────────────────────
const TABS = [
  { key: "overview",     label: "🏅 Models"      },
  { key: "charts",       label: "📊 Charts"      },
  { key: "tradeoffs",    label: "⚡ Trade-offs"  },
  { key: "eda",          label: "🔍 EDA"          },
];

export default function MetricsPanel({ result }) {
  const [tab, setTab] = useState("overview");
  const dark = true; // inherits from parent

  if (!result) return null;
  const winner = result.models?.[0];
  const isClass = result.taskType === "Classification";

  return (
    <motion.div initial={{ opacity:0, y:12 }} animate={{ opacity:1, y:0 }} className="space-y-5">

      {/* AI Recommendation */}
      {result.aiRecommendation && <AiRecommendation rec={result.aiRecommendation} dark={dark} />}

      {/* Tab bar */}
      <div className="flex gap-1 p-1.5 rounded-2xl border bg-white/[0.03] border-white/10 flex-wrap">
        {TABS.map(t => (
          <button key={t.key} onClick={() => setTab(t.key)}
            className={`px-3 py-2 text-xs font-bold rounded-xl transition-all flex-1 min-w-fit ${
              tab === t.key
                ? "bg-cyan-400/15 text-cyan-400 border border-cyan-400/30"
                : "text-white/40 hover:text-white/70"
            }`}>
            {t.label}
          </button>
        ))}
      </div>

      <AnimatePresence mode="wait">

        {/* MODELS OVERVIEW */}
        {tab === "overview" && (
          <motion.div key="overview" initial={{ opacity:0 }} animate={{ opacity:1 }} exit={{ opacity:0 }} className="space-y-4">
            {result.models?.map((m, i) => (
              <ModelJustificationCard
                key={m.name}
                model={m}
                isWinner={i === 0}
                dark={dark}
              />
            ))}
          </motion.div>
        )}

        {/* CHARTS */}
        {tab === "charts" && (
          <motion.div key="charts" initial={{ opacity:0 }} animate={{ opacity:1 }} exit={{ opacity:0 }} className="space-y-6">
            <div className="rounded-2xl border border-white/10 bg-white/[0.02] p-5">
              <PerformanceChart models={result.models} metric={result.metric} />
            </div>
            {isClass && winner?.confusionMatrix && (
              <div className="rounded-2xl border border-white/10 bg-white/[0.02] p-5">
                <ConfusionMatrix cm={winner.confusionMatrix} />
              </div>
            )}
            {isClass && (
              <div className="rounded-2xl border border-white/10 bg-white/[0.02] p-5">
                <RocCurve models={result.models} />
              </div>
            )}
            {result.featureImportances?.length > 0 && (
              <div className="rounded-2xl border border-white/10 bg-white/[0.02] p-5">
                <FeatureImportance features={result.featureImportances} />
              </div>
            )}
          </motion.div>
        )}

        {/* TRADE-OFFS */}
        {tab === "tradeoffs" && (
          <motion.div key="tradeoffs" initial={{ opacity:0 }} animate={{ opacity:1 }} exit={{ opacity:0 }}>
            <TradeoffPanel tradeoffs={result.tradeoffs} dark={dark} />
            {(!result.tradeoffs || result.tradeoffs.length === 0) && (
              <div className="text-center py-12 text-white/30">
                <p className="text-4xl mb-3">🏁</p>
                <p className="text-sm">Only one model raced — no trade-offs to compare.</p>
              </div>
            )}
          </motion.div>
        )}

        {/* EDA */}
        {tab === "eda" && (
          <motion.div key="eda" initial={{ opacity:0 }} animate={{ opacity:1 }} exit={{ opacity:0 }}>
            <div className="rounded-2xl border border-white/10 bg-white/[0.02] p-5">
              <EdaPanel eda={result.eda} />
            </div>
          </motion.div>
        )}

      </AnimatePresence>
    </motion.div>
  );
}
