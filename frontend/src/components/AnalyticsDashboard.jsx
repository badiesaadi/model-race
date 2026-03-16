import { useState } from "react";
import { motion } from "framer-motion";
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer,
  ScatterChart, Scatter, CartesianGrid, Legend, Cell
} from "recharts";

// ─── Color map ────────────────────────────────────────────────────────────────
const MODEL_COLORS = {
  "Logistic Regression": "#00e5ff",
  "Random Forest":       "#00ff9d",
  "SVC":                 "#ff6b35",
  "Linear Regression":   "#a78bfa",
  "SVR":                 "#ffd60a",
};
const getColor = (name) => MODEL_COLORS[name] || "#888";

// ─── Tab button ───────────────────────────────────────────────────────────────
function Tab({ label, active, onClick }) {
  return (
    <button
      onClick={onClick}
      className={`px-4 py-2 text-xs font-bold uppercase tracking-widest rounded-lg transition-all ${
        active
          ? "bg-cyan-400/20 text-cyan-400 border border-cyan-400/40"
          : "text-white/40 hover:text-white/70 border border-transparent"
      }`}
    >
      {label}
    </button>
  );
}

// ─── Performance Bar Chart ────────────────────────────────────────────────────
function PerformanceChart({ models, metric }) {
  const data = models.map((m) => ({
    name: m.name.replace(" Regression", " Reg.").replace(" Forest", " RF"),
    score: parseFloat((m.score * 100).toFixed(2)),
    fill: getColor(m.name),
  }));
  return (
    <div>
      <p className="text-xs text-white/40 mb-3 uppercase tracking-widest">{metric} Comparison</p>
      <ResponsiveContainer width="100%" height={220}>
        <BarChart data={data} margin={{ top: 5, right: 10, left: -10, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
          <XAxis dataKey="name" tick={{ fill: "#ffffff60", fontSize: 10 }} />
          <YAxis tick={{ fill: "#ffffff60", fontSize: 10 }} domain={[0, 100]} unit="%" />
          <Tooltip
            contentStyle={{ background: "#0d1420", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 8 }}
            labelStyle={{ color: "#fff" }}
            formatter={(v) => [`${v}%`, metric]}
          />
          <Bar dataKey="score" radius={[4, 4, 0, 0]}>
            {data.map((entry, i) => <Cell key={i} fill={entry.fill} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

// ─── Time vs Score Scatter ────────────────────────────────────────────────────
function ScatterPlot({ models, metric }) {
  const data = models.map((m) => ({
    x: m.executionTime,
    y: parseFloat((m.score * 100).toFixed(2)),
    name: m.name,
    fill: getColor(m.name),
  }));
  return (
    <div>
      <p className="text-xs text-white/40 mb-3 uppercase tracking-widest">Time vs {metric} Trade-off</p>
      <ResponsiveContainer width="100%" height={220}>
        <ScatterChart margin={{ top: 5, right: 10, left: -10, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
          <XAxis dataKey="x" name="Time (ms)" tick={{ fill: "#ffffff60", fontSize: 10 }} label={{ value: "ms", position: "insideRight", fill: "#ffffff40", fontSize: 10 }} />
          <YAxis dataKey="y" name={metric} tick={{ fill: "#ffffff60", fontSize: 10 }} unit="%" />
          <Tooltip
            cursor={{ strokeDasharray: "3 3" }}
            contentStyle={{ background: "#0d1420", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 8 }}
            formatter={(v, n) => n === "y" ? [`${v}%`, metric] : [`${v}ms`, "Time"]}
          />
          {data.map((d, i) => (
            <Scatter key={i} name={d.name} data={[d]} fill={d.fill}>
              <Cell fill={d.fill} />
            </Scatter>
          ))}
          <Legend
            formatter={(v) => <span style={{ color: "#ffffff80", fontSize: 10 }}>{v}</span>}
            payload={data.map(d => ({ value: d.name, color: d.fill, type: "circle" }))}
          />
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  );
}

// ─── Confusion Matrix Heatmap ────────────────────────────────────────────────
function ConfusionMatrix({ data }) {
  if (!data || !data.matrix) return null;
  const { matrix, labels } = data;
  const maxVal = Math.max(...matrix.flat());
  return (
    <div>
      <p className="text-xs text-white/40 mb-3 uppercase tracking-widest">Confusion Matrix (Winner)</p>
      <div className="overflow-auto">
        <table className="text-xs mx-auto">
          <thead>
            <tr>
              <th className="px-2 py-1 text-white/30">Actual ↓ / Pred →</th>
              {labels.map((l, i) => (
                <th key={i} className="px-2 py-1 text-white/50 font-mono">{l.length > 8 ? l.slice(0,8)+"…" : l}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, i) => (
              <tr key={i}>
                <td className="px-2 py-1 text-white/50 font-mono text-right pr-3">
                  {labels[i]?.length > 8 ? labels[i].slice(0,8)+"…" : labels[i]}
                </td>
                {row.map((val, j) => {
                  const intensity = maxVal > 0 ? val / maxVal : 0;
                  const isCorrect = i === j;
                  const bg = isCorrect
                    ? `rgba(0,229,255,${0.15 + intensity * 0.7})`
                    : `rgba(255,107,53,${intensity * 0.6})`;
                  return (
                    <td
                      key={j}
                      className="px-3 py-2 text-center font-mono font-bold rounded"
                      style={{ background: bg, color: intensity > 0.3 ? "#fff" : "#ffffff60" }}
                    >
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

// ─── Hyperparameter Accordion ────────────────────────────────────────────────
function HyperparamAccordion({ models }) {
  const [openIdx, setOpenIdx] = useState(0);
  return (
    <div className="space-y-2">
      {models.map((m, i) => {
        const color = getColor(m.name);
        const isOpen = openIdx === i;
        const params = m.hyperparams || {};
        return (
          <div key={m.name} className="rounded-xl border overflow-hidden" style={{ borderColor: `${color}30` }}>
            <button
              onClick={() => setOpenIdx(isOpen ? -1 : i)}
              className="w-full flex items-center justify-between px-4 py-3 text-left hover:bg-white/5 transition-colors"
            >
              <div className="flex items-center gap-3">
                <span style={{ color }} className="text-sm font-bold">{m.name}</span>
                <span className="text-xs text-white/30 font-mono">rank #{m.rank}</span>
              </div>
              <span className="text-white/30 text-xs">{isOpen ? "▲" : "▼"}</span>
            </button>
            {isOpen && (
              <motion.div
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                className="px-4 pb-4"
              >
                {Object.keys(params).length === 0 ? (
                  <p className="text-xs text-white/30">No hyperparameters available.</p>
                ) : (
                  <div className="grid grid-cols-2 gap-2">
                    {Object.entries(params).map(([k, v]) => (
                      <div key={k} className="bg-white/5 rounded-lg px-3 py-2">
                        <p className="text-xs text-white/30 uppercase tracking-wider">{k}</p>
                        <p className="text-sm font-mono font-bold text-white mt-0.5">{String(v)}</p>
                      </div>
                    ))}
                  </div>
                )}
              </motion.div>
            )}
          </div>
        );
      })}
    </div>
  );
}

// ─── EDA Panel ────────────────────────────────────────────────────────────────
function EDAPanel({ eda }) {
  if (!eda) return null;
  const { missingValues, numericStats, topCorrelations, dtypeSummary } = eda;
  return (
    <div className="space-y-6">
      {/* Dtype summary */}
      <div className="grid grid-cols-3 gap-3">
        {[
          { label: "Total Columns", val: dtypeSummary?.total },
          { label: "Numeric", val: dtypeSummary?.numeric },
          { label: "Categorical", val: dtypeSummary?.categorical },
        ].map((s) => (
          <div key={s.label} className="bg-white/5 rounded-xl p-3 text-center border border-white/10">
            <p className="text-2xl font-black text-white">{s.val}</p>
            <p className="text-xs text-white/40 mt-1">{s.label}</p>
          </div>
        ))}
      </div>

      {/* Missing values */}
      {missingValues?.length > 0 && (
        <div>
          <p className="text-xs text-white/40 uppercase tracking-widest mb-2">Missing Values</p>
          <div className="space-y-1">
            {missingValues.slice(0, 8).map((m) => (
              <div key={m.column} className="flex items-center gap-3">
                <span className="text-xs text-white/60 w-32 truncate font-mono">{m.column}</span>
                <div className="flex-1 bg-white/5 rounded-full h-2 overflow-hidden">
                  <div
                    className="h-full rounded-full bg-amber-400/70"
                    style={{ width: `${Math.min(m.pct, 100)}%` }}
                  />
                </div>
                <span className="text-xs text-amber-400 font-mono w-12 text-right">{m.pct}%</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Numeric stats */}
      {numericStats?.length > 0 && (
        <div>
          <p className="text-xs text-white/40 uppercase tracking-widest mb-2">Numeric Stats (top 5)</p>
          <div className="overflow-auto rounded-xl border border-white/10">
            <table className="w-full text-xs">
              <thead className="bg-white/5">
                <tr>
                  {["Column", "Mean", "Median", "Std", "Min", "Max"].map((h) => (
                    <th key={h} className="px-3 py-2 text-white/40 text-left font-semibold">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {numericStats.slice(0, 5).map((s, i) => (
                  <tr key={s.column} className={i % 2 === 0 ? "" : "bg-white/[0.02]"}>
                    <td className="px-3 py-2 font-mono text-white/70 truncate max-w-[80px]">{s.column}</td>
                    <td className="px-3 py-2 font-mono text-cyan-400">{s.mean}</td>
                    <td className="px-3 py-2 font-mono text-white/60">{s.median}</td>
                    <td className="px-3 py-2 font-mono text-white/60">{s.std}</td>
                    <td className="px-3 py-2 font-mono text-white/40">{s.min}</td>
                    <td className="px-3 py-2 font-mono text-white/40">{s.max}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Correlations */}
      {topCorrelations?.length > 0 && (
        <div>
          <p className="text-xs text-white/40 uppercase tracking-widest mb-2">Top Feature Correlations with Target</p>
          <div className="space-y-1">
            {topCorrelations.slice(0, 6).map((c) => {
              const abs = Math.abs(c.correlation);
              const positive = c.correlation >= 0;
              return (
                <div key={c.feature} className="flex items-center gap-3">
                  <span className="text-xs text-white/60 w-32 truncate font-mono">{c.feature}</span>
                  <div className="flex-1 bg-white/5 rounded-full h-2 overflow-hidden">
                    <div
                      className={`h-full rounded-full ${positive ? "bg-cyan-400/70" : "bg-rose-400/70"}`}
                      style={{ width: `${abs * 100}%` }}
                    />
                  </div>
                  <span className={`text-xs font-mono w-14 text-right ${positive ? "text-cyan-400" : "text-rose-400"}`}>
                    {c.correlation > 0 ? "+" : ""}{c.correlation}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}

// ─── Main Analytics Dashboard ─────────────────────────────────────────────────
export default function AnalyticsDashboard({ result }) {
  const [activeTab, setActiveTab] = useState("performance");
  const tabs = [
    { key: "eda", label: "📊 Data Preview" },
    { key: "performance", label: "🏁 Performance" },
    { key: "scatter", label: "⚡ Time vs Score" },
    ...(result.taskType === "Classification" ? [{ key: "matrix", label: "🧮 Confusion" }] : []),
    { key: "params", label: "⚙️ Parameters" },
  ];
  const winnerCM = result.models[0]?.confusionMatrix;

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: 0.3 }}
      className="mt-8 rounded-2xl border border-white/10 bg-white/[0.02] overflow-hidden"
    >
      {/* Tab Bar */}
      <div className="flex items-center gap-1 p-3 border-b border-white/10 flex-wrap">
        {tabs.map((t) => (
          <Tab key={t.key} label={t.label} active={activeTab === t.key} onClick={() => setActiveTab(t.key)} />
        ))}
      </div>

      {/* Panel */}
      <div className="p-5">
        {activeTab === "eda" && <EDAPanel eda={result.eda} />}
        {activeTab === "performance" && <PerformanceChart models={result.models} metric={result.metric} />}
        {activeTab === "scatter" && <ScatterPlot models={result.models} metric={result.metric} />}
        {activeTab === "matrix" && <ConfusionMatrix data={winnerCM} />}
        {activeTab === "params" && <HyperparamAccordion models={result.models} />}
      </div>
    </motion.div>
  );
}
