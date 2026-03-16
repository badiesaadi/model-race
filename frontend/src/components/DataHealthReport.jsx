import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";

const SEVERITY_CONFIG = {
  critical: { bg: "bg-red-500/10", border: "border-red-500/30", icon: "🔴", label: "Critical", text: "text-red-400" },
  warning:  { bg: "bg-amber-500/10", border: "border-amber-500/30", icon: "🟡", label: "Warning", text: "text-amber-400" },
  ok:       { bg: "bg-green-500/10", border: "border-green-500/30", icon: "🟢", label: "OK", text: "text-green-400" },
};

const GRADE_CONFIG = {
  A: { color: "text-green-400",  ring: "ring-green-400/30",  bg: "bg-green-400/10",  label: "Excellent",  desc: "Data is clean and well-structured." },
  B: { color: "text-cyan-400",   ring: "ring-cyan-400/30",   bg: "bg-cyan-400/10",   label: "Good",       desc: "Minor issues detected, handled automatically." },
  C: { color: "text-amber-400",  ring: "ring-amber-400/30",  bg: "bg-amber-400/10",  label: "Fair",       desc: "Moderate data quality concerns." },
  D: { color: "text-red-400",    ring: "ring-red-400/30",    bg: "bg-red-400/10",    label: "Poor",       desc: "Significant data quality issues present." },
};

function StatBar({ label, value, max = 100, color = "#00e5ff", unit = "%" }) {
  const pct = Math.min(100, (value / max) * 100);
  return (
    <div className="space-y-1">
      <div className="flex justify-between text-xs">
        <span className="text-white/50">{label}</span>
        <span className="text-white/70 font-mono">{value}{unit}</span>
      </div>
      <div className="h-1.5 bg-white/5 rounded-full overflow-hidden">
        <motion.div
          initial={{ width: 0 }}
          animate={{ width: `${pct}%` }}
          transition={{ duration: 0.8, ease: [0.16, 1, 0.3, 1] }}
          className="h-full rounded-full"
          style={{ background: color }}
        />
      </div>
    </div>
  );
}

function FeatureStatsTable({ stats }) {
  const [expanded, setExpanded] = useState(false);
  const shown = expanded ? stats : stats.slice(0, 5);

  const sevColor = (s) => s === "critical" ? "text-red-400" : s === "warning" ? "text-amber-400" : "text-green-400";

  return (
    <div>
      <p className="text-xs uppercase tracking-widest text-white/40 mb-2 mt-4">Numeric Feature Analysis</p>
      <div className="overflow-x-auto rounded-xl border border-white/10">
        <table className="w-full text-xs">
          <thead className="bg-white/5">
            <tr>
              {["Column", "Skewness", "Kurtosis", "IQR", "Outliers", "Status"].map(h => (
                <th key={h} className="px-3 py-2 text-left text-white/40 font-semibold whitespace-nowrap">{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {shown.map((s, i) => (
              <tr key={s.column} className={i % 2 === 0 ? "" : "bg-white/[0.02]"}>
                <td className="px-3 py-2 font-mono text-white/70 truncate max-w-[80px]">{s.column}</td>
                <td className={`px-3 py-2 font-mono ${Math.abs(s.skewness) > 1 ? "text-amber-400" : "text-white/60"}`}>
                  {s.skewness > 0 ? "+" : ""}{s.skewness}
                </td>
                <td className="px-3 py-2 font-mono text-white/50">{s.kurtosis}</td>
                <td className="px-3 py-2 font-mono text-white/50">{s.iqr}</td>
                <td className={`px-3 py-2 font-mono ${s.outlierPct > 5 ? "text-amber-400" : "text-white/50"}`}>
                  {s.outlierCount} <span className="text-white/30">({s.outlierPct}%)</span>
                </td>
                <td className={`px-3 py-2 font-bold ${sevColor(s.severity)}`}>
                  {s.severity === "critical" ? "🔴" : s.severity === "warning" ? "🟡" : "🟢"} {s.severity}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {stats.length > 5 && (
        <button onClick={() => setExpanded(!expanded)}
          className="mt-2 text-xs text-cyan-400/70 hover:text-cyan-400 transition-colors">
          {expanded ? "↑ Show less" : `↓ Show ${stats.length - 5} more columns`}
        </button>
      )}
    </div>
  );
}

export default function DataHealthReport({ audit, dark }) {
  const [open, setOpen] = useState(true);
  if (!audit) return null;

  const grade = GRADE_CONFIG[audit.grade] || GRADE_CONFIG.C;
  const hasCritical = audit.issues?.some(i => i.severity === "critical");

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      className={`rounded-2xl border overflow-hidden ${
        hasCritical ? "border-red-500/30 bg-red-500/5" : "border-white/10 bg-white/[0.02]"
      }`}
    >
      {/* Header toggle */}
      <button
        onClick={() => setOpen(!open)}
        className="w-full flex items-center justify-between px-5 py-4 hover:bg-white/5 transition-colors"
      >
        <div className="flex items-center gap-4">
          {/* Grade ring */}
          <div className={`relative w-14 h-14 rounded-full ring-2 ${grade.ring} ${grade.bg} flex items-center justify-center shrink-0`}>
            <span className={`text-2xl font-black ${grade.color}`}>{audit.grade}</span>
          </div>
          <div className="text-left">
            <p className="text-sm font-bold text-white/80">🔬 Pre-Race Technical Report</p>
            <p className={`text-xs mt-0.5 ${grade.color}`}>
              Health Score: <b>{audit.healthScore}/100</b> — {grade.label}. {grade.desc}
            </p>
            {hasCritical && (
              <p className="text-xs text-red-400 mt-0.5 font-semibold">⚠️ Critical issues detected — review before starting</p>
            )}
          </div>
        </div>
        <div className="text-white/30 text-sm">{open ? "▲" : "▼"}</div>
      </button>

      <AnimatePresence>
        {open && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.25 }}
          >
            <div className="px-5 pb-5 space-y-4 border-t border-white/10">
              {/* Quick stats */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mt-4">
                {[
                  { label: "Rows",       value: audit.rowCount?.toLocaleString(),    icon: "📋" },
                  { label: "Columns",    value: audit.columnCount,                   icon: "📐" },
                  { label: "Missing",    value: `${audit.missingPct}%`,              icon: "❓" },
                  { label: "Duplicates", value: audit.duplicateCount,                icon: "♊" },
                ].map(s => (
                  <div key={s.label} className="rounded-xl bg-white/5 border border-white/10 p-3 text-center">
                    <p className="text-lg">{s.icon}</p>
                    <p className="text-base font-black text-white mt-1">{s.value}</p>
                    <p className="text-xs text-white/40">{s.label}</p>
                  </div>
                ))}
              </div>

              {/* Health score bar */}
              <StatBar
                label="Overall Data Health"
                value={audit.healthScore}
                color={audit.healthScore >= 80 ? "#00e5ff" : audit.healthScore >= 60 ? "#ffd60a" : "#ff6b35"}
              />

              {/* Issues list */}
              {audit.issues?.length > 0 && (
                <div className="space-y-2">
                  <p className="text-xs uppercase tracking-widest text-white/40">Detected Issues</p>
                  {audit.issues.map((issue, i) => {
                    const cfg = SEVERITY_CONFIG[issue.severity] || SEVERITY_CONFIG.ok;
                    return (
                      <div key={i} className={`flex items-start gap-3 p-3 rounded-xl border ${cfg.bg} ${cfg.border}`}>
                        <span className="mt-0.5 shrink-0">{cfg.icon}</span>
                        <div>
                          <span className={`text-[10px] font-bold uppercase tracking-wider ${cfg.text}`}>{cfg.label}</span>
                          <p className="text-xs text-white/65 mt-0.5 leading-relaxed">{issue.message}</p>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}

              {audit.issues?.length === 0 && (
                <div className="flex items-center gap-3 p-3 rounded-xl bg-green-500/10 border border-green-500/25">
                  <span>✅</span>
                  <p className="text-xs text-green-400 font-semibold">No significant data quality issues found. You're good to race!</p>
                </div>
              )}

              {/* Feature stats table */}
              {audit.featureStats?.length > 0 && (
                <FeatureStatsTable stats={audit.featureStats} />
              )}

              {/* Imbalance ratio */}
              {audit.imbalanceRatio && audit.imbalanceRatio > 1 && (
                <div className={`p-3 rounded-xl border ${
                  audit.imbalanceRatio > 10 ? "bg-red-500/10 border-red-500/25" : "bg-amber-500/10 border-amber-500/25"
                }`}>
                  <p className="text-xs font-bold text-white/70 mb-1">⚖️ Class Imbalance</p>
                  <p className="text-xs text-white/50">
                    Majority:Minority class ratio is <b className="text-white/80">{audit.imbalanceRatio}:1</b>.
                    {audit.imbalanceRatio > 3 && " SMOTE oversampling will be applied during training."}
                  </p>
                </div>
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>
  );
}
