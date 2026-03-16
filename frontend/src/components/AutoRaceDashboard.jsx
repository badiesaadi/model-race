import { useState, useCallback, useRef } from "react";
import { motion, AnimatePresence } from "framer-motion";

// ─── Constants ────────────────────────────────────────────────────────────────
const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:5000/api";

const MODEL_COLORS = {
  "Logistic Regression": { track: "#00e5ff", glow: "#00e5ff55", emoji: "🔵" },
  "Random Forest":       { track: "#00ff9d", glow: "#00ff9d55", emoji: "🌲" },
  SVC:                   { track: "#ff6b35", glow: "#ff6b3555", emoji: "🔴" },
  "Linear Regression":   { track: "#a78bfa", glow: "#a78bfa55", emoji: "🟣" },
  SVR:                   { track: "#ffd60a", glow: "#ffd60a55", emoji: "🟡" },
};

const getColor = (name) =>
  MODEL_COLORS[name] || { track: "#ffffff", glow: "#ffffff33", emoji: "⚪" };

// ─── Medal helper ─────────────────────────────────────────────────────────────
const medal = (rank) => ["🥇", "🥈", "🥉"][rank - 1] || `#${rank}`;

// ─── Drag-and-Drop Zone ───────────────────────────────────────────────────────
function DropZone({ onFile }) {
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef();

  const handleDrop = useCallback(
    (e) => {
      e.preventDefault();
      setDragging(false);
      const file = e.dataTransfer.files[0];
      if (file && file.name.endsWith(".csv")) onFile(file);
    },
    [onFile]
  );

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      className={`relative border-2 border-dashed rounded-2xl p-12 text-center cursor-pointer transition-all duration-300 ${
        dragging
          ? "border-cyan-400 bg-cyan-400/10 scale-[1.02]"
          : "border-white/20 hover:border-cyan-400/60 hover:bg-white/5"
      }`}
      onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
      onClick={() => inputRef.current.click()}
    >
      <input
        ref={inputRef}
        type="file"
        accept=".csv"
        className="hidden"
        onChange={(e) => onFile(e.target.files[0])}
      />
      <div className="text-5xl mb-4">📂</div>
      <p className="text-lg font-semibold text-white/80">
        Drop your CSV dataset here
      </p>
      <p className="text-sm text-white/40 mt-1">or click to browse — up to 50 MB</p>

      {dragging && (
        <motion.div
          layoutId="dragGlow"
          className="absolute inset-0 rounded-2xl bg-cyan-400/5 pointer-events-none"
          animate={{ opacity: [0.5, 1, 0.5] }}
          transition={{ repeat: Infinity, duration: 1 }}
        />
      )}
    </motion.div>
  );
}

// ─── Race Track ───────────────────────────────────────────────────────────────
function RaceTrack({ models, isRacing, isDone }) {
  // Normalize scores to 0–100 track positions
  const maxScore = Math.max(...models.map((m) => Math.abs(m.score)), 0.001);

  return (
    <div className="space-y-4 my-8">
      {models.map((model, idx) => {
        const pct = isDone
          ? Math.max(5, (Math.abs(model.score) / maxScore) * 90) + 5
          : isRacing ? 5 : 0;
        const color = getColor(model.name);

        return (
          <div key={model.name} className="flex items-center gap-4">
            {/* Label */}
            <div className="w-44 text-right shrink-0">
              <p className="text-xs font-bold tracking-widest uppercase text-white/60">
                {model.name}
              </p>
            </div>

            {/* Track */}
            <div className="flex-1 relative h-10 rounded-full overflow-hidden bg-white/5 border border-white/10">
              {/* Lane stripes */}
              <div className="absolute inset-0 flex">
                {[...Array(20)].map((_, i) => (
                  <div key={i} className="flex-1 border-r border-white/5" />
                ))}
              </div>

              {/* Moving car bar */}
              <motion.div
                className="absolute top-0 left-0 h-full rounded-full"
                style={{
                  background: `linear-gradient(90deg, transparent, ${color.track}33, ${color.track})`,
                  boxShadow: isDone ? `0 0 20px ${color.glow}` : "none",
                }}
                initial={{ width: "0%" }}
                animate={{ width: isRacing || isDone ? `${pct}%` : "0%" }}
                transition={
                  isRacing && !isDone
                    ? { duration: 2.5, ease: "easeInOut", delay: idx * 0.3 }
                    : isDone
                    ? {
                        duration: 1.5,
                        ease: [0.16, 1, 0.3, 1],
                        delay: idx * 0.15,
                      }
                    : { duration: 0 }
                }
              />

              {/* Car emoji at tip */}
              <motion.div
                className="absolute top-1/2 -translate-y-1/2 text-lg leading-none select-none"
                initial={{ left: "0%" }}
                animate={{
                  left:
                    isRacing || isDone
                      ? `calc(${pct}% - 20px)`
                      : "0%",
                }}
                transition={
                  isDone
                    ? { duration: 1.5, ease: [0.16, 1, 0.3, 1], delay: idx * 0.15 }
                    : isRacing
                    ? { duration: 2.5, ease: "easeInOut", delay: idx * 0.3 }
                    : {}
                }
              >
                {color.emoji}
              </motion.div>
            </div>

            {/* Score */}
            <div className="w-28 shrink-0 text-left">
              {isDone ? (
                <motion.span
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  transition={{ delay: 0.5 + idx * 0.15 }}
                  className="font-mono text-sm font-bold"
                  style={{ color: color.track }}
                >
                  {medal(model.rank)} {(model.score * 100).toFixed(2)}%
                </motion.span>
              ) : (
                <span className="text-white/30 text-xs">—</span>
              )}
            </div>
          </div>
        );
      })}

      {/* Finish line */}
      <div className="flex items-center gap-4">
        <div className="w-44" />
        <div className="flex-1 flex justify-end pr-[5%]">
          <div className="h-12 w-px bg-white/30 border-l border-dashed border-white/50 relative">
            <span className="absolute -top-6 -left-5 text-xs text-white/40 whitespace-nowrap">
              🏁 FINISH
            </span>
          </div>
        </div>
        <div className="w-28" />
      </div>
    </div>
  );
}

// ─── Winner Card ──────────────────────────────────────────────────────────────
function WinnerCard({ result }) {
  const winner = result.models[0];
  const color = getColor(winner.name);

  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.8 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={{ type: "spring", stiffness: 200, damping: 18 }}
      className="rounded-2xl p-6 border text-center relative overflow-hidden"
      style={{
        borderColor: color.track,
        background: `radial-gradient(ellipse at center, ${color.glow} 0%, transparent 70%)`,
      }}
    >
      <div className="text-5xl mb-2">🏆</div>
      <p className="text-xs uppercase tracking-widest text-white/40 mb-1">
        {result.taskType} Winner
      </p>
      <h3 className="text-2xl font-black" style={{ color: color.track }}>
        {winner.name}
      </h3>
      <p className="text-sm text-white/60 mt-1">
        {result.metric}:{" "}
        <span className="font-bold text-white">
          {(winner.score * 100).toFixed(2)}%
        </span>
        &nbsp;·&nbsp;
        {winner.executionTime}ms
      </p>
    </motion.div>
  );
}

// ─── Leaderboard Table ────────────────────────────────────────────────────────
function LeaderboardTable({ records }) {
  if (!records.length) return null;
  return (
    <motion.div
      initial={{ opacity: 0, y: 30 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: 0.3 }}
      className="mt-12"
    >
      <h2 className="text-lg font-black tracking-widest uppercase text-white/50 mb-4">
        📋 Historical Leaderboard
      </h2>
      <div className="rounded-xl overflow-hidden border border-white/10">
        <table className="w-full text-sm">
          <thead>
            <tr className="bg-white/5 text-white/40 uppercase text-xs tracking-widest">
              <th className="px-4 py-3 text-left">Dataset</th>
              <th className="px-4 py-3 text-left">Task</th>
              <th className="px-4 py-3 text-left">Winner</th>
              <th className="px-4 py-3 text-left">Score</th>
              <th className="px-4 py-3 text-left">Rows</th>
            </tr>
          </thead>
          <tbody>
            {records.map((r, i) => {
              const top = r.models?.sort((a, b) => b.score - a.score)[0];
              const color = getColor(top?.name || "");
              return (
                <tr
                  key={r._id}
                  className={`border-t border-white/5 ${i % 2 === 0 ? "" : "bg-white/[0.02]"}`}
                >
                  <td className="px-4 py-3 text-white/70 truncate max-w-[160px]">
                    {r.datasetName}
                  </td>
                  <td className="px-4 py-3">
                    <span
                      className={`text-xs px-2 py-0.5 rounded-full font-bold ${
                        r.taskType === "Classification"
                          ? "bg-cyan-400/20 text-cyan-400"
                          : "bg-purple-400/20 text-purple-400"
                      }`}
                    >
                      {r.taskType}
                    </span>
                  </td>
                  <td
                    className="px-4 py-3 font-bold"
                    style={{ color: color.track }}
                  >
                    {r.winner}
                  </td>
                  <td className="px-4 py-3 font-mono text-white/60">
                    {top ? `${(top.score * 100).toFixed(1)}%` : "—"}
                  </td>
                  <td className="px-4 py-3 text-white/40">{r.rowCount?.toLocaleString()}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </motion.div>
  );
}

// ─── Stats Pills ──────────────────────────────────────────────────────────────
function StatPills({ result }) {
  const pills = [
    { label: "Task", value: result.taskType },
    { label: "Rows", value: result.rowCount?.toLocaleString() },
    { label: "Features", value: result.featureCount },
    { label: "Metric", value: result.metric },
    { label: "Missing → Filled", value: result.missingValuesFilled },
  ];
  return (
    <div className="flex flex-wrap gap-2 mb-6">
      {pills.map((p) => (
        <span
          key={p.label}
          className="px-3 py-1 rounded-full text-xs bg-white/5 border border-white/10 text-white/60"
        >
          <span className="text-white/30">{p.label}: </span>
          <span className="text-white font-semibold">{p.value}</span>
        </span>
      ))}
    </div>
  );
}

// ─── Main Dashboard ───────────────────────────────────────────────────────────
export default function AutoRaceDashboard() {
  const [file, setFile] = useState(null);
  const [columns, setColumns] = useState([]);
  const [targetCol, setTargetCol] = useState("");
  const [status, setStatus] = useState("idle"); // idle | parsing | racing | done | error
  const [raceResult, setRaceResult] = useState(null);
  const [leaderboard, setLeaderboard] = useState([]);
  const [error, setError] = useState("");
  const [isRacing, setIsRacing] = useState(false);
  const [isDone, setIsDone] = useState(false);

  // Parse CSV headers in-browser
  const handleFile = useCallback((f) => {
    setFile(f);
    setStatus("parsing");
    setRaceResult(null);
    setError("");
    setIsDone(false);

    const reader = new FileReader();
    reader.onload = (e) => {
      const firstLine = e.target.result.split("\n")[0];
      const cols = firstLine
        .split(",")
        .map((c) => c.trim().replace(/^"|"$/g, ""))
        .filter(Boolean);
      setColumns(cols);
      setTargetCol(cols[cols.length - 1] || "");
      setStatus("ready");
    };
    reader.readAsText(f.slice(0, 4096)); // only read first 4KB for headers
  }, []);

  const fetchLeaderboard = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/race/leaderboard`);
      const data = await res.json();
      setLeaderboard(Array.isArray(data) ? data : []);
    } catch (_) {}
  }, []);

  const startRace = useCallback(async () => {
    if (!file || !targetCol) return;
    setStatus("racing");
    setIsRacing(true);
    setIsDone(false);
    setError("");

    const form = new FormData();
    form.append("dataset", file);
    form.append("targetColumn", targetCol);
    form.append("datasetName", file.name);

    try {
      const res = await fetch(`${API_BASE}/race/run`, {
        method: "POST",
        body: form,
      });
      const data = await res.json();

      if (!res.ok || data.error) {
        throw new Error(data.error || "Race failed");
      }

      setRaceResult(data);
      setStatus("done");
      setIsRacing(false);

      // Small delay then animate final positions
      setTimeout(() => setIsDone(true), 400);
      fetchLeaderboard();
    } catch (err) {
      setError(err.message);
      setStatus("error");
      setIsRacing(false);
    }
  }, [file, targetCol, fetchLeaderboard]);

  const reset = () => {
    setFile(null);
    setColumns([]);
    setTargetCol("");
    setStatus("idle");
    setRaceResult(null);
    setError("");
    setIsRacing(false);
    setIsDone(false);
  };

  return (
    <div className="min-h-screen bg-[#080c14] text-white font-[var(--font-body)] overflow-x-hidden">
      {/* Background grid */}
      <div
        className="fixed inset-0 pointer-events-none opacity-20"
        style={{
          backgroundImage: `
            linear-gradient(rgba(0,229,255,0.07) 1px, transparent 1px),
            linear-gradient(90deg, rgba(0,229,255,0.07) 1px, transparent 1px)
          `,
          backgroundSize: "60px 60px",
        }}
      />

      {/* Glow orb */}
      <div className="fixed top-0 left-1/2 -translate-x-1/2 w-[800px] h-[400px] rounded-full bg-cyan-500/10 blur-[120px] pointer-events-none" />

      <div className="relative max-w-4xl mx-auto px-6 py-16">
        {/* Header */}
        <motion.header
          initial={{ opacity: 0, y: -30 }}
          animate={{ opacity: 1, y: 0 }}
          className="text-center mb-14"
        >
          <div className="inline-flex items-center gap-2 px-4 py-1.5 rounded-full border border-cyan-400/30 bg-cyan-400/5 text-xs text-cyan-400 tracking-widest uppercase mb-6">
            🏎️ Auto-ML Arena
          </div>
          <h1
            className="text-5xl md:text-6xl font-black tracking-tight"
            style={{
              background: "linear-gradient(135deg, #ffffff 30%, #00e5ff)",
              WebkitBackgroundClip: "text",
              WebkitTextFillColor: "transparent",
            }}
          >
            Model Race
          </h1>
          <p className="text-white/40 mt-3 text-lg max-w-lg mx-auto">
            Upload any CSV. Pick a target. Watch your models race to the finish.
          </p>
        </motion.header>

        {/* Step 1: Upload */}
        <AnimatePresence mode="wait">
          {status === "idle" && (
            <motion.div key="upload" exit={{ opacity: 0, y: -20 }}>
              <DropZone onFile={handleFile} />
            </motion.div>
          )}

          {/* Step 2: Configure */}
          {(status === "ready" || status === "racing") && (
            <motion.div
              key="configure"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              className="space-y-6"
            >
              {/* File info */}
              <div className="flex items-center gap-3 bg-white/5 rounded-xl px-4 py-3 border border-white/10">
                <span className="text-2xl">📄</span>
                <div className="flex-1 min-w-0">
                  <p className="text-sm font-semibold truncate">{file?.name}</p>
                  <p className="text-xs text-white/40">
                    {columns.length} columns detected
                  </p>
                </div>
                <button
                  onClick={reset}
                  className="text-xs text-white/30 hover:text-white/70 transition-colors px-2 py-1 rounded hover:bg-white/5"
                >
                  ✕ Change
                </button>
              </div>

              {/* Target column selector */}
              <div>
                <label className="block text-xs uppercase tracking-widest text-white/40 mb-2">
                  Target Variable
                </label>
                <select
                  value={targetCol}
                  onChange={(e) => setTargetCol(e.target.value)}
                  disabled={status === "racing"}
                  className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-3 text-white text-sm focus:outline-none focus:border-cyan-400/60 focus:ring-1 focus:ring-cyan-400/30 transition-all disabled:opacity-50"
                >
                  {columns.map((col) => (
                    <option key={col} value={col} className="bg-[#080c14]">
                      {col}
                    </option>
                  ))}
                </select>
                <p className="text-xs text-white/30 mt-1.5">
                  The engine will auto-detect Classification vs Regression
                </p>
              </div>

              {/* Race button */}
              {status !== "racing" && (
                <motion.button
                  whileHover={{ scale: 1.02 }}
                  whileTap={{ scale: 0.97 }}
                  onClick={startRace}
                  className="w-full py-4 rounded-xl font-black text-base tracking-widest uppercase transition-all"
                  style={{
                    background: "linear-gradient(135deg, #00e5ff, #0070f3)",
                    boxShadow: "0 0 30px #00e5ff33",
                  }}
                >
                  🚦 Start the Race
                </motion.button>
              )}

              {/* Racing state */}
              {status === "racing" && (
                <div className="text-center py-4">
                  <motion.div
                    animate={{ rotate: 360 }}
                    transition={{ repeat: Infinity, duration: 1, ease: "linear" }}
                    className="inline-block text-3xl mb-2"
                  >
                    ⚙️
                  </motion.div>
                  <p className="text-white/50 text-sm">
                    Training models concurrently…
                  </p>
                </div>
              )}

              {/* Live race track during racing */}
              {status === "racing" && raceResult === null && (
                <RaceTrack
                  models={[
                    { name: "Logistic Regression", score: 0, rank: 1 },
                    { name: "Random Forest", score: 0, rank: 2 },
                    { name: "SVC", score: 0, rank: 3 },
                  ]}
                  isRacing={true}
                  isDone={false}
                />
              )}
            </motion.div>
          )}

          {/* Step 3: Results */}
          {(status === "done" || (raceResult && status === "done")) && (
            <motion.div
              key="results"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              className="space-y-6"
            >
              <StatPills result={raceResult} />

              <RaceTrack
                models={raceResult.models}
                isRacing={false}
                isDone={isDone}
              />

              <WinnerCard result={raceResult} />

              {/* Detailed model cards */}
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mt-4">
                {raceResult.models.map((m, i) => {
                  const color = getColor(m.name);
                  return (
                    <motion.div
                      key={m.name}
                      initial={{ opacity: 0, y: 20 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ delay: 0.6 + i * 0.1 }}
                      className="rounded-xl p-4 border bg-white/[0.03]"
                      style={{ borderColor: `${color.track}40` }}
                    >
                      <div className="flex items-center justify-between mb-2">
                        <span className="text-lg">{color.emoji}</span>
                        <span className="text-xs text-white/30 font-mono">
                          {m.executionTime}ms
                        </span>
                      </div>
                      <p
                        className="text-sm font-bold"
                        style={{ color: color.track }}
                      >
                        {m.name}
                      </p>
                      <p className="text-xl font-black text-white mt-1">
                        {(m.score * 100).toFixed(2)}
                        <span className="text-xs text-white/40 font-normal ml-1">
                          %
                        </span>
                      </p>
                      <p className="text-xs text-white/30 mt-0.5">
                        {raceResult.metric}
                      </p>
                    </motion.div>
                  );
                })}
              </div>

              <motion.button
                whileHover={{ scale: 1.02 }}
                whileTap={{ scale: 0.97 }}
                onClick={reset}
                className="w-full py-3 rounded-xl border border-white/10 text-white/50 hover:text-white hover:border-white/30 text-sm font-semibold tracking-widest uppercase transition-all"
              >
                ↺ Race Another Dataset
              </motion.button>
            </motion.div>
          )}

          {/* Error state */}
          {status === "error" && (
            <motion.div
              key="error"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              className="rounded-xl p-6 border border-red-500/30 bg-red-500/5 text-center"
            >
              <div className="text-4xl mb-3">💥</div>
              <p className="text-red-400 font-semibold">{error}</p>
              <button
                onClick={reset}
                className="mt-4 text-xs text-white/40 hover:text-white transition-colors"
              >
                Try again →
              </button>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Leaderboard */}
        {leaderboard.length > 0 && <LeaderboardTable records={leaderboard} />}

        {/* Load leaderboard on first render */}
        {leaderboard.length === 0 && status === "idle" && (
          <motion.button
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 1 }}
            onClick={fetchLeaderboard}
            className="mt-12 w-full text-xs text-white/20 hover:text-white/40 transition-colors"
          >
            View leaderboard →
          </motion.button>
        )}
      </div>
    </div>
  );
}
