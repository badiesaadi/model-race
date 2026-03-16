import { useState, useCallback, useRef, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";
import toast, { Toaster } from "react-hot-toast";
import AnalyticsDashboard from "./AnalyticsDashboard";

const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:5000/api";

const MODEL_COLORS = {
  "Logistic Regression": { track: "#00e5ff", glow: "#00e5ff55", emoji: "🔵" },
  "Random Forest":       { track: "#00ff9d", glow: "#00ff9d55", emoji: "🌲" },
  SVC:                   { track: "#ff6b35", glow: "#ff6b3555", emoji: "🔴" },
  "Linear Regression":   { track: "#a78bfa", glow: "#a78bfa55", emoji: "🟣" },
  SVR:                   { track: "#ffd60a", glow: "#ffd60a55", emoji: "🟡" },
};
const getColor = (name) => MODEL_COLORS[name] || { track: "#ffffff", glow: "#ffffff33", emoji: "⚪" };
const medal = (rank) => ["🥇","🥈","🥉"][rank-1] || `#${rank}`;

// ─── Dark/Light Toggle ────────────────────────────────────────────────────────
function ThemeToggle({ dark, setDark }) {
  return (
    <button
      onClick={() => setDark(!dark)}
      className="fixed top-4 right-4 z-50 px-3 py-2 rounded-xl border text-xs font-bold transition-all"
      style={{
        background: dark ? "rgba(255,255,255,0.05)" : "rgba(0,0,0,0.05)",
        borderColor: dark ? "rgba(255,255,255,0.15)" : "rgba(0,0,0,0.15)",
        color: dark ? "#fff" : "#000",
      }}
    >
      {dark ? "☀️ Light" : "🌙 Dark"}
    </button>
  );
}

// ─── Skeleton Loader ──────────────────────────────────────────────────────────
function SkeletonRaceTrack() {
  return (
    <div className="space-y-4 my-8 animate-pulse">
      {[1,2,3].map((i) => (
        <div key={i} className="flex items-center gap-4">
          <div className="w-44 h-4 bg-white/10 rounded-full" />
          <div className="flex-1 h-10 bg-white/5 rounded-full overflow-hidden">
            <motion.div
              className="h-full bg-gradient-to-r from-white/5 via-white/10 to-white/5"
              animate={{ x: ["-100%", "200%"] }}
              transition={{ duration: 1.5, repeat: Infinity, ease: "linear", delay: i * 0.2 }}
            />
          </div>
          <div className="w-28 h-4 bg-white/5 rounded-full" />
        </div>
      ))}
    </div>
  );
}

// ─── Progress Bar ─────────────────────────────────────────────────────────────
function TrainingProgressBar({ phase }) {
  const phases = ["Uploading", "Preprocessing", "Training", "Analyzing"];
  const idx = phases.indexOf(phase);
  const pct = idx < 0 ? 0 : ((idx + 1) / phases.length) * 100;
  return (
    <div className="my-4">
      <div className="flex justify-between text-xs text-white/40 mb-1">
        <span>{phase || "Starting…"}</span>
        <span>{Math.round(pct)}%</span>
      </div>
      <div className="h-1.5 bg-white/10 rounded-full overflow-hidden">
        <motion.div
          className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-blue-500"
          initial={{ width: 0 }}
          animate={{ width: `${pct}%` }}
          transition={{ duration: 0.5 }}
        />
      </div>
      <div className="flex justify-between mt-2">
        {phases.map((p, i) => (
          <span key={p} className={`text-xs ${i <= idx ? "text-cyan-400" : "text-white/20"}`}>
            {i <= idx ? "✓" : "○"} {p}
          </span>
        ))}
      </div>
    </div>
  );
}

// ─── Drop Zone ────────────────────────────────────────────────────────────────
function DropZone({ onFile, dark }) {
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef();
  const handleDrop = useCallback((e) => {
    e.preventDefault(); setDragging(false);
    const file = e.dataTransfer.files[0];
    if (file && file.name.endsWith(".csv")) onFile(file);
    else toast.error("Please upload a CSV file.");
  }, [onFile]);
  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }}
      className={`relative border-2 border-dashed rounded-2xl p-12 text-center cursor-pointer transition-all duration-300 ${
        dragging ? "border-cyan-400 bg-cyan-400/10 scale-[1.02]" : dark ? "border-white/20 hover:border-cyan-400/60 hover:bg-white/5" : "border-gray-300 hover:border-cyan-500/60 hover:bg-gray-50"
      }`}
      onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
      onClick={() => inputRef.current.click()}
    >
      <input ref={inputRef} type="file" accept=".csv" className="hidden" onChange={(e) => { if(e.target.files[0]) onFile(e.target.files[0]); }} />
      <div className="text-5xl mb-4">📂</div>
      <p className={`text-lg font-semibold ${dark ? "text-white/80" : "text-gray-700"}`}>Drop your CSV dataset here</p>
      <p className={`text-sm mt-1 ${dark ? "text-white/40" : "text-gray-400"}`}>or click to browse — up to 50 MB</p>
    </motion.div>
  );
}

// ─── Race Track ───────────────────────────────────────────────────────────────
function RaceTrack({ models, isRacing, isDone }) {
  const maxScore = Math.max(...models.map((m) => Math.abs(m.score)), 0.001);
  return (
    <div className="space-y-4 my-8">
      {models.map((model, idx) => {
        const pct = isDone ? Math.max(5, (Math.abs(model.score) / maxScore) * 90) + 5 : isRacing ? 5 : 0;
        const color = getColor(model.name);
        return (
          <div key={model.name} className="flex items-center gap-4">
            <div className="w-44 text-right shrink-0">
              <p className="text-xs font-bold tracking-widest uppercase text-white/60">{model.name}</p>
            </div>
            <div className="flex-1 relative h-10 rounded-full overflow-hidden bg-white/5 border border-white/10">
              <div className="absolute inset-0 flex">{[...Array(20)].map((_,i)=><div key={i} className="flex-1 border-r border-white/5"/>)}</div>
              <motion.div
                className="absolute top-0 left-0 h-full rounded-full"
                style={{ background: `linear-gradient(90deg, transparent, ${color.track}33, ${color.track})`, boxShadow: isDone ? `0 0 20px ${color.glow}` : "none" }}
                initial={{ width: "0%" }}
                animate={{ width: isRacing || isDone ? `${pct}%` : "0%" }}
                transition={isDone ? { duration: 1.5, ease: [0.16,1,0.3,1], delay: idx*0.15 } : isRacing ? { duration: 2.5, ease: "easeInOut", delay: idx*0.3 } : { duration: 0 }}
              />
              <motion.div
                className="absolute top-1/2 -translate-y-1/2 text-lg leading-none select-none"
                initial={{ left: "0%" }}
                animate={{ left: isRacing || isDone ? `calc(${pct}% - 20px)` : "0%" }}
                transition={isDone ? { duration: 1.5, ease: [0.16,1,0.3,1], delay: idx*0.15 } : isRacing ? { duration: 2.5, ease: "easeInOut", delay: idx*0.3 } : {}}
              >
                {color.emoji}
              </motion.div>
            </div>
            <div className="w-28 shrink-0 text-left">
              {isDone ? (
                <motion.span initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.5+idx*0.15 }} className="font-mono text-sm font-bold" style={{ color: color.track }}>
                  {medal(model.rank)} {(model.score*100).toFixed(2)}%
                </motion.span>
              ) : <span className="text-white/30 text-xs">—</span>}
            </div>
          </div>
        );
      })}
      <div className="flex items-center gap-4">
        <div className="w-44" />
        <div className="flex-1 flex justify-end pr-[5%]">
          <div className="h-12 w-px bg-white/30 border-l border-dashed border-white/50 relative">
            <span className="absolute -top-6 -left-5 text-xs text-white/40 whitespace-nowrap">🏁 FINISH</span>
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
      initial={{ opacity: 0, scale: 0.8 }} animate={{ opacity: 1, scale: 1 }} transition={{ type: "spring", stiffness: 200, damping: 18 }}
      className="rounded-2xl p-6 border text-center relative overflow-hidden"
      style={{ borderColor: color.track, background: `radial-gradient(ellipse at center, ${color.glow} 0%, transparent 70%)` }}
    >
      <div className="text-5xl mb-2">🏆</div>
      <p className="text-xs uppercase tracking-widest text-white/40 mb-1">{result.taskType} Winner</p>
      <h3 className="text-2xl font-black" style={{ color: color.track }}>{winner.name}</h3>
      <p className="text-sm text-white/60 mt-1">{result.metric}: <span className="font-bold text-white">{(winner.score*100).toFixed(2)}%</span> · {winner.executionTime}ms</p>
    </motion.div>
  );
}

// ─── Export Buttons ───────────────────────────────────────────────────────────
function ExportButtons({ result }) {
  const exportPDF = async () => {
    try {
      const { jsPDF } = await import("jspdf");
      const doc = new jsPDF();
      doc.setFontSize(18);
      doc.text("Model Race — Race Report", 14, 22);
      doc.setFontSize(11);
      doc.text(`Dataset: ${result.datasetName || "Unknown"}`, 14, 34);
      doc.text(`Task: ${result.taskType}  |  Metric: ${result.metric}  |  Winner: ${result.winner}`, 14, 42);
      doc.text(`Rows: ${result.rowCount}  |  Features: ${result.featureCount}`, 14, 50);
      doc.setFontSize(13);
      doc.text("Model Results", 14, 64);
      const rows = result.models.map((m) => [m.rank, m.name, `${(m.score*100).toFixed(2)}%`, `${m.executionTime}ms`]);
      const { default: autoTable } = await import("jspdf-autotable");
      autoTable(doc, { head: [["Rank","Model","Score","Time"]], body: rows, startY: 70, theme: "grid", headStyles: { fillColor: [0,180,220] } });
      doc.save(`model-race-report-${Date.now()}.pdf`);
      toast.success("PDF exported!");
    } catch (e) {
      toast.error("PDF export failed: " + e.message);
    }
  };

  const downloadCSV = () => {
    if (!result.preprocessedCsvB64) { toast.error("No preprocessed data available."); return; }
    try {
      const bytes = atob(result.preprocessedCsvB64);
      const blob = new Blob([bytes], { type: "text/csv" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url; a.download = "preprocessed_data.csv"; a.click();
      URL.revokeObjectURL(url);
      toast.success("Preprocessed CSV downloaded!");
    } catch (e) {
      toast.error("Download failed.");
    }
  };

  return (
    <div className="flex gap-3 mt-4">
      <motion.button whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.97 }} onClick={exportPDF}
        className="flex-1 py-2.5 rounded-xl text-xs font-bold uppercase tracking-widest border border-cyan-400/30 text-cyan-400 hover:bg-cyan-400/10 transition-all">
        📄 Export PDF Report
      </motion.button>
      <motion.button whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.97 }} onClick={downloadCSV}
        className="flex-1 py-2.5 rounded-xl text-xs font-bold uppercase tracking-widest border border-green-400/30 text-green-400 hover:bg-green-400/10 transition-all">
        📥 Download Clean CSV
      </motion.button>
    </div>
  );
}

// ─── Leaderboard ──────────────────────────────────────────────────────────────
function LeaderboardTable({ records }) {
  if (!records.length) return null;
  return (
    <motion.div initial={{ opacity: 0, y: 30 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.3 }} className="mt-12">
      <h2 className="text-lg font-black tracking-widest uppercase text-white/50 mb-4">📋 Historical Leaderboard</h2>
      <div className="rounded-xl overflow-hidden border border-white/10">
        <table className="w-full text-sm">
          <thead><tr className="bg-white/5 text-white/40 uppercase text-xs tracking-widest">
            {["Dataset","Task","Winner","Score","Rows"].map(h=><th key={h} className="px-4 py-3 text-left">{h}</th>)}
          </tr></thead>
          <tbody>
            {records.map((r, i) => {
              const top = r.models?.sort((a,b)=>b.score-a.score)[0];
              const color = getColor(top?.name||"");
              return (
                <tr key={r._id} className={`border-t border-white/5 ${i%2===0?"":"bg-white/[0.02]"}`}>
                  <td className="px-4 py-3 text-white/70 truncate max-w-[160px]">{r.datasetName}</td>
                  <td className="px-4 py-3"><span className={`text-xs px-2 py-0.5 rounded-full font-bold ${r.taskType==="Classification"?"bg-cyan-400/20 text-cyan-400":"bg-purple-400/20 text-purple-400"}`}>{r.taskType}</span></td>
                  <td className="px-4 py-3 font-bold" style={{ color: color.track }}>{r.winner}</td>
                  <td className="px-4 py-3 font-mono text-white/60">{top?`${(top.score*100).toFixed(1)}%`:"—"}</td>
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

// ─── Main Dashboard ───────────────────────────────────────────────────────────
export default function AutoRaceDashboard() {
  const [dark, setDark] = useState(true);
  const [file, setFile] = useState(null);
  const [columns, setColumns] = useState([]);
  const [targetCol, setTargetCol] = useState("");
  const [status, setStatus] = useState("idle");
  const [raceResult, setRaceResult] = useState(null);
  const [leaderboard, setLeaderboard] = useState([]);
  const [error, setError] = useState("");
  const [isRacing, setIsRacing] = useState(false);
  const [isDone, setIsDone] = useState(false);
  const [trainPhase, setTrainPhase] = useState("");

  const handleFile = useCallback((f) => {
    setFile(f); setStatus("parsing"); setRaceResult(null); setError(""); setIsDone(false);
    const reader = new FileReader();
    reader.onload = (e) => {
      const firstLine = e.target.result.split("\n")[0];
      const cols = firstLine.split(",").map(c=>c.trim().replace(/^"|"$/g,"")).filter(Boolean);
      setColumns(cols); setTargetCol(cols[cols.length-1]||""); setStatus("ready");
      toast.success(`Detected ${cols.length} columns`);
    };
    reader.readAsText(f.slice(0,4096));
  }, []);

  const fetchLeaderboard = useCallback(async () => {
    try { const res = await fetch(`${API_BASE}/race/leaderboard`); const data = await res.json(); setLeaderboard(Array.isArray(data)?data:[]); }
    catch(_) {}
  }, []);

  const startRace = useCallback(async () => {
    if (!file||!targetCol) return;
    setStatus("racing"); setIsRacing(true); setIsDone(false); setError("");
    setTrainPhase("Uploading");
    const form = new FormData();
    form.append("dataset", file); form.append("targetColumn", targetCol); form.append("datasetName", file.name);
    try {
      toast.loading("Training models concurrently…", { id: "race" });
      setTrainPhase("Preprocessing");
      setTimeout(() => setTrainPhase("Training"), 800);
      setTimeout(() => setTrainPhase("Analyzing"), 2000);
      const res = await fetch(`${API_BASE}/race/run`, { method: "POST", body: form });
      const data = await res.json();
      toast.dismiss("race");
      if (!res.ok||data.error) throw new Error(data.error||"Race failed");
      setRaceResult(data); setStatus("done"); setIsRacing(false);
      toast.success(`🏆 ${data.winner} wins with ${(data.models[0].score*100).toFixed(1)}% ${data.metric}!`);
      setTimeout(()=>setIsDone(true), 400);
      fetchLeaderboard();
    } catch(err) {
      toast.dismiss("race");
      setError(err.message); setStatus("error"); setIsRacing(false);
      toast.error(err.message);
    }
  }, [file, targetCol, fetchLeaderboard]);

  const reset = () => {
    setFile(null); setColumns([]); setTargetCol(""); setStatus("idle");
    setRaceResult(null); setError(""); setIsRacing(false); setIsDone(false); setTrainPhase("");
  };

  const bg = dark ? "#080c14" : "#f4f6fa";
  const textPrimary = dark ? "#ffffff" : "#0d1420";

  return (
    <div className="min-h-screen overflow-x-hidden" style={{ background: bg, color: textPrimary, fontFamily: "'Syne', sans-serif" }}>
      <Toaster position="top-right" toastOptions={{ style: { background: dark?"#0d1420":"#fff", color: dark?"#fff":"#000", border: "1px solid rgba(0,229,255,0.3)" }, duration: 3500 }} />
      <ThemeToggle dark={dark} setDark={setDark} />

      {/* Background */}
      <div className="fixed inset-0 pointer-events-none opacity-20" style={{ backgroundImage: `linear-gradient(rgba(0,229,255,0.07) 1px, transparent 1px), linear-gradient(90deg, rgba(0,229,255,0.07) 1px, transparent 1px)`, backgroundSize: "60px 60px" }} />
      <div className="fixed top-0 left-1/2 -translate-x-1/2 w-[800px] h-[400px] rounded-full bg-cyan-500/10 blur-[120px] pointer-events-none" />

      <div className="relative max-w-4xl mx-auto px-6 py-16">
        {/* Header */}
        <motion.header initial={{ opacity:0, y:-30 }} animate={{ opacity:1, y:0 }} className="text-center mb-14">
          <div className="inline-flex items-center gap-2 px-4 py-1.5 rounded-full border border-cyan-400/30 bg-cyan-400/5 text-xs text-cyan-400 tracking-widest uppercase mb-6">🏎️ Auto-ML Arena v2</div>
          <h1 className="text-5xl md:text-6xl font-black tracking-tight" style={{ background: "linear-gradient(135deg, currentColor 30%, #00e5ff)", WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent" }}>Model Race</h1>
          <p className={`mt-3 text-lg max-w-lg mx-auto ${dark?"text-white/40":"text-gray-500"}`}>Upload any CSV. Pick a target. Watch your models race to the finish.</p>
        </motion.header>

        <AnimatePresence mode="wait">
          {/* Upload */}
          {status === "idle" && <motion.div key="upload" exit={{ opacity:0, y:-20 }}><DropZone onFile={handleFile} dark={dark} /></motion.div>}

          {/* Configure */}
          {(status === "ready" || status === "racing") && (
            <motion.div key="configure" initial={{ opacity:0, y:20 }} animate={{ opacity:1, y:0 }} exit={{ opacity:0 }} className="space-y-6">
              <div className={`flex items-center gap-3 rounded-xl px-4 py-3 border ${dark?"bg-white/5 border-white/10":"bg-gray-100 border-gray-200"}`}>
                <span className="text-2xl">📄</span>
                <div className="flex-1 min-w-0">
                  <p className="text-sm font-semibold truncate">{file?.name}</p>
                  <p className={`text-xs ${dark?"text-white/40":"text-gray-400"}`}>{columns.length} columns detected</p>
                </div>
                <button onClick={reset} className={`text-xs px-2 py-1 rounded hover:bg-white/5 transition-colors ${dark?"text-white/30 hover:text-white/70":"text-gray-400 hover:text-gray-600"}`}>✕ Change</button>
              </div>

              <div>
                <label className={`block text-xs uppercase tracking-widest mb-2 ${dark?"text-white/40":"text-gray-500"}`}>Target Variable</label>
                <select value={targetCol} onChange={(e)=>setTargetCol(e.target.value)} disabled={status==="racing"}
                  className={`w-full rounded-xl px-4 py-3 text-sm focus:outline-none focus:ring-1 focus:ring-cyan-400/30 transition-all disabled:opacity-50 ${dark?"bg-white/5 border border-white/10 text-white":"bg-white border border-gray-200 text-gray-800"}`}>
                  {columns.map(col=><option key={col} value={col} style={{ background: dark?"#080c14":"#fff" }}>{col}</option>)}
                </select>
                <p className={`text-xs mt-1.5 ${dark?"text-white/30":"text-gray-400"}`}>The engine will auto-detect Classification vs Regression</p>
              </div>

              {status !== "racing" && (
                <motion.button whileHover={{ scale:1.02 }} whileTap={{ scale:0.97 }} onClick={startRace}
                  className="w-full py-4 rounded-xl font-black text-base tracking-widest uppercase text-black transition-all"
                  style={{ background: "linear-gradient(135deg, #00e5ff, #0070f3)", boxShadow: "0 0 30px #00e5ff33" }}>
                  🚦 Start the Race
                </motion.button>
              )}

              {status === "racing" && (
                <div className="space-y-4">
                  <TrainingProgressBar phase={trainPhase} />
                  <SkeletonRaceTrack />
                </div>
              )}
            </motion.div>
          )}

          {/* Results */}
          {status === "done" && raceResult && (
            <motion.div key="results" initial={{ opacity:0 }} animate={{ opacity:1 }} className="space-y-6">
              {/* Stats pills */}
              <div className="flex flex-wrap gap-2">
                {[["Task",raceResult.taskType],["Rows",raceResult.rowCount?.toLocaleString()],["Features",raceResult.featureCount],["Metric",raceResult.metric],["Missing→Filled",raceResult.missingValuesFilled]].map(([l,v])=>(
                  <span key={l} className={`px-3 py-1 rounded-full text-xs border ${dark?"bg-white/5 border-white/10 text-white/60":"bg-white border-gray-200 text-gray-600"}`}>
                    <span className={dark?"text-white/30":"text-gray-400"}>{l}: </span><span className="font-semibold">{v}</span>
                  </span>
                ))}
              </div>

              <RaceTrack models={raceResult.models} isRacing={false} isDone={isDone} />
              <WinnerCard result={raceResult} />

              {/* Model cards */}
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                {raceResult.models.map((m,i)=>{
                  const color = getColor(m.name);
                  return (
                    <motion.div key={m.name} initial={{ opacity:0, y:20 }} animate={{ opacity:1, y:0 }} transition={{ delay:0.6+i*0.1 }}
                      className={`rounded-xl p-4 border ${dark?"bg-white/[0.03]":"bg-white"}`} style={{ borderColor: `${color.track}40` }}>
                      <div className="flex items-center justify-between mb-2">
                        <span className="text-lg">{color.emoji}</span>
                        <span className={`text-xs font-mono ${dark?"text-white/30":"text-gray-400"}`}>{m.executionTime}ms</span>
                      </div>
                      <p className="text-sm font-bold" style={{ color: color.track }}>{m.name}</p>
                      <p className="text-xl font-black mt-1">{(m.score*100).toFixed(2)}<span className={`text-xs font-normal ml-1 ${dark?"text-white/40":"text-gray-400"}`}>%</span></p>
                      <p className={`text-xs mt-0.5 ${dark?"text-white/30":"text-gray-400"}`}>{raceResult.metric}</p>
                    </motion.div>
                  );
                })}
              </div>

              <ExportButtons result={raceResult} />
              <AnalyticsDashboard result={raceResult} />

              <motion.button whileHover={{ scale:1.02 }} whileTap={{ scale:0.97 }} onClick={reset}
                className={`w-full py-3 rounded-xl border text-sm font-semibold tracking-widest uppercase transition-all ${dark?"border-white/10 text-white/50 hover:text-white hover:border-white/30":"border-gray-200 text-gray-500 hover:text-gray-800 hover:border-gray-300"}`}>
                ↺ Race Another Dataset
              </motion.button>
            </motion.div>
          )}

          {/* Error */}
          {status === "error" && (
            <motion.div key="error" initial={{ opacity:0 }} animate={{ opacity:1 }} className="rounded-xl p-6 border border-red-500/30 bg-red-500/5 text-center">
              <div className="text-4xl mb-3">💥</div>
              <p className="text-red-400 font-semibold">{error}</p>
              <button onClick={reset} className="mt-4 text-xs text-white/40 hover:text-white transition-colors">Try again →</button>
            </motion.div>
          )}
        </AnimatePresence>

        {leaderboard.length > 0 && <LeaderboardTable records={leaderboard} />}
        {leaderboard.length === 0 && status === "idle" && (
          <motion.button initial={{ opacity:0 }} animate={{ opacity:1 }} transition={{ delay:1 }} onClick={fetchLeaderboard}
            className="mt-12 w-full text-xs text-white/20 hover:text-white/40 transition-colors">
            View leaderboard →
          </motion.button>
        )}
      </div>
    </div>
  );
}
