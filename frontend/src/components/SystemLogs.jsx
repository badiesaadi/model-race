import { useEffect, useRef } from "react";
import { motion, AnimatePresence } from "framer-motion";

function parseLogType(msg) {
  if (msg.includes("FATAL") || msg.includes("✗") || msg.includes("failed")) return "error";
  if (msg.includes("🏆") || msg.includes("Winner") || msg.includes("Done")) return "success";
  if (msg.includes("⚠") || msg.includes("warning")) return "warn";
  if (msg.includes("✓")) return "ok";
  return "info";
}

const typeStyles = {
  error:   "text-red-400",
  success: "text-green-400",
  warn:    "text-amber-400",
  ok:      "text-cyan-400",
  info:    "text-white/60",
};

const typeIcons = {
  error:   "✗",
  success: "★",
  warn:    "⚠",
  ok:      "✓",
  info:    "›",
};

export default function SystemLogs({ logs, isRunning }) {
  const endRef = useRef(null);
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [logs]);

  return (
    <div className="rounded-2xl overflow-hidden border border-white/10 bg-[#030608]">
      {/* Terminal header */}
      <div className="flex items-center gap-2 px-4 py-2.5 border-b border-white/10 bg-white/[0.03]">
        <div className="flex gap-1.5">
          <span className="w-3 h-3 rounded-full bg-red-500/60" />
          <span className="w-3 h-3 rounded-full bg-amber-500/60" />
          <span className="w-3 h-3 rounded-full bg-green-500/60" />
        </div>
        <span className="text-xs text-white/40 font-mono ml-2">system.log</span>
        {isRunning && (
          <span className="ml-auto flex items-center gap-1.5 text-xs text-cyan-400">
            <motion.span animate={{ opacity:[1,0,1] }} transition={{ repeat:Infinity, duration:1 }}>●</motion.span>
            RUNNING
          </span>
        )}
        {!isRunning && logs.length > 0 && (
          <span className="ml-auto text-xs text-green-400">● COMPLETE</span>
        )}
      </div>

      {/* Log body */}
      <div className="h-64 overflow-y-auto p-4 font-mono text-xs space-y-0.5">
        {logs.length === 0 && !isRunning && (
          <p className="text-white/20 italic">Waiting for race to start…</p>
        )}
        <AnimatePresence initial={false}>
          {logs.map((entry, i) => {
            const type = parseLogType(entry.message);
            return (
              <motion.div
                key={i}
                initial={{ opacity: 0, x: -6 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ duration: 0.15 }}
                className={`flex items-start gap-2 leading-relaxed ${typeStyles[type]}`}
              >
                <span className="opacity-50 mt-0.5 shrink-0">{typeIcons[type]}</span>
                <span>{entry.message}</span>
              </motion.div>
            );
          })}
        </AnimatePresence>
        {isRunning && (
          <motion.div
            animate={{ opacity:[1,0] }}
            transition={{ repeat:Infinity, duration:0.8 }}
            className="text-cyan-400"
          >
            ▋
          </motion.div>
        )}
        <div ref={endRef} />
      </div>
    </div>
  );
}
