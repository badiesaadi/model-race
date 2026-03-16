import { useState } from "react";
import { motion } from "framer-motion";
import toast from "react-hot-toast";
import { Prism as SyntaxHighlighter } from "react-syntax-highlighter";
import { vscDarkPlus, vs } from "react-syntax-highlighter/dist/esm/styles/prism";

export default function CodeBlueprint({ code, dark = true }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = () => {
    navigator.clipboard.writeText(code).then(() => {
      setCopied(true);
      toast.success("Code copied to clipboard!");
      setTimeout(() => setCopied(false), 2000);
    });
  };

  if (!code) return (
    <div className="flex items-center justify-center h-48 text-white/30 text-sm">
      No blueprint available yet.
    </div>
  );

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      className="rounded-2xl overflow-hidden border border-white/10"
    >
      {/* Header bar */}
      <div className="flex items-center justify-between px-4 py-2.5 border-b border-white/10 bg-white/5">
        <div className="flex items-center gap-2">
          <div className="flex gap-1.5">
            <span className="w-3 h-3 rounded-full bg-red-500/70" />
            <span className="w-3 h-3 rounded-full bg-amber-500/70" />
            <span className="w-3 h-3 rounded-full bg-green-500/70" />
          </div>
          <span className="text-xs text-white/40 font-mono ml-2">model_blueprint.py</span>
        </div>
        <button
          onClick={handleCopy}
          className="text-xs px-3 py-1 rounded-lg border border-white/20 text-white/60 hover:text-white hover:border-white/40 transition-all font-mono"
        >
          {copied ? "✓ Copied!" : "Copy"}
        </button>
      </div>

      {/* Code */}
      <div className="max-h-[520px] overflow-auto">
        <SyntaxHighlighter
          language="python"
          style={dark ? vscDarkPlus : vs}
          customStyle={{
            margin: 0,
            padding: "1.25rem",
            background: dark ? "#0a0f1a" : "#fafafa",
            fontSize: "0.72rem",
            lineHeight: "1.6",
            fontFamily: "'JetBrains Mono', 'Fira Code', monospace",
          }}
          showLineNumbers
          lineNumberStyle={{ color: dark ? "#ffffff20" : "#00000030", fontSize: "0.65rem" }}
          wrapLines
        >
          {code}
        </SyntaxHighlighter>
      </div>
    </motion.div>
  );
}
