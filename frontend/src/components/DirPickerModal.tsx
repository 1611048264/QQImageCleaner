import React, { useEffect, useState } from "react";
import { Folder, FolderOpen, ArrowUp, HardDrive, X, Check } from "lucide-react";
import { apiFetch } from "../api";

interface Props {
  open: boolean;
  title?: string;
  initialPath?: string;
  onClose: () => void;
  onSelect: (path: string) => void;
}

export const DirPickerModal: React.FC<Props> = ({ open, title = "选择远端电脑目录", initialPath = "", onClose, onSelect }) => {
  const [current, setCurrent] = useState(initialPath);
  const [parent, setParent] = useState("");
  const [entries, setEntries] = useState<Array<{ name: string; path: string }>>([]);
  const [error, setError] = useState("");
  const [manualInput, setManualInput] = useState(initialPath);

  const loadDir = async (target: string) => {
    setError("");
    try {
      const res = await apiFetch(`/api/system/browse-dirs?path=${encodeURIComponent(target)}`);
      setCurrent(res.current || "");
      setManualInput(res.current || "");
      setParent(res.parent || "");
      setEntries(res.entries || []);
      if (res.error) setError(res.error);
    } catch (e: any) {
      setError(e.message);
    }
  };

  useEffect(() => {
    if (open) {
      loadDir(initialPath || "");
    }
  }, [open]);

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="flex max-h-[82vh] w-full max-w-2xl flex-col rounded-xl border border-zinc-800 bg-zinc-900 shadow-2xl">
        <div className="flex items-center justify-between border-b border-zinc-800 px-4 py-3">
          <div className="flex items-center gap-2 font-semibold text-zinc-100">
            <FolderOpen className="h-5 w-5 text-indigo-400" />
            <span>{title}</span>
          </div>
          <button onClick={onClose} className="rounded p-1 text-zinc-400 hover:bg-zinc-800 hover:text-white">
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="flex gap-2 border-b border-zinc-800 p-3">
          <button
            onClick={() => loadDir("")}
            className="flex items-center gap-1 rounded-lg bg-zinc-800 px-2.5 py-1.5 text-xs text-zinc-200 hover:bg-zinc-700"
            title="返回磁盘列表"
          >
            <HardDrive className="h-3.5 w-3.5" /> 盘符
          </button>
          <button
            onClick={() => loadDir(parent)}
            disabled={!current}
            className="flex items-center gap-1 rounded-lg bg-zinc-800 px-2.5 py-1.5 text-xs text-zinc-200 hover:bg-zinc-700 disabled:opacity-40"
          >
            <ArrowUp className="h-3.5 w-3.5" /> 上一级
          </button>
          <input
            value={manualInput}
            onChange={(e) => setManualInput(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && loadDir(manualInput)}
            placeholder="输入完整目录路径回车跳转..."
            className="flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-sm text-zinc-100 focus:border-indigo-500 focus:outline-none"
          />
          <button
            onClick={() => loadDir(manualInput)}
            className="rounded-lg bg-zinc-800 px-3 py-1.5 text-xs text-zinc-200 hover:bg-zinc-700"
          >
            进入
          </button>
        </div>

        {error && <div className="bg-rose-500/15 px-4 py-2 text-xs text-rose-300">{error}</div>}

        <div className="flex-1 overflow-y-auto p-2">
          {entries.length === 0 ? (
            <div className="py-10 text-center text-sm text-zinc-500">该目录下无子文件夹</div>
          ) : (
            <div className="grid grid-cols-1 gap-1 sm:grid-cols-2">
              {entries.map((ent) => (
                <button
                  key={ent.path}
                  onClick={() => loadDir(ent.path)}
                  className="flex items-center gap-2 rounded-lg px-3 py-2 text-left text-sm text-zinc-200 hover:bg-zinc-800"
                >
                  <Folder className="h-4 w-4 shrink-0 text-amber-400" />
                  <span className="truncate">{ent.name}</span>
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="flex items-center justify-between border-t border-zinc-800 px-4 py-3">
          <div className="truncate text-xs text-zinc-400">当前: {current || "未选择具体目录"}</div>
          <div className="flex gap-2">
            <button onClick={onClose} className="rounded-lg bg-zinc-800 px-4 py-1.5 text-sm text-zinc-300 hover:bg-zinc-700">
              取消
            </button>
            <button
              disabled={!current}
              onClick={() => {
                onSelect(current);
                onClose();
              }}
              className="flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-1.5 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-40"
            >
              <Check className="h-4 w-4" /> 选定此目录
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
