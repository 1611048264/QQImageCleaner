import React, { useEffect, useState } from "react";
import { Archive, ShieldAlert, Trash2, RotateCcw, FolderOpen, CheckCircle2, X } from "lucide-react";
import { apiFetch } from "../api";
import { DirPickerModal } from "../components/DirPickerModal";
import { formatBytes, formatMtime } from "../types";

const HISTORY_MODE_LABELS: Record<string, string> = {
  quarantine: "安全隔离批次",
  export_hardlink: "硬链接归档导出",
  export_copy: "完整复制导出",
};

export const ExportPage: React.FC = () => {
  const [sfwDir, setSfwDir] = useState(() => localStorage.getItem("qqvault_sfw_dir") || "");
  const [nsfwDir, setNsfwDir] = useState(() => localStorage.getItem("qqvault_nsfw_dir") || "");
  const [transferMode, setTransferMode] = useState<"hardlink" | "copy">("hardlink");
  const [separateNsfw, setSeparateNsfw] = useState(true);
  const [writeTagTxt, setWriteTagTxt] = useState(true);
  const [writeEagleJson, setWriteEagleJson] = useState(true);
  const [exportResult, setExportResult] = useState<any>(null);

  const [quarantineDir, setQuarantineDir] = useState(() => localStorage.getItem("qqvault_quarantine_dir") || "");
  const [savedHint, setSavedHint] = useState("");
  const [dryRunResult, setDryRunResult] = useState<any>(null);
  const [history, setHistory] = useState<any[]>([]);
  const [pickerTarget, setPickerTarget] = useState<"sfw" | "nsfw" | "quarantine" | null>(null);
  const [busy, setBusy] = useState(false);

  const persistDirConfig = async (patch: {
    default_sfw_export_dir?: string;
    default_nsfw_export_dir?: string;
    default_quarantine_dir?: string;
  }) => {
    try {
      if (patch.default_sfw_export_dir !== undefined) {
        localStorage.setItem("qqvault_sfw_dir", patch.default_sfw_export_dir);
      }
      if (patch.default_nsfw_export_dir !== undefined) {
        localStorage.setItem("qqvault_nsfw_dir", patch.default_nsfw_export_dir);
      }
      if (patch.default_quarantine_dir !== undefined) {
        localStorage.setItem("qqvault_quarantine_dir", patch.default_quarantine_dir);
      }
      await apiFetch("/api/system/config", {
        method: "POST",
        body: JSON.stringify(patch),
      });
      setSavedHint("目录已自动记住");
      setTimeout(() => setSavedHint(""), 2000);
    } catch {
      // ignore
    }
  };

  const loadHistory = async () => {
    const res = await apiFetch("/api/export/history");
    setHistory(res.history || []);
  };

  useEffect(() => {
    loadHistory();
    apiFetch("/api/system/info")
      .then((info) => {
        const cfg = info?.config || {};
        if (cfg.default_sfw_export_dir) {
          setSfwDir(cfg.default_sfw_export_dir);
          localStorage.setItem("qqvault_sfw_dir", cfg.default_sfw_export_dir);
        }
        if (cfg.default_nsfw_export_dir) {
          setNsfwDir(cfg.default_nsfw_export_dir);
          localStorage.setItem("qqvault_nsfw_dir", cfg.default_nsfw_export_dir);
        }
        if (cfg.default_quarantine_dir) {
          setQuarantineDir(cfg.default_quarantine_dir);
          localStorage.setItem("qqvault_quarantine_dir", cfg.default_quarantine_dir);
        }
      })
      .catch(() => {
        // ignore
      });
  }, []);

  const doExport = async () => {
    if (!sfwDir.trim()) {
      alert("请先选择普通保留图导出目录");
      return;
    }
    setBusy(true);
    try {
      const res = await apiFetch("/api/export/keep", {
        method: "POST",
        body: JSON.stringify({
          sfw_dir: sfwDir,
          nsfw_dir: nsfwDir,
          transfer_mode: transferMode,
          separate_nsfw: separateNsfw,
          write_tag_txt: writeTagTxt,
          write_eagle_json: writeEagleJson,
        }),
      });
      setExportResult(res);
      loadHistory();
    } catch (e: any) {
      alert(e.message);
    } finally {
      setBusy(false);
    }
  };

  const doQuarantine = async (dryRun: boolean) => {
    if (!quarantineDir.trim()) {
      alert("请先选择隔离区目录");
      return;
    }
    if (!dryRun && !window.confirm("确认将所有标记为【待删】的图片移入隔离区吗？\n（可随时点击撤销恢复原路径，不会立即永久删除）")) {
      return;
    }
    setBusy(true);
    try {
      const res = await apiFetch("/api/export/quarantine", {
        method: "POST",
        body: JSON.stringify({ quarantine_dir: quarantineDir, dry_run: dryRun }),
      });
      setDryRunResult(res);
      if (!dryRun) loadHistory();
    } catch (e: any) {
      alert(e.message);
    } finally {
      setBusy(false);
    }
  };

  const undoBatch = async (item: any) => {
    if (!window.confirm("确定要把这一批次移入隔离区的图片全部恢复回原始路径吗？")) return;
    setBusy(true);
    try {
      const res = await apiFetch("/api/export/undo", {
        method: "POST",
        body: JSON.stringify({ manifest_path: item.manifest_path || "", history_id: item.id }),
      });
      await loadHistory();
      if (res.already_empty) {
        alert("该批次隔离文件此前已全部恢复或不存在，已从列表中移除。");
      } else {
        const dbHint = res.db_restored > 0 ? `，同步恢复图库记录 ${res.db_restored} 条（状态已重置为未审）` : "";
        alert(`已恢复 ${res.restored} 个文件（失败 ${res.failed}）${dbHint}`);
      }
    } catch (e: any) {
      alert(e.message);
    } finally {
      setBusy(false);
    }
  };

  const deleteHistoryItem = async (id: number) => {
    if (!window.confirm("仅删除这条历史显示记录（不会删除磁盘文件），确认？")) return;
    try {
      await apiFetch(`/api/export/history/${id}`, { method: "DELETE" });
      await loadHistory();
    } catch (e: any) {
      alert(e.message);
    }
  };

  return (
    <div className="mx-auto max-w-5xl space-y-6 p-6">
      <div>
        <h1 className="text-xl font-bold text-white">双通道安全归档导出 & 可撤销清理中心</h1>
        <p className="mt-1 text-xs text-zinc-400">
          对于新版 NTQQ，最安全的方式是：先用下方「双通道导出」将保留的普通图与 NSFW 精品分别归档，确认无误后再用 QQ 客户端清理缓存或移入隔离区。
        </p>
      </div>

      {/* Dual-Channel Export */}
      <div className="space-y-4 rounded-xl border border-emerald-500/30 bg-zinc-900/70 p-5">
        <div className="flex items-center gap-2 text-base font-semibold text-emerald-300">
          <Archive className="h-5 w-5" /> 通道一：导出所有标记「保留」的精选图片（SFW / NSFW 严格隔离）
        </div>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 text-xs">
          <div className="space-y-1">
            <label className="text-zinc-300">SFW 普通珍藏导出根目录</label>
            <div className="flex gap-1.5">
              <input
                value={sfwDir}
                onChange={(e) => setSfwDir(e.target.value)}
                onBlur={(e) => persistDirConfig({ default_sfw_export_dir: e.target.value.trim() })}
                placeholder="如 D:\QQ_Archive_Keep"
                className="flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-zinc-100"
              />
              <button
                onClick={() => setPickerTarget("sfw")}
                className="rounded-lg bg-zinc-800 px-3 text-zinc-200 hover:bg-zinc-700"
              >
                <FolderOpen className="h-4 w-4" />
              </button>
            </div>
          </div>

          <div className="space-y-1">
            <label className="text-pink-300">NSFW 私密珍藏独立导出目录（留空则放主目录下 Archive_NSFW）</label>
            <div className="flex gap-1.5">
              <input
                value={nsfwDir}
                onChange={(e) => setNsfwDir(e.target.value)}
                onBlur={(e) => persistDirConfig({ default_nsfw_export_dir: e.target.value.trim() })}
                placeholder="如 E:\Private_Vault_NSFW"
                className="flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-zinc-100"
              />
              <button
                onClick={() => setPickerTarget("nsfw")}
                className="rounded-lg bg-zinc-800 px-3 text-zinc-200 hover:bg-zinc-700"
              >
                <FolderOpen className="h-4 w-4" />
              </button>
            </div>
          </div>
        </div>

        <div className="flex flex-wrap gap-4 text-xs text-zinc-300">
          <label className="flex items-center gap-1.5">
            <input type="radio" checked={transferMode === "hardlink"} onChange={() => setTransferMode("hardlink")} />
            NTFS 硬链接（同盘秒级完成，0 额外占用，跨盘自动降级为复制）
          </label>
          <label className="flex items-center gap-1.5">
            <input type="radio" checked={transferMode === "copy"} onChange={() => setTransferMode("copy")} />
            完整独立复制（适合拷贝到移动硬盘/新盘）
          </label>
        </div>

        <div className="flex flex-wrap gap-5 text-xs text-zinc-300">
          <label className="flex items-center gap-1.5">
            <input type="checkbox" checked={separateNsfw} onChange={(e) => setSeparateNsfw(e.target.checked)} className="accent-pink-500" />
            严格分离 NSFW（按 2D/3D → 尺度级别 → 角色/月份 自动建子目录）
          </label>
          <label className="flex items-center gap-1.5">
            <input type="checkbox" checked={writeTagTxt} onChange={(e) => setWriteTagTxt(e.target.checked)} className="accent-indigo-500" />
            生成同名 `.txt` 中文 Tag 伴随文件
          </label>
          <label className="flex items-center gap-1.5">
            <input type="checkbox" checked={writeEagleJson} onChange={(e) => setWriteEagleJson(e.target.checked)} className="accent-indigo-500" />
            生成 Eagle/Billfish 兼容标签导入清单 JSON
          </label>
        </div>

        <button
          disabled={busy}
          onClick={doExport}
          className="rounded-lg bg-emerald-600 px-5 py-2 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-40"
        >
          立即归档导出「保留」图片（自动修复 NTQQ 缺失后缀）
        </button>

        {exportResult && (
          <div className="flex items-center gap-2 rounded-lg border border-emerald-500/30 bg-emerald-950/30 p-3 text-xs text-emerald-200">
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            <span>
              导出成功！普通图 {exportResult.exported_sfw} 张，NSFW 私密图 {exportResult.exported_nsfw} 张，共 {formatBytes(exportResult.total_bytes)}。清单：{exportResult.manifest_path}
            </span>
          </div>
        )}
      </div>

      {/* Reversible Quarantine Cleanup */}
      <div className="space-y-4 rounded-xl border border-rose-500/30 bg-zinc-900/70 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-base font-semibold text-rose-300">
            <ShieldAlert className="h-5 w-5" /> 通道二：安全隔离区清理（将「待删」图片移至隔离区，支持 100% 撤销）
          </div>
          {savedHint ? (
            <span className="rounded bg-emerald-500/20 px-2 py-0.5 text-[11px] text-emerald-300">✓ {savedHint}</span>
          ) : quarantineDir ? (
            <span className="text-[11px] text-zinc-500">已持久保存至服务端配置，下次自动填充</span>
          ) : null}
        </div>
        <div className="flex gap-2 text-xs">
          <input
            value={quarantineDir}
            onChange={(e) => setQuarantineDir(e.target.value)}
            onBlur={(e) => persistDirConfig({ default_quarantine_dir: e.target.value.trim() })}
            placeholder="选择同盘隔离回收区目录（如 D:\QQ_Trash_Quarantine，设置一次自动永久记住）"
            className="flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-zinc-100"
          />
          <button
            onClick={() => setPickerTarget("quarantine")}
            className="rounded-lg bg-zinc-800 px-3 text-zinc-200 hover:bg-zinc-700"
          >
            <FolderOpen className="h-4 w-4" />
          </button>
          <button
            disabled={busy}
            onClick={() => doQuarantine(true)}
            className="rounded-lg bg-zinc-800 px-4 py-2 font-medium text-zinc-200 hover:bg-zinc-700"
          >
            预演统计 (Dry-Run)
          </button>
          <button
            disabled={busy}
            onClick={() => doQuarantine(false)}
            className="flex items-center gap-1 rounded-lg bg-rose-600 px-4 py-2 font-medium text-white hover:bg-rose-500"
          >
            <Trash2 className="h-3.5 w-3.5" /> 移入隔离区
          </button>
        </div>

        {dryRunResult && (
          <div className="rounded-lg border border-zinc-800 bg-zinc-950 p-3 text-xs text-zinc-300">
            {dryRunResult.dry_run ? (
              <span>
                预演结果：将移动 <b className="text-rose-300">{dryRunResult.would_move}</b> 张待删图片，预计释放{" "}
                <b className="text-emerald-300">{formatBytes(dryRunResult.reclaimable_bytes)}</b> 空间。
              </span>
            ) : (
              <span>
                已安全移入隔离区 <b className="text-rose-300">{dryRunResult.moved_count}</b> 张（释放{" "}
                <b className="text-emerald-300">{formatBytes(dryRunResult.reclaimed_bytes)}</b>）。确认无误后手动清空该目录即可彻底释放磁盘！
              </span>
            )}
          </div>
        )}
      </div>

      {/* History & Undo */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
        <h2 className="mb-3 text-sm font-semibold text-zinc-200">历史导出与隔离记录</h2>
        {history.length === 0 ? (
          <div className="py-6 text-center text-xs text-zinc-500">暂无记录</div>
        ) : (
          <div className="space-y-2 text-xs">
            {history.map((h) => (
              <div key={h.id} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2">
                <div>
                  <span className="font-medium text-zinc-200">{HISTORY_MODE_LABELS[h.mode] || h.mode}</span> · {h.item_count} 张 ({formatBytes(h.total_bytes)})
                  {h.created_at > 86400 && (
                    <span className="ml-2 font-mono text-[10px] text-zinc-500">{formatMtime(h.created_at)}</span>
                  )}
                  <div className="text-[11px] text-zinc-500">{h.target_dir}</div>
                </div>
                <div className="flex items-center gap-1.5">
                  {h.mode === "quarantine" && h.manifest_path && (
                    <button
                      disabled={busy}
                      onClick={() => undoBatch(h)}
                      className="flex items-center gap-1 rounded bg-amber-600/80 px-2.5 py-1 text-white hover:bg-amber-500 disabled:opacity-40"
                    >
                      <RotateCcw className="h-3.5 w-3.5" /> 撤销恢复原位
                    </button>
                  )}
                  <button
                    disabled={busy}
                    onClick={() => deleteHistoryItem(h.id)}
                    title="移除该条历史记录（不删磁盘文件）"
                    className="rounded bg-zinc-800 p-1 text-zinc-400 hover:bg-zinc-700 hover:text-zinc-200 disabled:opacity-40"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      <DirPickerModal
        open={pickerTarget !== null}
        title="选择远端目录"
        onClose={() => setPickerTarget(null)}
        onSelect={(dir) => {
          if (pickerTarget === "sfw") {
            setSfwDir(dir);
            persistDirConfig({ default_sfw_export_dir: dir });
          } else if (pickerTarget === "nsfw") {
            setNsfwDir(dir);
            persistDirConfig({ default_nsfw_export_dir: dir });
          } else if (pickerTarget === "quarantine") {
            setQuarantineDir(dir);
            persistDirConfig({ default_quarantine_dir: dir });
          }
        }}
      />
    </div>
  );
};
