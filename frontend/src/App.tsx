import React, { useEffect, useLayoutEffect, useRef, useState } from "react";
import {
  LayoutDashboard,
  Images,
  Layers,
  Crosshair,
  Cpu,
  Archive,
  Eye,
  EyeOff,
  Lock,
  ShieldCheck,
  Database,
  ChevronDown,
  Plus,
  Trash2,
  RotateCcw,
  Check,
  Activity,
} from "lucide-react";
import { apiFetch, getActiveLibraryCacheKey, setActiveLibraryCacheKey, setStoredToken } from "./api";
import { DashboardPage } from "./pages/DashboardPage";
import { GalleryPage } from "./pages/GalleryPage";
import { ClustersPage } from "./pages/ClustersPage";
import { SampleLabPage } from "./pages/SampleLabPage";
import { PipelinePage } from "./pages/PipelinePage";
import { ExportPage } from "./pages/ExportPage";
import { CompressTarget, JobState } from "./types";

const IDLE_JOB: JobState = {
  job_id: null,
  kind: "idle",
  status: "idle",
  progress: { stage: "idle", message: "空闲", done: 0, total: 0 },
};

const VALID_TABS = new Set(["dashboard", "gallery", "clusters", "samples", "pipeline", "export"]);

export const App: React.FC = () => {
  const [tab, setTab] = useState<string>(() => {
    try {
      const saved = sessionStorage.getItem("qqvault_active_tab");
      if (saved && VALID_TABS.has(saved)) return saved;
    } catch {
      // ignore
    }
    return "dashboard";
  });
  const [mountedTabs, setMountedTabs] = useState<Record<string, boolean>>(() => ({
    [tab]: true,
  }));
  const tabWindowScrollRef = useRef<Record<string, number>>({});
  const [galleryBackToClusters, setGalleryBackToClusters] = useState<string | null>(null);
  const [privacyMode, setPrivacyMode] = useState<boolean>(true);
  const [nsfwPinRequired, setNsfwPinRequired] = useState<boolean>(false);
  const [authRequired, setAuthRequired] = useState<boolean>(false);
  const [authed, setAuthed] = useState<boolean>(true);
  const [bootReady, setBootReady] = useState<boolean>(false);
  const [loginPwd, setLoginPwd] = useState<string>("");
  const [loginErr, setLoginErr] = useState<string>("");
  const [job, setJob] = useState<JobState>(IDLE_JOB);
  const [galleryInitFilters, setGalleryInitFilters] = useState<Record<string, any> | null>(null);
  const [compressTarget, setCompressTarget] = useState<CompressTarget | null>(null);

  // Project / Library Switcher
  const [activeProject, setActiveProject] = useState<string>("default");
  const [pinnedProject, setPinnedProject] = useState<boolean>(false);
  const [projects, setProjects] = useState<string[]>(["default"]);
  const [projMenuOpen, setProjMenuOpen] = useState<boolean>(false);
  const [newProjName, setNewProjName] = useState<string>("");
  const [projBusy, setProjBusy] = useState<boolean>(false);
  const [projectEpoch, setProjectEpoch] = useState<number>(0);
  const [pyMemMb, setPyMemMb] = useState<number | null>(null);
  const [trimmingMem, setTrimmingMem] = useState<boolean>(false);
  const projMenuRef = useRef<HTMLDivElement>(null);

  const handleTrimMemory = async () => {
    if (trimmingMem) return;
    setTrimmingMem(true);
    try {
      const res = await apiFetch<any>("/api/system/trim-memory", { method: "POST" });
      if (typeof res?.after_rss_mb === "number") {
        setPyMemMb(res.after_rss_mb);
      }
    } catch {
      // ignore
    } finally {
      setTrimmingMem(false);
    }
  };

  const loadProjectList = async () => {
    try {
      const info = await apiFetch("/api/system/info");
      if (info?.active_project) setActiveProject(info.active_project);
      if (info?.library_uid && info.library_uid !== getActiveLibraryCacheKey()) {
        setActiveLibraryCacheKey(info.library_uid);
        setProjectEpoch((n) => n + 1);
      }
      setPinnedProject(!!info?.pinned_project);
      if (Array.isArray(info?.projects) && info.projects.length > 0) {
        setProjects(info.projects);
      }
      if (typeof info?.memory?.rss_mb === "number") {
        setPyMemMb(info.memory.rss_mb);
      }
    } catch {
      // ignore
    }
  };

  const resetPagesForLibraryChange = () => {
    try {
      sessionStorage.removeItem("qqvault_clusters_view_state_v1");
    } catch {
      // ignore
    }
    setGalleryInitFilters(null);
    setGalleryBackToClusters(null);
    setCompressTarget(null);
    tabWindowScrollRef.current = {};
    setMountedTabs({ [tab]: true });
    setProjectEpoch((n) => n + 1);
  };

  const handleSwitchProject = async (targetName: string) => {
    const clean = targetName.trim();
    if (!clean) return;
    if (clean === activeProject) {
      setProjMenuOpen(false);
      return;
    }
    setProjBusy(true);
    try {
      const res = await apiFetch(`/api/system/projects/${encodeURIComponent(clean)}`, {
        method: "POST",
      });
      if (res?.library_uid) setActiveLibraryCacheKey(res.library_uid);
      setActiveProject(res.active_project || clean);
      setNewProjName("");
      setProjMenuOpen(false);
      resetPagesForLibraryChange();
      await loadProjectList();
    } catch (e: any) {
      alert(e.message);
    } finally {
      setProjBusy(false);
    }
  };

  const handleResetCurrentProject = async () => {
    if (
      !window.confirm(
        `确定要清空图库「${activeProject}」吗？\n\n仅清空该图库的数据库记录、缩略图缓存、向量索引与标注（绝不删除任何原始图片，不删除 AI 模型）。清空后可直接扫描新的文件夹！`
      )
    ) {
      return;
    }
    setProjBusy(true);
    try {
      const res = await apiFetch(`/api/system/projects/${encodeURIComponent(activeProject)}/reset`, {
        method: "POST",
      });
      if (res?.library_uid) setActiveLibraryCacheKey(res.library_uid);
      setProjMenuOpen(false);
      resetPagesForLibraryChange();
      await loadProjectList();
      alert(`图库「${activeProject}」已清空，现在可前往「扫描 · AI · 模型」扫描新文件夹！`);
    } catch (e: any) {
      alert(e.message);
    } finally {
      setProjBusy(false);
    }
  };

  const handleDeleteProject = async (name: string) => {
    if (name === activeProject) return;
    if (
      !window.confirm(
        `确定要永久删除非当前图库「${name}」的索引缓存目录吗？\n（仅删除该图库的数据库/缩略图/向量索引，绝不删除任何原始图片文件）`
      )
    ) {
      return;
    }
    setProjBusy(true);
    try {
      await apiFetch(`/api/system/projects/${encodeURIComponent(name)}`, {
        method: "DELETE",
      });
      await loadProjectList();
    } catch (e: any) {
      alert(e.message);
    } finally {
      setProjBusy(false);
    }
  };

  const checkAuth = async () => {
    try {
      const st = await apiFetch("/api/auth/status");
      if (st?.library_uid) setActiveLibraryCacheKey(st.library_uid);
      if (st?.active_project) setActiveProject(st.active_project);
      setAuthRequired(!!st.auth_required);
      setAuthed(!!st.authenticated);
      setNsfwPinRequired(!!st.nsfw_pin_required);
      setPrivacyMode(st.default_privacy_mode !== false);
    } catch {
      // ignore
    } finally {
      setBootReady(true);
    }
  };

  const pollJob = async () => {
    if (!authed) return;
    try {
      const st = await apiFetch<JobState>("/api/jobs/current");
      setJob(st);
      if (typeof st?.memory?.rss_mb === "number") {
        setPyMemMb(st.memory.rss_mb);
      }
      const cpuResUid = st?.lanes?.cpu?.result?.library_uid;
      if (
        st?.lanes?.cpu?.kind === "rebuild_thumbs" &&
        st?.lanes?.cpu?.status === "done" &&
        cpuResUid &&
        cpuResUid !== getActiveLibraryCacheKey()
      ) {
        setActiveLibraryCacheKey(cpuResUid);
        setProjectEpoch((n) => n + 1);
      }
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    checkAuth();
  }, []);

  useEffect(() => {
    if (!authed) return;
    pollJob();
    loadProjectList();
    const timer = setInterval(pollJob, 1500);
    return () => clearInterval(timer);
  }, [authed]);

  useEffect(() => {
    if (!projMenuOpen) return;
    const onDocClick = (e: MouseEvent) => {
      if (projMenuRef.current && !projMenuRef.current.contains(e.target as Node)) {
        setProjMenuOpen(false);
      }
    };
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, [projMenuOpen]);

  const switchTab = (nextTab: string) => {
    if (nextTab !== tab) {
      tabWindowScrollRef.current[tab] = window.scrollY || 0;
    }
    setMountedTabs((prev) => (prev[nextTab] ? prev : { ...prev, [nextTab]: true }));
    setTab(nextTab);
    try {
      sessionStorage.setItem("qqvault_active_tab", nextTab);
    } catch {
      // ignore
    }
  };

  const navigateTab = (nextTab: string) => {
    if (nextTab === "gallery") setGalleryBackToClusters(null);
    switchTab(nextTab);
  };

  // Restore document scroll position when returning to window-scrolled tabs (Dashboard/Samples/Pipeline/Export)
  useLayoutEffect(() => {
    const savedY = tabWindowScrollRef.current[tab] || 0;
    window.scrollTo(0, savedY);
  }, [tab]);

  // Global Boss Key (P) toggles Privacy Mode immediately!
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key.toLowerCase() === "p") {
        togglePrivacyMode();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [privacyMode, nsfwPinRequired]);

  const togglePrivacyMode = async () => {
    if (privacyMode && nsfwPinRequired) {
      const pin = window.prompt("请输入私密专区解锁口令：");
      if (pin === null) return;
      try {
        await apiFetch("/api/auth/verify-nsfw-pin", { method: "POST", body: JSON.stringify({ pin }) });
        setPrivacyMode(false);
      } catch (e: any) {
        alert(e.message);
      }
      return;
    }
    setPrivacyMode((v) => !v);
  };

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoginErr("");
    try {
      const res = await apiFetch("/api/auth/login", {
        method: "POST",
        body: JSON.stringify({ password: loginPwd }),
      });
      if (res.token) setStoredToken(res.token);
      setAuthed(true);
    } catch (err: any) {
      setLoginErr(err.message);
    }
  };

  if (authRequired && !authed) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-zinc-950 p-4">
        <form onSubmit={handleLogin} className="w-full max-w-sm space-y-4 rounded-2xl border border-zinc-800 bg-zinc-900 p-6 shadow-2xl">
          <div className="flex items-center gap-2 text-lg font-bold text-white">
            <Lock className="h-5 w-5 text-indigo-400" /> QQPicVault 远程访问认证
          </div>
          <p className="text-xs text-zinc-400">该远端图库已开启密码保护，请输入访问密码以继续。</p>
          <input
            type="password"
            value={loginPwd}
            onChange={(e) => setLoginPwd(e.target.value)}
            placeholder="输入远程访问密码..."
            className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
          />
          {loginErr && <div className="text-xs text-rose-400">{loginErr}</div>}
          <button type="submit" className="w-full rounded-lg bg-indigo-600 py-2 text-sm font-medium text-white hover:bg-indigo-500">
            解锁进入
          </button>
        </form>
      </div>
    );
  }

  const navItems = [
    { id: "dashboard", label: "空间体检", icon: LayoutDashboard },
    { id: "gallery", label: "多维筛选图库", icon: Images },
    { id: "clusters", label: "相似簇 / 重复", icon: Layers },
    { id: "samples", label: "样本精筛实验室", icon: Crosshair },
    { id: "pipeline", label: "扫描 · AI · 模型", icon: Cpu },
    { id: "export", label: "导出与清理", icon: Archive },
  ];

  const jobBusy = !!job.any_running || job.status === "running" || job.status === "paused";
  const activeCount = job.active_count || (jobBusy ? 1 : 0);

  return (
    <div className="flex min-h-screen flex-col bg-zinc-950 text-zinc-100">
      {/* Top Navigation Bar */}
      <header className="sticky top-0 z-30 flex h-14 items-center justify-between border-b border-zinc-800 bg-zinc-950/90 px-4 backdrop-blur-md">
        <div className="flex items-center gap-5">
          <div className="flex items-center gap-2 font-bold tracking-tight text-white">
            <ShieldCheck className="h-5 w-5 text-indigo-400" />
            <span>QQPicVault</span>
            <span className="hidden rounded bg-indigo-500/20 px-1.5 py-0.5 text-[10px] font-medium text-indigo-300 sm:inline">
              百万级 8G N卡版
            </span>
          </div>

          <nav className="flex items-center gap-1">
            {navItems.map((n) => {
              const Icon = n.icon;
              return (
                <button
                  key={n.id}
                  onClick={() => navigateTab(n.id)}
                  className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                    tab === n.id
                      ? "bg-indigo-600 text-white"
                      : "text-zinc-400 hover:bg-zinc-900 hover:text-zinc-200"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  <span className="hidden md:inline">{n.label}</span>
                </button>
              );
            })}
          </nav>
        </div>

        <div className="flex items-center gap-2">
          {jobBusy && (
            <button
              onClick={() => navigateTab("pipeline")}
              className="flex items-center gap-1.5 rounded-full border border-indigo-500/40 bg-indigo-500/15 px-3 py-1 text-[11px] text-indigo-200"
            >
              <span className="h-2 w-2 animate-pulse rounded-full bg-indigo-400" />
              <span className="max-w-52 truncate">
                {activeCount > 1 ? `[${activeCount} 轨并行] ` : ""}
                {job.progress?.message || job.kind}
              </span>
            </button>
          )}

          {/* Global Live Python RAM Indicator + 1-Click Release */}
          {pyMemMb !== null && (
            <button
              type="button"
              onClick={handleTrimMemory}
              disabled={trimmingMem}
              title="Python 后端实时内存占用（点击立即清理闲置连接/缓存并释放内存给系统）"
              className={`hidden items-center gap-1 rounded-lg border px-2 py-1.5 text-[11px] font-medium transition sm:flex disabled:opacity-60 ${
                pyMemMb >= 4096
                  ? "border-rose-500/50 bg-rose-500/15 text-rose-200 hover:bg-rose-500/25"
                  : pyMemMb >= 2048
                  ? "border-amber-500/40 bg-amber-500/15 text-amber-200 hover:bg-amber-500/25"
                  : "border-zinc-700/80 bg-zinc-900 text-zinc-300 hover:border-indigo-500/50 hover:text-white"
              }`}
            >
              <Activity className={`h-3 w-3 ${trimmingMem ? "animate-spin text-indigo-400" : "text-emerald-400"}`} />
              <span>
                {trimmingMem
                  ? "释放中…"
                  : pyMemMb >= 1024
                  ? `${(pyMemMb / 1024).toFixed(2)} GB`
                  : `${Math.round(pyMemMb)} MB`}
              </span>
              {!trimmingMem && <span className="text-[10px] text-zinc-400">· 释放</span>}
            </button>
          )}

          {/* Project / Library Switcher & Reset Menu */}
          <div ref={projMenuRef} className="relative">
            <button
              type="button"
              onClick={() => {
                if (!projMenuOpen) loadProjectList();
                setProjMenuOpen((v) => !v);
              }}
              title="切换图库 / 新建空图库 / 清空当前库"
              className="flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-xs font-medium text-zinc-200 hover:border-indigo-500/60 hover:bg-zinc-800"
            >
              <Database className="h-3.5 w-3.5 text-indigo-400" />
              <span className="max-w-28 truncate">{activeProject}</span>
              {pinnedProject && (
                <span className="rounded bg-amber-500/20 px-1 py-0.5 text-[9px] text-amber-300">独立</span>
              )}
              <ChevronDown className="h-3 w-3 text-zinc-400" />
            </button>

            {projMenuOpen && (
              <div className="absolute right-0 top-full z-40 mt-2 w-72 rounded-xl border border-zinc-700 bg-zinc-950 p-3 text-xs shadow-2xl">
                <div className="mb-2 flex items-center justify-between">
                  <span className="font-semibold text-zinc-200">切换 / 管理图库（共享 AI 模型）</span>
                  {pinnedProject && (
                    <span className="rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] text-amber-300">多开独立实例</span>
                  )}
                </div>

                <div className="max-h-48 space-y-1 overflow-y-auto pr-0.5">
                  {projects.map((p) => {
                    const isCur = p === activeProject;
                    return (
                      <div
                        key={p}
                        className={`flex items-center justify-between rounded-lg px-2 py-1.5 ${
                          isCur ? "bg-indigo-600/25 text-indigo-200" : "bg-zinc-900/70 text-zinc-300 hover:bg-zinc-800"
                        }`}
                      >
                        <button
                          type="button"
                          disabled={projBusy || jobBusy}
                          onClick={() => handleSwitchProject(p)}
                          className="flex min-w-0 flex-1 items-center gap-1.5 text-left disabled:opacity-50"
                        >
                          {isCur ? (
                            <Check className="h-3.5 w-3.5 shrink-0 text-indigo-400" />
                          ) : (
                            <Database className="h-3.5 w-3.5 shrink-0 text-zinc-500" />
                          )}
                          <span className="truncate font-medium">{p}</span>
                        </button>
                        {!isCur && (
                          <button
                            type="button"
                            disabled={projBusy || jobBusy}
                            onClick={() => handleDeleteProject(p)}
                            title={`删除图库「${p}」的索引缓存`}
                            className="ml-1 rounded p-1 text-zinc-500 hover:bg-zinc-700 hover:text-rose-400 disabled:opacity-40"
                          >
                            <Trash2 className="h-3 w-3" />
                          </button>
                        )}
                      </div>
                    );
                  })}
                </div>

                {/* Create & Switch New Empty Library */}
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    handleSwitchProject(newProjName);
                  }}
                  className="mt-2.5 flex gap-1.5 border-t border-zinc-800 pt-2.5"
                >
                  <input
                    value={newProjName}
                    onChange={(e) => setNewProjName(e.target.value)}
                    placeholder="新建空库名（如 photos）"
                    className="min-w-0 flex-1 rounded-lg border border-zinc-700 bg-zinc-900 px-2 py-1 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                  />
                  <button
                    type="submit"
                    disabled={projBusy || jobBusy || !newProjName.trim()}
                    className="flex shrink-0 items-center gap-1 rounded-lg bg-indigo-600 px-2.5 py-1 font-medium text-white hover:bg-indigo-500 disabled:opacity-40"
                  >
                    <Plus className="h-3.5 w-3.5" /> 新建
                  </button>
                </form>

                {/* Reset Current Library */}
                <div className="mt-2.5 border-t border-zinc-800 pt-2.5">
                  <button
                    type="button"
                    disabled={projBusy || jobBusy}
                    onClick={handleResetCurrentProject}
                    className="flex w-full items-center justify-center gap-1.5 rounded-lg border border-rose-500/40 bg-rose-600/15 py-1.5 font-medium text-rose-300 hover:bg-rose-600/30 disabled:opacity-40"
                  >
                    <RotateCcw className="h-3.5 w-3.5" /> 清空当前库「{activeProject}」重扫
                  </button>
                  {jobBusy && (
                    <div className="mt-1 text-center text-[10px] text-amber-400">
                      有后台任务运行中，请先停止再切库或清空
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>

          {/* Boss Key / NSFW Privacy Mode Toggle */}
          <button
            onClick={togglePrivacyMode}
            title="快捷键 P：一键模糊/显示 R15/R18 NSFW 图片"
            className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
              privacyMode
                ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300 hover:bg-emerald-500/25"
                : "border-pink-500/50 bg-pink-600/20 text-pink-200 hover:bg-pink-600/30"
            }`}
          >
            {privacyMode ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
            <span>{privacyMode ? "隐私遮罩中 (P)" : "NSFW 无码已解锁"}</span>
          </button>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1">
        {!bootReady ? (
          <div className="py-20 text-center text-xs text-zinc-500">正在初始化图库连接...</div>
        ) : (
          <>
        {mountedTabs.dashboard && (
          <div className={tab === "dashboard" ? "block" : "hidden"}>
            <DashboardPage
              key={`dash-${projectEpoch}`}
              active={tab === "dashboard"}
              privacyMode={privacyMode}
              onJumpTab={(t) => navigateTab(t)}
              onJumpGallery={(f) => {
                setGalleryInitFilters(f);
                setGalleryBackToClusters(null);
                switchTab("gallery");
              }}
            />
          </div>
        )}
        {mountedTabs.gallery && (
          <div className={tab === "gallery" ? "block" : "hidden"}>
            <GalleryPage
              key={`gal-${projectEpoch}`}
              active={tab === "gallery"}
              privacyMode={privacyMode}
              initialFilters={galleryInitFilters}
              onConsumeInitialFilters={() => setGalleryInitFilters(null)}
              backToClustersLabel={galleryBackToClusters}
              onBackToClusters={() => navigateTab("clusters")}
              onSendToCompress={(target) => {
                setCompressTarget(target);
                switchTab("export");
              }}
            />
          </div>
        )}
        {mountedTabs.clusters && (
          <div className={tab === "clusters" ? "block" : "hidden"}>
            <ClustersPage
              key={`cl-${projectEpoch}`}
              active={tab === "clusters"}
              privacyMode={privacyMode}
              job={job}
              onRefreshJob={pollJob}
              onOpenClusterInGallery={(cid) => {
                setGalleryInitFilters({ cluster_id: cid });
                setGalleryBackToClusters("返回相似簇");
                switchTab("gallery");
              }}
              onOpenDupGroupInGallery={(gid) => {
                setGalleryInitFilters({ dup_group_id: gid, sort_by: "file_size" });
                setGalleryBackToClusters("返回重复组");
                switchTab("gallery");
              }}
            />
          </div>
        )}
        {mountedTabs.samples && (
          <div className={tab === "samples" ? "block" : "hidden"}>
            <SampleLabPage
              key={`smp-${projectEpoch}`}
              active={tab === "samples"}
              privacyMode={privacyMode}
              onJumpGalleryWithTag={(tagName) => {
                setGalleryInitFilters({ include_tags: [tagName] });
                setGalleryBackToClusters(null);
                switchTab("gallery");
              }}
            />
          </div>
        )}
        {mountedTabs.pipeline && (
          <div className={tab === "pipeline" ? "block" : "hidden"}>
            <PipelinePage
              key={`pip-${projectEpoch}`}
              active={tab === "pipeline"}
              job={job}
              privacyMode={privacyMode}
              onRefreshJob={pollJob}
            />
          </div>
        )}
        {mountedTabs.export && (
          <div className={tab === "export" ? "block" : "hidden"}>
            <ExportPage
              key={`exp-${projectEpoch}`}
              active={tab === "export"}
              job={job}
              onRefreshJob={pollJob}
              compressTarget={compressTarget}
              onClearCompressTarget={() => setCompressTarget(null)}
              onBackToGallery={() => switchTab("gallery")}
              onJumpGalleryWithTag={(tagName) => {
                setGalleryInitFilters({ include_tags: [tagName] });
                setGalleryBackToClusters(null);
                switchTab("gallery");
              }}
            />
          </div>
        )}
          </>
        )}
      </main>
    </div>
  );
};
