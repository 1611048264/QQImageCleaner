import React, { useEffect, useState } from "react";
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
} from "lucide-react";
import { apiFetch, setStoredToken } from "./api";
import { DashboardPage } from "./pages/DashboardPage";
import { GalleryPage } from "./pages/GalleryPage";
import { ClustersPage } from "./pages/ClustersPage";
import { SampleLabPage } from "./pages/SampleLabPage";
import { PipelinePage } from "./pages/PipelinePage";
import { ExportPage } from "./pages/ExportPage";
import { JobState } from "./types";

const IDLE_JOB: JobState = {
  job_id: null,
  kind: "idle",
  status: "idle",
  progress: { stage: "idle", message: "空闲", done: 0, total: 0 },
};

export const App: React.FC = () => {
  const [tab, setTab] = useState<string>("dashboard");
  const [clustersMounted, setClustersMounted] = useState<boolean>(false);
  const [galleryBackToClusters, setGalleryBackToClusters] = useState<string | null>(null);
  const [privacyMode, setPrivacyMode] = useState<boolean>(true);
  const [nsfwPinRequired, setNsfwPinRequired] = useState<boolean>(false);
  const [authRequired, setAuthRequired] = useState<boolean>(false);
  const [authed, setAuthed] = useState<boolean>(true);
  const [loginPwd, setLoginPwd] = useState<string>("");
  const [loginErr, setLoginErr] = useState<string>("");
  const [job, setJob] = useState<JobState>(IDLE_JOB);
  const [galleryInitFilters, setGalleryInitFilters] = useState<Record<string, any> | null>(null);

  const checkAuth = async () => {
    try {
      const st = await apiFetch("/api/auth/status");
      setAuthRequired(!!st.auth_required);
      setAuthed(!!st.authenticated);
      setNsfwPinRequired(!!st.nsfw_pin_required);
      setPrivacyMode(st.default_privacy_mode !== false);
    } catch {
      // ignore
    }
  };

  const pollJob = async () => {
    if (!authed) return;
    try {
      const st = await apiFetch<JobState>("/api/jobs/current");
      setJob(st);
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
    const timer = setInterval(pollJob, 1500);
    return () => clearInterval(timer);
  }, [authed]);

  const navigateTab = (nextTab: string) => {
    if (nextTab === "clusters") setClustersMounted(true);
    if (nextTab === "gallery") setGalleryBackToClusters(null);
    setTab(nextTab);
  };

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
        {tab === "dashboard" && (
          <DashboardPage
            privacyMode={privacyMode}
            onJumpTab={(t) => navigateTab(t)}
            onJumpGallery={(f) => {
              setGalleryInitFilters(f);
              setGalleryBackToClusters(null);
              setTab("gallery");
            }}
          />
        )}
        {tab === "gallery" && (
          <GalleryPage
            privacyMode={privacyMode}
            initialFilters={galleryInitFilters}
            onConsumeInitialFilters={() => setGalleryInitFilters(null)}
            backToClustersLabel={galleryBackToClusters}
            onBackToClusters={() => navigateTab("clusters")}
          />
        )}
        {clustersMounted && (
          <div className={tab === "clusters" ? "block" : "hidden"}>
            <ClustersPage
              active={tab === "clusters"}
              privacyMode={privacyMode}
              onOpenClusterInGallery={(cid) => {
                setGalleryInitFilters({ cluster_id: cid });
                setGalleryBackToClusters("返回相似簇");
                setTab("gallery");
              }}
              onOpenDupGroupInGallery={(gid) => {
                setGalleryInitFilters({ dup_group_id: gid, sort_by: "file_size" });
                setGalleryBackToClusters("返回重复组");
                setTab("gallery");
              }}
            />
          </div>
        )}
        {tab === "samples" && <SampleLabPage privacyMode={privacyMode} />}
        {tab === "pipeline" && <PipelinePage job={job} onRefreshJob={pollJob} />}
        {tab === "export" && <ExportPage />}
      </main>
    </div>
  );
};
