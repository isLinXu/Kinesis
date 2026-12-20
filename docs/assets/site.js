/* Kinesis GitHub Pages Interactive Controls: Bilingual i18n, Theme, Video Chapters, Tabs, Gallery, Lightbox */

(function () {
  "use strict";

  const root = document.documentElement;
  const langBtn = document.getElementById("lang-toggle");
  const themeBtn = document.getElementById("theme-toggle");

  // 1. Bilingual EN / ZH Switcher
  function applyLang(lang) {
    const isZh = lang === "zh";
    root.setAttribute("data-lang", isZh ? "zh" : "en");
    root.lang = isZh ? "zh-CN" : "en";
    document.querySelectorAll("[data-en][data-zh]").forEach((el) => {
      el.textContent = isZh ? el.getAttribute("data-zh") : el.getAttribute("data-en");
    });
    if (langBtn) {
      langBtn.textContent = isZh ? "🌐 English" : "🌐 中文";
    }
    try {
      localStorage.setItem("kinesis_lang", isZh ? "zh" : "en");
    } catch (_) {}
  }

  let initLang = "en";
  try {
    const qp = new URLSearchParams(window.location.search).get("lang");
    const saved = localStorage.getItem("kinesis_lang");
    if (qp === "zh" || qp === "en") initLang = qp;
    else if (saved === "zh" || saved === "en") initLang = saved;
  } catch (_) {}
  applyLang(initLang);

  if (langBtn) {
    langBtn.addEventListener("click", () => {
      const cur = root.getAttribute("data-lang") || "en";
      applyLang(cur === "en" ? "zh" : "en");
    });
  }

  // 2. Dark / Light Theme Toggle
  function applyTheme(theme) {
    const t = theme === "light" ? "light" : "dark";
    root.setAttribute("data-theme", t);
    if (themeBtn) {
      themeBtn.textContent = t === "dark" ? "☀️" : "🌙";
      themeBtn.setAttribute("aria-label", t === "dark" ? "Switch to light mode" : "Switch to dark mode");
    }
    try {
      localStorage.setItem("kinesis_theme", t);
    } catch (_) {}
  }

  let initTheme = "dark";
  try {
    const savedT = localStorage.getItem("kinesis_theme");
    if (savedT === "light" || savedT === "dark") initTheme = savedT;
  } catch (_) {}
  applyTheme(initTheme);

  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const cur = root.getAttribute("data-theme") || "dark";
      applyTheme(cur === "dark" ? "light" : "dark");
    });
  }

  // 3. Code2Video Interactive Chapter Navigation & Dual Reel Switcher (Flagship vs Live Workbench)
  const demoVideo = document.getElementById("kinesis-demo-video");
  const chapterBar = document.getElementById("chapter-bar");
  const chapterBtns = Array.from(document.querySelectorAll(".chapter-btn"));
  const btnFlagship = document.getElementById("btn-reel-flagship");
  const btnWorkbench = document.getElementById("btn-reel-workbench");
  const metaLabel = document.getElementById("video-meta-label");
  const dlLink = document.getElementById("video-download-link");

  function switchReel(mode) {
    if (!demoVideo) return;
    const isWb = mode === "workbench";
    const src = isWb ? "./assets/kinesis_workbench_demo.mp4" : "./assets/kinesis_demo.mp4";
    demoVideo.pause();
    demoVideo.src = src;
    demoVideo.load();
    if (dlLink) dlLink.href = src;
    if (btnFlagship) btnFlagship.classList.toggle("primary", !isWb);
    if (btnWorkbench) btnWorkbench.classList.toggle("primary", isWb);
    if (chapterBar) chapterBar.style.display = isWb ? "none" : "";
    if (metaLabel) {
      const en = isWb
        ? "kinesis_workbench_demo.mp4 · 1920×1080 @ 30fps · 38s · Uncut Live Recorded 3D Studio & /#benchmarks Reel"
        : "kinesis_demo.mp4 · 1920×1080 @ 30fps · 78s · Real Live 3D Studio + GPU Code2Video v2 + Voiceover";
      const zh = isWb
        ? "kinesis_workbench_demo.mp4 · 1920×1080 @ 30fps · 38秒 · 纯实景 3D 工作室与 /#benchmarks 录制合集"
        : "kinesis_demo.mp4 · 1920×1080 @ 30fps · 78秒 · 实景工作台录屏 + GPU Code2Video v2 动效 + 英文配音";
      metaLabel.setAttribute("data-en", en);
      metaLabel.setAttribute("data-zh", zh);
      metaLabel.textContent = (root.getAttribute("data-lang") === "zh") ? zh : en;
    }
  }

  if (btnFlagship) btnFlagship.addEventListener("click", () => switchReel("flagship"));
  if (btnWorkbench) btnWorkbench.addEventListener("click", () => switchReel("workbench"));

  function highlightChapter(sec) {
    let best = chapterBtns[0];
    for (const btn of chapterBtns) {
      const t = parseFloat(btn.getAttribute("data-seek") || "0");
      if (sec + 0.15 >= t) best = btn;
    }
    chapterBtns.forEach((b) => b.classList.toggle("active", b === best));
  }

  chapterBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = parseFloat(btn.getAttribute("data-seek") || "0");
      if (demoVideo) {
        demoVideo.currentTime = target;
        demoVideo.play().catch(() => {});
      }
      highlightChapter(target);
    });
  });

  if (demoVideo) {
    demoVideo.addEventListener("timeupdate", () => {
      highlightChapter(demoVideo.currentTime || 0);
    });
  }

  // 4. Interactive Visual Gallery Filters
  const filterPills = Array.from(document.querySelectorAll(".filter-pill"));
  const galleryCards = Array.from(document.querySelectorAll(".gallery-card"));

  filterPills.forEach((pill) => {
    pill.addEventListener("click", () => {
      const cat = pill.getAttribute("data-filter") || "all";
      filterPills.forEach((p) => p.classList.toggle("active", p === pill));
      galleryCards.forEach((card) => {
        const cardCat = card.getAttribute("data-cat") || "";
        card.classList.toggle("hidden", cat !== "all" && cardCat !== cat);
      });
    });
  });

  // 5. Quantitative Benchmark Tabs
  const tabBtns = Array.from(document.querySelectorAll(".tab-btn"));
  const tabPanels = Array.from(document.querySelectorAll(".tab-panel"));

  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.getAttribute("data-tab");
      tabBtns.forEach((b) => b.classList.toggle("active", b === btn));
      tabPanels.forEach((p) => p.classList.toggle("active", p.id === id));
    });
  });

  // 6. Click-to-Zoom Lightbox Modal
  const lb = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightbox-img");
  const lbCap = document.getElementById("lightbox-cap");
  const lbClose = document.getElementById("lightbox-close");

  document.querySelectorAll("[data-zoomable]").forEach((el) => {
    el.addEventListener("click", () => {
      const img = el.tagName === "IMG" ? el : el.querySelector("img");
      if (!img || !lb || !lbImg) return;
      lbImg.src = img.getAttribute("data-fullsrc") || img.src;
      lbImg.alt = img.alt || "";
      if (lbCap) {
        const isZh = (root.getAttribute("data-lang") || "en") === "zh";
        lbCap.textContent = (isZh ? img.getAttribute("data-cap-zh") : img.getAttribute("data-cap-en")) || img.alt || "";
      }
      lb.classList.add("open");
    });
  });

  function closeLightbox() {
    if (lb) lb.classList.remove("open");
  }
  if (lbClose) lbClose.addEventListener("click", closeLightbox);
  if (lb) {
    lb.addEventListener("click", (e) => {
      if (e.target === lb) closeLightbox();
    });
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeLightbox();
  });

  // 7. One-Click Copy Buttons
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const targetId = btn.getAttribute("data-copy");
      const el = targetId ? document.getElementById(targetId) : null;
      if (!el) return;
      const orig = btn.textContent;
      try {
        await navigator.clipboard.writeText(el.textContent || "");
        btn.textContent = (root.getAttribute("data-lang") === "zh") ? "已复制 ✓" : "Copied ✓";
      } catch (_) {
        btn.textContent = "Copy";
      }
      setTimeout(() => {
        btn.textContent = orig;
      }, 1500);
    });
  });
})();
