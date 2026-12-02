(() => {
  const storageKey = "closer-color-mode";
  const systemTheme = window.matchMedia("(prefers-color-scheme: dark)");
  let preference = null;
  try {
    const saved = localStorage.getItem(storageKey);
    if (saved === "light" || saved === "dark") preference = saved;
  } catch {
    // The system theme still applies when browser storage is unavailable.
  }

  function applyTheme() {
    const dark = preference === "dark" || (preference === null && systemTheme.matches);
    document.documentElement.classList.toggle("dark", dark);
    document.querySelector("[data-theme-toggle]")?.setAttribute("aria-pressed", String(dark));
    document.dispatchEvent(new Event("themechange"));
  }

  applyTheme();
  systemTheme.addEventListener("change", () => {
    if (preference === null) applyTheme();
  });
  document.addEventListener("DOMContentLoaded", () => {
    const button = document.querySelector("[data-theme-toggle]");
    applyTheme();
    button?.addEventListener("click", () => {
      preference = document.documentElement.classList.contains("dark") ? "light" : "dark";
      applyTheme();
      try {
        localStorage.setItem(storageKey, preference);
      } catch {
        // Keep the current page's selection when persistence is unavailable.
      }
    });
  });
})();
