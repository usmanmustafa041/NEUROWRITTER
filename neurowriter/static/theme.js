(() => {
  const toggle = document.getElementById("theme-toggle");
  if (!toggle) return;
  const stored = localStorage.getItem("neurowriter-theme");
  const apply = (theme) => {
    document.documentElement.dataset.theme = theme;
    toggle.setAttribute("aria-label", `Switch to ${theme === "dark" ? "light" : "dark"} theme`);
    toggle.title = toggle.getAttribute("aria-label");
    toggle.firstElementChild.textContent = theme === "dark" ? "☀" : "◐";
  };
  apply(stored || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  toggle.addEventListener("click", () => { const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark"; localStorage.setItem("neurowriter-theme", next); apply(next); });
})();
