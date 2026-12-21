// The chosen theme, before the first paint: a module would run after it and the page would
// blink. "light" or "dark"; without a choice the page follows the system. app.mjs changes it.
{
  let theme = null;
  try {
    theme = localStorage.getItem("mc_theme");
  } catch {
    // storage is off in this browser: follow the system
  }
  if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;
}
