const LANGUAGE_STORAGE_KEY = "mlb-dashboard-language-v1";
const PATCH_FLAG = "__mlbLocaleSyncInstalled";

function resolveLocale(language) {
  return language === "zh-TW" ? "zh-TW" : "en-US";
}

function readInitialLanguage() {
  if (typeof window === "undefined") return "en";
  try {
    return window.localStorage.getItem(LANGUAGE_STORAGE_KEY) === "zh-TW" ? "zh-TW" : "en";
  } catch {
    return "en";
  }
}

let activeLocale = resolveLocale(readInitialLanguage());

function wrapIntlConstructor(OrigCtor) {
  if (typeof OrigCtor !== "function") return OrigCtor;
  function LocaleSyncedCtor(locales, options) {
    const resolved = locales === undefined ? activeLocale : locales;
    return new OrigCtor(resolved, options);
  }
  LocaleSyncedCtor.prototype = OrigCtor.prototype;
  Object.setPrototypeOf(LocaleSyncedCtor, OrigCtor);
  if (typeof OrigCtor.supportedLocalesOf === "function") {
    LocaleSyncedCtor.supportedLocalesOf = OrigCtor.supportedLocalesOf.bind(OrigCtor);
  }
  return LocaleSyncedCtor;
}

export function installIntlLocaleSync() {
  if (typeof globalThis === "undefined" || typeof globalThis.Intl !== "object" || !globalThis.Intl) {
    return;
  }
  if (globalThis.Intl[PATCH_FLAG]) return;

  try {
    globalThis.Intl.NumberFormat = wrapIntlConstructor(globalThis.Intl.NumberFormat);
    globalThis.Intl.DateTimeFormat = wrapIntlConstructor(globalThis.Intl.DateTimeFormat);
    if (typeof globalThis.Intl.DisplayNames === "function") {
      globalThis.Intl.DisplayNames = wrapIntlConstructor(globalThis.Intl.DisplayNames);
    }
    globalThis.Intl[PATCH_FLAG] = true;
  } catch {
    // Graceful no-op in frozen/restricted environments.
  }
}

export function syncIntlLocale(language) {
  activeLocale = resolveLocale(language);
  installIntlLocaleSync();
  if (typeof document !== "undefined" && document.documentElement) {
    document.documentElement.lang = language === "zh-TW" ? "zh-TW" : "en";
  }
  return activeLocale;
}

export function getActiveIntlLocale() {
  return activeLocale;
}

installIntlLocaleSync();
