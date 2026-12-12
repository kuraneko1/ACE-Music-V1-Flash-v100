const CACHE_NAME = "acemusic-pwa-v2";
const CACHEABLE_PATHS = new Set([
  "/manifest.webmanifest",
  "/icon-192.png",
  "/icon-512.png",
  "/apple-touch-icon.png",
  "/logo.jpg"
]);
const PRECACHE = [...CACHEABLE_PATHS];
const VERSION_CACHE_KEY = "/__sw_page_version__";

let knownPageVersion = null;
let versionSync = Promise.resolve();

function clearAllCaches() {
  return caches.keys().then((keys) => Promise.all(keys.map((k) => caches.delete(k))));
}

function syncPageVersion(version) {
  if (!version) return Promise.resolve();
  versionSync = versionSync.then(async () => {
    if (knownPageVersion === null) {
      try {
        const cache = await caches.open(CACHE_NAME);
        const marker = await cache.match(VERSION_CACHE_KEY);
        if (marker) knownPageVersion = await marker.text();
      } catch {}
    }
    if (knownPageVersion && knownPageVersion !== version) {
      await clearAllCaches();
    }
    if (knownPageVersion !== version) {
      knownPageVersion = version;
      try {
        const cache = await caches.open(CACHE_NAME);
        await cache.put(
          VERSION_CACHE_KEY,
          new Response(version, { headers: { "Content-Type": "text/plain" } })
        );
      } catch {}
    }
  }).catch(() => {});
  return versionSync;
}

function offlineResponse() {
  const html = `<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ACE Music Offline</title><style>body{margin:0;min-height:100vh;display:grid;place-items:center;background:#050505;color:#f6f6f6;font:16px/1.6 system-ui,sans-serif;padding:24px;text-align:center}code{background:#1f1f1f;padding:2px 6px;border-radius:6px}</style><main><p>ACE Music local service is offline. Start <code>acemusic serve</code> and reload.</p></main>`;
  return new Response(html, {
    status: 503,
    statusText: "Service Unavailable",
    headers: {
      "Content-Type": "text/html; charset=utf-8",
      "Cache-Control": "no-store"
    }
  });
}

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(PRECACHE)).catch(() => {})
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("message", (event) => {
  const type = event.data && event.data.type;
  const replyPort = event.ports && event.ports[0];
  if (type === "CLEAR_CACHES") {
    knownPageVersion = null;
    event.waitUntil(
      clearAllCaches().finally(() => {
        if (replyPort) replyPort.postMessage({ ok: true });
      })
    );
  } else if (type === "UNREGISTER") {
    knownPageVersion = null;
    event.waitUntil(
      clearAllCaches()
        .then(() => self.registration.unregister())
        .finally(() => {
          if (replyPort) replyPort.postMessage({ ok: true });
        })
    );
  }
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  if (url.pathname.startsWith("/api/")) return;

  if (req.mode === "navigate") {
    event.respondWith(
      fetch(req)
        .then((res) => {
          const version = res.headers.get("X-Page-Version");
          if (version) event.waitUntil(syncPageVersion(version));
          return res;
        })
        .catch(() => offlineResponse())
    );
    return;
  }

  if (!CACHEABLE_PATHS.has(url.pathname)) {
    event.respondWith(
      fetch(req)
        .then((res) => {
          const version = res.headers.get("X-Page-Version");
          if (version) event.waitUntil(syncPageVersion(version));
          return res;
        })
        .catch(() => Response.error())
    );
    return;
  }

  event.respondWith(
    fetch(req)
      .then((res) => {
        const version = res.headers.get("X-Page-Version");
        if (res && res.ok && res.type === "basic") {
          const copy = res.clone();
          event.waitUntil(
            syncPageVersion(version)
              .then(() => caches.open(CACHE_NAME).then((cache) => cache.put(req, copy)))
              .catch(() => {})
          );
        } else if (version) {
          event.waitUntil(syncPageVersion(version));
        }
        return res;
      })
      .catch(() => caches.match(req).then((hit) => hit || Response.error()))
  );
});
