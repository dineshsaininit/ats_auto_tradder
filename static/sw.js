// Installable-app service worker. Live data (API, websocket) always goes to the network; only the app shell
// is kept so the app opens instantly and shows a clear message when the phone is offline.
const SHELL = 'aasiom-shell-v1';
const FILES = ['/', '/static/logo.png', '/static/icon-192.png', '/static/icon-512.png', '/manifest.webmanifest'];
self.addEventListener('install', e => { e.waitUntil(caches.open(SHELL).then(c => c.addAll(FILES)).then(() => self.skipWaiting())); });
self.addEventListener('activate', e => { e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== SHELL).map(k => caches.delete(k)))).then(() => self.clients.claim())); });
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET' || u.pathname.startsWith('/api/') || u.pathname.startsWith('/ws')) return;   // never cache trading data
  e.respondWith(fetch(e.request).then(r => { if (r.ok && (u.pathname === '/' || u.pathname.startsWith('/static/'))) { const c = r.clone(); caches.open(SHELL).then(x => x.put(e.request, c)); } return r; })
    .catch(() => caches.match(e.request).then(r => r || new Response('<h2 style="font-family:sans-serif;color:#ccc;background:#060b14;padding:40px">Offline - connect to the internet and Tailscale, then reopen AASIOM.</h2>', {headers: {'Content-Type': 'text/html'}}))));
});
